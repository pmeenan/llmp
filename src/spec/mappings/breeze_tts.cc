// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Breeze-TTS-2 declarative mappings (slice P6b; written from BreezeBlue's
// BreezeForConditionalGeneration, BreezeBackboneAdapter, BreezeDepthDecoderForCausalLM,
// and T5Gemma2TextEncoder):
//
// 1. BreezeTtsBackboneMapping (Stage 0 token stage): 28-layer Qwen3 decoder
//    (`backbone_model.*`, `backbone_config.*`) with tied 16-codebook audio
//    embedding table (`depth_decoder.model.embed_tokens.weight`, [32816, 2048]
//    = 16 * 2051 rows via `embedding.sum` `table_groups = 16`) and `lm_head.weight`
//    ([2052, 2048], where index 2051 is `backbone_eos_token_id` and 2048..2050
//    are reserved).
// 2. BreezeTtsPredictorMapping (`--component predictor`, Stage 1 typed stage):
//    12-layer Llama-style depth decoder (`depth_decoder.*`, `depth_decoder_config.*`)
//    with Llama-3 RoPE scaling, `inputs_embeds_projector.weight` ([1024, 2048]),
//    and 3-D `codebooks_head.weight` ([15, 1024, 2051]), unrolled into one graph
//    per frame choosing codebooks 1..15 in [0, 2047] on-device (slicing off the
//    reserved 2048..2050 logits before `sample.rows`).
// 3. BreezeTtsTextEncoderMapping (`--component text_encoder`, Stage 3 typed stage):
//    26-layer bidirectional T5Gemma2 text encoder (`text_encoder.*`,
//    `text_encoder_config.*`) with sqrt(1152) scaled embeddings, zero-centered
//    RMSNorm (4 per layer + per-head QK norm), 5:1 sliding(512):full attention
//    (linear RoPE factor 8 on full layers), GELU-tanh GLU FFN, and linear
//    `text_encoder_proj.weight` ([2048, 1152]).

#include "spec/mappings/breeze_tts.h"

#include <array>
#include <span>
#include <string_view>

#include "spec/expr.h"
#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

using enum ValueType;

// ------------------------------------------------------------ shared config bookkeeping

constexpr std::string_view kBackboneKeys = "the backbone stage's (breeze mapping)";
constexpr std::string_view kDepthKeys = "the depth decoder stage's (breeze_tts_predictor)";
constexpr std::string_view kTextEncKeys = "the text encoder stage's (breeze_tts_text_encoder)";
constexpr std::string_view kCodecKeys = "the bundled codec config (unused Mimi / audio_tokenizer)";
constexpr std::string_view kSpecialTokKeys = "text encoder special token table (speech runner)";
constexpr std::string_view kBookkeeping = "transformers PretrainedConfig bookkeeping";

// ============================================================================
// 1. Backbone (Stage 0 token stage — Qwen3ForCausalLM adapter)
// ============================================================================
namespace backbone {

constexpr std::string_view kAudioTable = "audio_embd.weight";
constexpr std::string_view kCodecHead = "codec_output.weight";

constexpr std::array kSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.sum"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kTensors = {
    TensorRule{.pattern = kAudioTable, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v"},
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = kCodecHead, .slot = "output", .role = "weight"},
};

constexpr std::array kAliases{
    TensorAlias{"depth_decoder.model.embed_tokens.weight", kAudioTable},
    TensorAlias{"backbone_model.layers.{layer}.input_layernorm.weight", names::kAttnNorm.gguf},
    TensorAlias{"backbone_model.layers.{layer}.self_attn.q_proj.weight", names::kAttnQ.gguf},
    TensorAlias{"backbone_model.layers.{layer}.self_attn.k_proj.weight", names::kAttnK.gguf},
    TensorAlias{"backbone_model.layers.{layer}.self_attn.v_proj.weight", names::kAttnV.gguf},
    TensorAlias{"backbone_model.layers.{layer}.self_attn.q_norm.weight", names::kAttnQNorm.gguf},
    TensorAlias{"backbone_model.layers.{layer}.self_attn.k_norm.weight", names::kAttnKNorm.gguf},
    TensorAlias{"backbone_model.layers.{layer}.self_attn.o_proj.weight", names::kAttnOutput.gguf},
    TensorAlias{"backbone_model.layers.{layer}.post_attention_layernorm.weight",
                names::kFfnNorm.gguf},
    TensorAlias{"backbone_model.layers.{layer}.mlp.gate_proj.weight", names::kFfnGate.gguf},
    TensorAlias{"backbone_model.layers.{layer}.mlp.up_proj.weight", names::kFfnUp.gguf},
    TensorAlias{"backbone_model.layers.{layer}.mlp.down_proj.weight", names::kFfnDown.gguf},
    TensorAlias{"backbone_model.norm.weight", names::kOutputNorm.gguf},
    TensorAlias{"lm_head.weight", kCodecHead},
};

constexpr std::array kParams{
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "table_rows", "breeze.audio_vocab_size", kInt),
    FromKey("embedding", "table_groups", "breeze.audio_num_codebooks", kInt),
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
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Require("hidden_act", "silu", false),
    Require("breeze.backbone_model_type", "qwen3", false),
    ParamRule{.key = "breeze.tie_codebooks_embeddings",
              .type = kBool,
              .value = {.flag = true},
              .optional = false},
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "use_sliding_window", .type = kBool, .value = {.flag = false}, .optional = true},
};

constexpr std::array kKeyAliases{
    KeyAlias{"backbone_config.head_dim", "attention.key_length"},
    KeyAlias{"backbone_config.hidden_act", "hidden_act"},
    KeyAlias{"backbone_config.hidden_size", "embedding_length"},
    KeyAlias{"backbone_config.intermediate_size", "feed_forward_length"},
    KeyAlias{"backbone_config.max_position_embeddings", "context_length"},
    KeyAlias{"backbone_config.num_attention_heads", "attention.head_count"},
    KeyAlias{"backbone_config.num_hidden_layers", "block_count"},
    KeyAlias{"backbone_config.num_key_value_heads", "attention.head_count_kv"},
    KeyAlias{"backbone_config.rms_norm_eps", "attention.layer_norm_rms_epsilon"},
    KeyAlias{"backbone_config.rope_theta", "rope.freq_base"},
    KeyAlias{"backbone_config.attention_bias", "attention_bias"},
    KeyAlias{"backbone_config.use_sliding_window", "use_sliding_window"},
    KeyAlias{"audio_vocab_size", "breeze.audio_vocab_size"},
    KeyAlias{"audio_num_codebooks", "breeze.audio_num_codebooks"},
    KeyAlias{"backbone_model_type", "breeze.backbone_model_type"},
    KeyAlias{"tie_codebooks_embeddings", "breeze.tie_codebooks_embeddings"},
};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"architectures", kBookkeeping},
    AuxiliaryNamespace{"transformers_version", kBookkeeping},
    AuxiliaryNamespace{"dtype", kBookkeeping},
    AuxiliaryNamespace{"torch_dtype", kBookkeeping},
    AuxiliaryNamespace{"model_type", kBookkeeping},
    AuxiliaryNamespace{"use_cache", kBookkeeping},
    AuxiliaryNamespace{"initializer_range", "training weight init"},
    AuxiliaryNamespace{"attention_dropout", "training dropout"},
    AuxiliaryNamespace{"attention_bias", "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"head_dim", "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"hidden_act", "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"hidden_size", "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"intermediate_size",
                       "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"max_position_embeddings",
                       "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"mlp_bias", "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"num_attention_heads",
                       "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"num_hidden_layers",
                       "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"num_key_value_heads",
                       "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"rms_norm_eps", "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"rope_theta", "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"bos_token_id", "tokenizer special token"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer special token"},
    AuxiliaryNamespace{"pad_token_id", "tokenizer special token"},
    AuxiliaryNamespace{"tie_word_embeddings", "lm_head is untied"},
    AuxiliaryNamespace{"vocab_size", "audio_vocab_size (2051)"},
    AuxiliaryNamespace{"audio_embed_size", "same as hidden_size (2048)"},
    AuxiliaryNamespace{"audio_token_id", "audio prompt placeholder"},
    AuxiliaryNamespace{"audio_eos_token_id", "audio prompt EOS placeholder"},
    AuxiliaryNamespace{"backbone_flavor", "BreezeConfig preset label"},
    AuxiliaryNamespace{"decoder_flavor", "BreezeConfig preset label"},
    AuxiliaryNamespace{"codebook_eos_token_id", "codebook EOS marker"},
    AuxiliaryNamespace{"codebook_pad_token_id", "codebook pad marker"},
    AuxiliaryNamespace{"depth_header_loss_weight", "training loss weight"},
    AuxiliaryNamespace{"num_codebooks", "duplicated by audio_num_codebooks"},
    AuxiliaryNamespace{"rope_scaling.", "top-level BreezeConfig (backbone uses backbone_config)"},
    AuxiliaryNamespace{"text_vocab_size", "text encoder vocabulary size"},
    AuxiliaryNamespace{"text_encoder_bucket_max_length_ratio", "training bucket parameter"},
    AuxiliaryNamespace{"text_encoder_proj_type", "text encoder projection type"},
    AuxiliaryNamespace{"codec_config.", kCodecKeys},
    AuxiliaryNamespace{"depth_decoder_config.", kDepthKeys},
    AuxiliaryNamespace{"text_encoder_config.", kTextEncKeys},
    AuxiliaryNamespace{"text_encoder_lora_config.", kTextEncKeys},
    AuxiliaryNamespace{"text_encoder_special_tokens_config.", kSpecialTokKeys},
    AuxiliaryNamespace{"backbone_config.architectures", kBookkeeping},
    AuxiliaryNamespace{"backbone_config.attention_dropout", "training dropout"},
    AuxiliaryNamespace{"backbone_config.bos_token_id", "unused Qwen3 token id"},
    AuxiliaryNamespace{"backbone_config.eos_token_id", "unused Qwen3 token id"},
    AuxiliaryNamespace{"backbone_config.initializer_range", "training weight init"},
    AuxiliaryNamespace{"backbone_config.max_window_layers", "unused when use_sliding_window=false"},
    AuxiliaryNamespace{"backbone_config.model_type", "backbone_model_type checked above"},
    AuxiliaryNamespace{"backbone_config.tie_word_embeddings", "unused Qwen3 flag"},
    AuxiliaryNamespace{"backbone_config.torch_dtype", kBookkeeping},
    AuxiliaryNamespace{"backbone_config.transformers_version", kBookkeeping},
    AuxiliaryNamespace{"backbone_config.use_cache", kBookkeeping},
    AuxiliaryNamespace{"backbone_config.vocab_size", "unused Qwen3 vocab (lm_head is [2052,2048])"},
};

constexpr std::array<std::string_view, 8> kIgnoredPrefixes{
    "text_encoder.",
    "text_encoder_proj.",
    "codec_model.",
    "depth_decoder.model.layers.",
    "depth_decoder.model.norm.",
    "depth_decoder.model.inputs_embeds_projector.",
    "depth_decoder.codebooks_head.",
    "embed_text_tokens.",
};
constexpr std::array<std::string_view, 3> kNulls{
    "backbone_config.rope_scaling",
    "backbone_config.sliding_window",
    "backbone_model_name_or_path",
};
constexpr std::array<std::string_view, 1> kContainers{"safetensors"};

constexpr std::array kDialects{
    SourceDialect{.architecture = "breeze",
                  .container = "safetensors",
                  .parts = kHfMatrixParts,
                  .tensor_aliases = kAliases,
                  .key_aliases = kKeyAliases,
                  .auxiliary = kAuxiliary,
                  .semantic = kHfSemantic,
                  .null_semantics = kNulls,
                  .ignored_tensor_prefixes = kIgnoredPrefixes},
};

constexpr Mapping kMapping{
    .architecture = "breeze",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kTensors,
    .params = kParams,
    .containers = kContainers,
    .extended_components = true,
    .dialects = kDialects,
};

}  // namespace backbone

// ============================================================================
// 2. Depth Decoder (`--component predictor`, Stage 1 typed stage)
// ============================================================================
namespace predictor {

using ex::B;
using ex::E;
using ex::I;
using ex::Idx;
using ex::S;
using ex::TensorDim;
using ex::V;
using K = ExprKind;

constexpr RecipeParam P(std::string_view name, const RecipeValue& value) {
  return {.name = name, .value = value};
}
constexpr RecipeWeight W(std::string_view role, std::string_view tensor) {
  return {.role = role, .tensor = tensor};
}
constexpr RecipeRef Link(std::string_view name) {
  return {.kind = RecipeRefKind::kNamedValue, .name = name};
}
constexpr RecipeRef Input() { return {.kind = RecipeRefKind::kStageInput}; }
constexpr RecipeRef Codes() { return {.kind = RecipeRefKind::kHostPort, .port = 0}; }
constexpr RecipeRef SampleRows() { return {.kind = RecipeRefKind::kHostPort, .port = 1}; }
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}
constexpr RecipeStep Repeat(const RecipeRepeat& repeat) {
  return {.kind = RecipeStep::Kind::kRepeat, .repeat = &repeat};
}
constexpr RecipeNode Pair(std::string_view name, std::string_view kind,
                          std::span<const RecipeParam> params, RecipeRef input,
                          RecipeRef auxiliary) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .input = input,
          .auxiliary = auxiliary,
          .has_auxiliary = true};
}

#define LLMP_DD(KEY) "depth_decoder_config." KEY
constexpr auto kCodebooks = V(LLMP_DD("num_codebooks"));
constexpr auto kVocab = V(LLMP_DD("vocab_size"));
constexpr auto kHidden = V(LLMP_DD("hidden_size"));
constexpr auto kIntermediate = V(LLMP_DD("intermediate_size"));
constexpr auto kHeads = V(LLMP_DD("num_attention_heads"));
constexpr auto kKvHeads = V(LLMP_DD("num_key_value_heads"));
constexpr auto kHeadDim = V(LLMP_DD("head_dim"));
constexpr auto kLayers = V(LLMP_DD("num_hidden_layers"));
constexpr auto kRmsEps = V(LLMP_DD("rms_norm_eps"));
constexpr auto kRopeTheta = V(LLMP_DD("rope_theta"));
constexpr auto kAttentionBias = V(LLMP_DD("attention_bias"));
constexpr auto kHiddenAct = V(LLMP_DD("hidden_act"));
constexpr auto kBackboneWidth = V(LLMP_DD("backbone_hidden_size"));
constexpr auto kRopeFactor = V(LLMP_DD("rope_scaling.factor"));
constexpr auto kRopeOrigCtx = V(LLMP_DD("rope_scaling.original_max_position_embeddings"));
constexpr auto kRopeLowFreq = V(LLMP_DD("rope_scaling.low_freq_factor"));
constexpr auto kRopeHighFreq = V(LLMP_DD("rope_scaling.high_freq_factor"));
#undef LLMP_DD
constexpr auto kCodecSize = V("codec_config.codebook_size");

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kFalse = B(false);
constexpr auto kTrue = B(true);
constexpr auto kAxisRows = I(1);
constexpr auto kAxisChannels = I(2);
constexpr auto kQueryWidth = E(K::kMultiply, kHeads, kHeadDim);
constexpr auto kKeyWidth = E(K::kMultiply, kKvHeads, kHeadDim);
constexpr auto kRopeScale = ex::U(K::kReciprocal, kRopeFactor);
constexpr auto kOutputHeads = E(K::kSubtract, kCodebooks, kOne);

constexpr std::array<std::string_view, 0> kNoOthers{};
constexpr Expr kIsSilu{.kind = K::kMatchText,
                       .literal = true,
                       .name = "silu",
                       .left = &kHiddenAct,
                       .names = kNoOthers};
constexpr auto kSiluName = S("silu");
constexpr auto kSilu = ex::Select(kIsSilu, kSiluName, kSiluName);

// Code 0 lookup from packed [16 * 2051, 2048] embed_tokens (offset 0).
constexpr std::string_view kEmbedTable = "depth_decoder.model.embed_tokens.weight";
constexpr auto kEmbedRows = TensorDim(kEmbedTable, 0);
const std::array kCode0P{P("codebooks", kOne),     P("index", kZero), P("entries", kEmbedRows),
                         P("dim", kBackboneWidth), P("rows", kTrue),  P("normalized", kFalse)};
const std::array kCode0W{W("table", kEmbedTable)};
const RecipeNode kCode0{.name = "dd.code0",
                        .component_kind = "lookup.codebook",
                        .params = kCode0P,
                        .weights = kCode0W,
                        .input = Codes()};
const std::array kConcatP{P("axis", kAxisRows)};
const RecipeNode kFirstRows =
    Pair("dd.rows.0", "concat.spatial", kConcatP, Input(), Link("dd.code0"));
const std::array kInProjP{P("in_channels", kBackboneWidth), P("out_channels", kHidden),
                          P("bias", kFalse)};
const std::array kInProjW{W("weight", "depth_decoder.model.inputs_embeds_projector.weight")};
const RecipeNode kInProj{.name = "dd.in",
                         .component_kind = "projection.spatial",
                         .params = kInProjP,
                         .weights = kInProjW,
                         .input = Link("dd.rows.0")};

// Step g (0..14): choose code g + 1 from the first g + 2 rows.
constexpr auto kStep = Idx("g");
constexpr auto kStepRows = E(K::kAdd, kStep, kTwo);
const std::array kMaskP{P("window", kZero), P("blocks", kStepRows)};
const RecipeNode kMask{.name = "dd.{g}.mask",
                       .component_kind = "mask.causal",
                       .params = kMaskP,
                       .input = Link("dd.{g}.in")};

constexpr auto kLayer = Idx("layer");
constexpr RecipeNode LayerNode(std::string_view name, std::string_view kind,
                               std::span<const RecipeParam> params,
                               std::span<const RecipeWeight> weights, RecipeRef input) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .weights = weights,
          .input = input,
          .group = RecipeGroupKind::kLayer,
          .group_index = kLayer};
}
constexpr RecipeNode LayerPair(std::string_view name, std::string_view kind,
                               std::span<const RecipeParam> params, std::string_view input,
                               std::string_view auxiliary) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .input = Link(input),
          .auxiliary = Link(auxiliary),
          .has_auxiliary = true,
          .group = RecipeGroupKind::kLayer,
          .group_index = kLayer};
}
constexpr RecipeNode Residual(std::string_view name, std::string_view branch,
                              std::string_view stream) {
  return {.name = name,
          .component_kind = "residual.spatial",
          .input = Link(branch),
          .auxiliary = Link(stream),
          .has_auxiliary = true};
}

#define LLMP_DDL(TENSOR) "depth_decoder.model.layers.{layer}." TENSOR
const std::array kNormP{P("channels", kHidden), P("eps", kRmsEps)};
const std::array kAttnNormW{W("weight", LLMP_DDL("input_layernorm.weight"))};
const std::array kMlpNormW{W("weight", LLMP_DDL("post_attention_layernorm.weight"))};
const std::array kQP{P("in_channels", kHidden), P("out_channels", kQueryWidth),
                     P("bias", kAttentionBias)};
const std::array kKvP{P("in_channels", kHidden), P("out_channels", kKeyWidth),
                      P("bias", kAttentionBias)};
const std::array kOP{P("in_channels", kQueryWidth), P("out_channels", kHidden),
                     P("bias", kAttentionBias)};
const std::array kQW{W("weight", LLMP_DDL("self_attn.q_proj.weight"))};
const std::array kKW{W("weight", LLMP_DDL("self_attn.k_proj.weight"))};
const std::array kVW{W("weight", LLMP_DDL("self_attn.v_proj.weight"))};
const std::array kOW{W("weight", LLMP_DDL("self_attn.o_proj.weight"))};
const std::array kQRopeP{P("heads", kHeads),
                         P("base", kRopeTheta),
                         P("layout", S("sequence")),
                         P("blocks", kStepRows),
                         P("llama3", kTrue),
                         P("scale", kRopeScale),
                         P("original_context", kRopeOrigCtx),
                         P("low_freq_factor", kRopeLowFreq),
                         P("high_freq_factor", kRopeHighFreq)};
const std::array kKRopeP{P("heads", kKvHeads),
                         P("base", kRopeTheta),
                         P("layout", S("sequence")),
                         P("blocks", kStepRows),
                         P("llama3", kTrue),
                         P("scale", kRopeScale),
                         P("original_context", kRopeOrigCtx),
                         P("low_freq_factor", kRopeLowFreq),
                         P("high_freq_factor", kRopeHighFreq)};
const std::array kChannelConcatP{P("axis", kAxisChannels)};
const std::array kAttendP{P("blocks", kStepRows), P("heads", kHeads), P("kv_heads", kKvHeads)};
const std::array kUpP{P("in_channels", kHidden), P("out_channels", kIntermediate)};
const std::array kDownP{P("in_channels", kIntermediate), P("out_channels", kHidden)};
const std::array kGateW{W("weight", LLMP_DDL("mlp.gate_proj.weight"))};
const std::array kUpW{W("weight", LLMP_DDL("mlp.up_proj.weight"))};
const std::array kDownW{W("weight", LLMP_DDL("mlp.down_proj.weight"))};
const std::array kGluP{P("activation", kSilu)};
#undef LLMP_DDL

const RecipeNode kAttnNorm =
    LayerNode("dd.{g}.{layer}.an", "norm.rms", kNormP, kAttnNormW, Link("dd.{g}.{layer}.in"));
const RecipeNode kQ =
    LayerNode("dd.{g}.{layer}.q", "projection.spatial", kQP, kQW, Link("dd.{g}.{layer}.an"));
const RecipeNode kK =
    LayerNode("dd.{g}.{layer}.k", "projection.spatial", kKvP, kKW, Link("dd.{g}.{layer}.an"));
const RecipeNode kV =
    LayerNode("dd.{g}.{layer}.v", "projection.spatial", kKvP, kVW, Link("dd.{g}.{layer}.an"));
const RecipeNode kQRope =
    LayerNode("dd.{g}.{layer}.qr", "rope.spatial", kQRopeP, {}, Link("dd.{g}.{layer}.q"));
const RecipeNode kKRope =
    LayerNode("dd.{g}.{layer}.kr", "rope.spatial", kKRopeP, {}, Link("dd.{g}.{layer}.k"));
const RecipeNode kQk = LayerPair("dd.{g}.{layer}.qk", "concat.spatial", kChannelConcatP,
                                 "dd.{g}.{layer}.qr", "dd.{g}.{layer}.kr");
const RecipeNode kQkv = LayerPair("dd.{g}.{layer}.qkv", "concat.spatial", kChannelConcatP,
                                  "dd.{g}.{layer}.qk", "dd.{g}.{layer}.v");
const RecipeNode kAttend = LayerPair("dd.{g}.{layer}.att", "attention.spatial", kAttendP,
                                     "dd.{g}.{layer}.qkv", "dd.{g}.mask");
const RecipeNode kO =
    LayerNode("dd.{g}.{layer}.o", "projection.spatial", kOP, kOW, Link("dd.{g}.{layer}.att"));
const RecipeNode kAttnRes = Residual("dd.{g}.{layer}.ar", "dd.{g}.{layer}.o", "dd.{g}.{layer}.in");
const RecipeNode kMlpNorm =
    LayerNode("dd.{g}.{layer}.mn", "norm.rms", kNormP, kMlpNormW, Link("dd.{g}.{layer}.ar"));
const RecipeNode kGate =
    LayerNode("dd.{g}.{layer}.gate", "projection.spatial", kUpP, kGateW, Link("dd.{g}.{layer}.mn"));
const RecipeNode kUp =
    LayerNode("dd.{g}.{layer}.up", "projection.spatial", kUpP, kUpW, Link("dd.{g}.{layer}.mn"));
const RecipeNode kGlu = LayerPair("dd.{g}.{layer}.glu", "glu.spatial", kGluP, "dd.{g}.{layer}.gate",
                                  "dd.{g}.{layer}.up");
const RecipeNode kDown = LayerNode("dd.{g}.{layer}.down", "projection.spatial", kDownP, kDownW,
                                   Link("dd.{g}.{layer}.glu"));
const RecipeNode kMlpRes =
    Residual("dd.{g}.{layer}.out", "dd.{g}.{layer}.down", "dd.{g}.{layer}.ar");
const std::array kLayerSteps{
    Node(kAttnNorm), Node(kQ),   Node(kK),      Node(kV),    Node(kQRope),   Node(kKRope),
    Node(kQk),       Node(kQkv), Node(kAttend), Node(kO),    Node(kAttnRes), Node(kMlpNorm),
    Node(kGate),     Node(kUp),  Node(kGlu),    Node(kDown), Node(kMlpRes)};
const RecipeRepeat kLayersRepeat{.index = "layer",
                                 .count = kLayers,
                                 .body = kLayerSteps,
                                 .input = Link("dd.{g}.in"),
                                 .input_name = "dd.{g}.{layer}.in",
                                 .body_yield = "dd.{g}.{layer}.out",
                                 .yield = "dd.{g}.layers"};
const std::array kFinalNormW{W("weight", "depth_decoder.model.norm.weight")};
const RecipeNode kFinalNorm{.name = "dd.{g}.norm",
                            .component_kind = "norm.rms",
                            .params = kNormP,
                            .weights = kFinalNormW,
                            .input = Link("dd.{g}.layers")};

// Head g reads position g + 1, projects via slice g of [15, 1024, 2051], then
// slices off reserved tokens [2048..2050] so sample.rows chooses strictly in [0, 2047].
const std::array kSliceP{P("start", E(K::kAdd, kStep, kOne)), P("rows", kOne),
                         P("blocks", kStepRows)};
const RecipeNode kSlice{.name = "dd.{g}.step",
                        .component_kind = "slice.spatial",
                        .params = kSliceP,
                        .input = Link("dd.{g}.norm")};
const std::array kHeadP{P("in_channels", kHidden), P("out_channels", kVocab),
                        P("transposed", kTrue), P("slices", kOutputHeads), P("slice", kStep)};
const std::array kHeadW{W("weight", "depth_decoder.codebooks_head.weight")};
const RecipeNode kHeadNode{.name = "dd.{g}.logits_raw",
                           .component_kind = "projection.spatial",
                           .params = kHeadP,
                           .weights = kHeadW,
                           .input = Link("dd.{g}.step")};
const std::array kValidLogitsP{P("axis", kAxisChannels), P("start", kZero), P("rows", kCodecSize)};
const RecipeNode kValidLogits{.name = "dd.{g}.logits",
                              .component_kind = "slice.spatial",
                              .params = kValidLogitsP,
                              .input = Link("dd.{g}.logits_raw")};
const std::array kSampleP{P("block", kStep), P("blocks", kOutputHeads)};
const RecipeNode kChoice =
    Pair("dd.{g}.chosen", "sample.rows", kSampleP, Link("dd.{g}.logits"), SampleRows());

// Chosen code g + 1 -> lookup in embed_tokens at offset (g + 1) * vocab_size,
// project 2048 -> 1024, append as next step's row.
constexpr auto kNextCodebook = E(K::kAdd, kStep, kOne);
constexpr auto kEmbedOffset = E(K::kMultiply, kNextCodebook, kVocab);
const std::array kChosenP{P("channel", kCodecSize), P("entries", kEmbedRows),
                          P("dim", kBackboneWidth), P("offset", kEmbedOffset)};
const std::array kChosenW{W("table", kEmbedTable)};
const RecipeNode kChosenRow{.name = "dd.{g}.code",
                            .component_kind = "lookup.chosen",
                            .params = kChosenP,
                            .weights = kChosenW,
                            .input = Link("dd.{g}.chosen")};
const RecipeNode kCodeProj{.name = "dd.{g}.code.proj",
                           .component_kind = "projection.spatial",
                           .params = kInProjP,
                           .weights = kInProjW,
                           .input = Link("dd.{g}.code")};
const RecipeNode kGrown =
    Pair("dd.{g}.grown", "concat.spatial", kConcatP, Link("dd.{g}.in"), Link("dd.{g}.code.proj"));
const std::array kGrowSteps{Node(kChosenRow), Node(kCodeProj), Node(kGrown)};
const RecipeIf kGrowIf{.condition = E(K::kLess, kStepRows, kCodebooks),
                       .then_steps = kGrowSteps,
                       .input = Link("dd.{g}.in"),
                       .then_yield = "dd.{g}.grown",
                       .else_yield = "dd.{g}.kept",
                       .yield = "dd.{g}.next",
                       .input_name = "dd.{g}.kept"};
const RecipeNode kSoFar =
    Pair("dd.{g}.all", "concat.spatial", kConcatP, Link("dd.{g}.sofar"), Link("dd.{g}.chosen"));
const std::array kSoFarSteps{Node(kSoFar)};
const RecipeIf kSoFarIf{.condition = E(K::kEqual, kStep, kZero),
                        .else_steps = kSoFarSteps,
                        .input = Link("dd.{g}.chosen"),
                        .then_yield = "dd.{g}.first",
                        .else_yield = "dd.{g}.all",
                        .yield = "dd.{g}.out",
                        .input_name = "dd.{g}.first"};
const std::array kStepSteps{Node(kMask),
                            Repeat(kLayersRepeat),
                            Node(kFinalNorm),
                            Node(kSlice),
                            Node(kHeadNode),
                            Node(kValidLogits),
                            Node(kChoice),
                            RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kGrowIf},
                            RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kSoFarIf}};
const RecipeRepeat kStepRepeat{.index = "g",
                               .count = kOutputHeads,
                               .body = kStepSteps,
                               .input = Link("dd.in"),
                               .input_name = "dd.{g}.in",
                               .body_yield = "dd.{g}.next",
                               .yield = "dd.rows.last",
                               .also_input = Link("dd.in"),
                               .also_name = "dd.{g}.sofar",
                               .also_body_yield = "dd.{g}.out",
                               .also_yield = "dd.out"};
const std::array kSteps{Node(kCode0), Node(kFirstRows), Node(kInProj), Repeat(kStepRepeat)};

constexpr auto kFrames = I(4);
constexpr auto kSampleRowWords = I(12);
const RecipeSpatialOperand kPrimary{
    .shape = {.width = kOne, .height = kFrames, .channels = kBackboneWidth, .images = kOne}};
const std::array kHostPorts{
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kFrames, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    RecipeSpatialOperand{.shape = {.width = kSampleRowWords,
                                   .height = E(K::kMultiply, kOutputHeads, kFrames),
                                   .channels = kOne,
                                   .images = kOne},
                         .encoding = format::Encoding::kI32}};
const std::array kOutputs{RecipeSpatialShape{.width = kOne,
                                             .height = E(K::kMultiply, kOutputHeads, kFrames),
                                             .channels = E(K::kAdd, kCodecSize, kTwo),
                                             .images = kOne}};
constexpr std::array kPredictorChecks{
    RecipeCheck{
        .key = "depth_decoder_config.mlp_bias", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "depth_decoder_config.rope_scaling.rope_type",
                .kind = RecipeCheck::Kind::kString,
                .text = "llama3"},
};
const StageRecipe kRecipe{.name = "predictor",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kBackboneWidth,
                          .primary_input = kPrimary,
                          .host_ports = kHostPorts,
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kPredictorChecks};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"architectures", kBookkeeping},
    AuxiliaryNamespace{"transformers_version", kBookkeeping},
    AuxiliaryNamespace{"dtype", kBookkeeping},
    AuxiliaryNamespace{"model_type", kBookkeeping},
    AuxiliaryNamespace{"use_cache", kBookkeeping},
    AuxiliaryNamespace{"initializer_range", "training weight init"},
    AuxiliaryNamespace{"attention_bias", kBackboneKeys},
    AuxiliaryNamespace{"attention_dropout", "training dropout"},
    AuxiliaryNamespace{"audio_embed_size", kBackboneKeys},
    AuxiliaryNamespace{"audio_eos_token_id", kBackboneKeys},
    AuxiliaryNamespace{"audio_num_codebooks", kBackboneKeys},
    AuxiliaryNamespace{"audio_token_id", kBackboneKeys},
    AuxiliaryNamespace{"audio_vocab_size", kBackboneKeys},
    AuxiliaryNamespace{"backbone_config.", kBackboneKeys},
    AuxiliaryNamespace{"backbone_flavor", kBackboneKeys},
    AuxiliaryNamespace{"backbone_model_type", kBackboneKeys},
    AuxiliaryNamespace{"bos_token_id", kBackboneKeys},
    AuxiliaryNamespace{"codebook_eos_token_id", kBackboneKeys},
    AuxiliaryNamespace{"codebook_pad_token_id", kBackboneKeys},
    AuxiliaryNamespace{"codec_config.", kCodecKeys},
    AuxiliaryNamespace{"decoder_flavor", kBackboneKeys},
    AuxiliaryNamespace{"depth_decoder_config.attention_dropout", "training dropout"},
    AuxiliaryNamespace{"depth_decoder_config.audio_embed_size", "same as backbone_hidden_size"},
    AuxiliaryNamespace{"depth_decoder_config.codebook_loss_weights", "training loss weights"},
    AuxiliaryNamespace{"depth_decoder_config.dtype", kBookkeeping},
    AuxiliaryNamespace{"depth_decoder_config.initializer_range", "training weight init"},
    AuxiliaryNamespace{"depth_decoder_config.max_position_embeddings", "RoPE computed per step"},
    AuxiliaryNamespace{"depth_decoder_config.mlp_bias", "false (no bias tensors mapped)"},
    AuxiliaryNamespace{"depth_decoder_config.model_type", kBookkeeping},
    AuxiliaryNamespace{"depth_decoder_config.rope_scaling.rope_type", "llama3 scaling read above"},
    AuxiliaryNamespace{"depth_decoder_config.use_cache", kBookkeeping},
    AuxiliaryNamespace{"depth_header_loss_weight", "training loss weight"},
    AuxiliaryNamespace{"eos_token_id", kBackboneKeys},
    AuxiliaryNamespace{"head_dim", kBackboneKeys},
    AuxiliaryNamespace{"hidden_act", kBackboneKeys},
    AuxiliaryNamespace{"hidden_size", kBackboneKeys},
    AuxiliaryNamespace{"intermediate_size", kBackboneKeys},
    AuxiliaryNamespace{"max_position_embeddings", kBackboneKeys},
    AuxiliaryNamespace{"mlp_bias", kBackboneKeys},
    AuxiliaryNamespace{"num_attention_heads", kBackboneKeys},
    AuxiliaryNamespace{"num_codebooks", kBackboneKeys},
    AuxiliaryNamespace{"num_hidden_layers", kBackboneKeys},
    AuxiliaryNamespace{"num_key_value_heads", kBackboneKeys},
    AuxiliaryNamespace{"pad_token_id", kBackboneKeys},
    AuxiliaryNamespace{"rms_norm_eps", kBackboneKeys},
    AuxiliaryNamespace{"rope_scaling.", kBackboneKeys},
    AuxiliaryNamespace{"rope_theta", kBackboneKeys},
    AuxiliaryNamespace{"text_encoder_bucket_max_length_ratio", kTextEncKeys},
    AuxiliaryNamespace{"text_encoder_config.", kTextEncKeys},
    AuxiliaryNamespace{"text_encoder_lora_config.", kTextEncKeys},
    AuxiliaryNamespace{"text_encoder_proj_type", kTextEncKeys},
    AuxiliaryNamespace{"text_encoder_special_tokens_config.", kSpecialTokKeys},
    AuxiliaryNamespace{"text_vocab_size", kTextEncKeys},
    AuxiliaryNamespace{"tie_codebooks_embeddings", kBackboneKeys},
    AuxiliaryNamespace{"tie_word_embeddings", kBackboneKeys},
    AuxiliaryNamespace{"vocab_size", kBackboneKeys},
};
constexpr std::array<std::string_view, 1> kNulls{"backbone_model_name_or_path"};
constexpr std::array<std::string_view, 6> kIgnoredPrefixes{
    "backbone_model.", "text_encoder.", "text_encoder_proj.",
    "codec_model.",    "lm_head.",      "embed_text_tokens.",
};
constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kSourceArchitectures{"breeze"};

const Mapping kMapping{.architecture = "breeze_tts_predictor",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "predictor",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .null_semantics = kNulls,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace predictor

// ============================================================================
// 3. Text Encoder (`--component text_encoder`, Stage 3 typed stage — T5Gemma2)
// ============================================================================
namespace text_encoder {

using ex::B;
using ex::E;
using ex::I;
using ex::Idx;
using ex::R;
using ex::S;
using ex::TensorDim;
using ex::V;
using K = ExprKind;

constexpr RecipeParam P(std::string_view name, const RecipeValue& value) {
  return {.name = name, .value = value};
}
constexpr RecipeWeight W(std::string_view role, std::string_view tensor) {
  return {.role = role, .tensor = tensor};
}
constexpr RecipeRef Link(std::string_view name) {
  return {.kind = RecipeRefKind::kNamedValue, .name = name};
}
constexpr RecipeRef Input() { return {.kind = RecipeRefKind::kStageInput}; }
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}
constexpr RecipeStep Repeat(const RecipeRepeat& repeat) {
  return {.kind = RecipeStep::Kind::kRepeat, .repeat = &repeat};
}

#define LLMP_TE(KEY) "text_encoder_config." KEY
constexpr auto kHidden = V(LLMP_TE("hidden_size"));
constexpr auto kIntermediate = V(LLMP_TE("intermediate_size"));
constexpr auto kHeads = V(LLMP_TE("num_attention_heads"));
constexpr auto kKvHeads = V(LLMP_TE("num_key_value_heads"));
constexpr auto kHeadDim = V(LLMP_TE("head_dim"));
constexpr auto kLayers = V(LLMP_TE("num_hidden_layers"));
constexpr auto kRmsEps = V(LLMP_TE("rms_norm_eps"));
constexpr auto kSlidingWindow = V(LLMP_TE("sliding_window"));
constexpr auto kQueryScalar = V(LLMP_TE("query_pre_attn_scalar"));
constexpr auto kAttentionBias = V(LLMP_TE("attention_bias"));
constexpr auto kHiddenAct = V(LLMP_TE("hidden_activation"));
constexpr auto kSlidingTheta = V(LLMP_TE("rope_parameters.sliding_attention.rope_theta"));
constexpr auto kFullTheta = V(LLMP_TE("rope_parameters.full_attention.rope_theta"));
constexpr auto kFullFactor = V(LLMP_TE("rope_parameters.full_attention.factor"));
#undef LLMP_TE
constexpr auto kOutWidth = V("hidden_size");  // backbone hidden_size (2048)

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kSix = I(6);
constexpr auto kTwo = I(2);
constexpr auto kFalse = B(false);
constexpr auto kTrue = B(true);
constexpr auto kRealOne = R(1.0);
constexpr auto kQueryWidth = E(K::kMultiply, kHeads, kHeadDim);
constexpr auto kKeyWidth = E(K::kMultiply, kKvHeads, kHeadDim);
constexpr auto kEmbedScale = ex::U(K::kSqrt, kHidden);
constexpr auto kAttnScale = ex::U(K::kRsqrt, kQueryScalar);
constexpr auto kFullRopeScale = ex::U(K::kReciprocal, kFullFactor);

constexpr std::array<std::string_view, 0> kNoOthers{};
constexpr Expr kIsGeluTanh{.kind = K::kMatchText,
                           .literal = true,
                           .name = "gelu_pytorch_tanh",
                           .left = &kHiddenAct,
                           .names = kNoOthers};
constexpr auto kGeluTanhName = S("gelu_tanh");
constexpr auto kGeluTanh = ex::Select(kIsGeluTanh, kGeluTanhName, kGeluTanhName);

// Token embedding [1, T, 1, 1] I32 -> [T, 1, 1152, 1] F32 scaled by sqrt(1152).
constexpr std::string_view kEmbedTable = "text_encoder.embed_tokens.weight";
constexpr auto kVocabRows = TensorDim(kEmbedTable, 0);
const std::array kEmbedP{P("codebooks", kOne),   P("index", kZero), P("entries", kVocabRows),
                         P("dim", kHidden),      P("rows", kFalse), P("normalized", kFalse),
                         P("scale", kEmbedScale)};
const std::array kEmbedW{W("table", kEmbedTable)};
const RecipeNode kEmbed{.name = "te.embed",
                        .component_kind = "lookup.codebook",
                        .params = kEmbedP,
                        .weights = kEmbedW,
                        .input = Input()};

// Bidirectional sliding window mask for sliding_attention layers.
const std::array kSlidingMaskP{P("window", kSlidingWindow), P("bidirectional", kTrue)};
const RecipeNode kSlidingMask{.name = "te.mask.sliding",
                              .component_kind = "mask.causal",
                              .params = kSlidingMaskP,
                              .input = Link("te.embed")};

// 5:1 sliding:full attention pattern: (layer + 1) % 6 == 0 is full_attention.
constexpr auto kLayer = Idx("layer");
constexpr auto kLayerPlus1 = E(K::kAdd, kLayer, kOne);
constexpr auto kLayerDiv6 = E(K::kDivideFloor, kLayerPlus1, kSix);
constexpr auto kLayerMul6 = E(K::kMultiply, kLayerDiv6, kSix);
constexpr auto kIsFull = E(K::kEqual, kLayerPlus1, kLayerMul6);
constexpr auto kLayerTheta = ex::Select(kIsFull, kFullTheta, kSlidingTheta);
constexpr auto kLayerRopeScale = ex::Select(kIsFull, kFullRopeScale, kRealOne);

constexpr RecipeNode LayerNode(std::string_view name, std::string_view kind,
                               std::span<const RecipeParam> params,
                               std::span<const RecipeWeight> weights, RecipeRef input) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .weights = weights,
          .input = input,
          .group = RecipeGroupKind::kLayer,
          .group_index = kLayer};
}
constexpr RecipeNode LayerPair(std::string_view name, std::string_view kind,
                               std::span<const RecipeParam> params, std::string_view input,
                               std::string_view auxiliary) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .input = Link(input),
          .auxiliary = Link(auxiliary),
          .has_auxiliary = true,
          .group = RecipeGroupKind::kLayer,
          .group_index = kLayer};
}
constexpr RecipeNode Residual(std::string_view name, std::string_view branch,
                              std::string_view stream) {
  return {.name = name,
          .component_kind = "residual.spatial",
          .input = Link(branch),
          .auxiliary = Link(stream),
          .has_auxiliary = true};
}

#define LLMP_TEL(TENSOR) "text_encoder.layers.{layer}." TENSOR
const std::array kNormP{P("channels", kHidden), P("eps", kRmsEps), P("norm_zero_centered", kTrue)};
const std::array kQNormP{P("channels", kQueryWidth), P("heads", kHeads), P("eps", kRmsEps),
                         P("norm_zero_centered", kTrue)};
const std::array kKNormP{P("channels", kKeyWidth), P("heads", kKvHeads), P("eps", kRmsEps),
                         P("norm_zero_centered", kTrue)};
const std::array kPreAttnNormW{W("weight", LLMP_TEL("pre_self_attn_layernorm.weight"))};
const std::array kPostAttnNormW{W("weight", LLMP_TEL("post_self_attn_layernorm.weight"))};
const std::array kPreFfnNormW{W("weight", LLMP_TEL("pre_feedforward_layernorm.weight"))};
const std::array kPostFfnNormW{W("weight", LLMP_TEL("post_feedforward_layernorm.weight"))};
const std::array kQNormW{W("weight", LLMP_TEL("self_attn.q_norm.weight"))};
const std::array kKNormW{W("weight", LLMP_TEL("self_attn.k_norm.weight"))};
const std::array kQP{P("in_channels", kHidden), P("out_channels", kQueryWidth),
                     P("bias", kAttentionBias)};
const std::array kKvP{P("in_channels", kHidden), P("out_channels", kKeyWidth),
                      P("bias", kAttentionBias)};
const std::array kOP{P("in_channels", kQueryWidth), P("out_channels", kHidden),
                     P("bias", kAttentionBias)};
const std::array kQW{W("weight", LLMP_TEL("self_attn.q_proj.weight"))};
const std::array kKW{W("weight", LLMP_TEL("self_attn.k_proj.weight"))};
const std::array kVW{W("weight", LLMP_TEL("self_attn.v_proj.weight"))};
const std::array kOW{W("weight", LLMP_TEL("self_attn.o_proj.weight"))};
const std::array kQRopeP{P("heads", kHeads), P("base", kLayerTheta), P("layout", S("sequence")),
                         P("scale", kLayerRopeScale)};
const std::array kKRopeP{P("heads", kKvHeads), P("base", kLayerTheta), P("layout", S("sequence")),
                         P("scale", kLayerRopeScale)};
const std::array kChannelConcatP{P("axis", kTwo)};
const std::array kAttendP{P("heads", kHeads), P("kv_heads", kKvHeads), P("scale", kAttnScale)};
const std::array kUpP{P("in_channels", kHidden), P("out_channels", kIntermediate)};
const std::array kDownP{P("in_channels", kIntermediate), P("out_channels", kHidden)};
const std::array kGateW{W("weight", LLMP_TEL("mlp.gate_proj.weight"))};
const std::array kUpW{W("weight", LLMP_TEL("mlp.up_proj.weight"))};
const std::array kDownW{W("weight", LLMP_TEL("mlp.down_proj.weight"))};
const std::array kGluP{P("activation", kGeluTanh)};
#undef LLMP_TEL

const RecipeNode kPreAttnNorm =
    LayerNode("te.{layer}.an", "norm.rms", kNormP, kPreAttnNormW, Link("te.{layer}.in"));
const RecipeNode kQ =
    LayerNode("te.{layer}.q", "projection.spatial", kQP, kQW, Link("te.{layer}.an"));
const RecipeNode kK =
    LayerNode("te.{layer}.k", "projection.spatial", kKvP, kKW, Link("te.{layer}.an"));
const RecipeNode kV =
    LayerNode("te.{layer}.v", "projection.spatial", kKvP, kVW, Link("te.{layer}.an"));
const RecipeNode kQNorm =
    LayerNode("te.{layer}.qn", "norm.rms", kQNormP, kQNormW, Link("te.{layer}.q"));
const RecipeNode kKNorm =
    LayerNode("te.{layer}.kn", "norm.rms", kKNormP, kKNormW, Link("te.{layer}.k"));
const RecipeNode kQRope =
    LayerNode("te.{layer}.qr", "rope.spatial", kQRopeP, {}, Link("te.{layer}.qn"));
const RecipeNode kKRope =
    LayerNode("te.{layer}.kr", "rope.spatial", kKRopeP, {}, Link("te.{layer}.kn"));
const RecipeNode kQk =
    LayerPair("te.{layer}.qk", "concat.spatial", kChannelConcatP, "te.{layer}.qr", "te.{layer}.kr");
const RecipeNode kQkv =
    LayerPair("te.{layer}.qkv", "concat.spatial", kChannelConcatP, "te.{layer}.qk", "te.{layer}.v");

const RecipeNode kAttendFull =
    LayerNode("te.{layer}.att.full", "attention.spatial", kAttendP, {}, Link("te.{layer}.att.in"));
const RecipeNode kAttendSliding = LayerPair("te.{layer}.att.slide", "attention.spatial", kAttendP,
                                            "te.{layer}.att.in", "te.mask.sliding");
const std::array kFullSteps{Node(kAttendFull)};
const std::array kSlidingSteps{Node(kAttendSliding)};
const RecipeIf kAttendIf{.condition = kIsFull,
                         .then_steps = kFullSteps,
                         .else_steps = kSlidingSteps,
                         .input = Link("te.{layer}.qkv"),
                         .then_yield = "te.{layer}.att.full",
                         .else_yield = "te.{layer}.att.slide",
                         .yield = "te.{layer}.att",
                         .input_name = "te.{layer}.att.in"};

const RecipeNode kO =
    LayerNode("te.{layer}.o", "projection.spatial", kOP, kOW, Link("te.{layer}.att"));
const RecipeNode kPostAttnNorm =
    LayerNode("te.{layer}.pan", "norm.rms", kNormP, kPostAttnNormW, Link("te.{layer}.o"));
const RecipeNode kAttnRes = Residual("te.{layer}.ar", "te.{layer}.pan", "te.{layer}.in");
const RecipeNode kPreFfnNorm =
    LayerNode("te.{layer}.mn", "norm.rms", kNormP, kPreFfnNormW, Link("te.{layer}.ar"));
const RecipeNode kGate =
    LayerNode("te.{layer}.gate", "projection.spatial", kUpP, kGateW, Link("te.{layer}.mn"));
const RecipeNode kUp =
    LayerNode("te.{layer}.up", "projection.spatial", kUpP, kUpW, Link("te.{layer}.mn"));
const RecipeNode kGlu =
    LayerPair("te.{layer}.glu", "glu.spatial", kGluP, "te.{layer}.gate", "te.{layer}.up");
const RecipeNode kDown =
    LayerNode("te.{layer}.down", "projection.spatial", kDownP, kDownW, Link("te.{layer}.glu"));
const RecipeNode kPostFfnNorm =
    LayerNode("te.{layer}.pmn", "norm.rms", kNormP, kPostFfnNormW, Link("te.{layer}.down"));
const RecipeNode kMlpRes = Residual("te.{layer}.out", "te.{layer}.pmn", "te.{layer}.ar");

const std::array kLayerSteps{Node(kPreAttnNorm),
                             Node(kQ),
                             Node(kK),
                             Node(kV),
                             Node(kQNorm),
                             Node(kKNorm),
                             Node(kQRope),
                             Node(kKRope),
                             Node(kQk),
                             Node(kQkv),
                             RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kAttendIf},
                             Node(kO),
                             Node(kPostAttnNorm),
                             Node(kAttnRes),
                             Node(kPreFfnNorm),
                             Node(kGate),
                             Node(kUp),
                             Node(kGlu),
                             Node(kDown),
                             Node(kPostFfnNorm),
                             Node(kMlpRes)};
const RecipeRepeat kLayersRepeat{.index = "layer",
                                 .count = kLayers,
                                 .body = kLayerSteps,
                                 .input = Link("te.embed"),
                                 .input_name = "te.{layer}.in",
                                 .body_yield = "te.{layer}.out",
                                 .yield = "te.layers"};
const std::array kFinalNormW{W("weight", "text_encoder.norm.weight")};
const RecipeNode kFinalNorm{.name = "te.norm",
                            .component_kind = "norm.rms",
                            .params = kNormP,
                            .weights = kFinalNormW,
                            .input = Link("te.layers")};
const std::array kProjP{P("in_channels", kHidden), P("out_channels", kOutWidth), P("bias", kFalse)};
const std::array kProjW{W("weight", "text_encoder_proj.weight")};
const RecipeNode kProj{.name = "te.out",
                       .component_kind = "projection.spatial",
                       .params = kProjP,
                       .weights = kProjW,
                       .input = Link("te.norm")};

const std::array kSteps{Node(kEmbed), Node(kSlidingMask), Repeat(kLayersRepeat), Node(kFinalNorm),
                        Node(kProj)};

constexpr auto kInitTokens = I(8);
const RecipeSpatialOperand kPrimary{
    .shape = {.width = kOne, .height = kInitTokens, .channels = kOne, .images = kOne},
    .encoding = format::Encoding::kI32};
const std::array kOutputs{RecipeSpatialShape{
    .width = kInitTokens, .height = kOne, .channels = kOutWidth, .images = kOne}};
constexpr std::array<std::string_view, 6> kTeLayerPattern{
    "sliding_attention", "sliding_attention", "sliding_attention",
    "sliding_attention", "sliding_attention", "full_attention",
};
constexpr std::array kTeChecks{
    RecipeCheck{.key = "text_encoder_config.layer_types",
                .kind = RecipeCheck::Kind::kRepeatingStrings,
                .strings = kTeLayerPattern},
    // No check of text_encoder_config.use_bidirectional_attention: the
    // reference's T5Gemma2 encoder is never causal and never reads it (the
    // pinned checkpoint sets it false); the auxiliary list accounts for it.
    RecipeCheck{.key = "text_encoder_config.rope_parameters.full_attention.rope_type",
                .kind = RecipeCheck::Kind::kString,
                .text = "linear"},
    RecipeCheck{.key = "text_encoder_config.rope_parameters.sliding_attention.rope_type",
                .kind = RecipeCheck::Kind::kString,
                .text = "default"},
    RecipeCheck{
        .key = "text_encoder_proj_type", .kind = RecipeCheck::Kind::kString, .text = "linear"},
};
const StageRecipe kRecipe{.name = "text_encoder",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kOne,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kTeChecks};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"architectures", kBookkeeping},
    AuxiliaryNamespace{"transformers_version", kBookkeeping},
    AuxiliaryNamespace{"dtype", kBookkeeping},
    AuxiliaryNamespace{"model_type", kBookkeeping},
    AuxiliaryNamespace{"use_cache", kBookkeeping},
    AuxiliaryNamespace{"initializer_range", "training weight init"},
    AuxiliaryNamespace{"attention_bias", kBackboneKeys},
    AuxiliaryNamespace{"attention_dropout", "training dropout"},
    AuxiliaryNamespace{"audio_embed_size", kBackboneKeys},
    AuxiliaryNamespace{"audio_eos_token_id", kBackboneKeys},
    AuxiliaryNamespace{"audio_num_codebooks", kBackboneKeys},
    AuxiliaryNamespace{"audio_token_id", kBackboneKeys},
    AuxiliaryNamespace{"audio_vocab_size", kBackboneKeys},
    AuxiliaryNamespace{"backbone_config.", kBackboneKeys},
    AuxiliaryNamespace{"backbone_flavor", kBackboneKeys},
    AuxiliaryNamespace{"backbone_model_type", kBackboneKeys},
    AuxiliaryNamespace{"bos_token_id", kBackboneKeys},
    AuxiliaryNamespace{"codebook_eos_token_id", kBackboneKeys},
    AuxiliaryNamespace{"codebook_pad_token_id", kBackboneKeys},
    AuxiliaryNamespace{"codec_config.", kCodecKeys},
    AuxiliaryNamespace{"decoder_flavor", kBackboneKeys},
    AuxiliaryNamespace{"depth_decoder_config.", kDepthKeys},
    AuxiliaryNamespace{"depth_header_loss_weight", "training loss weight"},
    AuxiliaryNamespace{"eos_token_id", kBackboneKeys},
    AuxiliaryNamespace{"head_dim", kBackboneKeys},
    AuxiliaryNamespace{"hidden_act", kBackboneKeys},
    AuxiliaryNamespace{"intermediate_size", kBackboneKeys},
    AuxiliaryNamespace{"max_position_embeddings", kBackboneKeys},
    AuxiliaryNamespace{"mlp_bias", kBackboneKeys},
    AuxiliaryNamespace{"num_attention_heads", kBackboneKeys},
    AuxiliaryNamespace{"num_codebooks", kBackboneKeys},
    AuxiliaryNamespace{"num_hidden_layers", kBackboneKeys},
    AuxiliaryNamespace{"num_key_value_heads", kBackboneKeys},
    AuxiliaryNamespace{"pad_token_id", kBackboneKeys},
    AuxiliaryNamespace{"rms_norm_eps", kBackboneKeys},
    AuxiliaryNamespace{"rope_scaling.", kBackboneKeys},
    AuxiliaryNamespace{"rope_theta", kBackboneKeys},
    AuxiliaryNamespace{"text_encoder_bucket_max_length_ratio", "training bucket parameter"},
    AuxiliaryNamespace{"text_encoder_lora_config.", "LoRA merged into base weights"},
    AuxiliaryNamespace{"text_encoder_proj_type", "linear projection mapped above"},
    AuxiliaryNamespace{"text_encoder_special_tokens_config.", kSpecialTokKeys},
    AuxiliaryNamespace{"text_vocab_size", "same as text_encoder.embed_tokens.weight rows"},
    AuxiliaryNamespace{"tie_codebooks_embeddings", kBackboneKeys},
    AuxiliaryNamespace{"tie_word_embeddings", kBackboneKeys},
    AuxiliaryNamespace{"vocab_size", kBackboneKeys},
    // T5Gemma2TextConfig bookkeeping & unused generation fields.
    AuxiliaryNamespace{"text_encoder_config.add_cross_attention", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.architectures", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.attention_dropout", "training dropout"},
    AuxiliaryNamespace{"text_encoder_config.bos_token_id", "tokenizer special token"},
    AuxiliaryNamespace{"text_encoder_config.chunk_size_feed_forward", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.diversity_penalty", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.do_sample", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.dropout_rate", "training dropout (0.0)"},
    AuxiliaryNamespace{"text_encoder_config.dtype", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.early_stopping", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.encoder_no_repeat_ngram_size", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.eoi_token_index", "unused vision EOI token (256000)"},
    AuxiliaryNamespace{"text_encoder_config.eos_token_id", "tokenizer special token"},
    AuxiliaryNamespace{"text_encoder_config.id2label.", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.initializer_range", "training weight init"},
    AuxiliaryNamespace{"text_encoder_config.is_decoder", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.is_encoder_decoder", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.label2id.", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.layer_types", "5:1 sliding:full pattern"},
    AuxiliaryNamespace{"text_encoder_config.length_penalty", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.max_length", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.max_position_embeddings", "RoPE computed per position"},
    AuxiliaryNamespace{"text_encoder_config.min_length", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.model_type", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.no_repeat_ngram_size", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.num_beam_groups", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.num_beams", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.num_return_sequences", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.output_attentions", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.output_hidden_states", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.output_scores", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.pad_token_id", "tokenizer special token"},
    AuxiliaryNamespace{"text_encoder_config.preferred_attn_implementation", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.pruned_heads", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.remove_invalid_values", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.repetition_penalty", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.requires_grad", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.return_dict", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.return_dict_in_generate", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.rope_parameters.full_attention.rope_type",
                       "linear scaling read above"},
    AuxiliaryNamespace{"text_encoder_config.rope_parameters.sliding_attention.rope_type",
                       "default RoPE"},
    AuxiliaryNamespace{"text_encoder_config.temperature", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.tf_legacy_loss", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.tie_encoder_decoder", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.tie_word_embeddings", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.top_k", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.top_p", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.torchscript", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.typical_p", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.use_bfloat16", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.use_bidirectional_attention",
                       "T5Gemma2TextEncoder is always bidirectional"},
    AuxiliaryNamespace{"text_encoder_config.use_cache", kBookkeeping},
    AuxiliaryNamespace{"text_encoder_config.vocab_size", "read from embed_tokens tensor"},
};
constexpr std::array<std::string_view, 18> kNulls{
    "backbone_model_name_or_path",
    "text_encoder_config.attn_logit_softcapping",
    "text_encoder_config.bad_words_ids",
    "text_encoder_config.begin_suppress_tokens",
    "text_encoder_config.cross_attention_hidden_size",
    "text_encoder_config.decoder_start_token_id",
    "text_encoder_config.exponential_decay_length_penalty",
    "text_encoder_config.final_logit_softcapping",
    "text_encoder_config.finetuning_task",
    "text_encoder_config.forced_bos_token_id",
    "text_encoder_config.forced_eos_token_id",
    "text_encoder_config.prefix",
    "text_encoder_config.problem_type",
    "text_encoder_config.sep_token_id",
    "text_encoder_config.suppress_tokens",
    "text_encoder_config.task_specific_params",
    "text_encoder_config.tokenizer_class",
    "text_encoder_config.pruned_heads",
};
constexpr std::array<std::string_view, 1> kIgnoredTensors{
    "text_encoder.embed_tokens.eoi_embedding",
};
constexpr std::array<std::string_view, 5> kIgnoredPrefixes{
    "backbone_model.", "depth_decoder.", "codec_model.", "lm_head.", "embed_text_tokens.",
};
constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kSourceArchitectures{"breeze"};

const Mapping kMapping{.architecture = "breeze_tts_text_encoder",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "text_encoder",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kIgnoredTensors,
                       .null_semantics = kNulls,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace text_encoder

}  // namespace

const Mapping& BreezeTtsBackboneMapping() { return backbone::kMapping; }
const Mapping& BreezeTtsPredictorMapping() { return predictor::kMapping; }
const Mapping& BreezeTtsTextEncoderMapping() { return text_encoder::kMapping; }

}  // namespace llmp::spec::mappings
