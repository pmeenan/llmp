// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/dense.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>

#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {
using enum ValueType;
constexpr std::array kSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

// The canonical tensors, as llama.cpp's GGUF names them (names.h): a
// safetensors checkpoint's are aliases of these, an EXL3 one's its own
// rules below. Qwen2's QKV biases are required; the other families' are
// optional (kOptionalQkvBias).
constexpr std::array kGgufTensors = {
    TensorRule{.pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v"},
    TensorRule{.pattern = names::kAttnQBias.gguf, .slot = "attention", .role = "q_bias"},
    TensorRule{.pattern = names::kAttnKBias.gguf, .slot = "attention", .role = "k_bias"},
    TensorRule{.pattern = names::kAttnVBias.gguf, .slot = "attention", .role = "v_bias"},
    TensorRule{.pattern = names::kRopeFreqs.gguf,
               .slot = "attention",
               .role = "rope_freqs",
               .optional = true},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf},
};
// A safetensors checkpoint's names for them.
constexpr auto kHfTensors = Aliases(
    names::kTokenEmbd, names::kAttnNorm, names::kAttnQ, names::kAttnK, names::kAttnV,
    names::kAttnQBias, names::kAttnKBias, names::kAttnVBias, names::kAttnOutput, names::kFfnNorm,
    names::kFfnGate, names::kFfnUp, names::kFfnDown, names::kOutputNorm, names::kOutput);

// An EXL3 checkpoint's tensors, under their transformers names: its vectors
// whole, its matrices as their trellis parts (names.h kTrellisParts).
constexpr std::array kTrellisMatrices{
    TrellisMatrix{names::kAttnQ, "attention", "q"},
    TrellisMatrix{names::kAttnK, "attention", "k"},
    TrellisMatrix{names::kAttnV, "attention", "v"},
    TrellisMatrix{names::kAttnOutput, "attention", "output"},
    TrellisMatrix{names::kFfnGate, "ffn", "gate"},
    TrellisMatrix{names::kFfnUp, "ffn", "up"},
    TrellisMatrix{names::kFfnDown, "ffn", "down"},
    TrellisMatrix{names::kOutput, "output", "weight"},
};
constexpr auto kTrellisNames = TrellisNames(kTrellisMatrices);
constexpr std::array kTrellisVectors = {
    TensorRule{.pattern = names::kTokenEmbd.hf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.hf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQBias.hf, .slot = "attention", .role = "q_bias"},
    TensorRule{.pattern = names::kAttnKBias.hf, .slot = "attention", .role = "k_bias"},
    TensorRule{.pattern = names::kAttnVBias.hf, .slot = "attention", .role = "v_bias"},
    TensorRule{.pattern = names::kFfnNorm.hf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kOutputNorm.hf, .slot = "final_norm", .role = "weight"},
};
constexpr auto kTrellisTensors =
    Concat(kTrellisVectors, TrellisRules(kTrellisMatrices, kTrellisNames));
constexpr auto kTrellisMarkers = TrellisMarkerAliases(kTrellisNames);
// An untied head's codes are present.
constexpr std::array kTrellisHeadPresence{TensorPresenceRequirement{
    .flag = "tie_word_embeddings",
    .tensor = TrellisPartName(kTrellisNames, kTrellisMatrices.size() - 1, 0)}};

// The QKV biases of the families that may have them.
constexpr std::array kOptionalQkvBias{
    TensorEdit{.slot = "attention", .role = "q_bias", .optional = true},
    TensorEdit{.slot = "attention", .role = "k_bias", .optional = true},
    TensorEdit{.slot = "attention", .role = "v_bias", .optional = true},
};
constexpr auto kDenseGgufTensors = Overlay<kGgufTensors, kOptionalQkvBias, kNoTensorRules>();
constexpr auto kDenseTrellisTensors = Overlay<kTrellisTensors, kOptionalQkvBias, kNoTensorRules>();

// The transformers config keys (names.h): a decoder's, then each family's.
constexpr std::array kDecoderKeys{
    keys::kHeadDim, keys::kHiddenAct,  keys::kWidth,   keys::kFfnWidth, keys::kContext,
    keys::kHeads,   keys::kLayerCount, keys::kKvHeads, keys::kRmsEps,   keys::kRopeTheta};
constexpr auto kQwen2HfKeys = Concat(
    kDecoderKeys,
    std::array{keys::kRopeParametersTheta, KeyAlias{"use_sliding_window", "use_sliding_window"}});
constexpr auto kDenseHfKeysNoSliding = Concat(
    kDecoderKeys,
    std::array{keys::kAttentionBias, KeyAlias{"rope_scaling.rope_type", "rope.scaling.type"},
               KeyAlias{"rope_scaling.type", "rope.scaling.type"},
               KeyAlias{"rope_scaling.factor", "rope.scaling.factor"},
               KeyAlias{"rope_scaling.original_max_position_embeddings",
                        "rope.scaling.original_context_length"},
               KeyAlias{"rope_scaling.beta_fast", "rope.scaling.yarn_beta_fast"},
               KeyAlias{"rope_scaling.beta_slow", "rope.scaling.yarn_beta_slow"},
               KeyAlias{"rope_scaling.truncate", "rope.scaling.truncate"},
               KeyAlias{"rope_parameters.truncate", "rope.scaling.truncate"},
               KeyAlias{"rope_scaling.low_freq_factor", "rope.scaling.low_freq_factor"},
               KeyAlias{"rope_scaling.high_freq_factor", "rope.scaling.high_freq_factor"},
               keys::kRopeParametersTheta, keys::kRopeParametersType,
               KeyAlias{"rope_parameters.factor", "rope.scaling.factor"},
               KeyAlias{"rope_parameters.original_max_position_embeddings",
                        "rope.scaling.original_context_length"},
               KeyAlias{"rope_parameters.low_freq_factor", "rope.scaling.low_freq_factor"},
               KeyAlias{"rope_parameters.high_freq_factor", "rope.scaling.high_freq_factor"}});
constexpr auto kDenseHfKeys = Concat(kDenseHfKeysNoSliding, std::array{keys::kSlidingWindow});

// The GGUF metadata a family's checkpoint carries beside the keys it reads.
constexpr std::array kLlamaAuxiliary{
    kGgufAuxiliary[0], kGgufAuxiliary[1], kGgufAuxiliary[2],
    AuxiliaryNamespace{"llama.vocab_size", "the vocabulary the token table states",
                       names::kTokenEmbd.gguf, 1}};
constexpr std::array kMistralAuxiliary{
    kGgufAuxiliary[0], kGgufAuxiliary[1], kGgufAuxiliary[2],
    AuxiliaryNamespace{"mistral.vocab_size", "the vocabulary the token table states",
                       names::kTokenEmbd.gguf, 1}};
// Tensors a safetensors checkpoint holds that no rule binds: transformers'
// rotation caches and the per-tensor activation and KV scales of an FP8
// export (unread: the matrices' own encodings are bound).
constexpr std::array<std::string_view, 11> kDenseHfIgnored{
    "model.rotary_emb.inv_freq",
    "model.layers.{layer}.self_attn.rotary_emb.inv_freq",
    "model.layers.{layer}.mlp.down_proj.input_scale",
    "model.layers.{layer}.mlp.gate_proj.input_scale",
    "model.layers.{layer}.mlp.up_proj.input_scale",
    "model.layers.{layer}.self_attn.q_proj.input_scale",
    "model.layers.{layer}.self_attn.k_proj.input_scale",
    "model.layers.{layer}.self_attn.v_proj.input_scale",
    "model.layers.{layer}.self_attn.o_proj.input_scale",
    "model.layers.{layer}.self_attn.k_proj.k_scale",
    "model.layers.{layer}.self_attn.v_proj.v_scale",
};
constexpr std::array<std::string_view, 2> kQwen2HfNulls{"rope_scaling", "rope_parameters"};
constexpr std::array<std::string_view, 3> kDenseHfNulls{"rope_scaling", "rope_parameters",
                                                        "sliding_window"};

// Shared pre-norm dense decoder parameter skeleton parameterized by RMS-norm
// epsilon transform and container RoPE rotation convention (`"normal"` for
// Llama/Mistral GGUF, `"neox"` for Qwen2 and HuggingFace/EXL3 checkpoints).
#define LLMP_DENSE_DECODER_CORE_PARAMS(EPS_TRANSFORM, ROTATION)                                 \
  FromKey(kStageSlot, "context", "context_length", kInt),                                       \
      FromKey(kStreamSlot, "width", "embedding_length", kInt),                                  \
      Name("attention", "placement", "pre"),                                                    \
      FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal, EPS_TRANSFORM),    \
      FromKey("attention", "heads", "attention.head_count", kInt),                              \
      FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),                        \
      FromOrRatio("attention", "key_dim", "attention.key_length", "embedding_length",           \
                  "attention.head_count", kInt),                                                \
      FromKey("attention", "value_dim", "attention.value_length", kInt),                        \
      FromOrRatio("attention", "value_dim", "attention.key_length", "embedding_length",         \
                  "attention.head_count", kInt),                                                \
      FromOrRatio("attention", "scale", "attention.key_length", "embedding_length",             \
                  "attention.head_count", kReal, Transform::kRsqrt),                            \
      FromKey("attention", "window", "attention.sliding_window", kInt),                         \
      Int("attention", "window", 0), Name("attention", "rotation", ROTATION),                   \
      FromKey("attention", "rope_dims", "rope.dimension_count", kInt),                          \
      FromOrRatio("attention", "rope_dims", "attention.key_length", "embedding_length",         \
                  "attention.head_count", kInt),                                                \
      FromKey("attention", "rope_base", "rope.freq_base", kReal),                               \
      Real("attention", "rope_base", 10000.0),                                                  \
      FromTensor("attention", "rope_freqs", names::kRopeFreqs.gguf),                            \
      Flag("attention", "scale_scores", true), Flag("attention", "explicit_scores", false),     \
      Name("ffn", "placement", "pre"),                                                          \
      FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal, EPS_TRANSFORM),          \
      Name("ffn", "activation", "silu"), FromKey("ffn", "hidden", "feed_forward_length", kInt), \
      FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal, EPS_TRANSFORM)

// The dense decoders' rope.scaling.type: absent, none or default leave the
// frequencies unscaled (a factor other than 1 beside them is ambiguous: YaRN
// in the attention component's heuristic, linear in llama.cpp's reading of a
// GGUF, ignored by transformers' default; refused); yarn and llama3 select
// their component flags and read the factor, original context and their own
// shape keys (YaRN's truncate: false, the unrounded correction range, is
// honored, never rounded); linear is a frequency scale of 1 / factor, never YaRN. Any
// other type (dynamic, longrope, ...) is refused by the flags' string match,
// never run as YaRN. It holds the rope_scale rules (linear's, then the
// unscaled constant); the core parameters leave rope_scale to their users.
#define LLMP_DENSE_DECODER_ROPE_SCALING_PARAMS                                                    \
  KeyEquals("attention", "yarn", "rope.scaling.type", "yarn"),                                    \
      KeyEquals("attention", "llama3_rope", "rope.scaling.type", "llama3"),                       \
      When(FromKey("attention", "rope_scale", "rope.scaling.factor", kReal,                       \
                   Transform::kReciprocal, {}, true),                                             \
           "rope.scaling.type", "linear"),                                                        \
      Real("attention", "rope_scale", 1.0),                                                       \
      LLMP_DENSE_DECODER_SCALED_KEY("rope_factor", "rope.scaling.factor", kReal, "yarn"),         \
      LLMP_DENSE_DECODER_SCALED_KEY("rope_factor", "rope.scaling.factor", kReal, "llama3"),       \
      LLMP_DENSE_DECODER_SCALED_KEY("yarn_context", "rope.scaling.original_context_length", kInt, \
                                    "yarn"),                                                      \
      LLMP_DENSE_DECODER_SCALED_KEY("yarn_context", "rope.scaling.original_context_length", kInt, \
                                    "llama3"),                                                    \
      LLMP_DENSE_DECODER_SCALED_KEY("beta_fast", "rope.scaling.yarn_beta_fast", kReal, "yarn"),   \
      LLMP_DENSE_DECODER_SCALED_KEY("beta_slow", "rope.scaling.yarn_beta_slow", kReal, "yarn"),   \
      LLMP_DENSE_DECODER_SCALED_KEY("yarn_truncate", "rope.scaling.truncate", kBool, "yarn"),     \
      LLMP_DENSE_DECODER_SCALED_KEY("low_freq_factor", "rope.scaling.low_freq_factor", kReal,     \
                                    "llama3"),                                                    \
      LLMP_DENSE_DECODER_SCALED_KEY("high_freq_factor", "rope.scaling.high_freq_factor", kReal,   \
                                    "llama3"),                                                    \
      When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", {}),               \
      When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", "none"),           \
      When(RequireReal("rope.scaling.factor", 1.0, true), "rope.scaling.type", "default")
#define LLMP_DENSE_DECODER_SCALED_KEY(PARAM, KEY, TYPE, SCALING)                                \
  When(FromKey("attention", PARAM, KEY, TYPE, Transform::kNone, {}, true), "rope.scaling.type", \
       SCALING)

#define LLMP_DENSE_DECODER_OPTIONAL_QKV_BIAS                                       \
  FromKey("attention", "qkv_bias", "attention_bias", kBool),                       \
      FromTensor("attention", "qkv_bias", "blk.0.attn_q.bias"),                    \
      FromTensor("attention", "qkv_bias", "model.layers.0.self_attn.q_proj.bias"), \
      Flag("attention", "qkv_bias", false)

constexpr std::array kQwen2Params{
    LLMP_DENSE_DECODER_CORE_PARAMS(Transform::kNone, "neox"),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qkv_bias", true),
};
constexpr std::array kQwen2GgufExtras{Require("rope.scaling.type", "none", true)};
constexpr std::array kQwen2HfExtras{
    Require("hidden_act", "silu", false),
    ParamRule{.key = "use_sliding_window", .type = kBool, .value = {.flag = false}},
};
// EXL3 checkpoints' norms run at their float32 epsilon (exllamav3's).
constexpr std::array kFloat32Eps{
    ParamOverride{.slot = "attention",
                  .param = "eps",
                  .key = "attention.layer_norm_rms_epsilon",
                  .rule = FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal,
                                  Transform::kFloat32)},
    ParamOverride{.slot = "ffn",
                  .param = "eps",
                  .key = "attention.layer_norm_rms_epsilon",
                  .rule = FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal,
                                  Transform::kFloat32)},
    ParamOverride{.slot = "final_norm",
                  .param = "eps",
                  .key = "attention.layer_norm_rms_epsilon",
                  .rule = FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal,
                                  Transform::kFloat32)},
};
// Source spellings and container conventions for pre-norm dense decoders:
// one canonical table, each container's dialect its spellings (names.h),
// its matrices' parts and its source keys.
constexpr std::array<std::string_view, 3> kContainers{"gguf", "safetensors", "exl3"};
constexpr std::array kQwen2Dialects{
    SourceDialect{.architecture = "qwen2",
                  .container = "gguf",
                  .params = kQwen2GgufExtras,
                  .auxiliary = kGgufAuxiliary},
    SourceDialect{.architecture = "qwen2",
                  .container = "safetensors",
                  .params = kQwen2HfExtras,
                  .parts = kHfMatrixParts,
                  .tensor_aliases = kHfTensors,
                  .key_aliases = kQwen2HfKeys,
                  .auxiliary = kSafetensorsAuxiliary,
                  .semantic = kHfSemantic,
                  .ignored_tensors = kHfIgnored,
                  .null_semantics = kQwen2HfNulls,
                  .tensor_presence = kHfHeadPresence},
    SourceDialect{.architecture = "qwen2",
                  .container = "exl3",
                  .overrides = kFloat32Eps,
                  .params = kQwen2HfExtras,
                  .tensors = kTrellisTensors,
                  .tensor_aliases = kTrellisMarkers,
                  .key_aliases = kQwen2HfKeys,
                  .auxiliary = kSafetensorsAuxiliary,
                  .semantic = kHfSemantic,
                  .ignored_tensors = kHfIgnored,
                  .null_semantics = kQwen2HfNulls,
                  .tensor_presence = kTrellisHeadPresence},
};
// The dense pre-norm decoder's serving route: the default recipe, with
// multi-row verify qualified across all head sizes and formats (GGUF,
// safetensors, EXL3, MLX; verified by llmp_verify_equiv_check).
constexpr ServingRecipe kDenseServing{.family = "generic",
                                      .name = "default",
                                      .prefill_rows = 4096,
                                      .multirow_verify_qualified = true};

constexpr Mapping kQwen2Mapping{
    .architecture = "qwen2",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kGgufTensors,
    .params = kQwen2Params,
    .policies = kDensePolicies,
    .serving = &kDenseServing,
    .containers = kContainers,
    .dialects = kQwen2Dialects,
};

// A merged retrieval encoder has no language-model head. The biased
// projection is mandatory, and must never fall back to the token table.
constexpr auto kRetrievalTensors = [] {
  auto rules = kGgufTensors;
  rules.back() =
      TensorRule{.pattern = "custom_text_proj.weight", .slot = "output", .role = "weight"};
  return Concat(rules, std::array{TensorRule{
                           .pattern = "custom_text_proj.bias", .slot = "output", .role = "bias"}});
}();
constexpr auto kRetrievalParams = Concat(
    kQwen2Params, std::array{FromTensorDim("output", "bias_width", "custom_text_proj.bias", 0),
                             FromKey("attention", "rope_sections", "rope.dimension_sections", kInts,
                                     Transform::kNone, {}, true),
                             Flag("attention", "contiguous_sections", true)});
constexpr auto kRetrievalKeys = Concat(kQwen2HfKeys, std::array{keys::kRopeParametersMropeSection});
constexpr std::array kRetrievalLists{
    ListRequirement{.key = "rope.dimension_sections", .size = 3, .optional = true}};
constexpr std::array<std::string_view, 1> kRetrievalContainers{"safetensors"};
constexpr std::array kRetrievalDialects{
    SourceDialect{.architecture = "colqwen2_5_text",
                  .container = "safetensors",
                  .params = kQwen2HfExtras,
                  .tensor_aliases = std::span{kHfTensors}.first(kHfTensors.size() - 1),
                  .key_aliases = kRetrievalKeys,
                  .auxiliary = kSafetensorsAuxiliary,
                  .semantic = kHfSemantic,
                  .null_semantics = kQwen2HfNulls}};
constexpr TokenRowRecipe kQueryRows{"Query: ",
                                    "<|endoftext|>",
                                    10,
                                    "<|im_start|>user\n",
                                    "<|image_pad|>",
                                    "Describe the image.<|im_end|><|endoftext|>"};
constexpr ServingRecipe kRetrievalServing{.token_rows = &kQueryRows,
                                          .family = "generic",
                                          .name = "ColQwenText",
                                          .prefill_rows = 4096,
                                          .drafters = false};
constexpr Mapping kRetrievalMapping{
    .architecture = "colqwen2_5_text",
    .pipeline = PipelineKind::kEmbedding,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kRetrievalTensors,
    .params = kRetrievalParams,
    .policies = kDensePolicies,
    .serving = &kRetrievalServing,
    .containers = kRetrievalContainers,
    .lists = kRetrievalLists,
    .extended_components = true,
    .dialects = kRetrievalDialects,
};

// Qwen3 dense decoder (GGUF `qwen3`, Hugging Face `qwen3` / `Qwen3ForCausalLM`,
// EXL3): pre-norm dense GQA with per-head RMSNorm on Q and K before NEOX RoPE,
// explicit `head_dim` (which may exceed `hidden_size / num_attention_heads`, e.g.
// Qwen3-0.6B with width 1024, 16 heads, head_dim 128), optional QKV biases,
// optional RoPE scaling (YaRN/linear/llama3), and tied or untied output head.
constexpr std::array kQwen3QkNormTensors{
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm"},
};
constexpr auto kQwen3GgufTensors = Concat(kDenseGgufTensors, kQwen3QkNormTensors);
constexpr auto kQwen3HfTensors = Concat(kHfTensors, Aliases(names::kAttnQNorm, names::kAttnKNorm));
constexpr std::array kQwen3TrellisQkNorm{
    TensorRule{.pattern = names::kAttnQNorm.hf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnKNorm.hf, .slot = "attention", .role = "k_norm"},
};
constexpr auto kQwen3TrellisTensors = Concat(kDenseTrellisTensors, kQwen3TrellisQkNorm);
constexpr std::array kQwen3GgufAuxiliary{
    kGgufAuxiliary[0], kGgufAuxiliary[1], kGgufAuxiliary[2],
    AuxiliaryNamespace{"qwen3.vocab_size", "the vocabulary the token table states",
                       names::kTokenEmbd.gguf, 1}};
constexpr auto kQwen3HfKeys =
    Concat(kDenseHfKeysNoSliding, std::array{KeyAlias{"use_sliding_window", "use_sliding_window"}});
constexpr std::array kQwen3Params{
    LLMP_DENSE_DECODER_CORE_PARAMS(Transform::kNone, "neox"),
    Flag("attention", "qk_norm", true),
    LLMP_DENSE_DECODER_ROPE_SCALING_PARAMS,
    LLMP_DENSE_DECODER_OPTIONAL_QKV_BIAS,
};
constexpr std::array kQwen3HfExtras{
    Require("hidden_act", "silu", true),
    ParamRule{
        .key = "use_sliding_window", .type = kBool, .value = {.flag = false}, .optional = true},
};
constexpr std::array kQwen3Dialects{
    SourceDialect{.architecture = "qwen3", .container = "gguf", .auxiliary = kQwen3GgufAuxiliary},
    SourceDialect{.architecture = "qwen3",
                  .container = "safetensors",
                  .params = kQwen3HfExtras,
                  .parts = kHfMatrixParts,
                  .tensor_aliases = kQwen3HfTensors,
                  .key_aliases = kQwen3HfKeys,
                  .auxiliary = kSafetensorsAuxiliary,
                  .semantic = kHfSemantic,
                  .ignored_tensors = kDenseHfIgnored,
                  .null_semantics = kDenseHfNulls,
                  .tensor_presence = kHfHeadPresence},
    SourceDialect{.architecture = "qwen3",
                  .container = "exl3",
                  .overrides = kFloat32Eps,
                  .params = kQwen3HfExtras,
                  .tensors = kQwen3TrellisTensors,
                  .tensor_aliases = kTrellisMarkers,
                  .key_aliases = kQwen3HfKeys,
                  .auxiliary = kSafetensorsAuxiliary,
                  .semantic = kHfSemantic,
                  .ignored_tensors = kHfIgnored,
                  .null_semantics = kDenseHfNulls,
                  .tensor_presence = kTrellisHeadPresence},
};
constexpr Mapping kQwen3Mapping{
    .architecture = "qwen3",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kQwen3GgufTensors,
    .params = kQwen3Params,
    .policies = kDensePolicies,
    .serving = &kDenseServing,
    .containers = kContainers,
    .dialects = kQwen3Dialects,
};

constexpr std::array kDenseCanonicalParams{
    LLMP_DENSE_DECODER_CORE_PARAMS(Transform::kNone, "normal"),
    LLMP_DENSE_DECODER_ROPE_SCALING_PARAMS,
    LLMP_DENSE_DECODER_OPTIONAL_QKV_BIAS,
};
constexpr std::array kDenseHfExtras{Require("hidden_act", "silu", true)};
constexpr std::array kDenseHfOverrides{
    ParamOverride{.slot = "attention",
                  .param = "rotation",
                  .key = std::string_view{},
                  .rule = Name("attention", "rotation", "neox")},
};
constexpr auto kDenseTrellisOverrides = Concat(kFloat32Eps, kDenseHfOverrides);

// Llama and Mistral differ only in their architecture names and their GGUF
// vocabulary keys.
constexpr std::array<SourceDialect, 3> DenseDialects(std::string_view architecture,
                                                     std::span<const AuxiliaryNamespace> gguf) {
  return {SourceDialect{.architecture = architecture, .container = "gguf", .auxiliary = gguf},
          SourceDialect{.architecture = architecture,
                        .container = "safetensors",
                        .overrides = kDenseHfOverrides,
                        .params = kDenseHfExtras,
                        .parts = kHfMatrixParts,
                        .tensor_aliases = kHfTensors,
                        .key_aliases = kDenseHfKeys,
                        .auxiliary = kGemmaHfAuxiliary,
                        .semantic = kHfSemantic,
                        .ignored_tensors = kDenseHfIgnored,
                        .null_semantics = kDenseHfNulls,
                        .tensor_presence = kHfHeadPresence},
          SourceDialect{.architecture = architecture,
                        .container = "exl3",
                        .overrides = kDenseTrellisOverrides,
                        .params = kDenseHfExtras,
                        .tensors = kDenseTrellisTensors,
                        .tensor_aliases = kTrellisMarkers,
                        .key_aliases = kDenseHfKeys,
                        .auxiliary = kGemmaHfAuxiliary,
                        .semantic = kHfSemantic,
                        .ignored_tensors = kHfIgnored,
                        .null_semantics = kDenseHfNulls,
                        .tensor_presence = kTrellisHeadPresence}};
}
// Joined prompt chunks up to 4,096 rows (Track 2T): amortizes dense weight
// reads across concurrent Llama prefills while preserving per-owner KV state.
constexpr std::array kLlamaPolicies = {
    PolicyRule{.text = kDensePolicies[0].text, .prompts_alone = false, .joined_prompt_rows = 4096},
};

constexpr Mapping DenseMapping(std::string_view architecture,
                               std::span<const SourceDialect> dialects,
                               const ServingRecipe* serving = nullptr,
                               std::span<const PolicyRule> policies = kDensePolicies) {
  return {.architecture = architecture,
          .version = 1,
          .pipeline = PipelineKind::kLlm,
          .layer_count_key = "block_count",
          .layer_types = "g",
          .slots = kSlots,
          .tensors = kDenseGgufTensors,
          .params = kDenseCanonicalParams,
          .policies = policies,
          .serving = serving,
          .containers = kContainers,
          .dialects = dialects};
}
constexpr auto kLlamaDialects = DenseDialects("llama", kLlamaAuxiliary);
constexpr auto kMistralDialects = DenseDialects("mistral", kMistralAuxiliary);
constexpr Mapping kLlamaMapping =
    DenseMapping("llama", kLlamaDialects, &kDenseServing, kLlamaPolicies);
constexpr Mapping kMistralMapping = DenseMapping("mistral", kMistralDialects);

// Ministral 3 dense decoder (`model_type: "ministral3"`): handles both
// causal `Ministral3ForCausalLM` (`is_causal` true/absent -> PipelineKind::kLlm)
// and non-causal `NemotronForDecision` (`is_causal: false` -> single-stage
// PipelineKind::kDecision with stateless bidirectional attention), with YaRN
// unit-amplitude `cos`/`sin` (`yarn_inverse_attn_scale`) when `mscale ==
// mscale_all_dim == 1.0` and Llama 4 position query scaling
// (`llama4_scaling_beta` / `llama4_scaling_orig_ctx`).
constexpr std::array<std::string_view, 1> kSafetensorsOnly{"safetensors"};
constexpr auto kMinistral3HfKeys = Concat(
    kDenseHfKeys,
    std::array{
        KeyAlias{"rope_parameters.beta_fast", "rope.scaling.yarn_beta_fast"},
        KeyAlias{"rope_parameters.beta_slow", "rope.scaling.yarn_beta_slow"},
        KeyAlias{"rope_parameters.mscale", "rope.scaling.mscale"},
        KeyAlias{"rope_parameters.mscale_all_dim", "rope.scaling.mscale_all_dim"},
        KeyAlias{"rope_parameters.llama_4_scaling_beta", "rope.scaling.llama_4_scaling_beta"},
        KeyAlias{"is_causal", "is_causal"}});
constexpr auto kMinistral3HfAuxiliary = Concat(
    kGemmaHfAuxiliary,
    std::array{
        AuxiliaryNamespace{"auto_map.", "transformers custom modeling class provenance"},
        AuxiliaryNamespace{"mask_token_id", "decision readout token id (meta/decision.json)"},
        AuxiliaryNamespace{"state_end_token_id",
                           "decision state separator token id (meta/decision.json)"},
        AuxiliaryNamespace{"model_max_length", "tokenizer/decision input length limit"},
    });
constexpr std::array<std::string_view, 4> kMinistral3HfNulls{"rope_scaling", "rope_parameters",
                                                             "sliding_window", "pad_token_id"};
constexpr std::array kMinistral3Params{
    LLMP_DENSE_DECODER_CORE_PARAMS(Transform::kNone, "neox"),
    LLMP_DENSE_DECODER_ROPE_SCALING_PARAMS,
    LLMP_DENSE_DECODER_OPTIONAL_QKV_BIAS,
    When(RequireReal("rope.scaling.mscale", 1.0, false), "rope.scaling.type", "yarn"),
    When(RequireReal("rope.scaling.mscale_all_dim", 1.0, false), "rope.scaling.type", "yarn"),
    When(Flag("attention", "yarn_inverse_attn_scale", true), "rope.scaling.type", "yarn"),
    FromKey("attention", "llama4_scaling_beta", "rope.scaling.llama_4_scaling_beta", kReal,
            Transform::kNone, {}, true),
    FromKey("attention", "llama4_scaling_orig_ctx", "rope.scaling.original_context_length", kInt,
            Transform::kNone, {}, true),
    // Keep KV cache slots allocated for non-causal NemotronForDecision so
    // state_sees_no_questions can reuse [0, S) State KV across warm queries.
    FromKey("attention", "bidirectional", "is_causal", kBool, Transform::kNot, {}, true),
};
constexpr std::array kMinistral3Dialects{
    SourceDialect{.architecture = "ministral3",
                  .container = "safetensors",
                  .params = kDenseHfExtras,
                  .parts = kHfMatrixParts,
                  .tensor_aliases = kHfTensors,
                  .key_aliases = kMinistral3HfKeys,
                  .auxiliary = kMinistral3HfAuxiliary,
                  .semantic = kHfSemantic,
                  .ignored_tensors = kDenseHfIgnored,
                  .null_semantics = kMinistral3HfNulls,
                  .tensor_presence = kHfHeadPresence},
};
constexpr Mapping kMinistral3Mapping{
    .architecture = "ministral3",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .decision_when_false_key = "is_causal",
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kDenseGgufTensors,
    .params = kMinistral3Params,
    .policies = kDensePolicies,
    .containers = kSafetensorsOnly,
    .dialects = kMinistral3Dialects,
};

constexpr std::array<std::string_view, 1> kGgufOnlyContainers{"gguf"};

constexpr std::array kPhi3GgufTensors = {
    TensorRule{.pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = "blk.{layer}.attn_qkv.weight", .slot = "attention", .role = "qkv"},
    TensorRule{.pattern = "rope_factors_short.weight",
               .slot = "attention",
               .role = "rope_freqs_short",
               .optional = true},
    TensorRule{.pattern = "rope_factors_long.weight",
               .slot = "attention",
               .role = "rope_freqs_long",
               .optional = true},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kFfnNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = "blk.{layer}.ffn_up.weight", .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf},
};

constexpr std::array kPhi3Params{
    LLMP_DENSE_DECODER_CORE_PARAMS(Transform::kNone, "neox"),
    Flag("attention", "qkv_fused", true),
    Flag("ffn", "gated", false),
    KeyEquals("attention", "longrope", "rope.scaling.type", "longrope"),
    FromTensor("attention", "longrope", "rope_factors_short.weight"),
    Flag("attention", "longrope", false),
    FromKey("attention", "rope_factor", "rope.scaling.factor", kReal, Transform::kNone, {}, true),
    FromKey("attention", "yarn_context", "rope.scaling.original_context_length", kInt,
            Transform::kNone, {}, true),
    FromKey("attention", "attn_factor", "rope.scaling.attn_factor", kReal, Transform::kNone, {},
            true),
    FromKey("attention", "attn_factor", "rope.scaling.mscale", kReal, Transform::kNone, {}, true),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qkv_bias", false),
};

constexpr std::array kPhi3Dialects{
    SourceDialect{.architecture = "phi3", .container = "gguf", .auxiliary = kGgufAuxiliary},
};

constexpr Mapping kPhi3Mapping{
    .architecture = "phi3",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kPhi3GgufTensors,
    .params = kPhi3Params,
    .policies = kDensePolicies,
    .containers = kGgufOnlyContainers,
    .dialects = kPhi3Dialects,
};

constexpr std::array kParallelGgufTensors = {
    TensorRule{.pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v"},
    TensorRule{
        .pattern = names::kAttnQBias.gguf, .slot = "attention", .role = "q_bias", .optional = true},
    TensorRule{
        .pattern = names::kAttnKBias.gguf, .slot = "attention", .role = "k_bias", .optional = true},
    TensorRule{
        .pattern = names::kAttnVBias.gguf, .slot = "attention", .role = "v_bias", .optional = true},
    TensorRule{
        .pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm", .optional = true},
    TensorRule{
        .pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm", .optional = true},
    TensorRule{.pattern = names::kRopeFreqs.gguf,
               .slot = "attention",
               .role = "rope_freqs",
               .optional = true},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf},
};

constexpr std::array kCommandRParams{
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Name("attention", "placement", "pre"),
    Name("attention", "norm", "layer"),
    FromKey("attention", "eps", "attention.layer_norm_epsilon", kReal, Transform::kNone, {}, true),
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
    FromKey("attention", "window", "attention.sliding_window", kInt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "normal"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt),
    FromOrRatio("attention", "rope_dims", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 10000.0),
    FromTensor("attention", "rope_freqs", names::kRopeFreqs.gguf),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Flag("attention", "parallel", true),
    FromTensor("attention", "qk_norm", names::kAttnQNorm.gguf),
    Flag("attention", "qk_norm", false),
    LLMP_DENSE_DECODER_ROPE_SCALING_PARAMS,
    LLMP_DENSE_DECODER_OPTIONAL_QKV_BIAS,
    Name("ffn", "placement", "pre"),
    Name("ffn", "norm", "layer"),
    FromKey("ffn", "eps", "attention.layer_norm_epsilon", kReal, Transform::kNone, {}, true),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    Flag("ffn", "parallel", true),
    Name("final_norm", "norm", "layer"),
    FromKey("final_norm", "eps", "attention.layer_norm_epsilon", kReal, Transform::kNone, {}, true),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("output", "scale", "logit_scale", kReal, Transform::kNone, {}, true),
    Real("output", "scale", 1.0),
};

constexpr std::array kCohere2Auxiliary{
    kGgufAuxiliary[0],
    kGgufAuxiliary[1],
    kGgufAuxiliary[2],
    AuxiliaryNamespace{"cohere2.vocab_size", "the vocabulary the token table states",
                       names::kTokenEmbd.gguf, 1},
    AuxiliaryNamespace{"command-r.vocab_size", "the vocabulary the token table states",
                       names::kTokenEmbd.gguf, 1},
};

constexpr std::array kCommandRDialects{
    SourceDialect{.architecture = "command-r", .container = "gguf", .auxiliary = kCohere2Auxiliary},
};

constexpr Mapping kCommandRMapping{
    .architecture = "command-r",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kParallelGgufTensors,
    .params = kCommandRParams,
    .policies = kDensePolicies,
    .containers = kGgufOnlyContainers,
    .dialects = kCommandRDialects,
};

constexpr std::array kCohere2Params{
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    Name("attention", "placement", "pre"),
    Name("attention", "norm", "layer"),
    FromKey("attention", "eps", "attention.layer_norm_epsilon", kReal, Transform::kNone, {}, true),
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
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "s"),
    Int("attention", "window", 0, "s"),
    Int("attention", "window", 0, "g"),
    Name("attention", "rotation", "normal"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt, Transform::kNone, "s"),
    FromOrRatio("attention", "rope_dims", "attention.key_length", "embedding_length",
                "attention.head_count", kInt, Transform::kNone, "s"),
    Int("attention", "rope_dims", 0, "g"),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 10000.0),
    FromTensor("attention", "rope_freqs", names::kRopeFreqs.gguf),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    Flag("attention", "parallel", true),
    FromTensor("attention", "qk_norm", names::kAttnQNorm.gguf),
    Flag("attention", "qk_norm", false),
    LLMP_DENSE_DECODER_ROPE_SCALING_PARAMS,
    LLMP_DENSE_DECODER_OPTIONAL_QKV_BIAS,
    Name("ffn", "placement", "pre"),
    Name("ffn", "norm", "layer"),
    FromKey("ffn", "eps", "attention.layer_norm_epsilon", kReal, Transform::kNone, {}, true),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    Flag("ffn", "parallel", true),
    Name("final_norm", "norm", "layer"),
    FromKey("final_norm", "eps", "attention.layer_norm_epsilon", kReal, Transform::kNone, {}, true),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("output", "scale", "logit_scale", kReal, Transform::kNone, {}, true),
    Real("output", "scale", 1.0),
};

constexpr std::array kCohere2Dialects{
    SourceDialect{.architecture = "cohere2", .container = "gguf", .auxiliary = kCohere2Auxiliary},
};

constexpr Mapping kCohere2Mapping{
    .architecture = "cohere2",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "sssg",
    .slots = kSlots,
    .tensors = kParallelGgufTensors,
    .params = kCohere2Params,
    .policies = kDensePolicies,
    .containers = kGgufOnlyContainers,
    .dialects = kCohere2Dialects,
};

// IBM Granite dense decoder (granite.cpp: LLAMA_ROPE_TYPE_NORM, embedding
// multiplier, explicit attention scale override, uP residual_scale before
// residual adds, and logits divided by granite.logit_scale).
constexpr std::array kGraniteParams{
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "scale", "embedding_scale", kReal, Transform::kNone, {}, true),
    Real("embedding", "scale", 1.0),
    Name("attention", "placement", "pre"),
    FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromOrRatio("attention", "key_dim", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    FromOrRatio("attention", "value_dim", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "scale", "attention.scale", kReal, Transform::kNone, {}, true),
    FromOrRatio("attention", "scale", "attention.key_length", "embedding_length",
                "attention.head_count", kReal, Transform::kRsqrt),
    FromKey("attention", "residual_scale", "residual_scale", kReal, Transform::kNone, {}, true),
    Real("attention", "residual_scale", 1.0),
    FromKey("attention", "window", "attention.sliding_window", kInt),
    Int("attention", "window", 0),
    Name("attention", "rotation", "normal"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt),
    FromOrRatio("attention", "rope_dims", "attention.key_length", "embedding_length",
                "attention.head_count", kInt),
    FromKey("attention", "rope_base", "rope.freq_base", kReal),
    Real("attention", "rope_base", 10000.0),
    FromTensor("attention", "rope_freqs", names::kRopeFreqs.gguf),
    Flag("attention", "scale_scores", true),
    Flag("attention", "explicit_scores", false),
    LLMP_DENSE_DECODER_ROPE_SCALING_PARAMS,
    LLMP_DENSE_DECODER_OPTIONAL_QKV_BIAS,
    Name("ffn", "placement", "pre"),
    FromKey("ffn", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("ffn", "activation", "silu"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("ffn", "residual_scale", "residual_scale", kReal, Transform::kNone, {}, true),
    Real("ffn", "residual_scale", 1.0),
    FromKey("final_norm", "eps", "attention.layer_norm_rms_epsilon", kReal),
    FromKey("output", "scale", "logit_scale", kReal, Transform::kReciprocal, {}, true),
    Real("output", "scale", 1.0),
};

constexpr std::array kGraniteAuxiliary{
    kGgufAuxiliary[0], kGgufAuxiliary[1], kGgufAuxiliary[2],
    AuxiliaryNamespace{"granite.vocab_size", "the vocabulary the token table states",
                       names::kTokenEmbd.gguf, 1}};

constexpr std::array kGraniteDialects{
    SourceDialect{.architecture = "granite", .container = "gguf", .auxiliary = kGraniteAuxiliary},
};

constexpr Mapping kGraniteMapping{
    .architecture = "granite",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "g",
    .slots = kSlots,
    .tensors = kDenseGgufTensors,
    .params = kGraniteParams,
    .policies = kDensePolicies,
    .serving = &kDenseServing,
    .containers = kGgufOnlyContainers,
    .dialects = kGraniteDialects,
};
}  // namespace

const Mapping& ColQwenTextMapping() { return kRetrievalMapping; }
const Mapping& Qwen2Mapping() { return kQwen2Mapping; }
const Mapping& Qwen3Mapping() { return kQwen3Mapping; }
const Mapping& LlamaMapping() { return kLlamaMapping; }
const Mapping& MistralMapping() { return kMistralMapping; }
const Mapping& Ministral3Mapping() { return kMinistral3Mapping; }
const Mapping& Phi3Mapping() { return kPhi3Mapping; }
const Mapping& CommandRMapping() { return kCommandRMapping; }
const Mapping& Cohere2Mapping() { return kCohere2Mapping; }
const Mapping& GraniteMapping() { return kGraniteMapping; }
}  // namespace llmp::spec::mappings
