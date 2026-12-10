// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/gemma3.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "spec/mapping.h"
#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"
#include "spec/spec.h"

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

constexpr std::array kTensors = {
    TensorRule{.pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v"},
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kAttnPostNorm.gguf, .slot = "attention", .role = "post_norm"},
    TensorRule{.pattern = names::kFfnPreNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kFfnPostNorm.gguf, .slot = "ffn", .role = "post_norm"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    // The checkpoint ties its output to the embedding (no output.weight).
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf},
};

constexpr std::string_view kEps = "attention.layer_norm_rms_epsilon";
constexpr std::string_view kKeyLength = "attention.key_length";

constexpr std::array kParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "scale", "embedding_length", kReal, Transform::kSqrt),
    Name("attention", "placement", "sandwich"),
    FromKey("attention", "eps", kEps, kReal),
    FromKey("attention", "heads", "attention.head_count", kInt),
    FromKey("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", kKeyLength, kInt),
    FromKey("attention", "value_dim", "attention.value_length", kInt),
    // Explicit exporter semantics override the legacy key-length default.
    FromKey("attention", "scale", "attention.scale", kReal),
    FromKey("attention", "scale", kKeyLength, kReal, Transform::kRsqrt),
    Real("attention", "softcap", 0.0),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "l"),
    Int("attention", "window", 0, "g"),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt),
    FromKey("attention", "rope_dims", kKeyLength, kInt),
    // Local layers rotate at the checkpoint's sliding-window base, else
    // llama.cpp's built-in one, and unscaled; global ones at the checkpoint's base with its linear
    // factor (a scale of 1 / factor).
    FromKey("attention", "rope_base", "rope.freq_base_swa", kReal, Transform::kNone, "l"),
    Real("attention", "rope_base", 10000.0, "l"),
    FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, "g"),
    Real("attention", "rope_base", 10000.0, "g"),
    Real("attention", "rope_scale", 1.0, "l"),
    FromKey("attention", "rope_scale", "rope.scaling.factor", kReal, Transform::kReciprocal, "g"),
    Real("attention", "rope_scale", 1.0, "g"),
    Flag("attention", "qk_norm", true),
    Name("ffn", "placement", "sandwich"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "gelu_tanh"),
    FromKey("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    // A final logit softcap when the checkpoint has one (llama.cpp applies
    // it when not 0; a 0 here is refused, as a spec's softcap is above 0).
    FromKey(kHeadsSlot, "softcap", "final_logit_softcapping", kReal, Transform::kNone, {}, true),
    // The components scale rotations linearly, only.
    Require("rope.scaling.type", "linear", true),
    // The layer types are "lllllg": a checkpoint's own pattern may only
    // agree (llama.cpp's load_swa_pattern reads it; an array form is refused).
    RequireInt("attention.sliding_window_pattern", 6, true),
};

// The serving recipe (runtime/serving.cc's Gemma3): every pattern but the
// RoPE store (the fused norm-mul, norm-rope and norm-add, the quantized
// GeGLU, shared Q8 preparation, grouped KV stores, owner attention with
// bounded roots and the four-root carriers). One rule: every checkpoint.
constexpr std::array kPolicies = {
    PolicyRule{.text = "max_decode_rows 16\n"},
};

// Its bounded serving route: 4,096 tokens by default (a wider context is an
// explicit opt-in); actual component capabilities bound owners. No drafter;
// drafterless history-copy speculation (history_rows) is on by default for
// GGUF at head size 256: Gemma 3 4B QAT's multi-row verify passed the quality
// gate against llama.cpp, and 7 rows decode 2.29 times plain (geomean over
// C1/C2/C4) with uncached prefill within 0.3% (docs/experiments/
// m35-history-copy-drafts, section 10).
constexpr std::array<std::uint32_t, 1> kExactVerifyHeads{256};
constexpr ServingRecipe kServing{.family = "Gemma",
                                 .name = "Gemma3",
                                 .bounded = true,
                                 .deep_context = 32768,
                                 .deep_prefill_rows = 2048,
                                 .default_context = 4096,
                                 .drafters = false,
                                 .multirow_verify_qualified = true,
                                 .exact_verify_qualified = true,
                                 .exact_verify_head_dims = kExactVerifyHeads,
                                 .wide_context = 4096};

constexpr std::array kGemma3Requirements{ScalarRequirement{
    .key = "block_count", .reject_equal = 62, .unless_present = "attention.scale"}};

constexpr auto kHfKeys = [] {
  std::array<SourceKey, kGemmaHfKeys.size() + 2> out{};
  std::ranges::copy(kGemmaHfKeys, out.begin());
  out[kGemmaHfKeys.size()] = {"rope.freq_base_swa", "rope_local_base_freq"};
  out[kGemmaHfKeys.size() + 1] = {"rope.scaling.factor", "rope_scaling.factor"};
  return out;
}();
constexpr std::array kHfOverrides{
    kGemmaHfQueryScale, ParamOverride{.slot = "attention",
                                      .param = "rope_base",
                                      .layer_types = "g",
                                      .key = "",
                                      .rule = Real("attention", "rope_base", 1000000.0, "g")}};
constexpr std::array kHfDefaults{Int(kStageSlot, "context", 131072), Real("attention", "eps", 1e-6),
                                 Real("ffn", "eps", 1e-6), Real("final_norm", "eps", 1e-6)};
constexpr auto kGemma3ConditionalAuxiliary = [] {
  std::array<AuxiliaryNamespace, kGemmaHfAuxiliary.size() + 7> out{};
  std::ranges::copy(kGemmaHfAuxiliary, out.begin());
  // Root tokenizer/provenance fields are kept by the common declarations above.
  auto i = kGemmaHfAuxiliary.size();
  out[i++] = {"vision_config.", "vision component outside this text-only import"};
  out[i++] = {"text_config.initializer_range", "weight initializer scale"};
  out[i++] = {"text_config.attention_dropout", "training dropout configuration"};
  out[i++] = {"text_config.cache_implementation", "transformers cache implementation"};
  out[i++] = {"text_config.torch_dtype", "checkpoint nominal dtype"};
  out[i++] = {"text_config.use_cache", "transformers generation cache default"};
  out[i] = {"text_config.vocab_size", "vocabulary stated by embedding table",
            "language_model.model.embed_tokens.weight", 1};
  return out;
}();
constexpr std::array<std::string_view, 1> kGemma3ConditionalSemantic{"text_config."};
constexpr std::array<std::string_view, 5> kGemma3ConditionalNulls{
    "text_config.rope_scaling", "text_config.rope_parameters",
    "text_config.final_logit_softcapping", "text_config.attn_logit_softcapping",
    "text_config.use_bidirectional_attention"};
constexpr std::array<std::string_view, 2> kGemma3Excluded{"vision_tower.",
                                                          "multi_modal_projector."};
constexpr std::array kGemmaConditionalHeadPresence{
    TensorPresenceRequirement{.flag = "text_config.tie_word_embeddings",
                              .tensor = names::kOutput.gguf},
    TensorPresenceRequirement{.flag = "tie_word_embeddings", .tensor = names::kOutput.gguf}};

constexpr auto kConditionalDefaults = [] {
  std::array<ParamRule, kHfDefaults.size() + 1> out{};
  std::ranges::copy(kHfDefaults, out.begin());
  out.back() = Require("text_config.model_type", "gemma3_text", false);
  return out;
}();
constexpr std::array<std::string_view, 1> kSourceArchitectures{"gemma3_text"};
constexpr std::array kDialects{
    SourceDialect{.architecture = "gemma3",
                  .container = "gguf",
                  .folds = kGemmaGgufFolds,
                  .auxiliary = kGgufAuxiliary,
                  .requirements = kGemma3Requirements},
    SourceDialect{.architecture = "gemma3_text",
                  .container = "safetensors",
                  .unprefixed_keys = true,
                  .source_key_prefix = "text_config.",
                  .keys = kHfKeys,
                  .overrides = kHfOverrides,
                  .params = kGemmaHfParams,
                  .defaults = kHfDefaults,
                  .parts = kHfMatrixParts,
                  .folds = kGemmaHfFolds,
                  .tensor_aliases = kGemma3HfTensors,
                  .key_aliases = kGemmaSafetensorsKeys,
                  .auxiliary = kGemmaHfAuxiliary,
                  .requirements = kGemmaHfRequirements,
                  .semantic = kHfSemantic,
                  .ignored_tensors = kHfIgnored,
                  .null_semantics = kGemmaHfNulls,
                  .tensor_presence = kHfHeadPresence},
    SourceDialect{.architecture = "gemma3",
                  .container = "safetensors",
                  .key_prefix = "text_config",
                  .tensor_prefix = "language_model.",
                  .source_key_prefix = "text_config.",
                  .keys = kHfKeys,
                  .overrides = kHfOverrides,
                  .params = kGemmaHfParams,
                  .defaults = kConditionalDefaults,
                  .parts = kHfMatrixParts,
                  .folds = kGemmaHfFolds,
                  .tensor_aliases = kGemma3HfTensors,
                  .key_aliases = kGemmaSafetensorsKeys,
                  .auxiliary = kGemma3ConditionalAuxiliary,
                  .requirements = kGemmaHfRequirements,
                  .semantic = kGemma3ConditionalSemantic,
                  .null_semantics = kGemma3ConditionalNulls,
                  .ignored_tensor_prefixes = kGemma3Excluded,
                  .tensor_presence = kGemmaConditionalHeadPresence},
};

constexpr Mapping kMapping{
    .architecture = "gemma3",
    .source_architectures = kSourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "lllllg",
    .slots = kSlots,
    .tensors = kTensors,
    .params = kParams,
    .policies = kPolicies,
    .serving = &kServing,
    .containers = kGemmaContainers,
    .dialects = kDialects,
};

}  // namespace

const Mapping& Gemma3Mapping() { return kMapping; }

}  // namespace llmp::spec::mappings
