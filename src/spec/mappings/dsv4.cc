// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/dsv4.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "format/encoding.h"
#include "format/tensor_format.h"
#include "spec/mapping.h"
#include "spec/mappings/names.h"
#include "spec/mappings/rules.h"
#include "spec/spec.h"

namespace llmp::spec::mappings {
namespace {

using enum ValueType;

// The compression ratios of a CSA and an HCA layer.
constexpr std::uint32_t kCsaRatio = 4;
constexpr std::uint32_t kHcaRatio = 128;

constexpr TensorRule Plain(std::string_view pattern, std::string_view slot, std::string_view role,
                           std::string_view layer_types = {}) {
  return {.pattern = pattern, .slot = slot, .role = role, .layer_types = layer_types};
}
constexpr TensorRule Experts(std::string_view pattern, std::string_view slot,
                             std::string_view role) {
  return {.pattern = pattern, .slot = slot, .role = role, .experts = true};
}

// Each layer's type by its compression ratio.
constexpr std::array kCodes = {
    LayerTypeCode{.value = 0, .type = 'w'},
    LayerTypeCode{.value = kCsaRatio, .type = 'c'},
    LayerTypeCode{.value = kHcaRatio, .type = 'h'},
};

// The block slots both mappings have: each block between its Sinkhorn mix
// and combine.
#define LLMP_DSV4_BLOCK_SLOTS                                                       \
  SlotRule{.slot = "streams", .site = Site::kMixing, .kind = "residual.hc"},        \
      SlotRule{.slot = "attn_mix", .site = Site::kLayer, .kind = "hc.mix"},         \
      SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.mqa"}, \
      SlotRule{.slot = "attn_combine", .site = Site::kLayer, .kind = "hc.combine"}, \
      SlotRule{.slot = "ffn_mix", .site = Site::kLayer, .kind = "hc.mix"}

// A block's tensors, but its MoE's (by slot) and the head's.
#define LLMP_DSV4_BLOCK_TENSORS                                           \
  Plain("blk.{layer}.hc_attn_fn.weight", "attn_mix", "fn"),               \
      Plain("blk.{layer}.hc_attn_base.weight", "attn_mix", "base"),       \
      Plain("blk.{layer}.hc_attn_scale.weight", "attn_mix", "scale"),     \
      Plain(names::kAttnNorm.gguf, "attn_mix", "post_norm"),              \
      Plain("blk.{layer}.attn_q_a.weight", "attention", "q_a"),           \
      Plain("blk.{layer}.attn_q_a_norm.weight", "attention", "q_norm"),   \
      Plain("blk.{layer}.attn_q_b.weight", "attention", "q_b"),           \
      Plain("blk.{layer}.attn_kv.weight", "attention", "kv"),             \
      Plain("blk.{layer}.attn_kv_a_norm.weight", "attention", "kv_norm"), \
      Plain("blk.{layer}.attn_sinks.weight", "attention", "sinks"),       \
      Plain("blk.{layer}.attn_output_a.weight", "attention", "out_a"),    \
      Plain("blk.{layer}.attn_output_b.weight", "attention", "out_b"),    \
      Plain("blk.{layer}.hc_ffn_fn.weight", "ffn_mix", "fn"),             \
      Plain("blk.{layer}.hc_ffn_base.weight", "ffn_mix", "base"),         \
      Plain("blk.{layer}.hc_ffn_scale.weight", "ffn_mix", "scale"),       \
      Plain(names::kFfnNorm.gguf, "ffn_mix", "post_norm"),                \
      Plain("output_hc_fn.weight", "output_mix", "fn"),                   \
      Plain("output_hc_base.weight", "output_mix", "base"),               \
      Plain("output_hc_scale.weight", "output_mix", "scale"),             \
      Plain(names::kOutputNorm.gguf, "output_mix", "post_norm")

// An MoE slot's tensors.
#define LLMP_DSV4_MOE_TENSORS(SLOT)                                                               \
  Plain(names::kFfnGateInp.gguf, SLOT, "router"),                                                 \
      Experts(names::kFfnGateExps.gguf, SLOT, "gate_experts"),                                    \
      Experts(names::kFfnUpExps.gguf, SLOT, "up_experts"),                                        \
      Experts(names::kFfnDownExps.gguf, SLOT, "down_experts"),                                    \
      Plain(names::kFfnGateShexp.gguf, SLOT, "gate"), Plain(names::kFfnUpShexp.gguf, SLOT, "up"), \
      Plain(names::kFfnDownShexp.gguf, SLOT, "down")

// The block parameters both mappings read.
#define LLMP_DSV4_BLOCK_PARAMS                                                                     \
  Name("streams", "mix", "sinkhorn"), Name("attn_mix", "mix", "sinkhorn"),                         \
      FromKey("attn_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),                       \
      FromKey("attn_mix", "hc_eps", "hyper_connection.epsilon", kReal),                            \
      FromKey("attn_mix", "iterations", "hyper_connection.sinkhorn_iterations", kInt),             \
      Name("attn_combine", "mix", "sinkhorn"), Name("ffn_mix", "mix", "sinkhorn"),                 \
      FromKey("ffn_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),                        \
      FromKey("ffn_mix", "hc_eps", "hyper_connection.epsilon", kReal),                             \
      FromKey("ffn_mix", "iterations", "hyper_connection.sinkhorn_iterations", kInt),              \
      Name("ffn_combine", "mix", "sinkhorn"), Name("output_mix", "mix", "sinkhorn"),               \
      FromKey("output_mix", "eps", "attention.layer_norm_rms_epsilon", kReal),                     \
      FromKey("output_mix", "hc_eps", "hyper_connection.epsilon", kReal),                          \
      Flag("output_mix", "inject", false),                                                         \
      FromKey("attention", "eps", "attention.layer_norm_rms_epsilon", kReal),                      \
      FromKey("attention", "heads", "attention.head_count", kInt),                                 \
      FromKey("attention", "head_dim", "attention.key_length", kInt),                              \
      FromKey("attention", "rope_dims", "rope.dimension_count", kInt),                             \
      FromKey("attention", "q_rank", "attention.q_lora_rank", kInt),                               \
      FromKey("attention", "o_rank", "attention.output_lora_rank", kInt),                          \
      FromKey("attention", "o_groups", "attention.output_group_count", kInt),                      \
      FromKey("attention", "window", "attention.sliding_window", kInt),                            \
      FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, "w"),           \
      FromKey("attention", "rope_base", "attention.compress_rope_freq_base", kReal,                \
              Transform::kNone, "ch"),                                                             \
      FromKey("attention", "rope_factor", "rope.scaling.factor", kReal, Transform::kNone, "ch"),   \
      FromKey("attention", "yarn_context", "rope.scaling.original_context_length", kInt,           \
              Transform::kNone, "ch"),                                                             \
      FromKey("attention", "beta_fast", "rope.scaling.yarn_beta_fast", kReal, Transform::kNone,    \
              "ch"),                                                                               \
      FromKey("attention", "beta_slow", "rope.scaling.yarn_beta_slow", kReal, Transform::kNone,    \
              "ch"),                                                                               \
      Int("attention", "ratio", kCsaRatio, "c"), Int("attention", "ratio", kHcaRatio, "h"),        \
      Flag("attention", "overlap", true, "c"), Flag("attention", "indexer", true, "c"),            \
      FromKey("attention", "indexer_heads", "attention.indexer.head_count", kInt,                  \
              Transform::kNone, "c"),                                                              \
      FromKey("attention", "index_dim", "attention.indexer.key_length", kInt, Transform::kNone,    \
              "c"),                                                                                \
      FromKey("attention", "top_k", "attention.indexer.top_k", kInt, Transform::kNone, "c"),       \
      FromKey(kStageSlot, "context", "context_length", kInt),                                      \
      FromKey(kStreamSlot, "width", "embedding_length", kInt),                                     \
      FromKey(kStreamSlot, "streams", "hyper_connection.count",                                    \
              kInt), /* One KV head; the rotation's YaRN where it is scaled. */                    \
      RequireInt("attention.head_count_kv", 1, false), Require("rope.scaling.type", "yarn", true), \
      RequireInt("expert_shared_count", 1, false)

// An MoE slot's parameters (its router aside). A source listing no shared
// expert clamps (antirez's GGUFs) clamps its shared expert as its routed
// ones, as the M3 profile served it.
#define LLMP_DSV4_MOE_PARAMS(SLOT)                                                                 \
  Name(SLOT, "placement", "none"),                                                                 \
      FromKey(SLOT, "eps", "attention.layer_norm_rms_epsilon", kReal),                             \
      Name(SLOT, "activation", "silu_clamp"),                                                      \
      FromKey(SLOT, "hidden", "expert_feed_forward_length", kInt),                                 \
      FromKey(SLOT, "experts", "expert_count", kInt),                                              \
      FromKey(SLOT, "used", "expert_used_count", kInt),                                            \
      FromKey(SLOT, "expert_hidden", "expert_feed_forward_length", kInt),                          \
      Name(SLOT, "router_input", "stream"),                                                        \
      FromKey(SLOT, "normalize", "expert_weights_norm", kBool),                                    \
      FromKey(SLOT, "route_scale", "expert_weights_scale", kReal), Flag(SLOT, "router_f32", true), \
      PerLayer(SLOT, "limit", "swiglu_clamp_exp", kReal),                                          \
      PerLayer(SLOT, "shared_limit", "swiglu_clamp_shexp", kReal),                                 \
      PerLayer(SLOT, "shared_limit", "swiglu_clamp_exp", kReal)

// ---------------------------------------------------------------- deepseek4

constexpr std::string_view kHashLayers = "hash_layer_count";

constexpr std::array kSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    // A token-hash side input a hash-routed layer.
    SlotRule{.slot = "hash",
             .site = Site::kSide,
             .kind = "side.hash",
             .count_key = kHashLayers,
             .per_layer = true},
    LLMP_DSV4_BLOCK_SLOTS,
    SlotRule{.slot = "moe_hash", .site = Site::kLayer, .kind = "ffn.moe", .count_key = kHashLayers},
    SlotRule{.slot = "moe",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .count_key = kHashLayers,
             .count_above = true},
    SlotRule{.slot = "ffn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "output_mix", .site = Site::kFinalNorm, .kind = "hc.mix"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kTensors = {
    Plain(names::kTokenEmbd.gguf, "embedding", "table"),
    Plain("blk.{layer}.ffn_gate_tid2eid.weight", "hash", "table"),
    LLMP_DSV4_BLOCK_TENSORS,
    // The compressor (CSA and HCA layers) and the indexer (CSA's).
    Plain("blk.{layer}.attn_compressor_kv.weight", "attention", "comp_kv", "ch"),
    Plain("blk.{layer}.attn_compressor_gate.weight", "attention", "comp_gate", "ch"),
    Plain("blk.{layer}.attn_compressor_ape.weight", "attention", "comp_ape", "ch"),
    Plain("blk.{layer}.attn_compressor_norm.weight", "attention", "comp_norm", "ch"),
    Plain("blk.{layer}.indexer.attn_q_b.weight", "attention", "idx_q", "c"),
    Plain("blk.{layer}.indexer.proj.weight", "attention", "idx_proj", "c"),
    Plain("blk.{layer}.indexer_compressor_kv.weight", "attention", "idx_kv", "c"),
    Plain("blk.{layer}.indexer_compressor_gate.weight", "attention", "idx_gate", "c"),
    Plain("blk.{layer}.indexer_compressor_ape.weight", "attention", "idx_ape", "c"),
    Plain("blk.{layer}.indexer_compressor_norm.weight", "attention", "idx_norm", "c"),
    LLMP_DSV4_MOE_TENSORS("moe_hash"),
    LLMP_DSV4_MOE_TENSORS("moe"),
    Plain("blk.{layer}.exp_probs_b.bias", "moe", "router_bias"),
    Plain(names::kOutput.gguf, "output", "weight"),
};

constexpr std::array kParams = {
    LLMP_DSV4_BLOCK_PARAMS,
    Real("embedding", "scale", 1.0),
    FromKey("hash", "experts", "expert_count", kInt),
    FromKey("hash", "used", "expert_used_count", kInt),
    Name("attention", "cache", "ring"),
    LLMP_DSV4_MOE_PARAMS("moe_hash"),
    Name("moe_hash", "router", "hash"),
    Name("moe_hash", "hash", "hash_{layer}"),
    LLMP_DSV4_MOE_PARAMS("moe"),
    Name("moe", "router", "sqrt_softplus"),
    // sqrt(softplus) gating (LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS).
    RequireInt("expert_gating_func", 4, true),
};

// Its serving: the derived shared route, in its automatic shape only (no
// qualified envelopes of its own), with kDeepSeekServingPolicy, joined prompt
// chunks bounded to 4,096 rows per step (none captured ahead; its fast plan's
// attention mask bounds a prompt chunk's rows, RE-037); 4,096-row prompt
// chunks (2,048 above 262,144 tokens: the mask's memory); at most eight owners
// while speculating (a DSpark verify takes two of a wave's sixteen rows);
// adaptive waves on lanes of their own. Its chat route thinks unless a request
// turns thinking off.
constexpr PolicyRule kServingRule{.text = kDeepSeekServingPolicy,
                                  .prompts_alone = false,
                                  .joined_prompt_rows = 4096,
                                  .common_read = true,
                                  .capture_ahead = false};
constexpr ServingRecipe kServing{.family = "DeepSeek V4",
                                 .name = "DeepSeek V4",
                                 .prefill_rows = 4096,
                                 .deep_context = 262144,
                                 .deep_prefill_rows = 2048,
                                 .draft_rows = true,
                                 .block_drafts = true,
                                 // DSpark's drafts a step (its verify takes
                                 // one row more), and the state a joined
                                 // wave reads rounded as Qwen3.8's.
                                 .default_draft_rows = 3,
                                 .multirow_verify_qualified = true,
                                 .default_wave_lanes = true,
                                 .default_wave_read_align = 2048,
                                 .default_thinking = true,

                                 .frozen_host_masks = false,

                                 .serving_rule = &kServingRule};

constexpr std::array kGates = {GateRule{.key = "deepseek4.expert_count", .kind = "ffn.moe"}};
constexpr std::array kDsv4Requirements{
    ScalarRequirement{.key = "attention.value_length", .equals_key = "attention.key_length"}};
constexpr std::array kDsv4Auxiliary{
    kGgufAuxiliary[0], kGgufAuxiliary[1], kGgufAuxiliary[2],
    AuxiliaryNamespace{"deepseek4.nextn_predict_layers", "MTP layers the import does not hold"},
    AuxiliaryNamespace{"deepseek4.vocab_size", "the vocabulary the token table states",
                       names::kTokenEmbd.gguf, 1}};
constexpr std::array kDsv4Lists{
    ListRequirement{.key = "attention.compress_ratios",
                    .size = kLayerLimit,
                    .min_size = 1,
                    .per_layer = true,
                    .extra_layers_key = "nextn_predict_layers",
                    .allow_unstated_extra = true},
    ListRequirement{
        .key = "swiglu_clamp_exp", .size = kLayerLimit, .min_size = 1, .per_layer = true},
    ListRequirement{.key = "swiglu_clamp_shexp",
                    .size = kLayerLimit,
                    .min_size = 1,
                    .optional = true,
                    .per_layer = true}};

constexpr Mapping kMapping{
    .architecture = "deepseek4",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "wch",
    .layer_type_key = "attention.compress_ratios",
    .layer_type_codes = kCodes,
    .slots = kSlots,
    .tensors = kTensors,
    .params = kParams,
    .serving = &kServing,
    .containers = kGgufContainers,
    .gates = kGates,
    .auxiliary = kDsv4Auxiliary,
    .requirements = kDsv4Requirements,
    .lists = kDsv4Lists,
    .extended_components = true,
};

// ---------------------------------------------------------------- dflash

// The drafter's ring: its window and a draft block, in attention's
// 256-cell steps.
constexpr std::int64_t kDsparkRing = 256;

constexpr std::array kDsparkSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.inject"},
    LLMP_DSV4_BLOCK_SLOTS,
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "ffn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "output_mix", .site = Site::kFinalNorm, .kind = "hc.mix"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kDsparkTensors = {
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    Plain("fc.weight", "embedding", "fc"),
    Plain("enc.output_norm.weight", "embedding", "norm"),
    LLMP_DSV4_BLOCK_TENSORS,
    LLMP_DSV4_MOE_TENSORS("moe"),
    Plain("blk.{layer}.exp_probs_b.bias", "moe", "router_bias"),
    TensorRule{.pattern = names::kOutput.gguf, .slot = "output", .role = "weight", .target = true},
    Plain("markov_w1.weight", "output", "markov_w1"),
    Plain("markov_w2.weight", "output", "markov_w2"),
    // The confidence head: bound by today's runner, never read.
    TensorRule{.pattern = "conf_proj.weight", .slot = "output", .unbound = true},
};

constexpr std::array kDsparkParams = {
    LLMP_DSV4_BLOCK_PARAMS,
    FromKey("embedding", "eps", "attention.layer_norm_rms_epsilon", kReal),
    Name("embedding", "tap", "features"),
    Int("embedding", "taps", 3),
    Int("embedding", "cells", kDsparkRing),
    Name("attention", "cache", "injected"),
    Int("attention", "cells", kDsparkRing),
    LLMP_DSV4_MOE_PARAMS("moe"),
    Name("moe", "router", "sqrt_softplus"),
    Flag("output_mix", "gather", false),
    Flag("output", "gather", false),
    Flag("output", "markov", true),
    // Every block routed by its bias, sqrt(softplus).
    RequireInt("hash_layer_count", 0, true),
    RequireInt("expert_gating_func", 4, true),
};

// The streams' means entering the target layers it names.
constexpr std::array kDsparkReads = {
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_0",
             .point = TapPoint::kStreamMean,
             .layers_key = "target_layers",
             .index = 0,
             .entering = true},
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_1",
             .point = TapPoint::kStreamMean,
             .layers_key = "target_layers",
             .index = 1,
             .entering = true},
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_2",
             .point = TapPoint::kStreamMean,
             .layers_key = "target_layers",
             .index = 2,
             .entering = true},
};

// A block of proposals: at most dflash.block_size drafts, filled with
// tokenizer.ggml.mask_token_id, both from the drafter's kept metadata.
constexpr DraftRecipe kDsparkDraft{.shape = DraftRecipe::Shape::kBlock,
                                   .depth_key = "dflash.block_size",
                                   .fill_key = "tokenizer.ggml.mask_token_id",
                                   .target_architecture = "deepseek4"};

constexpr std::array kDsparkPolicies = {PolicyRule{.text = kDsparkServingPolicy}};
constexpr std::array kDsparkRequirements{
    ScalarRequirement{.key = "attention.value_length", .equals_key = "attention.key_length"},
    ScalarRequirement{.key = "block_size", .positive = true}};
constexpr std::array kDsparkLists{
    ListRequirement{
        .key = "attention.compress_ratios", .size = kLayerLimit, .min_size = 1, .per_layer = true},
    ListRequirement{
        .key = "swiglu_clamp_exp", .size = kLayerLimit, .min_size = 1, .per_layer = true},
    ListRequirement{
        .key = "swiglu_clamp_shexp", .size = kLayerLimit, .min_size = 1, .per_layer = true},
    ListRequirement{.key = "target_layers", .size = kLayerLimit, .min_size = 1}};

constexpr Mapping kDsparkMapping{
    .architecture = "dflash",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "wch",
    .layer_type_key = "attention.compress_ratios",
    .layer_type_codes = std::span(kCodes).first(1),
    .slots = kDsparkSlots,
    .tensors = kDsparkTensors,
    .params = kDsparkParams,
    .role = StageRole::kDrafter,
    .stage = "dspark",
    .reads = kDsparkReads,
    .policies = kDsparkPolicies,
    .draft = &kDsparkDraft,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
    .requirements = kDsparkRequirements,
    .lists = kDsparkLists,
    .extended_components = true,
};

// The 1214 GGUF stores a shifted HC drafter with a collapsed output,
// sharing the target's embedding and output instead of storing its own.
constexpr auto kDspark41GgufTensors = [] {
  std::array<TensorRule, kDsparkTensors.size() - 3> rules{};
  std::size_t i = 0;
  for (auto rule : kDsparkTensors) {
    if (rule.pattern.starts_with("output_hc_")) continue;
    if (rule.target) {
      rule.pattern = rule.slot == "embedding" ? "embed.weight" : "head.weight";
      rule.any_part = true;
    }
    if (rule.pattern == "conf_proj.weight") rule = Plain("conf_proj.weight", "output", "conf_proj");
    rules[i++] = rule;
  }
  return rules;
}();
constexpr auto kDspark41GgufParams = Concat(
    kDsparkParams, std::array{
                       FromKey("attn_mix", "shifted", "hyper_connection.single_pass", kBool),
                       FromKey("ffn_mix", "shifted", "hyper_connection.single_pass", kBool),
                       FromKey("output_mix", "shifted", "hyper_connection.single_pass", kBool),
                       Flag("output_mix", "head_collapse", true),
                       Flag("attention", "q_post_norm", false),
                       FromKey("output", "confidence", "has_confidence_head", kBool),
                   });
constexpr std::array<std::string_view, 1> kDspark41Sources{"dflash"};
constexpr std::array<std::string_view, 1> kGguf41Targets{"deepseek41"};
constexpr DraftRecipe kDspark41GgufDraft{.shape = DraftRecipe::Shape::kBlock,
                                         .depth_key = "dflash.block_size",
                                         .fill_key = "tokenizer.ggml.mask_token_id",
                                         .sample_from_anchor_key = "sample_from_anchor",
                                         .target_architecture = "deepseek_v41",
                                         .target_architectures = kGguf41Targets};
constexpr auto kDspark41GgufMapping = [] {
  auto m = kDsparkMapping;
  m.architecture = "dspark_v41_gguf";
  m.source_architectures = kDspark41Sources;
  m.key_prefix = "dflash";
  m.stage = "dspark_v41";
  m.tensors = kDspark41GgufTensors;
  m.params = kDspark41GgufParams;
  m.draft = &kDspark41GgufDraft;
  return m;
}();

#undef LLMP_DSV4_BLOCK_SLOTS
#undef LLMP_DSV4_BLOCK_TENSORS
#undef LLMP_DSV4_MOE_TENSORS
#undef LLMP_DSV4_BLOCK_PARAMS
#undef LLMP_DSV4_MOE_PARAMS

}  // namespace

const Mapping& Dsv4Mapping() { return kMapping; }
const Mapping& Dspark41GgufMapping() { return kDspark41GgufMapping; }
const Mapping& DsparkMapping() { return kDsparkMapping; }

// ------------------------------------------------------------ deepseek_v41

namespace {

constexpr std::array<std::string_view, 3> kDsv41Containers{"safetensors", "exl3", "tfq6"};
constexpr std::array<std::string_view, 1> kDsv41SourceArchitectures{"DeepseekV41ForCausalLM"};
constexpr std::array kDsv41Codes = {
    LayerTypeCode{.value = 0, .type = 'w'},
    LayerTypeCode{.value = 2, .type = 'c'},
    LayerTypeCode{.value = 1, .type = 'y'},
};

// DeepSeek-V4.1 safetensors backbone: 40 layers, shifted 4-stream Sinkhorn HC,
// CSA2 four-owner KV ({2,8,14,20}) + index owners ({2,8,14,20,24,28,32,36}) +
// L20 candidate source (2048x8), Engram layers {1,14} (external_row_table
// excluded from copy routes), attn_sink, and per-modality routing bias_vl.
constexpr std::array kDsv41Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "streams", .site = Site::kMixing, .kind = "residual.hc"},
    SlotRule{.slot = "engram_side",
             .site = Site::kSide,
             .kind = "side.ngram",
             .layers_key = "text_config.engram_layer_ids",
             .per_layer = true},
    SlotRule{.slot = "engram",
             .site = Site::kLayer,
             .kind = "residual.engram",
             .layers_key = "text_config.engram_layer_ids"},
    SlotRule{.slot = "attn_mix", .site = Site::kLayer, .kind = "hc.mix"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.mqa"},
    SlotRule{.slot = "attn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "ffn_mix", .site = Site::kLayer, .kind = "hc.mix"},
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "ffn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "output_mix", .site = Site::kFinalNorm, .kind = "hc.mix"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr TensorRule OptionalPlain(std::string_view pattern, std::string_view slot,
                                   std::string_view role, std::string_view layer_types = {}) {
  return {
      .pattern = pattern, .slot = slot, .role = role, .optional = true, .layer_types = layer_types};
}
constexpr TensorRule AnyPart(std::string_view pattern, std::string_view slot, std::string_view role,
                             std::string_view layer_types = {}, bool optional = false) {
  return {.pattern = pattern,
          .slot = slot,
          .role = role,
          .optional = optional,
          .layer_types = layer_types,
          .any_part = true};
}
constexpr TensorRule Scales(std::string_view pattern, std::string_view slot, std::string_view role,
                            std::string_view layer_types = {}) {
  return {.pattern = pattern,
          .slot = slot,
          .role = role,
          .part = format::PartRole::kBlockScales,
          .optional = true,
          .layer_types = layer_types};
}
constexpr ParamRule LayerInt(std::string_view slot, std::string_view param, std::uint32_t layer,
                             std::int64_t value) {
  return {
      .slot = slot, .param = param, .type = kInt, .value = {.integer = value}, .when_layer = layer};
}

constexpr TensorRule ExpertsAny(std::string_view pattern, std::string_view slot,
                                std::string_view role, bool optional = false) {
  return {.pattern = pattern,
          .slot = slot,
          .role = role,
          .experts = true,
          .optional = optional,
          .any_part = true};
}
constexpr TensorRule ExpertScales(std::string_view pattern, std::string_view slot,
                                  std::string_view role) {
  return {.pattern = pattern,
          .slot = slot,
          .role = role,
          .part = format::PartRole::kBlockScales,
          .experts = true,
          .optional = true};
}

constexpr std::array kDsv41Tensors = {
    Plain("embed.weight", "embedding", "table"),
    AnyPart("layers.{layer}.engram.embed.weight", "engram_side", "table"),
    Scales("layers.{layer}.engram.embed.scale", "engram_side", "table"),
    Plain("layers.{layer}.engram.q_weight", "engram", "q_weight"),
    Plain("layers.{layer}.engram.k_weight", "engram", "k_weight"),
    AnyPart("layers.{layer}.engram.wkv.weight", "engram", "wkv"),
    Scales("layers.{layer}.engram.wkv.scale", "engram", "wkv"),
    Plain("layers.{layer}.hc_attn_fn", "attn_mix", "fn"),
    Plain("layers.{layer}.hc_attn_base", "attn_mix", "base"),
    Plain("layers.{layer}.hc_attn_scale", "attn_mix", "scale"),
    Plain("layers.{layer}.attn_norm.weight", "attn_mix", "post_norm"),
    AnyPart("layers.{layer}.attn.wq_a.weight", "attention", "q_a"),
    Scales("layers.{layer}.attn.wq_a.scale", "attention", "q_a"),
    Plain("layers.{layer}.attn.q_norm.weight", "attention", "q_norm"),
    AnyPart("layers.{layer}.attn.wq_b.weight", "attention", "q_b"),
    Scales("layers.{layer}.attn.wq_b.scale", "attention", "q_b"),
    AnyPart("layers.{layer}.attn.wkv.weight", "attention", "kv"),
    Scales("layers.{layer}.attn.wkv.scale", "attention", "kv"),
    Plain("layers.{layer}.attn.kv_norm.weight", "attention", "kv_norm"),
    Plain("layers.{layer}.attn.attn_sink", "attention", "sinks"),
    AnyPart("layers.{layer}.attn.wo_a.weight", "attention", "out_a"),
    Scales("layers.{layer}.attn.wo_a.scale", "attention", "out_a"),
    AnyPart("layers.{layer}.attn.wo_b.weight", "attention", "out_b"),
    Scales("layers.{layer}.attn.wo_b.scale", "attention", "out_b"),
    AnyPart("layers.{layer}.attn.compressor.wkv.weight", "attention", "comp_kv", "cy", true),
    AnyPart("layers.{layer}.attn.compressor.wgate.weight", "attention", "comp_gate", "c", true),
    OptionalPlain("layers.{layer}.attn.compressor.ape", "attention", "comp_ape", "cy"),
    OptionalPlain("layers.{layer}.attn.compressor.norm.weight", "attention", "comp_norm", "cy"),
    AnyPart("layers.{layer}.attn.indexer.wq_b.weight", "attention", "idx_q", "cy", true),
    Scales("layers.{layer}.attn.indexer.wq_b.scale", "attention", "idx_q", "cy"),
    OptionalPlain("layers.{layer}.attn.indexer.weights_proj.weight", "attention", "idx_proj", "cy"),
    AnyPart("layers.{layer}.attn.indexer.wk.weight", "attention", "idx_kv", "cy", true),
    OptionalPlain("layers.{layer}.attn.indexer.k_norm.weight", "attention", "idx_norm", "cy"),
    Plain("layers.{layer}.hc_ffn_fn", "ffn_mix", "fn"),
    Plain("layers.{layer}.hc_ffn_base", "ffn_mix", "base"),
    Plain("layers.{layer}.hc_ffn_scale", "ffn_mix", "scale"),
    Plain("layers.{layer}.ffn_norm.weight", "ffn_mix", "post_norm"),
    Plain("layers.{layer}.ffn.gate.weight", "moe", "router"),
    Plain("layers.{layer}.ffn.gate.bias", "moe", "router_bias"),
    Plain("layers.{layer}.ffn.gate.bias_vl", "moe", "router_bias_vl"),
    TensorRule{.pattern = names::kFfnGateUpExpsFused.gguf,
               .slot = "moe",
               .role = "gate_up_experts",
               .experts = true,
               .optional = true,
               .any_part = true},
    ExpertsAny(names::kFfnGateExps.gguf, "moe", "gate_experts", true),
    ExpertScales("blk.{layer}.ffn_gate_exps.scale", "moe", "gate_experts"),
    ExpertsAny(names::kFfnUpExps.gguf, "moe", "up_experts", true),
    ExpertScales("blk.{layer}.ffn_up_exps.scale", "moe", "up_experts"),
    ExpertsAny(names::kFfnDownExps.gguf, "moe", "down_experts"),
    ExpertScales("blk.{layer}.ffn_down_exps.scale", "moe", "down_experts"),
    AnyPart("layers.{layer}.ffn.shared_experts.w1.weight", "moe", "gate"),
    Scales("layers.{layer}.ffn.shared_experts.w1.scale", "moe", "gate"),
    AnyPart("layers.{layer}.ffn.shared_experts.w3.weight", "moe", "up"),
    Scales("layers.{layer}.ffn.shared_experts.w3.scale", "moe", "up"),
    AnyPart("layers.{layer}.ffn.shared_experts.w2.weight", "moe", "down"),
    Scales("layers.{layer}.ffn.shared_experts.w2.scale", "moe", "down"),
    Plain("norm.weight", "output_mix", "post_norm"),
    AnyPart("head.weight", "output", "weight"),
};

constexpr std::array kDsv41Params = {
    FromKey(kStageSlot, "context", "text_config.max_position_embeddings", kInt),
    FromKey(kStreamSlot, "width", "text_config.hidden_size", kInt),
    FromKey(kStreamSlot, "streams", "text_config.hc_mult", kInt),
    Real("embedding", "scale", 1.0),
    Name("streams", "mix", "sinkhorn"),
    // Engram side input (dead_cuts_media=true matches inference/engram.py).
    FromKey("engram_side", "ngram", "text_config.engram_max_ngram_size", kInt),
    FromKey("engram_side", "heads_per_ngram", "text_config.engram_n_heads", kInt),
    FromKey("engram_side", "row", "text_config.engram_head_dim", kInt),
    FromKey("engram_side", "eos", "text_config.engram_pad_token_id", kInt),
    Flag("engram_side", "dead_cuts_media", true),
    ParamRule{.slot = "engram",
              .param = "input",
              .type = kString,
              .value = {.text = "engram_side_1"},
              .when_layer = 1},
    ParamRule{.slot = "engram",
              .param = "input",
              .type = kString,
              .value = {.text = "engram_side_14"},
              .when_layer = 14},
    FromKey("engram", "eps", "text_config.rms_norm_eps", kReal),
    Real("engram", "clamp_value", 1e-6),
    // Shifted Sinkhorn hyper-connections.
    Name("attn_mix", "mix", "sinkhorn"),
    Flag("attn_mix", "shifted", true),
    FromKey("attn_mix", "eps", "text_config.rms_norm_eps", kReal),
    FromKey("attn_mix", "hc_eps", "text_config.hc_eps", kReal),
    FromKey("attn_mix", "iterations", "text_config.hc_sinkhorn_iters", kInt),
    Name("attn_combine", "mix", "sinkhorn"),
    Name("ffn_mix", "mix", "sinkhorn"),
    Flag("ffn_mix", "shifted", true),
    FromKey("ffn_mix", "eps", "text_config.rms_norm_eps", kReal),
    FromKey("ffn_mix", "hc_eps", "text_config.hc_eps", kReal),
    FromKey("ffn_mix", "iterations", "text_config.hc_sinkhorn_iters", kInt),
    Name("ffn_combine", "mix", "sinkhorn"),
    Name("output_mix", "mix", "sinkhorn"),
    Flag("output_mix", "shifted", true),
    Flag("output_mix", "head_collapse", true),
    Flag("output_mix", "inject", false),
    FromKey("output_mix", "eps", "text_config.rms_norm_eps", kReal),
    FromKey("output_mix", "hc_eps", "text_config.hc_eps", kReal),
    // CSA2 attention with four-owner KV + attn_sink + hierarchical L20 indexer.
    FromKey("attention", "eps", "text_config.rms_norm_eps", kReal),
    FromKey("attention", "heads", "text_config.num_attention_heads", kInt),
    FromKey("attention", "head_dim", "text_config.head_dim", kInt),
    FromKey("attention", "rope_dims", "text_config.qk_rope_head_dim", kInt),
    FromKey("attention", "q_rank", "text_config.q_lora_rank", kInt),
    FromKey("attention", "o_rank", "text_config.o_lora_rank", kInt),
    FromKey("attention", "o_groups", "text_config.o_groups", kInt),
    FromKey("attention", "window", "text_config.sliding_window", kInt),
    FromKey("attention", "rope_base", "text_config.rope_theta", kReal, Transform::kNone, "w"),
    FromKey("attention", "rope_base", "text_config.compress_rope_theta", kReal, Transform::kNone,
            "cy"),
    FromKey("attention", "rope_factor", "text_config.rope_scaling.factor", kReal, Transform::kNone,
            "cy"),
    FromKey("attention", "yarn_context",
            "text_config.rope_scaling.original_max_position_embeddings", kInt, Transform::kNone,
            "cy"),
    FromKey("attention", "beta_fast", "text_config.rope_scaling.beta_fast", kReal, Transform::kNone,
            "cy"),
    FromKey("attention", "beta_slow", "text_config.rope_scaling.beta_slow", kReal, Transform::kNone,
            "cy"),
    Flag("attention", "yarn_unit_magnitude", true, "cy"),
    Flag("attention", "q_post_norm", false),
    Flag("attention", "overlap", false, "cy"),
    Flag("attention", "no_ape", true, "cy"),
    FromTensor("attention", "compressor_ape", "layers.{layer}.attn.compressor.ape", "cy"),
    Flag("attention", "compressor_ape", false, "cy"),
    Flag("attention", "indexer_hadamard", false, "cy"),
    Int("attention", "ratio", 0, "w"),
    Int("attention", "ratio", 2, "c"),
    Int("attention", "ratio", 1, "y"),
    Flag("attention", "indexer", true, "cy"),
    FromKey("attention", "indexer_heads", "text_config.index_n_heads", kInt, Transform::kNone,
            "cy"),
    FromKey("attention", "index_dim", "text_config.index_head_dim", kInt, Transform::kNone, "cy"),
    FromKey("attention", "top_k", "text_config.index_topk", kInt, Transform::kNone, "cy"),
    FromKey("attention", "candidate_source_layer", "text_config.candidate_source_layer_id", kInt,
            Transform::kNone, "cy"),
    FromKey("attention", "candidate_topk_blocks", "text_config.candidate_topk_blocks", kInt,
            Transform::kNone, "cy"),
    FromKey("attention", "candidate_block_size", "text_config.candidate_block_size", kInt,
            Transform::kNone, "cy"),
    // CSA2 four-owner KV source layers: {2, 8, 14, 20}.
    LayerInt("attention", "kv_source_layer", 2, 2),
    LayerInt("attention", "kv_source_layer", 3, 2),
    LayerInt("attention", "kv_source_layer", 4, 2),
    LayerInt("attention", "kv_source_layer", 5, 2),
    LayerInt("attention", "kv_source_layer", 6, 2),
    LayerInt("attention", "kv_source_layer", 7, 2),
    LayerInt("attention", "kv_source_layer", 8, 8),
    LayerInt("attention", "kv_source_layer", 9, 8),
    LayerInt("attention", "kv_source_layer", 10, 8),
    LayerInt("attention", "kv_source_layer", 11, 8),
    LayerInt("attention", "kv_source_layer", 12, 8),
    LayerInt("attention", "kv_source_layer", 13, 8),
    LayerInt("attention", "kv_source_layer", 14, 14),
    LayerInt("attention", "kv_source_layer", 15, 14),
    LayerInt("attention", "kv_source_layer", 16, 14),
    LayerInt("attention", "kv_source_layer", 17, 14),
    LayerInt("attention", "kv_source_layer", 18, 14),
    LayerInt("attention", "kv_source_layer", 19, 14),
    LayerInt("attention", "kv_source_layer", 20, 20),
    LayerInt("attention", "kv_source_layer", 21, 20),
    LayerInt("attention", "kv_source_layer", 22, 20),
    LayerInt("attention", "kv_source_layer", 23, 20),
    LayerInt("attention", "kv_source_layer", 24, 20),
    LayerInt("attention", "kv_source_layer", 25, 20),
    LayerInt("attention", "kv_source_layer", 26, 20),
    LayerInt("attention", "kv_source_layer", 27, 20),
    LayerInt("attention", "kv_source_layer", 28, 20),
    LayerInt("attention", "kv_source_layer", 29, 20),
    LayerInt("attention", "kv_source_layer", 30, 20),
    LayerInt("attention", "kv_source_layer", 31, 20),
    LayerInt("attention", "kv_source_layer", 32, 20),
    LayerInt("attention", "kv_source_layer", 33, 20),
    LayerInt("attention", "kv_source_layer", 34, 20),
    LayerInt("attention", "kv_source_layer", 35, 20),
    LayerInt("attention", "kv_source_layer", 36, 20),
    LayerInt("attention", "kv_source_layer", 37, 20),
    LayerInt("attention", "kv_source_layer", 38, 20),
    LayerInt("attention", "kv_source_layer", 39, 20),
    // CSA2 index source layers: {2, 8, 14, 20, 24, 28, 32, 36}.
    LayerInt("attention", "index_source_layer", 2, 2),
    LayerInt("attention", "index_source_layer", 3, 2),
    LayerInt("attention", "index_source_layer", 4, 2),
    LayerInt("attention", "index_source_layer", 5, 2),
    LayerInt("attention", "index_source_layer", 6, 2),
    LayerInt("attention", "index_source_layer", 7, 2),
    LayerInt("attention", "index_source_layer", 8, 8),
    LayerInt("attention", "index_source_layer", 9, 8),
    LayerInt("attention", "index_source_layer", 10, 8),
    LayerInt("attention", "index_source_layer", 11, 8),
    LayerInt("attention", "index_source_layer", 12, 8),
    LayerInt("attention", "index_source_layer", 13, 8),
    LayerInt("attention", "index_source_layer", 14, 14),
    LayerInt("attention", "index_source_layer", 15, 14),
    LayerInt("attention", "index_source_layer", 16, 14),
    LayerInt("attention", "index_source_layer", 17, 14),
    LayerInt("attention", "index_source_layer", 18, 14),
    LayerInt("attention", "index_source_layer", 19, 14),
    LayerInt("attention", "index_source_layer", 20, 20),
    LayerInt("attention", "index_source_layer", 21, 20),
    LayerInt("attention", "index_source_layer", 22, 20),
    LayerInt("attention", "index_source_layer", 23, 20),
    LayerInt("attention", "index_source_layer", 24, 24),
    LayerInt("attention", "index_source_layer", 25, 24),
    LayerInt("attention", "index_source_layer", 26, 24),
    LayerInt("attention", "index_source_layer", 27, 24),
    LayerInt("attention", "index_source_layer", 28, 28),
    LayerInt("attention", "index_source_layer", 29, 28),
    LayerInt("attention", "index_source_layer", 30, 28),
    LayerInt("attention", "index_source_layer", 31, 28),
    LayerInt("attention", "index_source_layer", 32, 32),
    LayerInt("attention", "index_source_layer", 33, 32),
    LayerInt("attention", "index_source_layer", 34, 32),
    LayerInt("attention", "index_source_layer", 35, 32),
    LayerInt("attention", "index_source_layer", 36, 36),
    LayerInt("attention", "index_source_layer", 37, 36),
    LayerInt("attention", "index_source_layer", 38, 36),
    LayerInt("attention", "index_source_layer", 39, 36),
    Name("attention", "cache", "ring"),
    // MoE with per-modality bias_vl and SwiGLU clamp 10.0.
    Name("moe", "placement", "none"),
    FromKey("moe", "eps", "text_config.rms_norm_eps", kReal),
    Name("moe", "activation", "silu_clamp"),
    FromKey("moe", "hidden", "text_config.moe_intermediate_size", kInt),
    FromKey("moe", "experts", "text_config.n_routed_experts", kInt),
    FromKey("moe", "used", "text_config.num_experts_per_tok", kInt),
    FromKey("moe", "expert_hidden", "text_config.moe_intermediate_size", kInt),
    Name("moe", "router", "sqrt_softplus"),
    Name("moe", "router_input", "stream"),
    FromKey("moe", "normalize", "text_config.norm_topk_prob", kBool),
    FromKey("moe", "route_scale", "text_config.routed_scaling_factor", kReal),
    Flag("moe", "router_f32", true),
    Flag("moe", "router_bias_vl", true),
    FromKey("moe", "limit", "text_config.swiglu_limit", kReal),
    FromKey("moe", "shared_limit", "text_config.swiglu_limit", kReal),
    FromTensor("moe", "stacked", names::kFfnGateUpExpsFused.gguf),
    Flag("moe", "stacked", false),
    RequireInt("text_config.num_key_value_heads", 1, false),
    RequireInt("text_config.n_shared_experts", 1, false),
    Require("text_config.rope_scaling.rope_type", "yarn", true),
    Require("text_config.scoring_func", "sqrtsoftplus", true),
};

constexpr std::array kDsv41Auxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"model_type", "transformers model type identifier"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"bos_token_id", "tokenizer bos token id"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"pad_token_id", "tokenizer pad token id"},
    AuxiliaryNamespace{"image_token_id", "placeholder token id for image spans"},
    AuxiliaryNamespace{"transformers_version", "checkpoint exporter provenance"},
    AuxiliaryNamespace{"quantization_config.", "HF quantization config"},
    AuxiliaryNamespace{"vision_config.", "on-demand vision tower stage"},
    AuxiliaryNamespace{"eaq_external_engram", "Mia EXL3 external Engram flag"},
    AuxiliaryNamespace{"eaq_mtp_included", "Mia EXL3 MTP inclusion flag"},
    AuxiliaryNamespace{"eaq_text_only", "Mia EXL3 text-only flag"},
    AuxiliaryNamespace{"eaq_vision_included", "Mia EXL3 vision inclusion flag"},
    AuxiliaryNamespace{"text_config.model_type", "text stage family identifier"},
    AuxiliaryNamespace{"text_config.vocab_size", "the vocabulary stated by embed.weight",
                       "embed.weight", 1},
    AuxiliaryNamespace{"text_config.hidden_act", "fixed silu_clamp activation metadata"},
    AuxiliaryNamespace{"text_config.attention_bias", "no attention projection bias metadata"},
    AuxiliaryNamespace{"text_config.attention_dropout", "training dropout"},
    AuxiliaryNamespace{"text_config.initializer_range", "weight initializer scale"},
    AuxiliaryNamespace{"text_config.use_cache", "transformers generation cache default"},
    AuxiliaryNamespace{"text_config.tie_word_embeddings", "explicit embed/head tensors"},
    AuxiliaryNamespace{"text_config.topk_method", "routing selection metadata"},
    AuxiliaryNamespace{"text_config.kv_source_layer_ids",
                       "CSA2 four-owner KV source layers (bound via when_layer)"},
    AuxiliaryNamespace{"text_config.index_source_layer_ids",
                       "CSA2 index source layers (bound via when_layer)"},
    AuxiliaryNamespace{"text_config.num_nextn_predict_layers", "DSpark MTP drafter stage"},
    AuxiliaryNamespace{"text_config.dspark_block_size", "DSpark MTP drafter stage"},
    AuxiliaryNamespace{"text_config.dspark_noise_token_id", "DSpark MTP drafter stage"},
    AuxiliaryNamespace{"text_config.dspark_target_layer_ids", "DSpark MTP drafter stage"},
    AuxiliaryNamespace{"text_config.dspark_markov_rank", "DSpark MTP drafter stage"},
    AuxiliaryNamespace{"text_config.dspark_n_routed_experts", "DSpark MTP drafter stage"},
    AuxiliaryNamespace{"text_config.dspark_num_experts_per_tok", "DSpark MTP drafter stage"},
    AuxiliaryNamespace{"text_config.engram_num_embeddings", "external Engram table sizes"},
    AuxiliaryNamespace{"text_config.engram_vocab_size", "external Engram hash vocab size"},
    AuxiliaryNamespace{"text_config.engram_compressed_vocab_size",
                       "external Engram compressed token vocab size"},
};

constexpr std::array<std::string_view, 3> kDsv41IgnoredPrefixes{"vision.", "aligner.", "mtp."};
constexpr std::array<std::string_view, 3> kDsv41IgnoredTensors{"image_start", "image_end",
                                                               "image_newline"};

constexpr std::array kDsv41Lists{
    ListRequirement{.key = "text_config.compress_ratios",
                    .size = kLayerLimit,
                    .min_size = 1,
                    .per_layer = true,
                    .extra_layers_key = "text_config.num_nextn_predict_layers",
                    .allow_unstated_extra = true},
    ListRequirement{.key = "text_config.engram_layer_ids", .size = kLayerLimit, .min_size = 1},
};

constexpr ServingRecipe kServingV41{.family = "DeepSeek V4.1",
                                    .name = "DeepSeek V4.1",
                                    .prefill_rows = 4096,
                                    .deep_context = 262144,
                                    .deep_prefill_rows = 2048,
                                    .draft_rows = true,
                                    .block_drafts = true,
                                    .default_draft_rows = 5,
                                    .multirow_verify_qualified = true,
                                    .default_wave_lanes = true,
                                    .default_wave_read_align = 2048,
                                    .default_thinking = true,
                                    .frozen_host_masks = false,
                                    .serving_rule = &kServingRule};

constexpr std::array kDsv41Aliases{
    TensorAlias{"layers.{layer}.ffn.experts.{expert}.w1.weight", names::kFfnGateExps.gguf},
    TensorAlias{"layers.{layer}.ffn.experts.{expert}.w3.weight", names::kFfnUpExps.gguf},
    TensorAlias{"layers.{layer}.ffn.experts.{expert}.w2.weight", names::kFfnDownExps.gguf},
    TensorAlias{"layers.{layer}.ffn.experts.{expert}.w1.scale", "blk.{layer}.ffn_gate_exps.scale"},
    TensorAlias{"layers.{layer}.ffn.experts.{expert}.w3.scale", "blk.{layer}.ffn_up_exps.scale"},
    TensorAlias{"layers.{layer}.ffn.experts.{expert}.w2.scale", "blk.{layer}.ffn_down_exps.scale"},
    TensorAlias{"layers.{layer}.attn.wo_a.slice.{expert}.weight",
                "layers.{layer}.attn.wo_a.weight"},
};

constexpr Mapping kDsv41Mapping{
    .architecture = "deepseek_v41",
    .source_architectures = kDsv41SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "text_config",
    .source_key_prefix = "text_config.",
    .layer_count_key = "text_config.num_hidden_layers",
    .layer_types = "wcy",
    .layer_type_key = "text_config.compress_ratios",
    .layer_type_codes = kDsv41Codes,
    .slots = kDsv41Slots,
    .tensors = kDsv41Tensors,
    .params = kDsv41Params,
    .serving = &kServingV41,
    .containers = kDsv41Containers,
    .tensor_aliases = kDsv41Aliases,
    .auxiliary = kDsv41Auxiliary,
    .lists = kDsv41Lists,
    .extended_components = true,
    .ignored_tensors = kDsv41IgnoredTensors,
    .ignored_tensor_prefixes = kDsv41IgnoredPrefixes,
};

// The GGUF dialect carries the same CSA2 ownership and shifted HC math.
// Keep one set of per-layer policies and translate only the source keys.
constexpr auto kGguf41Slots = [] {
  auto slots = kDsv41Slots;
  for (auto& slot : slots)
    if (slot.layers_key == "text_config.engram_layer_ids") slot.layers_key = "ple.layers";
  return slots;
}();
constexpr auto kGguf41Params = [] {
  auto rules = kDsv41Params;
  for (auto& r : rules) {
    if (r.tensor == "layers.{layer}.attn.compressor.ape")
      r.tensor = "blk.{layer}.attn_compressor_ape.weight";
    if (r.key.empty()) continue;
    if (r.key == "text_config.swiglu_limit") {
      r = PerLayer("moe", r.param, r.param == "limit" ? "swiglu_clamp_exp" : "swiglu_clamp_shexp",
                   kReal);
    } else if (r.key == "text_config.scoring_func")
      r = RequireInt("expert_gating_func", 4, false);
    else if (r.key == "text_config.max_position_embeddings")
      r.key = "context_length";
    else if (r.key == "text_config.hidden_size")
      r.key = "embedding_length";
    else if (r.key == "text_config.hc_mult")
      r.key = "hyper_connection.count";
    else if (r.key == "text_config.engram_max_ngram_size")
      r.key = "ple.ngram_size";
    else if (r.key == "text_config.engram_n_heads")
      r.key = "ple.heads_per_ngram";
    else if (r.key == "text_config.engram_head_dim")
      r.key = "embedding_length_per_layer_input";
    else if (r.key == "text_config.engram_pad_token_id")
      r.key = "engram.pad_token_id";
    else if (r.key == "text_config.rms_norm_eps")
      r.key = "attention.layer_norm_rms_epsilon";
    else if (r.key == "text_config.hc_eps")
      r.key = "hyper_connection.epsilon";
    else if (r.key == "text_config.hc_sinkhorn_iters")
      r.key = "hyper_connection.sinkhorn_iterations";
    else if (r.key == "text_config.num_attention_heads")
      r.key = "attention.head_count";
    else if (r.key == "text_config.head_dim")
      r.key = "attention.key_length";
    else if (r.key == "text_config.qk_rope_head_dim")
      r.key = "rope.dimension_count";
    else if (r.key == "text_config.q_lora_rank")
      r.key = "attention.q_lora_rank";
    else if (r.key == "text_config.o_lora_rank")
      r.key = "attention.output_lora_rank";
    else if (r.key == "text_config.o_groups")
      r.key = "attention.output_group_count";
    else if (r.key == "text_config.sliding_window")
      r.key = "attention.sliding_window";
    else if (r.key == "text_config.rope_theta")
      r.key = "rope.freq_base";
    else if (r.key == "text_config.compress_rope_theta")
      r.key = "attention.compress_rope_freq_base";
    else if (r.key == "text_config.rope_scaling.factor")
      r.key = "rope.scaling.factor";
    else if (r.key == "text_config.rope_scaling.original_max_position_embeddings")
      r.key = "rope.scaling.original_context_length";
    else if (r.key == "text_config.rope_scaling.beta_fast")
      r.key = "rope.scaling.yarn_beta_fast";
    else if (r.key == "text_config.rope_scaling.beta_slow")
      r.key = "rope.scaling.yarn_beta_slow";
    else if (r.key == "text_config.index_n_heads")
      r.key = "attention.indexer.head_count";
    else if (r.key == "text_config.index_head_dim")
      r.key = "attention.indexer.key_length";
    else if (r.key == "text_config.index_topk")
      r.key = "attention.indexer.top_k";
    else if (r.key == "text_config.candidate_source_layer_id")
      r.key = "attention.indexer.candidate_source_layer";
    else if (r.key == "text_config.candidate_topk_blocks")
      r.key = "attention.indexer.candidate_top_k_blocks";
    else if (r.key == "text_config.candidate_block_size")
      r.key = "attention.indexer.candidate_block_size";
    else if (r.key == "text_config.moe_intermediate_size")
      r.key = "expert_feed_forward_length";
    else if (r.key == "text_config.n_routed_experts")
      r.key = "expert_count";
    else if (r.key == "text_config.num_experts_per_tok")
      r.key = "expert_used_count";
    else if (r.key == "text_config.norm_topk_prob")
      r.key = "expert_weights_norm";
    else if (r.key == "text_config.routed_scaling_factor")
      r.key = "expert_weights_scale";
    else if (r.key == "text_config.num_key_value_heads")
      r.key = "attention.head_count_kv";
    else if (r.key == "text_config.n_shared_experts")
      r.key = "expert_shared_count";
    else if (r.key == "text_config.rope_scaling.rope_type")
      r.key = "rope.scaling.type";
  }
  return Concat(rules, std::array{Flag("engram", "folded_gate", true),
                                  RequireInt("hash_layer_count", 0, false)});
}();
constexpr auto kGguf41Tensors = [] {
  constexpr auto keep = [](const TensorRule& r) {
    return r.slot != "hash" && r.slot != "moe_hash" && !r.pattern.starts_with("output_hc_") &&
           r.role != "idx_gate" && r.role != "idx_ape";
  };
  constexpr auto count = std::ranges::count_if(kTensors, keep);
  std::array<TensorRule, count> rules{};
  std::size_t i = 0;
  for (auto r : kTensors) {
    if (!keep(r)) continue;
    if (r.slot == "attention" && !r.layer_types.empty()) {
      r.layer_types = r.role == "comp_gate" ? "c" : "cy";
      r.optional = true;
      if (r.role == "idx_kv") r.pattern = "blk.{layer}.indexer.attn_k.weight";
      if (r.role == "idx_norm") r.pattern = "blk.{layer}.indexer.k_norm.weight";
    }
    if (r.slot == "embedding") r.pattern = "embed.weight";
    if (r.slot == "output") r.pattern = "head.weight";
    rules[i++] = r;
  }
  return Concat(rules, std::array{Plain("blk.{layer}.engram_table.weight", "engram_side", "table"),
                                  Plain("blk.{layer}.engram_gate.weight", "engram", "q_weight"),
                                  Plain("blk.{layer}.engram_kv.weight", "engram", "wkv"),
                                  Plain("blk.{layer}.exp_probs_b_vl.bias", "moe", "router_bias_vl"),
                                  TensorRule{.pattern = names::kFfnGateUpExpsFused.gguf,
                                             .slot = "moe",
                                             .role = "gate_up_experts",
                                             .experts = true,
                                             .optional = true}});
}();
constexpr std::array kGguf41Aliases{TensorAlias{"token_embd.weight", "embed.weight"},
                                    TensorAlias{"output.weight", "head.weight"}};
constexpr auto kGguf41Aux = Concat(
    kGgufAuxiliary,
    std::array{
        AuxiliaryNamespace{"deepseek41.ple.head_offsets",
                           "offsets checked when splitting the shared table"},
        AuxiliaryNamespace{"deepseek41.ple.head_vocab_sizes",
                           "sizes checked when splitting the shared table"},
        AuxiliaryNamespace{"deepseek41.ple.layer_multipliers", "Engram hash metadata"},
        AuxiliaryNamespace{"deepseek41.engram.token_map", "Engram token compression"},
        AuxiliaryNamespace{"deepseek41.engram.vocab_size", "Engram vocabulary"},
        AuxiliaryNamespace{"deepseek41.engram.compressed_vocab_size", "Engram vocabulary"},
        AuxiliaryNamespace{"deepseek41.embedding_length_out", "HC stream width"},
        AuxiliaryNamespace{"deepseek41.attention.kv_source_layers", "CSA2 owner schedule"},
        AuxiliaryNamespace{"deepseek41.attention.indexer.source_layers", "CSA2 index schedule"},
        AuxiliaryNamespace{"deepseek41.dspark.", "separate drafter"}});
constexpr std::array kGguf41Lists{
    ListRequirement{.key = "attention.compress_ratios",
                    .size = kLayerLimit,
                    .min_size = 1,
                    .per_layer = true,
                    .allow_unstated_extra = true},
    ListRequirement{.key = "ple.layers", .size = kLayerLimit, .min_size = 1}, kDsv4Lists[1],
    kDsv4Lists[2]};
constexpr Mapping kGguf41Mapping{.architecture = "deepseek41",
                                 .version = 1,
                                 .pipeline = PipelineKind::kLlm,
                                 .layer_count_key = "block_count",
                                 .layer_types = "wcy",
                                 .layer_type_key = "attention.compress_ratios",
                                 .layer_type_codes = kDsv41Codes,
                                 .slots = kGguf41Slots,
                                 .tensors = kGguf41Tensors,
                                 .params = kGguf41Params,
                                 .serving = &kServingV41,
                                 .containers = kGgufContainers,
                                 .tensor_aliases = kGguf41Aliases,
                                 .auxiliary = kGguf41Aux,
                                 .requirements = kDsv4Requirements,
                                 .lists = kGguf41Lists,
                                 .extended_components = true};
// ------------------------------------------------------------ dspark_v41

constexpr std::array kDsparkV41Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.inject"},
    SlotRule{.slot = "streams", .site = Site::kMixing, .kind = "residual.hc"},
    SlotRule{.slot = "attn_mix", .site = Site::kLayer, .kind = "hc.mix"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.mqa"},
    SlotRule{.slot = "attn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "ffn_mix", .site = Site::kLayer, .kind = "hc.mix"},
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "ffn_combine", .site = Site::kLayer, .kind = "hc.combine"},
    SlotRule{.slot = "output_mix", .site = Site::kFinalNorm, .kind = "hc.mix"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kDsparkV41Tensors = {
    TensorRule{.pattern = "embed.weight", .slot = "embedding", .role = "table", .target = true},
    AnyPart("mtp.0.main_proj.weight", "embedding", "fc"),
    Scales("mtp.0.main_proj.scale", "embedding", "fc"),
    Plain("mtp.0.main_norm.weight", "embedding", "norm"),
    Plain("mtp.{layer}.hc_attn_fn", "attn_mix", "fn"),
    Plain("mtp.{layer}.hc_attn_base", "attn_mix", "base"),
    Plain("mtp.{layer}.hc_attn_scale", "attn_mix", "scale"),
    Plain("mtp.{layer}.attn_norm.weight", "attn_mix", "post_norm"),
    AnyPart("mtp.{layer}.attn.wq_a.weight", "attention", "q_a"),
    Scales("mtp.{layer}.attn.wq_a.scale", "attention", "q_a"),
    Plain("mtp.{layer}.attn.q_norm.weight", "attention", "q_norm"),
    AnyPart("mtp.{layer}.attn.wq_b.weight", "attention", "q_b"),
    Scales("mtp.{layer}.attn.wq_b.scale", "attention", "q_b"),
    AnyPart("mtp.{layer}.attn.wkv.weight", "attention", "kv"),
    Scales("mtp.{layer}.attn.wkv.scale", "attention", "kv"),
    Plain("mtp.{layer}.attn.kv_norm.weight", "attention", "kv_norm"),
    Plain("mtp.{layer}.attn.attn_sink", "attention", "sinks"),
    AnyPart("mtp.{layer}.attn.wo_a.weight", "attention", "out_a"),
    Scales("mtp.{layer}.attn.wo_a.scale", "attention", "out_a"),
    AnyPart("mtp.{layer}.attn.wo_b.weight", "attention", "out_b"),
    Scales("mtp.{layer}.attn.wo_b.scale", "attention", "out_b"),
    Plain("mtp.{layer}.hc_ffn_fn", "ffn_mix", "fn"),
    Plain("mtp.{layer}.hc_ffn_base", "ffn_mix", "base"),
    Plain("mtp.{layer}.hc_ffn_scale", "ffn_mix", "scale"),
    Plain("mtp.{layer}.ffn_norm.weight", "ffn_mix", "post_norm"),
    Plain("mtp.{layer}.ffn.gate.weight", "moe", "router"),
    Plain("mtp.{layer}.ffn.gate.bias", "moe", "router_bias"),
    OptionalPlain("mtp.{layer}.ffn.gate.bias_vl", "moe", "router_bias_vl"),
    TensorRule{.pattern = names::kFfnGateUpExpsFused.gguf,
               .slot = "moe",
               .role = "gate_up_experts",
               .experts = true,
               .optional = true,
               .any_part = true},
    ExpertsAny(names::kFfnGateExps.gguf, "moe", "gate_experts", true),
    ExpertScales("blk.{layer}.ffn_gate_exps.scale", "moe", "gate_experts"),
    ExpertsAny(names::kFfnUpExps.gguf, "moe", "up_experts", true),
    ExpertScales("blk.{layer}.ffn_up_exps.scale", "moe", "up_experts"),
    ExpertsAny(names::kFfnDownExps.gguf, "moe", "down_experts"),
    ExpertScales("blk.{layer}.ffn_down_exps.scale", "moe", "down_experts"),
    AnyPart("mtp.{layer}.ffn.shared_experts.w1.weight", "moe", "gate"),
    Scales("mtp.{layer}.ffn.shared_experts.w1.scale", "moe", "gate"),
    AnyPart("mtp.{layer}.ffn.shared_experts.w3.weight", "moe", "up"),
    Scales("mtp.{layer}.ffn.shared_experts.w3.scale", "moe", "up"),
    AnyPart("mtp.{layer}.ffn.shared_experts.w2.weight", "moe", "down"),
    Scales("mtp.{layer}.ffn.shared_experts.w2.scale", "moe", "down"),
    Plain("mtp.2.norm.weight", "output_mix", "post_norm"),
    TensorRule{.pattern = "head.weight",
               .slot = "output",
               .role = "weight",
               .target = true,
               .any_part = true},
    Plain("mtp.2.markov_head.embed.weight", "output", "markov_w1"),
    Plain("mtp.2.markov_head.head.weight", "output", "markov_w2"),
    TensorRule{.pattern = "conf_proj.weight",
               .slot = "output",
               .role = "conf_proj",
               .optional = true,
               .any_part = true},
};

constexpr std::array kDsparkV41Params = {
    FromKey(kStageSlot, "context", "text_config.max_position_embeddings", kInt),
    FromKey(kStreamSlot, "width", "text_config.hidden_size", kInt),
    FromKey(kStreamSlot, "streams", "text_config.hc_mult", kInt),
    FromKey("embedding", "eps", "text_config.rms_norm_eps", kReal),
    Name("embedding", "tap", "features"),
    Int("embedding", "taps", 3),
    Int("embedding", "cells", kDsparkRing),
    Name("streams", "mix", "sinkhorn"),
    Name("attn_mix", "mix", "sinkhorn"),
    Flag("attn_mix", "shifted", true),
    FromKey("attn_mix", "eps", "text_config.rms_norm_eps", kReal),
    FromKey("attn_mix", "hc_eps", "text_config.hc_eps", kReal),
    FromKey("attn_mix", "iterations", "text_config.hc_sinkhorn_iters", kInt),
    Name("attn_combine", "mix", "sinkhorn"),
    Name("ffn_mix", "mix", "sinkhorn"),
    Flag("ffn_mix", "shifted", true),
    FromKey("ffn_mix", "eps", "text_config.rms_norm_eps", kReal),
    FromKey("ffn_mix", "hc_eps", "text_config.hc_eps", kReal),
    FromKey("ffn_mix", "iterations", "text_config.hc_sinkhorn_iters", kInt),
    Name("ffn_combine", "mix", "sinkhorn"),
    Name("output_mix", "mix", "sinkhorn"),
    Flag("output_mix", "shifted", true),
    Flag("output_mix", "head_collapse", true),
    Flag("output_mix", "inject", false),
    Flag("output_mix", "gather", false),
    FromKey("output_mix", "eps", "text_config.rms_norm_eps", kReal),
    FromKey("output_mix", "hc_eps", "text_config.hc_eps", kReal),
    FromKey("attention", "eps", "text_config.rms_norm_eps", kReal),
    FromKey("attention", "heads", "text_config.num_attention_heads", kInt),
    FromKey("attention", "head_dim", "text_config.head_dim", kInt),
    FromKey("attention", "rope_dims", "text_config.qk_rope_head_dim", kInt),
    FromKey("attention", "q_rank", "text_config.q_lora_rank", kInt),
    FromKey("attention", "o_rank", "text_config.o_lora_rank", kInt),
    FromKey("attention", "o_groups", "text_config.o_groups", kInt),
    FromKey("attention", "window", "text_config.sliding_window", kInt),
    FromKey("attention", "rope_base", "text_config.rope_theta", kReal),
    Flag("attention", "q_post_norm", false),
    Name("attention", "cache", "injected"),
    Int("attention", "cells", kDsparkRing),
    Name("moe", "placement", "none"),
    FromKey("moe", "eps", "text_config.rms_norm_eps", kReal),
    Name("moe", "activation", "silu_clamp"),
    FromKey("moe", "hidden", "text_config.moe_intermediate_size", kInt),
    FromKey("moe", "experts", "text_config.dspark_n_routed_experts", kInt),
    FromKey("moe", "used", "text_config.dspark_num_experts_per_tok", kInt),
    FromKey("moe", "expert_hidden", "text_config.moe_intermediate_size", kInt),
    Name("moe", "router", "sqrt_softplus"),
    Name("moe", "router_input", "stream"),
    FromKey("moe", "normalize", "text_config.norm_topk_prob", kBool),
    FromKey("moe", "route_scale", "text_config.routed_scaling_factor", kReal),
    Flag("moe", "router_f32", true),
    FromTensor("moe", "router_bias_vl", "mtp.{layer}.ffn.gate.bias_vl"),
    Flag("moe", "router_bias_vl", false),
    FromKey("moe", "limit", "text_config.swiglu_limit", kReal),
    FromKey("moe", "shared_limit", "text_config.swiglu_limit", kReal),
    FromTensor("moe", "stacked", names::kFfnGateUpExpsFused.gguf),
    Flag("moe", "stacked", false),
    Flag("output", "gather", false),
    Flag("output", "markov", true),
    FromTensor("output", "confidence", "conf_proj.weight"),
    Flag("output", "confidence", false),
};

constexpr std::array kDsparkV41Reads = {
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_0",
             .point = TapPoint::kStreamMean,
             .layers_key = "text_config.dspark_target_layer_ids",
             .index = 0,
             .entering = true},
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_1",
             .point = TapPoint::kStreamMean,
             .layers_key = "text_config.dspark_target_layer_ids",
             .index = 1,
             .entering = true},
    ReadRule{.kind = ReadKind::kTap,
             .name = "features_2",
             .point = TapPoint::kStreamMean,
             .layers_key = "text_config.dspark_target_layer_ids",
             .index = 2,
             .entering = true},
};

constexpr DraftRecipe kDsparkV41Draft{.shape = DraftRecipe::Shape::kBlock,
                                      .depth_key = "text_config.dspark_block_size",
                                      .fill_key = "text_config.dspark_noise_token_id",
                                      .target_architecture = "deepseek_v41"};

constexpr std::array kDsparkV41Policies = {PolicyRule{.text = kDsparkServingPolicy}};
constexpr std::array<std::string_view, 6> kDsparkV41IgnoredPrefixes{
    "embed.", "norm.", "head.", "layers.", "vision.", "aligner."};

constexpr std::array kDsparkV41Aliases{
    TensorAlias{"mtp.2.confidence_head.proj.weight", "conf_proj.weight"},
    TensorAlias{"mtp.{layer}.ffn.experts.{expert}.w1.weight", names::kFfnGateExps.gguf},
    TensorAlias{"mtp.{layer}.ffn.experts.{expert}.w3.weight", names::kFfnUpExps.gguf},
    TensorAlias{"mtp.{layer}.ffn.experts.{expert}.w2.weight", names::kFfnDownExps.gguf},
    TensorAlias{"mtp.{layer}.ffn.experts.{expert}.w1.scale", "blk.{layer}.ffn_gate_exps.scale"},
    TensorAlias{"mtp.{layer}.ffn.experts.{expert}.w3.scale", "blk.{layer}.ffn_up_exps.scale"},
    TensorAlias{"mtp.{layer}.ffn.experts.{expert}.w2.scale", "blk.{layer}.ffn_down_exps.scale"},
    TensorAlias{"mtp.{layer}.attn.wo_a.slice.{expert}.weight", "mtp.{layer}.attn.wo_a.weight"},
    TensorAlias{"mtp.2.markov_head.markov_w1.weight", "mtp.2.markov_head.embed.weight"},
    TensorAlias{"mtp.2.markov_head.markov_w2.weight", "mtp.2.markov_head.head.weight"},
};

constexpr std::array kDsparkV41Auxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"model_type", "transformers model type identifier"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"bos_token_id", "tokenizer bos token id"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"pad_token_id", "tokenizer pad token id"},
    AuxiliaryNamespace{"image_token_id", "placeholder token id for image spans"},
    AuxiliaryNamespace{"transformers_version", "checkpoint exporter provenance"},
    AuxiliaryNamespace{"quantization_config.", "HF quantization config"},
    AuxiliaryNamespace{"vision_config.", "on-demand vision tower stage"},
    AuxiliaryNamespace{"eaq_external_engram", "Mia EXL3 external Engram flag"},
    AuxiliaryNamespace{"eaq_mtp_included", "Mia EXL3 MTP inclusion flag"},
    AuxiliaryNamespace{"eaq_text_only", "Mia EXL3 text-only flag"},
    AuxiliaryNamespace{"eaq_vision_included", "Mia EXL3 vision inclusion flag"},
    AuxiliaryNamespace{"text_config.model_type", "text stage family identifier"},
    AuxiliaryNamespace{"text_config.vocab_size", "target vocabulary size"},
    AuxiliaryNamespace{"text_config.num_hidden_layers", "target trunk layer count"},
    AuxiliaryNamespace{"text_config.compress_ratios", "target trunk compression ratios"},
    AuxiliaryNamespace{"text_config.compress_rope_theta", "target trunk compress rope theta"},
    AuxiliaryNamespace{"text_config.rope_scaling.", "target trunk yarn scaling"},
    AuxiliaryNamespace{"text_config.hidden_act", "fixed silu_clamp activation metadata"},
    AuxiliaryNamespace{"text_config.attention_bias", "no attention projection bias metadata"},
    AuxiliaryNamespace{"text_config.attention_dropout", "training dropout"},
    AuxiliaryNamespace{"text_config.initializer_range", "weight initializer scale"},
    AuxiliaryNamespace{"text_config.use_cache", "transformers generation cache default"},
    AuxiliaryNamespace{"text_config.tie_word_embeddings", "explicit embed/head tensors"},
    AuxiliaryNamespace{"text_config.topk_method", "routing selection metadata"},
    AuxiliaryNamespace{"text_config.scoring_func", "target trunk scoring func"},
    AuxiliaryNamespace{"text_config.n_routed_experts", "target trunk routed expert count"},
    AuxiliaryNamespace{"text_config.n_shared_experts", "target trunk shared expert count"},
    AuxiliaryNamespace{"text_config.num_experts_per_tok", "target trunk experts per token"},
    AuxiliaryNamespace{"text_config.num_key_value_heads", "target trunk kv head count"},
    AuxiliaryNamespace{"text_config.kv_source_layer_ids", "target trunk kv source layers"},
    AuxiliaryNamespace{"text_config.index_source_layer_ids", "target trunk index source layers"},
    AuxiliaryNamespace{"text_config.index_n_heads", "target trunk indexer heads"},
    AuxiliaryNamespace{"text_config.index_head_dim", "target trunk indexer head dim"},
    AuxiliaryNamespace{"text_config.index_topk", "target trunk indexer topk"},
    AuxiliaryNamespace{"text_config.candidate_source_layer_id", "target trunk candidate source"},
    AuxiliaryNamespace{"text_config.candidate_topk_blocks", "target trunk candidate topk"},
    AuxiliaryNamespace{"text_config.candidate_block_size", "target trunk candidate block size"},
    AuxiliaryNamespace{"text_config.dspark_block_size", "DSpark draft block size"},
    AuxiliaryNamespace{"text_config.dspark_noise_token_id", "DSpark draft fill token id"},
    AuxiliaryNamespace{"text_config.dspark_markov_rank", "DSpark Markov head rank"},
    AuxiliaryNamespace{"text_config.engram_layer_ids", "target trunk Engram layers"},
    AuxiliaryNamespace{"text_config.engram_max_ngram_size", "target trunk Engram ngram size"},
    AuxiliaryNamespace{"text_config.engram_n_heads", "target trunk Engram head count"},
    AuxiliaryNamespace{"text_config.engram_head_dim", "target trunk Engram head dim"},
    AuxiliaryNamespace{"text_config.engram_pad_token_id", "target trunk Engram pad token id"},
    AuxiliaryNamespace{"text_config.engram_num_embeddings", "external Engram table sizes"},
    AuxiliaryNamespace{"text_config.engram_vocab_size", "external Engram hash vocab size"},
    AuxiliaryNamespace{"text_config.engram_compressed_vocab_size",
                       "external Engram compressed token vocab size"},
};

constexpr std::array<std::string_view, 2> kDsparkSources{"DeepseekV41ForCausalLM", "deepseek_v41"};
constexpr std::array kDsparkV41Lists{
    ListRequirement{.key = "text_config.dspark_target_layer_ids", .size = 3, .min_size = 3}};
constexpr Mapping kDsparkV41Mapping{
    .architecture = "dspark_v41",
    .source_architectures = kDsparkSources,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "text_config",
    .source_key_prefix = "text_config.",
    .layer_count_key = "text_config.num_nextn_predict_layers",
    .layer_types = "w",
    .slots = kDsparkV41Slots,
    .tensors = kDsparkV41Tensors,
    .params = kDsparkV41Params,
    .role = StageRole::kDrafter,
    .stage = "dspark",
    .reads = kDsparkV41Reads,
    .policies = kDsparkV41Policies,
    .draft = &kDsparkV41Draft,
    .containers = kDsv41Containers,
    .tensor_aliases = kDsparkV41Aliases,
    .auxiliary = kDsparkV41Auxiliary,
    .lists = kDsparkV41Lists,
    .extended_components = true,
    .ignored_tensors = kDsv41IgnoredTensors,
    .ignored_tensor_prefixes = kDsparkV41IgnoredPrefixes,
};

}  // namespace

const Mapping& Dsv41GgufMapping() { return kGguf41Mapping; }
const Mapping& Dsv41Mapping() { return kDsv41Mapping; }
const Mapping& DsparkV41Mapping() { return kDsparkV41Mapping; }

}  // namespace llmp::spec::mappings
