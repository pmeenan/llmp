// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/gemma4.h"

#include <array>
#include <cstdint>
#include <expected>
#include <format>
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

// ------------------------------------------------------------------ gemma4

constexpr std::string_view kExperts = "expert_count";
constexpr std::string_view kPolicyExperts = "gemma4.expert_count";
// E2B's and E4B's per-layer inputs (their policy's gate).
constexpr std::string_view kPolicyPerLayer = "gemma4.embedding_length_per_layer_input";

// Gemma 4's own tensors: its routed-expert block's three extra norms, its
// router's and experts' scales, and each layer's output scale.
constexpr TensorName kFfnPostNorm1{"blk.{layer}.post_ffw_norm_1.weight",
                                   "model.layers.{layer}.post_feedforward_layernorm_1.weight"};
constexpr TensorName kFfnPreNorm2{"blk.{layer}.pre_ffw_norm_2.weight",
                                  "model.layers.{layer}.pre_feedforward_layernorm_2.weight"};
constexpr TensorName kFfnPostNorm2{"blk.{layer}.post_ffw_norm_2.weight",
                                   "model.layers.{layer}.post_feedforward_layernorm_2.weight"};
constexpr std::string_view kRouterScale = "blk.{layer}.ffn_gate_inp.scale";
constexpr std::string_view kExpertScale = "blk.{layer}.ffn_down_exps.scale";
constexpr std::string_view kLayerOutputScale = "blk.{layer}.layer_output_scale.weight";
// The smaller checkpoints' (E2B, E4B) per-layer inputs and KV-shared layers.
constexpr std::string_view kPerLayerWidth = "embedding_length_per_layer_input";
constexpr std::string_view kSharedKv = "attention.shared_kv_layers";
constexpr std::string_view kPerLayerTable = "per_layer_token_embd.weight";
constexpr std::string_view kPerLayerProjection = "per_layer_model_proj.weight";
constexpr std::string_view kPerLayerProjectionNorm = "per_layer_proj_norm.weight";
constexpr std::string_view kPerLayerGate = "blk.{layer}.inp_gate.weight";
constexpr std::string_view kPerLayerOutProjection = "blk.{layer}.proj.weight";
constexpr std::string_view kPerLayerPostNorm = "blk.{layer}.post_norm.weight";

constexpr std::array kSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    // E2B's and E4B's per-layer inputs, every layer's (llama.cpp's
    // inp_per_layer).
    SlotRule{
        .slot = "ple_input", .site = Site::kSide, .kind = "side.per_layer", .gate = kPerLayerWidth},
    // A layer of its own K and V, or past them (the last shared_kv_layers,
    // llama.cpp's has_kv) one that reads its type's last such layer's.
    SlotRule{.slot = "attention",
             .site = Site::kLayer,
             .kind = "attention.dense",
             .count_key = kSharedKv,
             .count_from_end = true},
    SlotRule{.slot = "shared_attention",
             .site = Site::kLayer,
             .kind = "attention.dense",
             .count_key = kSharedKv,
             .count_above = true,
             .count_from_end = true},
    // A checkpoint with experts has routed-expert layers, one without dense
    // ones.
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe", .gate = kExperts},
    SlotRule{.slot = "ffn",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .gate = kExperts,
             .gate_absent = true},
    // Its per-layer input's block, after the FFN's residual add.
    SlotRule{
        .slot = "ple", .site = Site::kLayer, .kind = "residual.per_layer", .gate = kPerLayerWidth},
    SlotRule{.slot = "output_scale", .site = Site::kLayer, .kind = "scale.learned"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kTensors = {
    TensorRule{.pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    // The larger checkpoints' global layers have none: their V is K's
    // (kv_tie, by its absence); E2B's and E4B's have their own.
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .layer_types = "l"},
    TensorRule{.pattern = names::kAttnV.gguf,
               .slot = "attention",
               .role = "v",
               .optional = true,
               .layer_types = "g"},
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kAttnPostNorm.gguf, .slot = "attention", .role = "post_norm"},
    // The global layers' proportional rotation factors, one table.
    TensorRule{.pattern = names::kRopeFreqs.gguf,
               .slot = "attention",
               .role = "rope_freqs",
               .layer_types = "g"},
    // A KV-shared layer's queries; its own K and V products, which a
    // converter keeps, are never read (llama.cpp's TENSOR_NOT_REQUIRED). The
    // importer drops them first (kGemma4SharedKvGguf); spec::Synthesize on a
    // whole source (spec_test's shared_kv_layers case) still meets them,
    // hence the unbound rules below.
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "shared_attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "shared_attention", .role = "q"},
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "shared_attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "shared_attention", .role = "output"},
    TensorRule{
        .pattern = names::kAttnPostNorm.gguf, .slot = "shared_attention", .role = "post_norm"},
    TensorRule{.pattern = names::kRopeFreqs.gguf,
               .slot = "shared_attention",
               .role = "rope_freqs",
               .layer_types = "g"},
    TensorRule{.pattern = names::kAttnK.gguf,
               .slot = "shared_attention",
               .optional = true,
               .unbound = true},
    TensorRule{.pattern = names::kAttnV.gguf,
               .slot = "shared_attention",
               .optional = true,
               .unbound = true},
    TensorRule{.pattern = names::kAttnKNorm.gguf,
               .slot = "shared_attention",
               .optional = true,
               .unbound = true},
    // Per-layer inputs: the table, the embedding's projection and its norm;
    // each layer's gate, projection and norm.
    TensorRule{.pattern = kPerLayerTable, .slot = "ple_input", .role = "table"},
    TensorRule{.pattern = kPerLayerProjection, .slot = "ple_input", .role = "projection"},
    TensorRule{.pattern = kPerLayerProjectionNorm, .slot = "ple_input", .role = "projection_norm"},
    TensorRule{.pattern = kPerLayerGate, .slot = "ple", .role = "gate"},
    TensorRule{.pattern = kPerLayerOutProjection, .slot = "ple", .role = "projection"},
    TensorRule{.pattern = kPerLayerPostNorm, .slot = "ple", .role = "post_norm"},
    // Routed-expert layers: the dense GLU beside the experts.
    TensorRule{.pattern = names::kFfnPreNorm.gguf, .slot = "moe", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "moe", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "moe", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "moe", .role = "down"},
    TensorRule{.pattern = kFfnPostNorm1.gguf, .slot = "moe", .role = "dense_post_norm"},
    TensorRule{.pattern = names::kFfnGateInp.gguf, .slot = "moe", .role = "router"},
    TensorRule{.pattern = kRouterScale, .slot = "moe", .role = "router_scale"},
    TensorRule{.pattern = kFfnPreNorm2.gguf, .slot = "moe", .role = "routed_norm"},
    TensorRule{.pattern = names::kFfnGateUpExpsFused.gguf,
               .slot = "moe",
               .role = "gate_up_experts",
               .experts = true},
    TensorRule{.pattern = names::kFfnDownExps.gguf,
               .slot = "moe",
               .role = "down_experts",
               .experts = true},
    TensorRule{.pattern = kExpertScale, .slot = "moe", .role = "expert_scale"},
    TensorRule{.pattern = kFfnPostNorm2.gguf, .slot = "moe", .role = "routed_post_norm"},
    TensorRule{.pattern = names::kFfnPostNorm.gguf, .slot = "moe", .role = "post_norm"},
    // Dense layers.
    TensorRule{.pattern = names::kFfnPreNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kFfnPostNorm.gguf, .slot = "ffn", .role = "post_norm"},
    TensorRule{.pattern = kLayerOutputScale, .slot = "output_scale", .role = "weight"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    // The checkpoint ties its output to the embedding (no output.weight).
    TensorRule{.pattern = names::kOutput.gguf,
               .slot = "output",
               .role = "weight",
               .fallback = names::kTokenEmbd.gguf},
};

constexpr std::string_view kPadToken = "tokenizer.ggml.padding_token_id";
constexpr std::string_view kEps = "attention.layer_norm_rms_epsilon";
constexpr std::string_view kFfn = "feed_forward_length";

// A layer's attention, of its own K and V (`attention`) or a KV-shared
// layer's (`shared_attention`: its queries over its type's last owning
// layer's cache).
template <bool kShared>
constexpr auto GgufAttentionParams(std::string_view slot) {
  constexpr std::size_t kCommonRules = 21;
  std::array<ParamRule, kCommonRules + (kShared ? 1 : 4)> out{
      Name(slot, "placement", "sandwich"),
      FromKey(slot, "eps", kEps, kReal),
      PerLayer(slot, "heads", "attention.head_count", kInt),
      PerLayer(slot, "kv_heads", "attention.head_count_kv", kInt),
      FromKey(slot, "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
      FromKey(slot, "key_dim", "attention.key_length", kInt, Transform::kNone, "g"),
      FromKey(slot, "value_dim", "attention.value_length_swa", kInt, Transform::kNone, "l"),
      FromKey(slot, "value_dim", "attention.value_length", kInt, Transform::kNone, "g"),
      // Queries unscaled (llama.cpp's f_attention_scale), no attention softcap.
      Real(slot, "scale", 1.0),
      Real(slot, "softcap", 0.0),
      FromKey(slot, "window", "attention.sliding_window", kInt, Transform::kNone, "l"),
      Int(slot, "window", 0, "g"),
      Name(slot, "rotation", "neox"),
      FromKey(slot, "rope_dims", "rope.dimension_count_swa", kInt, Transform::kNone, "l"),
      FromKey(slot, "rope_dims", "rope.dimension_count", kInt, Transform::kNone, "g"),
      FromKey(slot, "rope_base", "rope.freq_base_swa", kReal, Transform::kNone, "l"),
      FromKey(slot, "rope_base", "rope.freq_base", kReal, Transform::kNone, "g"),
      Real(slot, "rope_scale", 1.0),
      Flag(slot, "qk_norm", true),
      Flag(slot, "rope_freqs", false, "l"),
      Flag(slot, "rope_freqs", true, "g"),
  };
  if constexpr (kShared) {
    // The last layer of its type before the KV-shared ones (llama.cpp's
    // reuse of n_layer_kv_from_start's layers).
    out[kCommonRules] = FromKey(slot, "kv_layer", kSharedKv, kInt, Transform::kLastOfTypeBefore);
  } else {
    out[kCommonRules] = Flag(slot, "v_norm", true);
    out[kCommonRules + 1] = Flag(slot, "kv_tie", false, "l");
    // A global layer's V is its K's where it has no V (26B-A4B, 31B; E2B and
    // E4B have one).
    out[kCommonRules + 2] = FromTensorAbsent(slot, "kv_tie", names::kAttnV.gguf, "g");
    out[kCommonRules + 3] = Flag(slot, "kv_tie", false, "g");
  }
  return out;
}

constexpr std::array kBaseParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "scale", "embedding_length", kReal, Transform::kSqrt),
    Name("moe", "placement", "parallel"),
    FromKey("moe", "eps", kEps, kReal),
    Name("moe", "activation", "gelu_tanh"),
    FromTensorDim("moe", "hidden", names::kFfnGate.gguf, 0),
    PerLayer("moe", "hidden", kFfn, kInt),
    FromKey("moe", "experts", kExperts, kInt),
    FromKey("moe", "used", "expert_used_count", kInt),
    FromTensorDim("moe", "expert_hidden", names::kFfnDownExps.gguf, -1),
    PerLayer("moe", "expert_hidden", "expert_feed_forward_length", kInt),
    Name("moe", "router", "softmax_topk"),
    Name("moe", "router_input", "rms_scaled"),
    Flag("moe", "normalize", true),
    Flag("moe", "expert_scales", true),
    Flag("moe", "stacked", true),
    Name("ffn", "placement", "sandwich"),
    FromKey("ffn", "eps", kEps, kReal),
    Name("ffn", "activation", "gelu_tanh"),
    FromTensorDim("ffn", "hidden", names::kFfnGate.gguf, 0),
    PerLayer("ffn", "hidden", kFfn, kInt),
    FromKey("final_norm", "eps", kEps, kReal),
    FromKey(kHeadsSlot, "softcap", "final_logit_softcapping", kReal, Transform::kNone, {}, true),
};

// The per-layer inputs (E2B, E4B): llama.cpp's gemma4 build_inp_per_layer
// (the table's rows scaled by sqrt(its width)) and project_per_layer_inputs
// (the embedding's projection scaled by 1 / sqrt(width), the sum by
// 1 / sqrt(2), its per_layer_input_scale).
constexpr std::array kPerLayerParams = {
    FromKey("ple_input", "row", kPerLayerWidth, kInt),
    FromKey("ple_input", "layers", "block_count", kInt),
    FromKey("ple_input", "eps", kEps, kReal),
    FromKey("ple_input", "table_scale", kPerLayerWidth, kReal, Transform::kSqrt),
    FromKey("ple_input", "projection_scale", "embedding_length", kReal, Transform::kRsqrt),
    Real("ple_input", "input_scale", 0.70710678118654752),
    // The token an injected media row reads its table row by: the pad
    // token, as HF's Gemma4Model replaces multimodal IDs with
    // pad_token_id before the per-layer lookup (slice P4b). Read from the
    // checkpoint (GGUF tokenizer.ggml.padding_token_id; HF
    // text_config.pad_token_id, aliased below); a checkpoint that declares
    // none gets 0, Gemma's <pad> and the config class's default. A
    // negative id refuses (ParamSpec) and so does one past the per-layer
    // table's rows (side.per_layer's emit).
    FromKey("ple_input", "media_token", kPadToken, kInt),
    Int("ple_input", "media_token", 0),
    FromKey("ple", "eps", kEps, kReal),
    Name("ple", "input", "ple_input"),
    FromKey("ple", "row", kPerLayerWidth, kInt),
    FromKey("ple", "layers", "block_count", kInt),
    Name("ple", "activation", "gelu_tanh"),
};

constexpr auto kParams = Concat(kBaseParams, GgufAttentionParams<false>("attention"),
                                GgufAttentionParams<true>("shared_attention"), kPerLayerParams);

// The serving policies: structural eligibility is shared across envelopes,
// with `owner_padded_reads` disabled because padding narrower owners' caches
// in unequal-width 4-owner global attention waves regresses Gemma 4 26B-A4B
// C4 decode by +4.715% (102.342 -> 97.734 tok/s, +0.951 ms/wave GPU span from
// 20 `concat_cont` KV-padding launches adding +3.038 ms/wave across the five
// global layers, outweighing the -1.897 ms/wave attention + grouped-stores
// gain; consistent with docs/experiments/gemma4-bounded-owner-roots/README.md).
// The bounded rules inherit the engine's default prompt chunk (4,096 rows,
// kDefaultServingRecipe.prefill_rows) for both 26B-A4B and 31B, matching their
// unbounded rules (M3.7 lifted the stale M3.5 1,024 / 256 caps that streamed
// 31B's weights 32x over an 8K prompt and missed fp4_gemm's m >= 1,024 AlongN
// swizzle). On the MoE profile
// (`kPolicyExperts`), `compact_expert_min_rows 64` activates compact expert
// MMQ (`llmp.mul_mat_id.mmq_pair_compact` and `llmp.mul_mat_id.mmq_compact`)
// from 64-row prefill chunks upward (-5.27% 8K TTFT, +4.38% wall throughput,
// bit-identical output; docs/experiments/m35-u7c-schedule-products/README.md).
// Inside the envelope, prompt chunks join in prefill (slice J2,
// docs/experiments/m35-j2-gemma4-joined): no joined-step row cap, since
// none measured beat the unbounded step (at most four 1,024-row chunks on
// 26B-A4B, four 256-row chunks on 31B) within 3%; quality gated against
// llama.cpp, and no row depends on a peer's content. Two owners' joined
// prompt chunks take each owner's own attention (`owner_solo_prompts`):
// owner attention's prompt form made a 31B 2 x 1,024-ID wave 8% slower than
// its prompts alone, and each owner's own 3% (26B-A4B 0.955 of alone).
// Outside the envelope (context above 8,192 or more than four slots) owners
// join too (slice J3, docs/experiments/m35-j3-gemma4-wide: quality against
// llama.cpp's own batch spread at 32,768 and eight owners, decodes at reads
// to 20K, and speed against owners alone); the experts and dense unbounded
// rules name no prompt chunk, so serving takes the engine's measured default
// there (slice D2f-2d, docs/experiments/m35-d2f2d). E2B and E4B (gated by
// their per-layer inputs) also join owners outside 8,192 and four slots while
// keeping 512-row prompt chunks at every context: F16's 8K prefill sweep
// (docs/experiments/m35-f16-gemma4-e4b) measured 3,947 tok/s at 512, 3,690 at
// 1,024, 3,235 at 2,048 and 2,383 at 4,096 rows (their D256 and D512 layers
// group four query heads a KV head, which no grouped flash-attention tile
// takes yet, so their attention decomposes and wider chunks cost more).
constexpr std::array kPolicies = {
    PolicyRule{.gate = kPolicyPerLayer,
               .max_context = 4096,
               .max_slots = 2,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false,
               .prefill_chunk = 512},
    PolicyRule{.gate = kPolicyPerLayer,
               .max_context = 8192,
               .max_slots = 4,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false,
               .prefill_chunk = 512},
    PolicyRule{.gate = kPolicyPerLayer,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false,
               .prefill_chunk = 512},
    PolicyRule{.gate = kPolicyExperts,
               .max_context = 4096,
               .max_slots = 2,
               .text = "max_decode_rows 16\n"
                       "compact_expert_min_rows 64\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false},
    PolicyRule{.gate = kPolicyExperts,
               .max_context = 8192,
               .max_slots = 4,
               .text = "max_decode_rows 16\n"
                       "compact_expert_min_rows 64\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false},
    PolicyRule{.gate = kPolicyExperts,
               .text = "max_decode_rows 16\n"
                       "compact_expert_min_rows 64\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false},
    PolicyRule{.gate = kPolicyExperts,
               .gate_absent = true,
               .max_context = 4096,
               .max_slots = 2,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false},
    PolicyRule{.gate = kPolicyExperts,
               .gate_absent = true,
               .max_context = 8192,
               .max_slots = 4,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false},
    PolicyRule{.gate = kPolicyExperts,
               .gate_absent = true,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .common_read = true,
               .prefill_lookahead = 1,
               .capture_ahead = false},
};

// Its bounded serving route; the prompt chunk its envelope's policy rule
// names (kPolicies) where a setting names none. Its chat route serves the
// slice its retired M3 class did: thinking off by default and refused on,
// tool declarations refused, its channel and tool-call openers ending a
// reply (no parser here reads them).
// Without a drafter, history-copy speculation (history_rows) is on by default
// for GGUF at the sliding layers' head size 256 and the global layers' 512:
// Gemma 4 26B-A4B's and 31B's multi-row verify passed the quality gate
// against llama.cpp, and 7 rows decode 1.46 and 1.76 times plain (geomean
// over C1/C2/C4) with uncached prefill within 1.2% (docs/experiments/
// m35-history-copy-drafts, section 10). With the assistant as drafter the
// setting is ignored.
constexpr auto kChatStops = std::to_array<std::string_view>({"<|channel>", "<|tool_call>"});
constexpr std::array<std::uint32_t, 2> kExactVerifyHeads{256, 512};

constexpr ServingRecipe kServing{.family = "Gemma",
                                 .name = "Gemma4",
                                 .bounded = true,
                                 .multirow_verify_qualified = true,
                                 .exact_verify_qualified = true,
                                 .exact_verify_head_dims = kExactVerifyHeads,
                                 .default_wave_read_buckets = 4,
                                 .chat_thinking = false,
                                 .chat_tools = false,
                                 .chat_stops = kChatStops};

constexpr std::array kGates = {GateRule{.key = kPolicyExperts, .kind = "ffn.moe"},
                               GateRule{.key = kPolicyPerLayer, .kind = "side.per_layer"}};

// kGgufAuxiliary, its tokenizer metadata but for the pad token the per-layer
// side input's media token reads (P4b).
static_assert(kGgufAuxiliary.size() == 3 && kGgufAuxiliary[1].prefix == "tokenizer.");
constexpr std::array kGemma4GgufAuxiliary{
    kGgufAuxiliary[0],
    AuxiliaryNamespace{.prefix = "tokenizer.",
                       .reason = "tokenizer metadata retained for the writer",
                       .mapped = kPadToken},
    kGgufAuxiliary[2]};

constexpr Mapping kMapping{
    .architecture = "gemma4",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = "block_count",
    .layer_types = "lllllg",
    .slots = kSlots,
    .tensors = kTensors,
    .params = kParams,
    .folds = {},
    .layer_flags_key = "attention.sliding_window_pattern",
    .layer_flag_type = 'l',
    .policies = kPolicies,
    .serving = &kServing,
    .containers = kGgufContainers,
    .gates = kGates,
    .auxiliary = kGemma4GgufAuxiliary,
};

constexpr std::array kGemma4LayerTypeCodes{
    LayerTypeCode{.value = 1, .type = 'l', .label = "sliding_attention"},
    LayerTypeCode{.value = 0, .type = 'g', .label = "full_attention"},
};
// Gemma 4 stores direct RMS gamma in HF and MLX, as in GGUF. Unlike
// Gemma 2/3, neither a zero-centered parameter nor a plus-one fold applies.
// The native form of the canonical rules: matrices with whatever part they
// hold, the rotation factors and the stacked experts optional (an MLX or
// ModelOpt export's per-expert arrays and their tensor scales instead).
constexpr std::array kGemma4NativeEdits{
    TensorEdit{.slot = "attention", .role = "rope_freqs", .optional = true},
    TensorEdit{.slot = "shared_attention", .role = "rope_freqs", .optional = true},
    TensorEdit{.slot = "moe", .role = "gate_up_experts", .optional = true, .any_part = true},
    TensorEdit{.slot = "moe", .role = "down_experts", .optional = true, .any_part = true},
    TensorEdit{.slot = "embedding", .role = "table", .any_part = true},
    TensorEdit{.slot = "attention", .role = "q", .any_part = true},
    TensorEdit{.slot = "attention", .role = "k", .any_part = true},
    TensorEdit{.slot = "attention", .role = "v", .any_part = true},
    TensorEdit{.slot = "attention", .role = "output", .any_part = true},
    TensorEdit{.slot = "moe", .role = "gate", .any_part = true},
    TensorEdit{.slot = "moe", .role = "up", .any_part = true},
    TensorEdit{.slot = "moe", .role = "down", .any_part = true},
    TensorEdit{.slot = "moe", .role = "router", .any_part = true},
    TensorEdit{.slot = "ffn", .role = "gate", .any_part = true},
    TensorEdit{.slot = "ffn", .role = "up", .any_part = true},
    TensorEdit{.slot = "ffn", .role = "down", .any_part = true},
    TensorEdit{.slot = "output", .role = "weight", .any_part = true},
    TensorEdit{.slot = "shared_attention", .role = "q", .any_part = true},
    TensorEdit{.slot = "shared_attention", .role = "output", .any_part = true},
    TensorEdit{.slot = "ple_input", .role = "table", .any_part = true},
    TensorEdit{.slot = "ple_input", .role = "projection", .any_part = true},
    TensorEdit{.slot = "ple", .role = "gate", .any_part = true},
    TensorEdit{.slot = "ple", .role = "projection", .any_part = true},
};
constexpr std::array kGemma4NativeExtras{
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
};
constexpr auto kGemma4NativeTensors = Overlay<kTensors, kGemma4NativeEdits, kGemma4NativeExtras>();
// A native checkpoint's attention (its rules as kParams' over a
// transformers config, whose global layers state their own KV heads and head
// size, or the sliding layers' where absent).
template <bool kShared>
constexpr auto NativeAttentionParams(std::string_view slot) {
  constexpr std::size_t kCommonRules = 31;
  std::array<ParamRule, kCommonRules + (kShared ? 1 : 5)> out{
      Name(slot, "placement", "sandwich"),
      FromKey(slot, "eps", kEps, kReal),
      PerLayer(slot, "heads", "attention.head_count", kInt),
      PerLayer(slot, "kv_heads", "attention.head_count_kv", kInt, "l"),
      FromKey(slot, "kv_heads", "attention.head_count_kv_global", kInt, Transform::kNone, "g"),
      PerLayer(slot, "kv_heads", "attention.head_count_kv", kInt, "g"),
      FromKey(slot, "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
      FromKey(slot, "key_dim", "attention.key_length", kInt, Transform::kNone, "g"),
      FromKey(slot, "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "g"),
      FromKey(slot, "value_dim", "attention.value_length_swa", kInt, Transform::kNone, "l"),
      FromKey(slot, "value_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
      FromKey(slot, "value_dim", "attention.value_length", kInt, Transform::kNone, "g"),
      FromKey(slot, "value_dim", "attention.key_length", kInt, Transform::kNone, "g"),
      FromKey(slot, "value_dim", "attention.key_length_swa", kInt, Transform::kNone, "g"),
      Real(slot, "scale", 1.0),
      Real(slot, "softcap", 0.0),
      FromKey(slot, "window", "attention.sliding_window", kInt, Transform::kNone, "l"),
      Int(slot, "window", 0, "g"),
      Name(slot, "rotation", "neox"),
      FromKey(slot, "rope_dims", "rope.dimension_count_swa", kInt, Transform::kNone, "l"),
      FromKey(slot, "rope_dims", "attention.key_length_swa", kInt, Transform::kNone, "l"),
      FromKey(slot, "rope_dims", "rope.dimension_count", kInt, Transform::kNone, "g"),
      FromKey(slot, "rope_partial_factor", "rope.partial_rotary_factor", kReal, Transform::kNone,
              "g", true),
      FromKey(slot, "rope_dims", "attention.key_length", kInt, Transform::kNone, "g"),
      FromKey(slot, "rope_base", "rope.freq_base_swa", kReal, Transform::kNone, "l"),
      Real(slot, "rope_base", 10000.0, "l"),
      FromKey(slot, "rope_base", "rope.freq_base", kReal, Transform::kNone, "g"),
      Real(slot, "rope_base", 1000000.0, "g"),
      Real(slot, "rope_scale", 1.0),
      Flag(slot, "qk_norm", true),
      Flag(slot, "rope_freqs", false, "l"),
  };
  if constexpr (kShared) {
    out[kCommonRules] = FromKey(slot, "kv_layer", kSharedKv, kInt, Transform::kLastOfTypeBefore);
  } else {
    out[kCommonRules] = Flag(slot, "v_norm", true);
    out[kCommonRules + 1] = Flag(slot, "kv_tie", false, "l");
    // transformers' attention_k_eq_v (its global layers' alternative
    // attention), or where a config does not state it, K for V where the
    // layer has no V.
    out[kCommonRules + 2] =
        FromKey(slot, "kv_tie", "attention_k_eq_v", kBool, Transform::kNone, "g", true);
    out[kCommonRules + 3] = FromTensorAbsent(slot, "kv_tie", names::kAttnV.gguf, "g");
    out[kCommonRules + 4] = Flag(slot, "kv_tie", false, "g");
  }
  return out;
}

// The rotation factors' rules (both slots).
constexpr std::array kGemma4NativeRopeFreqs = {
    FromTensor("attention", "rope_freqs", names::kRopeFreqs.gguf, "g"),
    Flag("attention", "rope_freqs", false, "g"),
    FromTensor("shared_attention", "rope_freqs", names::kRopeFreqs.gguf, "g"),
    Flag("shared_attention", "rope_freqs", false, "g"),
};

constexpr auto Gemma4NativeBase(std::string_view text_model_type) {
  return std::array{
      FromKey(kStageSlot, "context", "context_length", kInt),
      Int(kStageSlot, "context", 131072),
      FromKey(kStreamSlot, "width", "embedding_length", kInt),
      FromKey("embedding", "scale", "embedding_length", kReal, Transform::kSqrt),
      Name("moe", "placement", "parallel"),
      FromKey("moe", "eps", kEps, kReal),
      Name("moe", "activation", "gelu_tanh"),
      FromTensorDim("moe", "hidden", names::kFfnGate.gguf, 0),
      PerLayer("moe", "hidden", kFfn, kInt),
      FromKey("moe", "experts", kExperts, kInt),
      FromKey("moe", "used", "expert_used_count", kInt),
      FromTensorDim("moe", "expert_hidden", names::kFfnDownExps.gguf, -1),
      PerLayer("moe", "expert_hidden", "expert_feed_forward_length", kInt),
      Name("moe", "router", "softmax_topk"),
      Name("moe", "router_input", "rms_scaled"),
      Flag("moe", "normalize", true),
      Flag("moe", "expert_scales", true),
      Flag("moe", "projection_scales", false),
      FromTensor("moe", "gate_scale", "blk.{layer}.ffn_gate_exps.weight_scale_2"),
      Flag("moe", "gate_scale", false),
      FromTensor("moe", "up_scale", "blk.{layer}.ffn_up_exps.weight_scale_2"),
      Flag("moe", "up_scale", false),
      FromTensor("moe", "down_scale", "blk.{layer}.ffn_down_exps.weight_scale_2"),
      Flag("moe", "down_scale", false),
      FromTensor("moe", "stacked", names::kFfnGateUpExpsFused.gguf),
      Flag("moe", "stacked", false),
      Name("ffn", "placement", "sandwich"),
      FromKey("ffn", "eps", kEps, kReal),
      Name("ffn", "activation", "gelu_tanh"),
      FromTensorDim("ffn", "hidden", names::kFfnGate.gguf, 0),
      PerLayer("ffn", "hidden", kFfn, kInt),
      FromKey("final_norm", "eps", kEps, kReal),
      FromKey(kHeadsSlot, "softcap", "final_logit_softcapping", kReal, Transform::kNone, {}, true),
      Require("hidden_activation", "gelu_pytorch_tanh", true),
      Require("hidden_act", "gelu_pytorch_tanh", true),
      Require("rope.full.type", "proportional", true),
      Require("rope.local.type", "default", true),
      Require("text_model_type", text_model_type, true),
      ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
      ParamRule{
          .key = "is_encoder_decoder", .type = kBool, .value = {.flag = false}, .optional = true},
      ParamRule{.key = "use_bidirectional_attention",
                .type = kBool,
                .value = {.flag = false},
                .flag_text = "vision",
                .optional = true},
  };
}

constexpr auto kGemma4NativeParams = Concat(
    Gemma4NativeBase("gemma4_text"), NativeAttentionParams<false>("attention"),
    NativeAttentionParams<true>("shared_attention"), kGemma4NativeRopeFreqs, kPerLayerParams);
constexpr auto kGemma4UnifiedNativeParams = Concat(
    Gemma4NativeBase("gemma4_unified_text"), NativeAttentionParams<false>("attention"),
    NativeAttentionParams<true>("shared_attention"), kGemma4NativeRopeFreqs, kPerLayerParams);
constexpr std::array kGemma4KeyAliases = {
    KeyAlias{"enable_moe_block", "enable_moe_block"},
    KeyAlias{"hidden_activation", "hidden_activation"},
    keys::kHiddenAct,
    keys::kAttentionBias,
    keys::kEncoderDecoder,
    KeyAlias{"attention_k_eq_v", "attention_k_eq_v"},
    KeyAlias{"use_double_wide_mlp", "use_double_wide_mlp"},
    keys::kBidirectional,
    KeyAlias{"text_config.model_type", "text_model_type"},
    KeyAlias{"pad_token_id", kPadToken},
    KeyAlias{"rope_parameters.full_attention.rope_type", "rope.full.type"},
    KeyAlias{"rope_parameters.sliding_attention.rope_type", "rope.local.type"},
    keys::kLayerCount,
    keys::kContext,
    keys::kWidth,
    keys::kFfnWidth,
    keys::kRmsEps,
    keys::kHeads,
    keys::kKvHeads,
    KeyAlias{"num_global_key_value_heads", "attention.head_count_kv_global"},
    KeyAlias{"head_dim", "attention.key_length_swa"},
    KeyAlias{"global_head_dim", "attention.key_length"},
    keys::kSlidingWindow,
    KeyAlias{"rope_local_base_freq", "rope.freq_base_swa"},
    KeyAlias{"rope_parameters.sliding_attention.rope_theta", "rope.freq_base_swa"},
    keys::kRopeTheta,
    KeyAlias{"rope_parameters.full_attention.rope_theta", "rope.freq_base"},
    KeyAlias{"rope_parameters.full_attention.partial_rotary_factor", "rope.partial_rotary_factor"},
    keys::kExperts,
    KeyAlias{"top_k_experts", "expert_used_count"},
    keys::kExpertsUsed,
    keys::kExpertWidth,
    KeyAlias{"num_kv_shared_layers", "attention.shared_kv_layers"},
    KeyAlias{"hidden_size_per_layer_input", "embedding_length_per_layer_input"},
    keys::kLayerTypes,
    KeyAlias{"final_logit_softcapping", "final_logit_softcapping"},
};
constexpr auto kGemma4TensorAliases = Aliases(
    names::kTokenEmbd, names::kOutputNorm, names::kOutput, names::kAttnNorm, names::kAttnQ,
    names::kAttnK, names::kAttnV, names::kAttnQNorm, names::kAttnKNorm, names::kAttnOutput,
    names::kAttnPostNorm, names::kFfnPreNorm, names::kFfnGate, names::kFfnUp, names::kFfnDown,
    names::kFfnPostNorm,
    // Its routed-expert block's own norms, router and scales.
    kFfnPostNorm1, kFfnPreNorm2, kFfnPostNorm2,
    TensorAlias{"model.layers.{layer}.mlp.router.proj.weight", names::kFfnGateInp.gguf},
    TensorAlias{"model.layers.{layer}.mlp.router.scale", kRouterScale},
    TensorAlias{"model.layers.{layer}.router.proj.weight", names::kFfnGateInp.gguf},
    TensorAlias{"model.layers.{layer}.router.scale", kRouterScale},
    TensorAlias{"model.layers.{layer}.router.per_expert_scale", kExpertScale},
    names::kFfnGateUpExpsFused, names::kFfnGateUpExpsFusedWeight, names::kFfnDownExpsFused,
    names::kFfnDownExpsFusedWeight,
    TensorAlias{"model.layers.{layer}.mlp.experts.per_expert_scale", kExpertScale},
    names::kFfnGateExps, names::kFfnUpExps, names::kFfnDownExps,
    // An export's experts outside its MLP.
    TensorAlias{"model.layers.{layer}.experts.{expert}.gate_proj.weight", names::kFfnGateExps.gguf},
    TensorAlias{"model.layers.{layer}.experts.{expert}.up_proj.weight", names::kFfnUpExps.gguf},
    TensorAlias{"model.layers.{layer}.experts.{expert}.down_proj.weight", names::kFfnDownExps.gguf},
    TensorAlias{"model.layers.{layer}.layer_scalar", kLayerOutputScale},
    TensorAlias{"model.layers.{layer}.layer_scalar.weight", kLayerOutputScale},
    // Per-layer inputs (E2B, E4B).
    TensorAlias{"model.embed_tokens_per_layer.weight", kPerLayerTable},
    TensorAlias{"model.per_layer_model_projection.weight", kPerLayerProjection},
    TensorAlias{"model.per_layer_projection_norm.weight", kPerLayerProjectionNorm},
    TensorAlias{"model.layers.{layer}.per_layer_input_gate.weight", kPerLayerGate},
    TensorAlias{"model.layers.{layer}.per_layer_projection.weight", kPerLayerOutProjection},
    TensorAlias{"model.layers.{layer}.post_per_layer_input_norm.weight", kPerLayerPostNorm});
constexpr std::array<std::string_view, 14> kGemma4IgnoredTensors{
    "model.layers.{layer}.mlp.experts.{expert}.gate_proj.input_scale",
    "model.layers.{layer}.mlp.experts.{expert}.up_proj.input_scale",
    "model.layers.{layer}.mlp.experts.{expert}.down_proj.input_scale",
    "model.layers.{layer}.experts.{expert}.gate_proj.input_scale",
    "model.layers.{layer}.experts.{expert}.up_proj.input_scale",
    "model.layers.{layer}.experts.{expert}.down_proj.input_scale",
    "model.layers.{layer}.mlp.gate_proj.input_scale",
    "model.layers.{layer}.mlp.up_proj.input_scale",
    "model.layers.{layer}.mlp.down_proj.input_scale",
    "model.layers.{layer}.self_attn.q_proj.input_scale",
    "model.layers.{layer}.self_attn.k_proj.input_scale",
    "model.layers.{layer}.self_attn.v_proj.input_scale",
    "model.layers.{layer}.self_attn.o_proj.input_scale",
    "lm_head.input_scale",
};
// A KV-shared layer's own K, V and K norm, which a converter keeps and no
// component reads (llama.cpp's TENSOR_NOT_REQUIRED): not imported.
constexpr std::array<std::string_view, 3> kGemma4SharedKvGguf{
    "blk.{layer}.attn_k.weight", "blk.{layer}.attn_v.weight", "blk.{layer}.attn_k_norm.weight"};
constexpr std::array<std::string_view, 9> kGemma4SharedKvNative{
    "model.layers.{layer}.self_attn.k_proj.weight",
    "model.layers.{layer}.self_attn.v_proj.weight",
    "model.layers.{layer}.self_attn.k_norm.weight",
    "model.layers.{layer}.self_attn.k_proj.weight_packed",
    "model.layers.{layer}.self_attn.v_proj.weight_packed",
    "model.layers.{layer}.self_attn.k_proj.weight_scale",
    "model.layers.{layer}.self_attn.v_proj.weight_scale",
    "model.layers.{layer}.self_attn.k_proj.weight_shape",
    "model.layers.{layer}.self_attn.v_proj.weight_shape"};
constexpr std::array<std::string_view, 8> kGemma4IgnoredPrefixes{
    "model.vision_tower.", "model.embed_vision.", "model.vision_embedder.", "model.audio_tower.",
    "model.embed_audio.",  "vision_tower.",       "multi_modal_projector.", "audio_tower."};
// These settings are math-bearing even in nested text configs. Training,
// tokenizer and excluded media metadata remain source provenance.
constexpr auto kGemma4NativeAuxiliary = kNativeAuxiliary;
constexpr std::array kGemma4NativeSemantic{std::string_view("rope_*"),
                                           std::string_view("rotary_*"),
                                           std::string_view("attention_*"),
                                           std::string_view("attn_*"),
                                           std::string_view("hidden_*"),
                                           std::string_view("num_*"),
                                           std::string_view("rms_norm_*"),
                                           std::string_view("norm_*"),
                                           std::string_view("head_dim"),
                                           std::string_view("global_head_dim"),
                                           std::string_view("partial_rotary_factor"),
                                           std::string_view("final_logit_softcapping"),
                                           std::string_view("use_bidirectional_attention"),
                                           std::string_view("use_double_wide_mlp"),
                                           std::string_view("is_encoder_decoder"),
                                           std::string_view("enable_moe_block"),
                                           std::string_view("moe_*"),
                                           std::string_view("top_k_experts"),
                                           std::string_view("zz_*")};
// A dense release states its absent experts' width as null
// (`expert_intermediate_size`; its `num_experts` and `top_k_experts` are
// read): a width given is not read, and refuses (D-125 as amended).
constexpr std::array kGemma4NativeNulls{std::string_view("rope_scaling"),
                                        std::string_view("num_global_key_value_heads"),
                                        std::string_view("rope_parameters"),
                                        std::string_view("final_logit_softcapping"),
                                        std::string_view("use_bidirectional_attention"),
                                        std::string_view("expert_intermediate_size"),
                                        std::string_view("moe_intermediate_size")};
constexpr std::array kGemma4NativeRequirements{
    ScalarRequirement{.key = "enable_moe_block",
                      .optional = true,
                      .boolean = true,
                      .flag_of_positive = "expert_count"},
    // E2B's KV-shared layers' FFNs are twice as wide; each layer's width is
    // its own tensors' (ffn.hidden from the gate's rows), either value read.
    ScalarRequirement{.key = "use_double_wide_mlp", .optional = true, .boolean = true}};
constexpr std::array<std::string_view, 4> kGemma4Containers{"gguf", "safetensors", "mlx", "exl3"};
constexpr std::array<std::string_view, 3> kGemma4NativeSourceAliases{
    "gemma4_text", "gemma4_unified", "gemma4_unified_text"};
constexpr auto kGemma4AllTensors = WithNewIdentities<kTensors, kGemma4NativeTensors>();
constexpr auto kGemma4AllParams = WithNewIdentities<kParams, kGemma4NativeParams>();
constexpr SourceDialect Gemma4NativeDialect(
    std::string_view architecture, std::string_view container,
    std::span<const ParamRule> params = kGemma4NativeParams) {
  return {.architecture = architecture,
          .container = container,
          .execution_architecture = "gemma4",
          .source_architectures = kGemma4NativeSourceAliases,
          .source_key_prefix = "text_config.",
          .layer_count_key = "block_count",
          .context_key = "context_length",
          .softcap_key = "final_logit_softcapping",
          .layer_types = "lllllg",
          .layer_type_key = "layer_types",
          .layer_flags_key = "attention.sliding_window_pattern",
          .layer_flag_type = 'l',
          .layer_type_codes = kGemma4LayerTypeCodes,
          .explicit_layer_rules = true,
          .complete_params = true,
          .params = params,
          .tensors = kGemma4NativeTensors,
          .tensor_aliases = kGemma4TensorAliases,
          .key_aliases = kGemma4KeyAliases,
          .auxiliary = kGemma4NativeAuxiliary,
          .requirements = kGemma4NativeRequirements,
          .semantic = kGemma4NativeSemantic,
          .ignored_tensors = kGemma4IgnoredTensors,
          .null_semantics = kGemma4NativeNulls,
          .trailing_ignored_tensors = kGemma4SharedKvNative,
          .trailing_ignored_key = kSharedKv,
          .ignored_tensor_prefixes = kGemma4IgnoredPrefixes,
          .policies = kPolicies,
          .gates = kGates,
          .extended_components = true,
          .explicit_source_semantics = true};
}
constexpr std::array<SourceDialect, 13> kGemma4Dialects = {
    SourceDialect{.architecture = "gemma4",
                  .container = "gguf",
                  .execution_architecture = "gemma4",
                  .source_architectures = {},
                  .key_prefix = {},
                  .layer_count_key = "block_count",
                  .context_key = {},
                  .layer_types = "lllllg",
                  .layer_flags_key = "attention.sliding_window_pattern",
                  .layer_flag_type = 'l',
                  .explicit_layer_rules = true,
                  .complete_params = true,
                  .params = kParams,
                  .tensors = kTensors,
                  .folds = {},
                  .auxiliary = kGemma4GgufAuxiliary,
                  .trailing_ignored_tensors = kGemma4SharedKvGguf,
                  .trailing_ignored_key = kSharedKv,
                  .policies = kPolicies,
                  .gates = kGates,
                  .extended_components = true,
                  .explicit_source_semantics = true},
    Gemma4NativeDialect("gemma4_text", "safetensors"),
    Gemma4NativeDialect("gemma4_text", "mlx"),
    Gemma4NativeDialect("gemma4_text", "exl3"),
    Gemma4NativeDialect("gemma4", "safetensors"),
    Gemma4NativeDialect("gemma4", "mlx"),
    Gemma4NativeDialect("gemma4", "exl3"),
    Gemma4NativeDialect("gemma4_unified_text", "safetensors", kGemma4UnifiedNativeParams),
    Gemma4NativeDialect("gemma4_unified_text", "mlx", kGemma4UnifiedNativeParams),
    Gemma4NativeDialect("gemma4_unified_text", "exl3", kGemma4UnifiedNativeParams),
    Gemma4NativeDialect("gemma4_unified", "safetensors", kGemma4UnifiedNativeParams),
    Gemma4NativeDialect("gemma4_unified", "mlx", kGemma4UnifiedNativeParams),
    Gemma4NativeDialect("gemma4_unified", "exl3", kGemma4UnifiedNativeParams),
};
constexpr Mapping kCanonicalMapping = [] {
  auto m = kMapping;
  m.source_architectures = kGemma4NativeSourceAliases;
  m.tensors = kGemma4AllTensors;
  m.params = kGemma4AllParams;
  m.containers = kGemma4Containers;
  m.dialects = kGemma4Dialects;
  return m;
}();

// -------------------------------------------------------- gemma4-assistant

constexpr std::array kAssistantSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.projected"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.borrowed"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu"},
    SlotRule{.slot = "output_scale", .site = Site::kLayer, .kind = "scale.learned"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kAssistantTensors = {
    // Its input rows are its target's token table's.
    TensorRule{
        .pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table", .target = true},
    TensorRule{.pattern = "nextn.pre_projection.weight", .slot = "embedding", .role = "projection"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kAttnPostNorm.gguf, .slot = "attention", .role = "post_norm"},
    TensorRule{.pattern = names::kRopeFreqs.gguf,
               .slot = "attention",
               .role = "rope_freqs",
               .layer_types = "g"},
    TensorRule{.pattern = names::kFfnPreNorm.gguf, .slot = "ffn", .role = "norm"},
    TensorRule{.pattern = names::kFfnGate.gguf, .slot = "ffn", .role = "gate"},
    TensorRule{.pattern = names::kFfnUp.gguf, .slot = "ffn", .role = "up"},
    TensorRule{.pattern = names::kFfnDown.gguf, .slot = "ffn", .role = "down"},
    TensorRule{.pattern = names::kFfnPostNorm.gguf, .slot = "ffn", .role = "post_norm"},
    TensorRule{.pattern = kLayerOutputScale, .slot = "output_scale", .role = "weight"},
    TensorRule{.pattern = names::kOutputNorm.gguf, .slot = "final_norm", .role = "weight"},
    // Its own token table is its head.
    TensorRule{.pattern = names::kTokenEmbd.gguf, .slot = "output", .role = "weight"},
    TensorRule{.pattern = "nextn.post_projection.weight", .slot = "output", .role = "projection"},
};

constexpr std::string_view kAEps = "attention.layer_norm_rms_epsilon";
constexpr std::string_view kAOut = "embedding_length_out";

constexpr std::array kAssistantParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    // The target's rows scaled by sqrt(the target's width), its feature beside them.
    FromKey("embedding", "scale", kAOut, kReal, Transform::kSqrt),
    FromKey("embedding", "feature", kAOut, kInt),
    Name("embedding", "tap", "features"),
    Name("attention", "placement", "sandwich"),
    FromKey("attention", "eps", kAEps, kReal),
    PerLayer("attention", "heads", "attention.head_count", kInt),
    PerLayer("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
    FromKey("attention", "key_dim", "attention.key_length", kInt, Transform::kNone, "g"),
    FromKey("attention", "value_dim", "attention.value_length_swa", kInt, Transform::kNone, "l"),
    FromKey("attention", "value_dim", "attention.value_length", kInt, Transform::kNone, "g"),
    Real("attention", "scale", 1.0),
    Real("attention", "softcap", 0.0),
    FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "l"),
    Int("attention", "window", 0, "g"),
    Name("attention", "rotation", "neox"),
    FromKey("attention", "rope_dims", "rope.dimension_count_swa", kInt, Transform::kNone, "l"),
    FromKey("attention", "rope_dims", "rope.dimension_count", kInt, Transform::kNone, "g"),
    FromKey("attention", "rope_base", "rope.freq_base_swa", kReal, Transform::kNone, "l"),
    FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, "g"),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "qk_norm", true),
    Flag("attention", "rope_freqs", false, "l"),
    Flag("attention", "rope_freqs", true, "g"),
    // Each layer reads its target's last layer of its type.
    FromKey("attention", "target_layer", "llmp.target.last_layer.l", kInt, Transform::kNone, "l"),
    FromKey("attention", "target_layer", "llmp.target.last_layer.g", kInt, Transform::kNone, "g"),
    Name("ffn", "placement", "sandwich"),
    FromKey("ffn", "eps", kAEps, kReal),
    Name("ffn", "activation", "gelu_tanh"),
    PerLayer("ffn", "hidden", "feed_forward_length", kInt),
    FromKey("final_norm", "eps", kAEps, kReal),
    // Every row an output (a drafter's), projected back to the target's width.
    Flag("output", "gather", false),
    FromKey("output", "features", kAOut, kInt),
    RequireInt("attention.shared_kv_layers", 4, true),
    RequireInt("embedding_length_per_layer_input", 0, true),
    RequireInt("nextn_predict_layers", 4, true),
};

constexpr std::array kAssistantReads = {
    ReadRule{.kind = ReadKind::kState, .name = "k"},
    ReadRule{.kind = ReadKind::kState, .name = "v"},
    ReadRule{.kind = ReadKind::kTap, .name = "features", .point = TapPoint::kPostFinalNorm},
};

// All standard shared fusions are enabled on the assistant stage (the legacy
// gemma4_assistant.cc runner was removed in M3.6). `owner_padded_reads` stays
// disabled for the same unequal-width 4-owner global attention wave KV-padding
// regression measured on the target (`kPolicies` above).
constexpr std::array kAssistantPolicies = {
    PolicyRule{.text = "max_decode_rows 16\n"
                       "vector_rows 16\n"
                       "disable owner_padded_reads\n",
               .common_read = true},
};

// Anchored on its target's tapped features, borrowing its target's state:
// three drafts is its measured default, not a structural maximum
// (docs/experiments/gemma-assistant-throughput).
constexpr DraftRecipe kAssistantDraft{
    .shape = DraftRecipe::Shape::kAnchored, .depth = 3, .target_architecture = "gemma4"};

constexpr std::array kAssistantNativeEdits = {
    TensorEdit{.slot = "attention", .role = "rope_freqs", .optional = true},
};
constexpr std::array<TensorRule, 0> kAssistantNativeExtras{};
constexpr auto kAssistantNativeTensors =
    Overlay<kAssistantTensors, kAssistantNativeEdits, kAssistantNativeExtras>();

constexpr auto Gemma4AssistantNativeParams(std::string_view text_model_type) {
  return std::array{
      FromKey(kStageSlot, "context", "context_length", kInt),
      Int(kStageSlot, "context", 131072),
      FromKey(kStreamSlot, "width", "embedding_length", kInt),
      // The target's rows scaled by sqrt(the target's width), its feature beside them.
      FromKey("embedding", "scale", kAOut, kReal, Transform::kSqrt),
      FromKey("embedding", "feature", kAOut, kInt),
      Name("embedding", "tap", "features"),
      Name("attention", "placement", "sandwich"),
      FromKey("attention", "eps", kAEps, kReal),
      PerLayer("attention", "heads", "attention.head_count", kInt),
      PerLayer("attention", "kv_heads", "attention.head_count_kv", kInt, "l"),
      FromKey("attention", "kv_heads", "attention.head_count_kv_global", kInt, Transform::kNone,
              "g"),
      PerLayer("attention", "kv_heads", "attention.head_count_kv", kInt, "g"),
      FromKey("attention", "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
      FromKey("attention", "key_dim", "attention.key_length", kInt, Transform::kNone, "g"),
      FromKey("attention", "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "g"),
      FromKey("attention", "value_dim", "attention.value_length_swa", kInt, Transform::kNone, "l"),
      FromKey("attention", "value_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
      FromKey("attention", "value_dim", "attention.value_length", kInt, Transform::kNone, "g"),
      FromKey("attention", "value_dim", "attention.key_length", kInt, Transform::kNone, "g"),
      FromKey("attention", "value_dim", "attention.key_length_swa", kInt, Transform::kNone, "g"),
      Real("attention", "scale", 1.0),
      Real("attention", "softcap", 0.0),
      FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "l"),
      Int("attention", "window", 0, "g"),
      Name("attention", "rotation", "neox"),
      FromKey("attention", "rope_dims", "rope.dimension_count_swa", kInt, Transform::kNone, "l"),
      FromKey("attention", "rope_dims", "attention.key_length_swa", kInt, Transform::kNone, "l"),
      FromKey("attention", "rope_dims", "rope.dimension_count", kInt, Transform::kNone, "g"),
      FromKey("attention", "rope_partial_factor", "rope.partial_rotary_factor", kReal,
              Transform::kNone, "g", true),
      FromKey("attention", "rope_dims", "attention.key_length", kInt, Transform::kNone, "g"),
      FromKey("attention", "rope_base", "rope.freq_base_swa", kReal, Transform::kNone, "l"),
      Real("attention", "rope_base", 10000.0, "l"),
      FromKey("attention", "rope_base", "rope.freq_base", kReal, Transform::kNone, "g"),
      Real("attention", "rope_base", 1000000.0, "g"),
      Real("attention", "rope_scale", 1.0),
      Flag("attention", "qk_norm", true),
      Flag("attention", "rope_freqs", false, "l"),
      FromTensor("attention", "rope_freqs", names::kRopeFreqs.gguf, "g"),
      Flag("attention", "rope_freqs", false, "g"),
      // Each layer reads its target's last KV-owning layer of its type.
      FromKey("attention", "target_layer", "llmp.target.last_layer.l", kInt, Transform::kNone, "l"),
      FromKey("attention", "target_layer", "llmp.target.last_layer.g", kInt, Transform::kNone, "g"),
      Name("ffn", "placement", "sandwich"),
      FromKey("ffn", "eps", kAEps, kReal),
      Name("ffn", "activation", "gelu_tanh"),
      FromTensorDim("ffn", "hidden", names::kFfnGate.gguf, 0),
      PerLayer("ffn", "hidden", "feed_forward_length", kInt),
      FromKey("final_norm", "eps", kAEps, kReal),
      // Every row an output (a drafter's), projected back to the target's width.
      Flag("output", "gather", false),
      FromKey("output", "features", kAOut, kInt),
      RequireInt("attention.shared_kv_layers", 4, true),
      RequireInt("embedding_length_per_layer_input", 0, true),
      Require("hidden_activation", "gelu_pytorch_tanh", true),
      Require("hidden_act", "gelu_pytorch_tanh", true),
      Require("rope.full.type", "proportional", true),
      Require("rope.local.type", "default", true),
      Require("text_model_type", text_model_type, true),
      ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
      ParamRule{
          .key = "is_encoder_decoder", .type = kBool, .value = {.flag = false}, .optional = true},
      ParamRule{.key = "use_bidirectional_attention",
                .type = kBool,
                .value = {.flag = false},
                .flag_text = "vision",
                .optional = true},
      // Ordered-embedding shortlist tables (E2B/E4B HF assistants) reorder the
      // vocabulary and are not yet implemented: refuse honestly if enabled.
      ParamRule{.key = "use_ordered_embeddings",
                .type = kBool,
                .value = {.flag = false},
                .optional = true},
  };
}

constexpr auto kAssistantNativeParams = Gemma4AssistantNativeParams("gemma4_text");
constexpr auto kAssistantUnifiedNativeParams = Gemma4AssistantNativeParams("gemma4_unified_text");

constexpr std::array kAssistantKeyAliases = {
    KeyAlias{"backbone_hidden_size", kAOut},
    KeyAlias{"use_ordered_embeddings", "use_ordered_embeddings"},
    KeyAlias{"hidden_activation", "hidden_activation"},
    keys::kHiddenAct,
    keys::kAttentionBias,
    keys::kEncoderDecoder,
    keys::kBidirectional,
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
    KeyAlias{"num_global_key_value_heads", "attention.head_count_kv_global"},
    KeyAlias{"head_dim", "attention.key_length_swa"},
    KeyAlias{"global_head_dim", "attention.key_length"},
    keys::kSlidingWindow,
    KeyAlias{"rope_local_base_freq", "rope.freq_base_swa"},
    KeyAlias{"rope_parameters.sliding_attention.rope_theta", "rope.freq_base_swa"},
    keys::kRopeTheta,
    KeyAlias{"rope_parameters.full_attention.rope_theta", "rope.freq_base"},
    KeyAlias{"rope_parameters.full_attention.partial_rotary_factor", "rope.partial_rotary_factor"},
    KeyAlias{"num_kv_shared_layers", "attention.shared_kv_layers"},
    KeyAlias{"hidden_size_per_layer_input", "embedding_length_per_layer_input"},
    keys::kLayerTypes,
};

constexpr auto kAssistantTensorAliases = Aliases(
    names::kTokenEmbd, names::kOutputNorm,
    TensorAlias{"pre_projection.weight", "nextn.pre_projection.weight"},
    TensorAlias{"post_projection.weight", "nextn.post_projection.weight"}, names::kAttnNorm,
    names::kAttnQ, names::kAttnQNorm, names::kAttnOutput, names::kAttnPostNorm, names::kFfnPreNorm,
    names::kFfnGate, names::kFfnUp, names::kFfnDown, names::kFfnPostNorm,
    TensorAlias{"model.layers.{layer}.layer_scalar", kLayerOutputScale},
    TensorAlias{"model.layers.{layer}.layer_scalar.weight", kLayerOutputScale});

constexpr std::array kAssistantExtraAuxiliary = {
    AuxiliaryNamespace{"num_centroids",
                       "optional shortlist centroid count (unused when unordered)"},
    AuxiliaryNamespace{"centroid_intermediate_top_k",
                       "optional shortlist top-k (unused when unordered)"},
    AuxiliaryNamespace{"attention_k_eq_v",
                       "inherited from target's borrowed KV cache (assistant has no K/V)"},
    AuxiliaryNamespace{"enable_moe_block", "dense assistant flag"},
    AuxiliaryNamespace{"use_double_wide_mlp", "dense assistant flag"},
    AuxiliaryNamespace{"eoa_token_index", "audio encoder end token id"},
    AuxiliaryNamespace{"eoa_token_id", "audio encoder end token id"},
    AuxiliaryNamespace{"eoi_token_id", "vision encoder end token id"},
    AuxiliaryNamespace{"boa_token_id", "audio encoder start token id"},
    AuxiliaryNamespace{"boi_token_id", "vision encoder start token id"},
    AuxiliaryNamespace{"image_token_id", "image placeholder token id"},
    AuxiliaryNamespace{"audio_token_id", "audio placeholder token id"},
};
constexpr auto kAssistantNativeAuxiliary = Concat(kNativeAuxiliary, kAssistantExtraAuxiliary);

constexpr std::array kAssistantNativeNulls{
    std::string_view("rope_scaling"),
    std::string_view("num_global_key_value_heads"),
    std::string_view("rope_parameters"),
    std::string_view("final_logit_softcapping"),
    std::string_view("use_bidirectional_attention"),
    std::string_view("expert_intermediate_size"),
    std::string_view("moe_intermediate_size"),
    std::string_view("num_experts"),
    std::string_view("top_k_experts"),
};

constexpr std::array<std::string_view, 2> kAssistantContainers{"gguf", "safetensors"};
constexpr std::array<std::string_view, 2> kAssistantNativeSourceAliases{"gemma4_assistant",
                                                                        "gemma4_unified_assistant"};
constexpr auto kAssistantAllTensors =
    WithNewIdentities<kAssistantTensors, kAssistantNativeTensors>();
constexpr auto kAssistantAllParams = WithNewIdentities<kAssistantParams, kAssistantNativeParams>();

constexpr SourceDialect Gemma4AssistantNativeDialect(std::string_view architecture,
                                                     std::span<const ParamRule> params) {
  return {.architecture = architecture,
          .container = "safetensors",
          .execution_architecture = "gemma4-assistant",
          .source_architectures = kAssistantNativeSourceAliases,
          .source_key_prefix = "text_config.",
          .layer_count_key = "block_count",
          .context_key = "context_length",
          .layer_types = "lllg",
          .layer_type_key = "layer_types",
          .layer_flags_key = "attention.sliding_window_pattern",
          .layer_flag_type = 'l',
          .layer_type_codes = kGemma4LayerTypeCodes,
          .explicit_layer_rules = true,
          .complete_params = true,
          .params = params,
          .tensors = kAssistantNativeTensors,
          .tensor_aliases = kAssistantTensorAliases,
          .key_aliases = kAssistantKeyAliases,
          .auxiliary = kAssistantNativeAuxiliary,
          .semantic = kGemma4NativeSemantic,
          .null_semantics = kAssistantNativeNulls,
          .policies = kAssistantPolicies,
          .extended_components = true,
          .explicit_source_semantics = true};
}

constexpr std::array<SourceDialect, 4> kAssistantDialects = {
    SourceDialect{.architecture = "gemma4-assistant",
                  .container = "gguf",
                  .execution_architecture = "gemma4-assistant",
                  .source_architectures = {},
                  .key_prefix = {},
                  .layer_count_key = "block_count",
                  .context_key = {},
                  .layer_types = "lllg",
                  .layer_flags_key = "attention.sliding_window_pattern",
                  .layer_flag_type = 'l',
                  .explicit_layer_rules = true,
                  .complete_params = true,
                  .params = kAssistantParams,
                  .tensors = kAssistantTensors,
                  .folds = {},
                  .auxiliary = kGgufAuxiliary,
                  .policies = kAssistantPolicies,
                  .extended_components = true,
                  .explicit_source_semantics = true},
    Gemma4AssistantNativeDialect("gemma4-assistant", kAssistantNativeParams),
    Gemma4AssistantNativeDialect("gemma4_assistant", kAssistantNativeParams),
    Gemma4AssistantNativeDialect("gemma4_unified_assistant", kAssistantUnifiedNativeParams),
};

constexpr Mapping kAssistantMapping{
    .architecture = "gemma4-assistant",
    .source_architectures = kAssistantNativeSourceAliases,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "gemma4-assistant",
    .layer_count_key = "block_count",
    .layer_types = "lllg",
    .slots = kAssistantSlots,
    .tensors = kAssistantAllTensors,
    .params = kAssistantAllParams,
    .folds = {},
    .layer_flags_key = "attention.sliding_window_pattern",
    .layer_flag_type = 'l',
    .role = StageRole::kDrafter,
    .stage = "assistant",
    .reads = kAssistantReads,
    .policies = kAssistantPolicies,
    .draft = &kAssistantDraft,
    .containers = kAssistantContainers,
    .auxiliary = kGgufAuxiliary,
    .dialects = kAssistantDialects,
};

}  // namespace

const Mapping& Gemma4Mapping() { return kCanonicalMapping; }
const Mapping& Gemma4AssistantMapping() { return kAssistantMapping; }

}  // namespace llmp::spec::mappings
