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

constexpr std::array kSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    // A checkpoint with experts has routed-expert layers, one without dense
    // ones.
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe", .gate = kExperts},
    SlotRule{.slot = "ffn",
             .site = Site::kLayer,
             .kind = "ffn.glu",
             .gate = kExperts,
             .gate_absent = true},
    SlotRule{.slot = "output_scale", .site = Site::kLayer, .kind = "scale.learned"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kTensors = {
    TensorRule{.pattern = names::kTokenEmbd.gguf, .slot = "embedding", .role = "table"},
    TensorRule{.pattern = names::kAttnNorm.gguf, .slot = "attention", .role = "norm"},
    TensorRule{.pattern = names::kAttnQ.gguf, .slot = "attention", .role = "q"},
    TensorRule{.pattern = names::kAttnK.gguf, .slot = "attention", .role = "k"},
    // The global layers have none: their V is K's.
    TensorRule{.pattern = names::kAttnV.gguf, .slot = "attention", .role = "v", .layer_types = "l"},
    TensorRule{.pattern = names::kAttnQNorm.gguf, .slot = "attention", .role = "q_norm"},
    TensorRule{.pattern = names::kAttnKNorm.gguf, .slot = "attention", .role = "k_norm"},
    TensorRule{.pattern = names::kAttnOutput.gguf, .slot = "attention", .role = "output"},
    TensorRule{.pattern = names::kAttnPostNorm.gguf, .slot = "attention", .role = "post_norm"},
    // The global layers' proportional rotation factors, one table.
    TensorRule{.pattern = names::kRopeFreqs.gguf,
               .slot = "attention",
               .role = "rope_freqs",
               .layer_types = "g"},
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

constexpr std::string_view kEps = "attention.layer_norm_rms_epsilon";
constexpr std::string_view kFfn = "feed_forward_length";

constexpr std::array kParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "scale", "embedding_length", kReal, Transform::kSqrt),
    Name("attention", "placement", "sandwich"),
    FromKey("attention", "eps", kEps, kReal),
    PerLayer("attention", "heads", "attention.head_count", kInt),
    PerLayer("attention", "kv_heads", "attention.head_count_kv", kInt),
    FromKey("attention", "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),
    FromKey("attention", "key_dim", "attention.key_length", kInt, Transform::kNone, "g"),
    FromKey("attention", "value_dim", "attention.value_length_swa", kInt, Transform::kNone, "l"),
    FromKey("attention", "value_dim", "attention.value_length", kInt, Transform::kNone, "g"),
    // Queries unscaled (llama.cpp's f_attention_scale), no attention softcap.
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
    Flag("attention", "v_norm", true),
    Flag("attention", "kv_tie", false, "l"),
    Flag("attention", "kv_tie", true, "g"),
    Flag("attention", "rope_freqs", false, "l"),
    Flag("attention", "rope_freqs", true, "g"),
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
    // The components implement neither KV shared between layers nor
    // per-layer input embeddings (Gemma 4's smaller checkpoints).
    RequireInt("attention.shared_kv_layers", 0, true),
    RequireInt("embedding_length_per_layer_input", 0, true),
};

// The serving policies: structural eligibility is shared across envelopes,
// with `owner_padded_reads` disabled because padding narrower owners' caches
// in unequal-width 4-owner global attention waves regresses Gemma 4 26B-A4B
// C4 decode by +4.715% (102.342 -> 97.734 tok/s, +0.951 ms/wave GPU span from
// 20 `concat_cont` KV-padding launches adding +3.038 ms/wave across the five
// global layers, outweighing the -1.897 ms/wave attention + grouped-stores
// gain; consistent with docs/experiments/gemma4-bounded-owner-roots/README.md).
// The bounded rules also name the prompt chunk the recipes were qualified at
// (26B-A4B at stock's matched 1,024 rows, where its MoE arithmetic reproduces
// stock's tokens, docs/experiments/gemma26-production; 31B at 256), which
// serving takes unless a setting overrides it. On the MoE profile
// (`kPolicyExperts`), `compact_expert_min_rows 1024` activates compact expert
// MMQ (`llmp.mul_mat_id.mmq_pair_compact` and `llmp.mul_mat_id.mmq_compact`)
// at the 1,024-row prompt chunk (-5.27% 8K TTFT, +4.38% wall throughput, bit-
// identical output; docs/experiments/m35-u7c-schedule-products/README.md).
// Inside the envelope, prompt chunks join in prefill (slice J2,
// docs/experiments/m35-j2-gemma4-joined): no joined-step row cap, since
// none measured beat the unbounded step (at most four 1,024-row chunks on
// 26B-A4B, four 256-row chunks on 31B) within 3%; quality gated against
// llama.cpp, and no row depends on a peer's content. Two owners' joined
// prompt chunks take each owner's own attention (`owner_solo_prompts`):
// owner attention's prompt form made a 31B 2 x 1,024-ID wave 8% slower than
// its prompts alone, and each owner's own 3% (26B-A4B 0.955 of alone).
// Outside the envelope each owner still steps alone (`owners_alone`), as M3
// served.
constexpr std::array kPolicies = {
    PolicyRule{.gate = kPolicyExperts,
               .max_context = 4096,
               .max_slots = 2,
               .text = "max_decode_rows 16\n"
                       "compact_expert_min_rows 1024\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .prefill_lookahead = 1,
               .capture_ahead = false,
               .prefill_chunk = 1024},
    PolicyRule{.gate = kPolicyExperts,
               .max_context = 8192,
               .max_slots = 4,
               .text = "max_decode_rows 16\n"
                       "compact_expert_min_rows 1024\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .prefill_lookahead = 1,
               .capture_ahead = false,
               .prefill_chunk = 1024},
    PolicyRule{.gate = kPolicyExperts,
               .text = "max_decode_rows 16\n"
                       "compact_expert_min_rows 1024\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .owners_alone = true,
               .prefill_lookahead = 1,
               .capture_ahead = false},
    PolicyRule{.gate = kPolicyExperts,
               .gate_absent = true,
               .max_context = 4096,
               .max_slots = 2,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .prefill_lookahead = 1,
               .capture_ahead = false,
               .prefill_chunk = 256},
    PolicyRule{.gate = kPolicyExperts,
               .gate_absent = true,
               .max_context = 8192,
               .max_slots = 4,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .prefill_lookahead = 1,
               .capture_ahead = false,
               .prefill_chunk = 256},
    PolicyRule{.gate = kPolicyExperts,
               .gate_absent = true,
               .text = "max_decode_rows 16\n"
                       "enable owner_solo_prompts\n"
                       "disable owner_padded_reads\n",
               .owners_alone = true,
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
constexpr std::array<std::uint32_t, 2> kVerifyHeads{256, 512};
constexpr ServingRecipe kServing{.family = "Gemma",
                                 .name = "Gemma4",
                                 .bounded = true,
                                 .prefill_rows = 128,
                                 .default_history_rows = 7,
                                 .multirow_verify_qualified = true,
                                 .multirow_verify_head_dims = kVerifyHeads,
                                 .chat_thinking = false,
                                 .chat_tools = false,
                                 .chat_stops = kChatStops};

constexpr std::array kGates = {GateRule{.key = kPolicyExperts, .kind = "ffn.moe"}};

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
    .auxiliary = kGgufAuxiliary,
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
constexpr std::array kGemma4NativeParams = {
    FromKey(kStageSlot, "context", "context_length", kInt),
    Int(kStageSlot, "context", 131072),
    FromKey(kStreamSlot, "width", "embedding_length", kInt),
    FromKey("embedding", "scale", "embedding_length", kReal, Transform::kSqrt),
    Name("attention", "placement", "sandwich"),
    FromKey("attention", "eps", kEps, kReal),
    PerLayer("attention", "heads", "attention.head_count", kInt),
    PerLayer("attention", "kv_heads", "attention.head_count_kv", kInt, "l"),
    FromKey("attention", "kv_heads", "attention.head_count_kv_global", kInt, Transform::kNone, "g"),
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
    Flag("attention", "v_norm", true),
    Flag("attention", "kv_tie", false, "l"),
    Flag("attention", "kv_tie", true, "g"),
    Flag("attention", "rope_freqs", false, "l"),
    FromTensor("attention", "rope_freqs", names::kRopeFreqs.gguf, "g"),
    Flag("attention", "rope_freqs", false, "g"),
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
    RequireInt("attention.shared_kv_layers", 0, true),
    RequireInt("embedding_length_per_layer_input", 0, true),
    Require("hidden_activation", "gelu_pytorch_tanh", true),
    Require("hidden_act", "gelu_pytorch_tanh", true),
    Require("rope.full.type", "proportional", true),
    Require("rope.local.type", "default", true),
    Require("text_model_type", "gemma4_text", true),
    ParamRule{.key = "attention_bias", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{
        .key = "is_encoder_decoder", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "attention_k_eq_v", .type = kBool, .value = {.flag = true}, .optional = true},
    ParamRule{
        .key = "use_double_wide_mlp", .type = kBool, .value = {.flag = false}, .optional = true},
    ParamRule{.key = "use_bidirectional_attention",
              .type = kBool,
              .value = {.flag = false},
              .flag_text = "vision",
              .optional = true},
};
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
    TensorAlias{"model.layers.{layer}.layer_scalar.weight", kLayerOutputScale});
constexpr std::array<std::string_view, 6> kGemma4IgnoredTensors{
    "model.layers.{layer}.mlp.experts.{expert}.gate_proj.input_scale",
    "model.layers.{layer}.mlp.experts.{expert}.up_proj.input_scale",
    "model.layers.{layer}.mlp.experts.{expert}.down_proj.input_scale",
    "model.layers.{layer}.experts.{expert}.gate_proj.input_scale",
    "model.layers.{layer}.experts.{expert}.up_proj.input_scale",
    "model.layers.{layer}.experts.{expert}.down_proj.input_scale",
};
constexpr std::array<std::string_view, 7> kGemma4IgnoredPrefixes{
    "model.vision_tower.", "model.embed_vision.",    "model.audio_tower.", "model.embed_audio.",
    "vision_tower.",       "multi_modal_projector.", "audio_tower."};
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
                                        std::string_view("rope_parameters"),
                                        std::string_view("final_logit_softcapping"),
                                        std::string_view("use_bidirectional_attention"),
                                        std::string_view("expert_intermediate_size"),
                                        std::string_view("moe_intermediate_size")};
constexpr std::array kGemma4NativeRequirements{
    ScalarRequirement{.key = "enable_moe_block",
                      .optional = true,
                      .boolean = true,
                      .flag_of_positive = "expert_count"}};
constexpr std::array<std::string_view, 4> kGemma4Containers{"gguf", "safetensors", "mlx", "exl3"};
constexpr std::array<std::string_view, 1> kGemma4NativeSourceAliases{"gemma4_text"};
constexpr auto kGemma4AllTensors = WithNewIdentities<kTensors, kGemma4NativeTensors>();
constexpr auto kGemma4AllParams = WithNewIdentities<kParams, kGemma4NativeParams>();
constexpr SourceDialect Gemma4NativeDialect(std::string_view architecture,
                                            std::string_view container) {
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
          .params = kGemma4NativeParams,
          .tensors = kGemma4NativeTensors,
          .tensor_aliases = kGemma4TensorAliases,
          .key_aliases = kGemma4KeyAliases,
          .auxiliary = kGemma4NativeAuxiliary,
          .requirements = kGemma4NativeRequirements,
          .semantic = kGemma4NativeSemantic,
          .ignored_tensors = kGemma4IgnoredTensors,
          .null_semantics = kGemma4NativeNulls,
          .ignored_tensor_prefixes = kGemma4IgnoredPrefixes,
          .policies = kPolicies,
          .gates = kGates,
          .extended_components = true,
          .explicit_source_semantics = true};
}
constexpr std::array<SourceDialect, 7> kGemma4Dialects = {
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
                  .auxiliary = kGgufAuxiliary,
                  .policies = kPolicies,
                  .gates = kGates,
                  .extended_components = false,
                  .explicit_source_semantics = true},
    Gemma4NativeDialect("gemma4_text", "safetensors"),
    Gemma4NativeDialect("gemma4_text", "mlx"),
    Gemma4NativeDialect("gemma4_text", "exl3"),
    Gemma4NativeDialect("gemma4", "safetensors"),
    Gemma4NativeDialect("gemma4", "mlx"),
    Gemma4NativeDialect("gemma4", "exl3"),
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

// The assistant's plans are plain primitives today (engine/
// gemma4_assistant.cc: no target fusion is inherited).
constexpr std::array kAssistantPolicies = {
    PolicyRule{.text = "max_decode_rows 16\n"
                       ""},
};

// Anchored on its target's tapped features, borrowing its target's state:
// three drafts is its measured default, not a structural maximum
// (docs/experiments/gemma-assistant-throughput).
constexpr DraftRecipe kAssistantDraft{
    .shape = DraftRecipe::Shape::kAnchored, .depth = 3, .target_architecture = "gemma4"};

constexpr Mapping kAssistantMapping{
    .architecture = "gemma4-assistant",
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .key_prefix = "gemma4-assistant",
    .layer_count_key = "block_count",
    .layer_types = "lllg",
    .slots = kAssistantSlots,
    .tensors = kAssistantTensors,
    .params = kAssistantParams,
    .folds = {},
    .layer_flags_key = "attention.sliding_window_pattern",
    .layer_flag_type = 'l',
    .role = StageRole::kDrafter,
    .stage = "assistant",
    .reads = kAssistantReads,
    .policies = kAssistantPolicies,
    .draft = &kAssistantDraft,
    .containers = kGgufContainers,
    .auxiliary = kGgufAuxiliary,
};

}  // namespace

const Mapping& Gemma4Mapping() { return kCanonicalMapping; }
const Mapping& Gemma4AssistantMapping() { return kAssistantMapping; }

}  // namespace llmp::spec::mappings
