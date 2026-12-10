// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Inkling 2's looped text model (slice INK-4b; D-141), written from
// transformers PR #51050 head 6173a2f6 models/inkling2_loop/
// modeling_inkling2_loop.py (the four decoder layers' forward, lines
// 876-1150; Inkling2LoopTextModel.forward, 1308-1450), its
// configuration_inkling2_loop.py and conversion_mapping.py's
// inkling2_loop_text renames, over thinkingmachines/Inkling-2-Mini@ed40e7da's
// config.json and tensors. Nothing here is per family beyond names and
// declared constants: the layers are the shared components.
//
// A stored layer, in the PR's order (one slot each, in this order):
//   attn_mix   block.mix "attention": the stream entering the layer is the
//              partial block (at a block boundary, every 6 stored layers,
//              also the closed block appended); Q's input the learned-query
//              mix of the closed blocks and the partial (`attention_input`;
//              layer 0 has none: the partial itself), and on the full
//              layers 5, 11, 17, 23 three queries, Q's, K's and V's
//              (attn_res.attn_queries.<i - 1> [3, 2304]); a loop's first
//              stored layer from its second pass restarts from the pre-loop
//              stream, the previous pass's sources kept as messages;
//   k_gate, v_gate, q_gate  gate.message on carry (K's input), carry2 (V's)
//              and the stream (Q's), from the loop's second pass, stored
//              layers 6-17 only (controllers.{k,v,attn}); each gate reads its
//              own mixed input before the attention's norms (the sliding
//              loop layer gates the one mix three times, lines 954-959; the
//              full loop layer each of the three, 1115-1119);
//   attention  attention.dense placement normed (its norm: attn_norm on the
//              sliding layers, which normalizes Q's, K's and V's inputs
//              alike; q_input_norm with k_/v_input_norm on the full ones),
//              kv_streams; its output is the gated o_proj's, no residual;
//   attn_conv  conv.short (attn_sconv: post_attention_convolution, its
//              input added back, times 1 / sqrt(kernel + 1));
//   mlp_mix    block.mix "mlp": r = the attention's output at a boundary
//              (the block restarts), else the partial plus it; the MLP's
//              input the mix (mlp_queries.<i>) of the blocks closed through
//              this layer and r;
//   mlp_gate   gate.message on the stream from the second pass
//              (controllers.mlp), on the mixed MLP input (lines 978-979);
//   moe        ffn.moe placement normed (mlp_norm, no residual);
//   mlp_conv   conv.short (mlp_sconv: post_mlp_convolution);
//   add        block.mix "add": r plus the MLP's output.
// The final norm is block.mix "output" (output_query over the 4 closed
// blocks and the stream, then norm.weight); the head is unembed.weight's
// first unpadded_vocab_size rows, softcapped at final_logit_softcapping.
//
// The stage's 7 streams are its 4 closed blocks (24 stored layers / 6), the
// partial and the loop's 2 message sources (the blocks the loop closes
// after its first, ceil(18 / 6) - ceil(6 / 6) = 2: the stream entering
// stored layer 12 and the pass's output). The constants that count them
// are required to agree with the keys they follow from.
//
// The schedule (D-141): loop_config.core_start 6, core_end 18, num_passes
// 3 give 6 + 3 x 12 + 6 = 48 visits.
//
// Not this target's: model.visual. (the vision tower, a later slice) and
// mtp.safetensors (the DFlare drafter, a later slice's mapping; it is not
// in model.safetensors.index.json, so the importer never reads it as the
// target's weights).

#include "spec/mappings/inkling.h"

#include <array>
#include <cstdint>
#include <string_view>

#include "spec/mapping.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {

using enum ValueType;
using format::PartRole;

constexpr std::array kSlots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "streams", .site = Site::kMixing, .kind = "residual.blocks"},
    SlotRule{.slot = "attn_mix", .site = Site::kLayer, .kind = "block.mix"},
    SlotRule{.slot = "k_gate", .site = Site::kLayer, .kind = "gate.message", .from_pass = 1},
    SlotRule{.slot = "v_gate", .site = Site::kLayer, .kind = "gate.message", .from_pass = 1},
    SlotRule{.slot = "q_gate", .site = Site::kLayer, .kind = "gate.message", .from_pass = 1},
    SlotRule{.slot = "attention", .site = Site::kLayer, .kind = "attention.dense"},
    SlotRule{.slot = "attn_conv", .site = Site::kLayer, .kind = "conv.short"},
    SlotRule{.slot = "mlp_mix", .site = Site::kLayer, .kind = "block.mix"},
    SlotRule{.slot = "mlp_gate", .site = Site::kLayer, .kind = "gate.message", .from_pass = 1},
    SlotRule{.slot = "moe", .site = Site::kLayer, .kind = "ffn.moe"},
    SlotRule{.slot = "mlp_conv", .site = Site::kLayer, .kind = "conv.short"},
    SlotRule{.slot = "add", .site = Site::kLayer, .kind = "block.mix"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "block.mix"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

// A message gate's controller (controllers.<name>: down [64, 4608], forget
// and gain [2304, 64]) and its shared query table.
// NOLINTBEGIN(bugprone-macro-parentheses)
// N is a string literal concatenated with adjacent literals; S and T are designated initializer
// values.
#define LLMP_INKLING_GATE(S, N, T)                                                               \
  TensorRule{.pattern = T, .slot = S, .role = "queries"},                                        \
      TensorRule{                                                                                \
          .pattern = "layers.{layer}.controllers." N ".down_weight", .slot = S, .role = "down"}, \
      TensorRule{.pattern = "layers.{layer}.controllers." N ".forget_weight",                    \
                 .slot = S,                                                                      \
                 .role = "forget"},                                                              \
      TensorRule{                                                                                \
          .pattern = "layers.{layer}.controllers." N ".gain_weight", .slot = S, .role = "gain"}
// NOLINTEND(bugprone-macro-parentheses)

constexpr std::string_view kQueries = "middle_cycle_cross_pass_queries";
constexpr std::string_view kW13Scale = "layers.{layer}.mlp.experts.w13.weight_scale_2";
constexpr std::string_view kW2Scale = "layers.{layer}.mlp.experts.w2.weight_scale_2";
constexpr std::string_view kKvQueries = "middle_cycle_cross_pass_kv_queries";

// The checkpoint's names once `model.llm.` is stripped (the importer's
// tensor_prefix); the ModelOpt parameter-group reader (import/readers/
// hf_quant.cc) reads the experts `<m>.w13_weight` / `w2_weight` as
// `<m>.w13.weight` / `w2.weight` with their `weight_scale` (block scales)
// and, NVFP4's (stored layers 0-19), `weight_scale_2` (amax / denominator).
constexpr std::array kTensors = {
    TensorRule{.pattern = "embed.weight", .slot = "embedding", .role = "table"},
    TensorRule{.pattern = "embed_norm.weight", .slot = "embedding", .role = "norm"},
    // attention_input's query: attn_res.attn_queries.<i> is stored layer
    // i + 1's (Inkling2IndexOffsetWeightRename, offset 1); layer 0 has none.
    TensorRule{.pattern = "attn_res.attn_queries.{layer}",
               .slot = "attn_mix",
               .role = "query",
               .layer_offset = -1},
    LLMP_INKLING_GATE("k_gate", "k", kKvQueries),
    LLMP_INKLING_GATE("v_gate", "v", kKvQueries),
    LLMP_INKLING_GATE("q_gate", "attn", kQueries),
    // The attention's norm: input_layernorm (attn_norm) on the sliding
    // layers, q_input_layernorm on the full ones.
    TensorRule{.pattern = "layers.{layer}.attn_norm.weight",
               .slot = "attention",
               .role = "norm",
               .layer_types = "l"},
    TensorRule{.pattern = "layers.{layer}.q_input_norm.weight",
               .slot = "attention",
               .role = "norm",
               .layer_types = "g"},
    TensorRule{.pattern = "layers.{layer}.k_input_norm.weight",
               .slot = "attention",
               .role = "k_input_norm",
               .layer_types = "g"},
    TensorRule{.pattern = "layers.{layer}.v_input_norm.weight",
               .slot = "attention",
               .role = "v_input_norm",
               .layer_types = "g"},
    TensorRule{.pattern = "layers.{layer}.attn.wq_du.weight", .slot = "attention", .role = "q"},
    TensorRule{.pattern = "layers.{layer}.attn.wk_dv.weight", .slot = "attention", .role = "k"},
    TensorRule{.pattern = "layers.{layer}.attn.wv_dv.weight", .slot = "attention", .role = "v"},
    TensorRule{
        .pattern = "layers.{layer}.attn.wo_ud.weight", .slot = "attention", .role = "output"},
    TensorRule{
        .pattern = "layers.{layer}.attn.gate_attn.weight", .slot = "attention", .role = "gate"},
    TensorRule{
        .pattern = "layers.{layer}.attn.q_l2_clip.scale", .slot = "attention", .role = "q_scale"},
    // K's and V's convolutions: the sliding layers' static [C, 1, K] taps
    // (conv order, squeezed by the role's import transform); the full
    // layers' lag-major static_w [K, C] (static_weight[lag]: the token lag
    // steps back, lines 405-407 and 444-445) reversed into conv order and
    // transposed, plus the dynamic taps' projection.
    TensorRule{.pattern = "layers.{layer}.attn.k_sconv.weight",
               .slot = "attention",
               .role = "k_conv",
               .layer_types = "l"},
    TensorRule{.pattern = "layers.{layer}.attn.v_sconv.weight",
               .slot = "attention",
               .role = "v_conv",
               .layer_types = "l"},
    TensorRule{.pattern = "layers.{layer}.attn.k_sconv.static_w",
               .slot = "attention",
               .role = "k_conv",
               .layer_types = "g",
               .relayout = SourceRelayout::kTransposeReversed},
    TensorRule{.pattern = "layers.{layer}.attn.v_sconv.static_w",
               .slot = "attention",
               .role = "v_conv",
               .layer_types = "g",
               .relayout = SourceRelayout::kTransposeReversed},
    TensorRule{.pattern = "layers.{layer}.attn.k_sconv.weight_proj",
               .slot = "attention",
               .role = "k_conv_proj",
               .layer_types = "g"},
    TensorRule{.pattern = "layers.{layer}.attn.v_sconv.weight_proj",
               .slot = "attention",
               .role = "v_conv_proj",
               .layer_types = "g"},
    TensorRule{.pattern = "layers.{layer}.attn.wr_du.weight", .slot = "attention", .role = "rel"},
    TensorRule{.pattern = "layers.{layer}.attn.rel_l2_clip.scale",
               .slot = "attention",
               .role = "rel_scale"},
    // proj [d_rel, rel_extent] (relative_states @ proj): our [rel_extent,
    // d_rel] rows (ne {d_rel, rel_extent}) are its transpose.
    TensorRule{.pattern = "layers.{layer}.attn.rel_logits_proj.proj",
               .slot = "attention",
               .role = "rel_proj",
               .relayout = SourceRelayout::kTranspose},
    TensorRule{.pattern = "layers.{layer}.attn.attn_sink_proj.weight",
               .slot = "attention",
               .role = "sink_proj"},
    TensorRule{
        .pattern = "layers.{layer}.attn_sconv.weight", .slot = "attn_conv", .role = "weight"},
    TensorRule{.pattern = "attn_res.mlp_queries.{layer}", .slot = "mlp_mix", .role = "query"},
    LLMP_INKLING_GATE("mlp_gate", "mlp", kQueries),
    TensorRule{.pattern = "layers.{layer}.mlp_norm.weight", .slot = "moe", .role = "norm"},
    TensorRule{.pattern = "layers.{layer}.mlp.gate.weight", .slot = "moe", .role = "router"},
    TensorRule{.pattern = "layers.{layer}.mlp.gate.bias", .slot = "moe", .role = "router_bias"},
    TensorRule{.pattern = "layers.{layer}.mlp.experts.w13.weight",
               .slot = "moe",
               .role = "gate_up_experts",
               .part = PartRole::kCodes,
               .experts = true,
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.mlp.experts.w2.weight",
               .slot = "moe",
               .role = "down_experts",
               .part = PartRole::kCodes,
               .experts = true,
               .any_part = true},
    // NVFP4's per-expert tensor scales (the reader's amax / denominator),
    // which the importer keeps as F32 [experts] vectors beside a split table
    // (import/expert_relayout.cc: `<table>_scale_2`): the stacked w13's one
    // vector scales its gate and its up rows (the up's rule names no tensor
    // of its own and reads the gate's); MXFP8's layers 20-23 have none.
    TensorRule{.pattern = kW13Scale, .slot = "moe", .role = "gate_scale", .optional = true},
    TensorRule{.pattern = "layers.{layer}.mlp.experts.w13.up_weight_scale_2",
               .slot = "moe",
               .role = "up_scale",
               .optional = true,
               .fallback = kW13Scale},
    TensorRule{.pattern = kW2Scale, .slot = "moe", .role = "down_scale", .optional = true},
    TensorRule{.pattern = "layers.{layer}.mlp_sconv.weight", .slot = "mlp_conv", .role = "weight"},
    TensorRule{.pattern = "norm.weight", .slot = "final_norm", .role = "norm"},
    TensorRule{.pattern = "attn_res.output_query", .slot = "final_norm", .role = "query"},
    TensorRule{.pattern = "unembed.weight", .slot = "output", .role = "weight"},
};
#undef LLMP_INKLING_GATE

// Keys under text_config (the dialect's key prefix).
constexpr std::string_view kEps = "rms_norm_eps";
constexpr std::string_view kLayers = "num_hidden_layers";
constexpr std::string_view kBlockLayers = "n_layers_per_attn_res_block";
constexpr std::string_view kLoopStart = "loop_config.core_start";
constexpr std::string_view kLoopEnd = "loop_config.core_end";
constexpr std::string_view kKernel = "sconv_kernel_size";
// The unweighted norms of the block mixes (Inkling2LoopUnweightedRMSNorm()
// constructed without an eps: its default, lines 68-69; the message gate's
// own norms take rms_norm_eps, required equal below).
constexpr double kMixEps = 1e-6;
// The PR's convolution output scales: 1 / sqrt(kernel + 1) (the short
// convolution, line 393) and 1 / sqrt(2 kernel + 1) (the dynamic one, line
// 454), at the required kernel 4.
constexpr double kConvScale = 0.4472135954999579;  // 1 / sqrt(5)
constexpr double kDynamicConvScale = 1.0 / 3.0;    // 1 / sqrt(9)

constexpr ParamRule Index(std::string_view slot, std::string_view param, std::string_view index) {
  return {.slot = slot,
          .param = param,
          .type = kInt,
          .transform = Transform::kIndex,
          .value = {.text = index}};
}

// A block mix's structure: its point, the closed blocks' slots (layers /
// block layers: 4) and the stored layer it is at.
#define LLMP_INKLING_MIX(S, P)                                              \
  Name(S, "point", P), FromRatio(S, "blocks", kLayers, kBlockLayers, kInt), \
      FromKey(S, "block_layers", kBlockLayers, kInt), Real(S, "eps", kMixEps)
#define LLMP_INKLING_GATE_PARAMS(S, I, O)                                                         \
  Name(S, "input", I), Name(S, "output", I), FromRatio(S, "blocks", kLayers, kBlockLayers, kInt), \
      Int(S, "messages", 2), FromKey(S, "rank", "loop_config.gate_rank", kInt),                   \
      FromKey(S, "eps", kEps, kReal), Index(S, "layer", "layer"),                                 \
      FromKey(S, "loop_start", kLoopStart, kInt), Int(S, "query_stride", 2),                      \
      Int(S, "query_offset", O)

constexpr std::array kParams = {
    FromKey(kStageSlot, "context", "model_max_length", kInt),
    FromKey(kStreamSlot, "width", "hidden_size", kInt),
    // 4 closed blocks + the partial + 2 message sources (see above).
    Int(kStreamSlot, "streams", 7),
    FromKey(kHeadsSlot, "softcap", "final_logit_softcapping", kReal),
    FromKey("embedding", "norm_eps", kEps, kReal),
    Flag("embedding", "norm_weight", true),
    // The attention input's mix: one query, three on the full layers.
    LLMP_INKLING_MIX("attn_mix", "attention"),
    Index("attn_mix", "layer", "layer"),
    Int("attn_mix", "queries", 1, "l"),
    Int("attn_mix", "queries", 3, "g"),
    Index("attn_mix", "pass", "pass"),
    FromKey("attn_mix", "loop_start", kLoopStart, kInt),
    FromKey("attn_mix", "loop_end", kLoopEnd, kInt),
    // The message gates: K's and V's message queries are
    // middle_cycle_cross_pass_kv_queries' rows 2j and 2j + 1, Q's and the
    // MLP's middle_cycle_cross_pass_queries' (loop layer j = stored - 6;
    // Inkling2LoopMergeMessageQueries).
    LLMP_INKLING_GATE_PARAMS("k_gate", "carry", 0),
    LLMP_INKLING_GATE_PARAMS("v_gate", "carry2", 1),
    LLMP_INKLING_GATE_PARAMS("q_gate", "stream", 0),
    LLMP_INKLING_GATE_PARAMS("mlp_gate", "stream", 1),
    // The attention (Inkling2LoopSlidingAttention / FullAttention): the
    // sliding layers' sizes are the swa_* keys, the full layers' the global
    // ones.
    Name("attention", "placement", "normed"),
    Flag("attention", "kv_streams", true),
    FromKey("attention", "eps", kEps, kReal),
    FromKey("attention", "heads", "swa_num_attention_heads", kInt, Transform::kNone, "l"),
    FromKey("attention", "heads", "num_attention_heads", kInt, Transform::kNone, "g"),
    FromKey("attention", "kv_heads", "swa_num_key_value_heads", kInt, Transform::kNone, "l"),
    FromKey("attention", "kv_heads", "num_key_value_heads", kInt, Transform::kNone, "g"),
    FromKey("attention", "key_dim", "swa_head_dim", kInt, Transform::kNone, "l"),
    FromKey("attention", "key_dim", "head_dim", kInt, Transform::kNone, "g"),
    FromKey("attention", "value_dim", "swa_head_dim", kInt, Transform::kNone, "l"),
    FromKey("attention", "value_dim", "head_dim", kInt, Transform::kNone, "g"),
    FromKey("attention", "scale", "swa_head_dim", kReal, Transform::kRsqrt, "l"),
    FromKey("attention", "scale", "head_dim", kReal, Transform::kRsqrt, "g"),
    Flag("attention", "scale_scores", true),
    Real("attention", "softcap", 0.0),
    FromKey("attention", "window", "sliding_window_size", kInt, Transform::kNone, "l"),
    Int("attention", "window", 0, "g"),
    // No rotation: positions reach the scores through the relative bias.
    Name("attention", "rotation", "none"),
    Int("attention", "rope_dims", 0),
    Real("attention", "rope_base", 10000.0),
    Real("attention", "rope_scale", 1.0),
    Flag("attention", "q_scale", true),
    FromKey("attention", "q_clip", "qk_l2_clip_threshold", kReal),
    FromKey("attention", "k_clip", "qk_l2_clip_threshold", kReal),
    FromKey("attention", "v_norm", "use_value_norm_no_gamma", kBool),
    Flag("attention", "separate_output_gate", true),
    FromKey("attention", "kv_conv", kKernel, kInt),
    Flag("attention", "kv_conv_residual", true),
    Real("attention", "kv_conv_scale", kConvScale, "l"),
    Real("attention", "kv_conv_scale", kDynamicConvScale, "g"),
    Flag("attention", "kv_conv_dynamic", true, "g"),
    Flag("attention", "kv_input_norms", true, "g"),
    FromKey("attention", "log_scaling_floor", "log_scaling_n_floor", kReal, Transform::kNone, "g"),
    FromKey("attention", "log_scaling_alpha", "log_scaling_alpha", kReal, Transform::kNone, "g"),
    Flag("attention", "explicit_scores", true),
    Flag("attention", "relative_bias", true),
    FromKey("attention", "rel_dim", "d_rel", kInt),
    // The sliding layers' bias reaches their window (rel_extent =
    // sliding_window_size, line 559), the full layers' rel_extent.
    FromKey("attention", "rel_extent", "sliding_window_size", kInt, Transform::kNone, "l"),
    FromKey("attention", "rel_extent", "rel_extent", kInt, Transform::kNone, "g"),
    FromKey("attention", "rel_clip", "rel_l2_clip_threshold", kReal),
    Flag("attention", "row_sinks", true),
    FromKey("attn_conv", "kernel", kKernel, kInt),
    Flag("attn_conv", "residual", true),
    Real("attn_conv", "scale", kConvScale),
    LLMP_INKLING_MIX("mlp_mix", "mlp"),
    Index("mlp_mix", "layer", "layer"),
    Int("mlp_mix", "queries", 1),
    // The routed experts (Inkling2LoopSparseMoeBlock): sigmoid scores, the
    // top 8 by score plus the selection bias (mlp.gate.bias, the PR's
    // e_score_correction_bias), renormalized, times route_scale; F32 routing.
    Name("moe", "placement", "normed"),
    FromKey("moe", "eps", kEps, kReal),
    Name("moe", "activation", "silu_softcap"),
    FromKey("moe", "gate_softcap", "mlp_gate_softcap", kReal),
    FromKey("moe", "up_softcap", "mlp_up_softcap", kReal),
    FromKey("moe", "experts", "n_routed_experts", kInt),
    FromKey("moe", "used", "num_experts_per_tok", kInt),
    FromKey("moe", "expert_hidden", "intermediate_size", kInt),
    FromKey("moe", "route_scale", "route_scale", kReal),
    Name("moe", "router", "sigmoid_topk"),
    FromKey("moe", "router_bias", "use_gate_bias", kBool),
    Flag("moe", "router_f32", true),
    Name("moe", "router_input", "stream"),
    Flag("moe", "normalize", true),
    Flag("moe", "stacked", true),
    FromTensor("moe", "gate_scale", kW13Scale),
    Flag("moe", "gate_scale", false),
    FromTensor("moe", "up_scale", kW13Scale),
    Flag("moe", "up_scale", false),
    FromTensor("moe", "down_scale", kW2Scale),
    Flag("moe", "down_scale", false),
    FromKey("mlp_conv", "kernel", kKernel, kInt),
    Flag("mlp_conv", "residual", true),
    Real("mlp_conv", "scale", kConvScale),
    LLMP_INKLING_MIX("add", "add"),
    Index("add", "layer", "layer"),
    Int("add", "queries", 1),
    LLMP_INKLING_MIX("final_norm", "output"),
    FromKey("final_norm", "layers", kLayers, kInt),
    Int("final_norm", "queries", 1),
    FromKey("final_norm", "norm_eps", kEps, kReal),
    FromKey("output", "rows", "unpadded_vocab_size", kInt),
    // The constants above (streams, messages, the scales, the mixes' eps)
    // hold only at the geometry they were counted at.
    RequireInt(kLayers, 24, false),
    RequireInt(kBlockLayers, 6, false),
    RequireInt(kLoopStart, 6, false),
    RequireInt(kLoopEnd, 18, false),
    RequireInt(kKernel, 4, false),
    RequireReal(kEps, kMixEps, false),
    // What the components implement, as the config states it.
    Require("model_type", "inkling2_loop_text", false),
    ParamRule{.key = "q_bias", .type = kBool, .value = {.flag = false}},
    ParamRule{.key = "o_bias", .type = kBool, .value = {.flag = false}},
    RequireInt("n_shared_experts", 0, false),
    ParamRule{.key = "use_value_norm_no_gamma", .type = kBool, .value = {.flag = true}},
    ParamRule{.key = "attn_res_normalize_values", .type = kBool, .value = {.flag = true}},
    ParamRule{.key = "use_gate_bias", .type = kBool, .value = {.flag = true}},
    ParamRule{.key = "loop_config.is_varloop", .type = kBool, .value = {.flag = false}},
};
#undef LLMP_INKLING_MIX
#undef LLMP_INKLING_GATE_PARAMS

// The sliding layers, as the config lists them (the PR derives layer_types
// from the "lllllg" pattern, configuration_inkling2_loop.py
// __post_init__; the list must agree exactly).
constexpr std::array<std::int64_t, 20> kLocalLayers{0,  1,  2,  3,  4,  6,  7,  8,  9,  10,
                                                    12, 13, 14, 15, 16, 18, 19, 20, 21, 22};
constexpr std::array kLists{
    ListRequirement{.key = "local_layer_ids", .size = kLocalLayers.size(), .exact = kLocalLayers},
};

// Fused biased attention (llmp.attn.biased) eliminates the explicit [cells, rows,
// heads] score matrix, and factored relative bias (INK-9, fa2_prefill_kernels.cu
// kRelMode = 1) eliminates the [rel_extent, heads, rows] rel_table (leaving only
// 12 MiB of rel_states [16, 24, 8192] at 8,192 rows). Setting prefill_rows = 8192
// lets an 8K prompt run in a single chunk instead of streaming the 48-visit
// weights twice.
constexpr ServingRecipe kServing{.family = "Inkling",
                                 .name = "Inkling2Loop",
                                 .prefill_rows = 8192,
                                 .drafters = true,
                                 .multirow_verify_qualified = true};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"quantization_config.", "checkpoint quantization metadata (its reader's)"},
    AuxiliaryNamespace{"quantization.", "checkpoint quantization metadata (its reader's)"},
    AuxiliaryNamespace{"vision_config.", "the vision tower, outside this text import"},
    AuxiliaryNamespace{"mtp_config.",
                       "the DFlare drafter (mtp.safetensors), outside the target: its own mapping"},
    AuxiliaryNamespace{"text_config.torch_dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"text_config.vocab_size", "the padded vocabulary stated by embed.weight"},
};
constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"model.visual."};
constexpr std::array<std::string_view, 2> kContainers{"safetensors", "gguf"};

// GGUF dialects (M3.10 W2B):
//   - inkling2_loop (@8078d149, Mainline_Support/*.gguf_file): block_count=24
//     stored blocks, loop.{start,end,count,gate_rank,varying}, per-block
//     blk.{layer}.loop_msg_query.weight [2304, 4] (rows: q=0, k=1, v=2, mlp=3;
//     query_stride=0) and blk.{layer}.loop_{q,k,v,ffn}_ctrl_{down,forget,gain}.weight.
//   - inkling2 (@ea0c79b2, *.gguf): block_count=48 visited layers over the same
//     24 stored blocks (blk.0..23), loop.{core_start,core_end,gate_rank} +
//     num_loops=3, stage-level loop_res_query.weight [2304, 24] /
//     loop_kv_res_query.weight [2304, 24] (query_stride=2), and
//     blk.{layer}.loop_{attn,k,v,mlp}_{down,forget,gain}.weight.
// Both emit execution_architecture = "inkling2_loop" with 48 visits over 24
// stored blocks so DSpark (target_layers = [5, 23, 41, 48]) taps identically.
constexpr std::string_view kGgufEps = "attention.layer_norm_rms_epsilon";
constexpr std::string_view kGgufBlockLayers = "attn_res.block_size";
constexpr std::string_view kGgufKernel = "shortconv.l_cache";
constexpr std::string_view kGgufW13Scale = "blk.{layer}.ffn_gate_up_exps.scale";
constexpr std::string_view kGgufW2Scale = "blk.{layer}.ffn_down_exps.scale";
// GGUF stores layer_norm_rms_epsilon as IEEE-754 F32 (1e-6f widened to double).
constexpr double kMixEpsF32 = static_cast<double>(static_cast<float>(kMixEps));

#define LLMP_INKLING_GGUF_COMMON_TENSORS                                                    \
  TensorRule{.pattern = "token_embd.weight", .slot = "embedding", .role = "table"},         \
      TensorRule{.pattern = "token_embd_norm.weight", .slot = "embedding", .role = "norm"}, \
      TensorRule{.pattern = "blk.{layer}.attn_res_query.weight",                            \
                 .slot = "attn_mix",                                                        \
                 .role = "query",                                                           \
                 .optional = true},                                                         \
      TensorRule{.pattern = "blk.{layer}.attn_norm.weight",                                 \
                 .slot = "attention",                                                       \
                 .role = "norm",                                                            \
                 .layer_types = "l"},                                                       \
      TensorRule{.pattern = "blk.{layer}.attn_q_inp_norm.weight",                           \
                 .slot = "attention",                                                       \
                 .role = "norm",                                                            \
                 .layer_types = "g"},                                                       \
      TensorRule{.pattern = "blk.{layer}.attn_k_inp_norm.weight",                           \
                 .slot = "attention",                                                       \
                 .role = "k_input_norm",                                                    \
                 .layer_types = "g"},                                                       \
      TensorRule{.pattern = "blk.{layer}.attn_v_inp_norm.weight",                           \
                 .slot = "attention",                                                       \
                 .role = "v_input_norm",                                                    \
                 .layer_types = "g"},                                                       \
      TensorRule{.pattern = "blk.{layer}.attn_q.weight", .slot = "attention", .role = "q"}, \
      TensorRule{.pattern = "blk.{layer}.attn_k.weight", .slot = "attention", .role = "k"}, \
      TensorRule{.pattern = "blk.{layer}.attn_v.weight", .slot = "attention", .role = "v"}, \
      TensorRule{                                                                           \
          .pattern = "blk.{layer}.attn_output.weight", .slot = "attention", .role = "output"}, \
      TensorRule{                                                                           \
          .pattern = "blk.{layer}.attn_gate.weight", .slot = "attention", .role = "gate"},  \
      TensorRule{.pattern = "blk.{layer}.attn_q_clip.weight",                               \
                 .slot = "attention",                                                       \
                 .role = "q_scale"},                                                        \
      TensorRule{.pattern = "blk.{layer}.attn_k_conv.weight",                               \
                 .slot = "attention",                                                       \
                 .role = "k_conv"},                                                         \
      TensorRule{.pattern = "blk.{layer}.attn_v_conv.weight",                               \
                 .slot = "attention",                                                       \
                 .role = "v_conv"},                                                         \
      TensorRule{.pattern = "blk.{layer}.attn_k_conv_proj.weight",                          \
                 .slot = "attention",                                                       \
                 .role = "k_conv_proj",                                                     \
                 .layer_types = "g"},                                                       \
      TensorRule{.pattern = "blk.{layer}.attn_v_conv_proj.weight",                          \
                 .slot = "attention",                                                       \
                 .role = "v_conv_proj",                                                     \
                 .layer_types = "g"},                                                       \
      TensorRule{                                                                           \
          .pattern = "blk.{layer}.attn_rel.weight", .slot = "attention", .role = "rel"},    \
      TensorRule{.pattern = "blk.{layer}.attn_rel_clip.weight",                             \
                 .slot = "attention",                                                       \
                 .role = "rel_scale"},                                                      \
      TensorRule{.pattern = "blk.{layer}.attn_rel_bias.weight",                             \
                 .slot = "attention",                                                       \
                 .role = "rel_proj"},                                                       \
      TensorRule{.pattern = "blk.{layer}.attn_sink_proj.weight",                            \
                 .slot = "attention",                                                       \
                 .role = "sink_proj"},                                                      \
      TensorRule{.pattern = "blk.{layer}.attn_post_conv.weight",                            \
                 .slot = "attn_conv",                                                       \
                 .role = "weight"},                                                         \
      TensorRule{                                                                           \
          .pattern = "blk.{layer}.ffn_res_query.weight", .slot = "mlp_mix", .role = "query"}, \
      TensorRule{.pattern = "blk.{layer}.ffn_norm.weight", .slot = "moe", .role = "norm"},  \
      TensorRule{                                                                           \
          .pattern = "blk.{layer}.ffn_gate_inp.weight", .slot = "moe", .role = "router"},   \
      TensorRule{                                                                           \
          .pattern = "blk.{layer}.exp_probs_b.bias", .slot = "moe", .role = "router_bias"}, \
      TensorRule{.pattern = "blk.{layer}.ffn_gate_up_exps.weight",                          \
                 .slot = "moe",                                                             \
                 .role = "gate_up_experts",                                                 \
                 .experts = true,                                                           \
                 .any_part = true},                                                         \
      TensorRule{.pattern = "blk.{layer}.ffn_down_exps.weight",                             \
                 .slot = "moe",                                                             \
                 .role = "down_experts",                                                    \
                 .experts = true,                                                           \
                 .any_part = true},                                                         \
      TensorRule{                                                                           \
          .pattern = kGgufW13Scale, .slot = "moe", .role = "gate_scale", .optional = true}, \
      TensorRule{.pattern = "blk.{layer}.ffn_up_exps.scale",                                \
                 .slot = "moe",                                                             \
                 .role = "up_scale",                                                        \
                 .optional = true,                                                          \
                 .fallback = kGgufW13Scale},                                                \
      TensorRule{                                                                           \
          .pattern = kGgufW2Scale, .slot = "moe", .role = "down_scale", .optional = true},  \
      TensorRule{.pattern = "blk.{layer}.ffn_post_conv.weight",                             \
                 .slot = "mlp_conv",                                                        \
                 .role = "weight"},                                                         \
      TensorRule{.pattern = "output_norm.weight", .slot = "final_norm", .role = "norm"},    \
      TensorRule{.pattern = "output_res_query.weight", .slot = "final_norm", .role = "query"}, \
      TensorRule{.pattern = "output.weight", .slot = "output", .role = "weight"}

// NOLINTBEGIN(bugprone-macro-parentheses)
#define LLMP_INKLING_GGUF_GATE(S, N, T)                                                   \
  TensorRule{.pattern = T, .slot = S, .role = "queries"},                                 \
      TensorRule{.pattern = "blk.{layer}." N "_down.weight", .slot = S, .role = "down"},  \
      TensorRule{                                                                         \
          .pattern = "blk.{layer}." N "_forget.weight", .slot = S, .role = "forget"},     \
      TensorRule{.pattern = "blk.{layer}." N "_gain.weight", .slot = S, .role = "gain"}
// NOLINTEND(bugprone-macro-parentheses)

constexpr std::string_view kGgufLoopMsgQuery = "blk.{layer}.loop_msg_query.weight";
constexpr std::array kGgufLoopTensors = {
    LLMP_INKLING_GGUF_COMMON_TENSORS,
    LLMP_INKLING_GGUF_GATE("k_gate", "loop_k_ctrl", kGgufLoopMsgQuery),
    LLMP_INKLING_GGUF_GATE("v_gate", "loop_v_ctrl", kGgufLoopMsgQuery),
    LLMP_INKLING_GGUF_GATE("q_gate", "loop_q_ctrl", kGgufLoopMsgQuery),
    LLMP_INKLING_GGUF_GATE("mlp_gate", "loop_ffn_ctrl", kGgufLoopMsgQuery),
};

constexpr std::string_view kGgufResQuery = "loop_res_query.weight";
constexpr std::string_view kGgufKvResQuery = "loop_kv_res_query.weight";
constexpr std::array kGgufUnrolledTensors = {
    LLMP_INKLING_GGUF_COMMON_TENSORS,
    LLMP_INKLING_GGUF_GATE("k_gate", "loop_k", kGgufKvResQuery),
    LLMP_INKLING_GGUF_GATE("v_gate", "loop_v", kGgufKvResQuery),
    LLMP_INKLING_GGUF_GATE("q_gate", "loop_attn", kGgufResQuery),
    LLMP_INKLING_GGUF_GATE("mlp_gate", "loop_mlp", kGgufResQuery),
};
#undef LLMP_INKLING_GGUF_COMMON_TENSORS
#undef LLMP_INKLING_GGUF_GATE

#define LLMP_INKLING_GGUF_MIX(S, P)                                                      \
  Name(S, "point", P), Int(S, "blocks", 4), FromKey(S, "block_layers", kGgufBlockLayers, kInt), \
      Real(S, "eps", kMixEps)

#define LLMP_INKLING_GGUF_GATE_PARAMS(S, I, START, STRIDE, OFFSET)                            \
  Name(S, "input", I), Name(S, "output", I), Int(S, "blocks", 4), Int(S, "messages", 2),      \
      FromKey(S, "rank", "loop.gate_rank", kInt), FromKey(S, "eps", kGgufEps, kReal),         \
      Index(S, "layer", "layer"), FromKey(S, "loop_start", START, kInt),                      \
      Int(S, "query_stride", STRIDE), Int(S, "query_offset", OFFSET)

#define LLMP_INKLING_GGUF_COMMON_PARAMS(LOOP_START, LOOP_END)                                    \
  FromKey(kStageSlot, "context", "context_length", kInt),                                        \
      FromKey(kStreamSlot, "width", "embedding_length", kInt), Int(kStreamSlot, "streams", 7),   \
      FromKey(kHeadsSlot, "softcap", "final_logit_softcapping", kReal),                          \
      FromKey("embedding", "norm_eps", kGgufEps, kReal), Flag("embedding", "norm_weight", true), \
      LLMP_INKLING_GGUF_MIX("attn_mix", "attention"), Index("attn_mix", "layer", "layer"),       \
      Int("attn_mix", "queries", 1, "l"), Int("attn_mix", "queries", 3, "g"),                    \
      Index("attn_mix", "pass", "pass"), FromKey("attn_mix", "loop_start", LOOP_START, kInt),    \
      FromKey("attn_mix", "loop_end", LOOP_END, kInt), Name("attention", "placement", "normed"), \
      Flag("attention", "kv_streams", true), FromKey("attention", "eps", kGgufEps, kReal),       \
      ParamRule{.slot = "attention",                                                             \
                .param = "heads",                                                                \
                .key = "attention.head_count",                                                   \
                .type = kInt,                                                                    \
                .per_layer = true},                                                              \
      ParamRule{.slot = "attention",                                                             \
                .param = "kv_heads",                                                             \
                .key = "attention.head_count_kv",                                                \
                .type = kInt,                                                                    \
                .per_layer = true},                                                              \
      FromKey("attention", "key_dim", "attention.key_length_swa", kInt, Transform::kNone, "l"),  \
      FromKey("attention", "key_dim", "attention.key_length", kInt, Transform::kNone, "g"),      \
      FromKey("attention", "value_dim", "attention.value_length_swa", kInt, Transform::kNone,    \
              "l"),                                                                              \
      FromKey("attention", "value_dim", "attention.value_length", kInt, Transform::kNone, "g"),  \
      FromKey("attention", "scale", "attention.key_length_swa", kReal, Transform::kRsqrt, "l"),  \
      FromKey("attention", "scale", "attention.key_length", kReal, Transform::kRsqrt, "g"),      \
      Flag("attention", "scale_scores", true), Real("attention", "softcap", 0.0),                \
      FromKey("attention", "window", "attention.sliding_window", kInt, Transform::kNone, "l"),   \
      Int("attention", "window", 0, "g"), Name("attention", "rotation", "none"),                 \
      FromKey("attention", "rope_dims", "rope.dimension_count", kInt),                           \
      Real("attention", "rope_base", 10000.0), Real("attention", "rope_scale", 1.0),             \
      Flag("attention", "q_scale", true),                                                        \
      FromKey("attention", "q_clip", "attention.qk_clip", kReal),                                \
      FromKey("attention", "k_clip", "attention.qk_clip", kReal),                                \
      Flag("attention", "v_norm", true), Flag("attention", "separate_output_gate", true),        \
      FromKey("attention", "kv_conv", kGgufKernel, kInt),                                        \
      Flag("attention", "kv_conv_residual", true),                                               \
      Real("attention", "kv_conv_scale", kConvScale, "l"),                                       \
      Real("attention", "kv_conv_scale", kDynamicConvScale, "g"),                                \
      Flag("attention", "kv_conv_dynamic", true, "g"),                                           \
      Flag("attention", "kv_input_norms", true, "g"),                                            \
      FromKey("attention", "log_scaling_floor", "attention.log_scale_floor", kReal,              \
              Transform::kNone, "g"),                                                            \
      FromKey("attention", "log_scaling_alpha", "attention.log_scale_alpha", kReal,              \
              Transform::kNone, "g"),                                                            \
      Flag("attention", "explicit_scores", true), Flag("attention", "relative_bias", true),      \
      FromKey("attention", "rel_dim", "attention.relative_length", kInt),                        \
      FromKey("attention", "rel_extent", "attention.sliding_window", kInt, Transform::kNone,     \
              "l"),                                                                              \
      FromKey("attention", "rel_extent", "attention.relative_extent", kInt, Transform::kNone,    \
              "g"),                                                                              \
      FromKey("attention", "rel_clip", "attention.relative_clip", kReal),                        \
      Flag("attention", "row_sinks", true), FromKey("attn_conv", "kernel", kGgufKernel, kInt),   \
      Flag("attn_conv", "residual", true), Real("attn_conv", "scale", kConvScale),               \
      LLMP_INKLING_GGUF_MIX("mlp_mix", "mlp"), Index("mlp_mix", "layer", "layer"),               \
      Int("mlp_mix", "queries", 1), Name("moe", "placement", "normed"),                          \
      FromKey("moe", "eps", kGgufEps, kReal), Name("moe", "activation", "silu_softcap"),         \
      FromKey("moe", "gate_softcap", "activation.situ_beta", kReal),                             \
      FromKey("moe", "up_softcap", "activation.situ_linear_beta", kReal),                        \
      FromKey("moe", "experts", "expert_count", kInt),                                           \
      FromKey("moe", "used", "expert_used_count", kInt),                                         \
      FromKey("moe", "expert_hidden", "expert_feed_forward_length", kInt),                       \
      FromKey("moe", "route_scale", "expert_weights_scale", kReal),                              \
      Name("moe", "router", "sigmoid_topk"), Flag("moe", "router_bias", true),                   \
      Flag("moe", "router_f32", true), Name("moe", "router_input", "stream"),                    \
      Flag("moe", "normalize", true), Flag("moe", "stacked", true),                              \
      FromTensor("moe", "gate_scale", kGgufW13Scale), Flag("moe", "gate_scale", false),          \
      FromTensor("moe", "up_scale", kGgufW13Scale), Flag("moe", "up_scale", false),              \
      FromTensor("moe", "down_scale", kGgufW2Scale), Flag("moe", "down_scale", false),           \
      FromKey("mlp_conv", "kernel", kGgufKernel, kInt), Flag("mlp_conv", "residual", true),      \
      Real("mlp_conv", "scale", kConvScale), LLMP_INKLING_GGUF_MIX("add", "add"),                \
      Index("add", "layer", "layer"), Int("add", "queries", 1),                                  \
      LLMP_INKLING_GGUF_MIX("final_norm", "output"), Int("final_norm", "layers", 24),            \
      Int("final_norm", "queries", 1), FromKey("final_norm", "norm_eps", kGgufEps, kReal),       \
      FromKey("output", "rows", "vocab_size_unpadded", kInt),                                    \
      RequireInt(kGgufBlockLayers, 6, false), RequireInt(LOOP_START, 6, false),                  \
      RequireInt(LOOP_END, 18, false), RequireInt(kGgufKernel, 4, false),                        \
      RequireInt("rope.dimension_count", 0, false), RequireReal(kGgufEps, kMixEpsF32, false)

constexpr std::array kGgufLoopParams = {
    LLMP_INKLING_GGUF_COMMON_PARAMS("loop.start", "loop.end"),
    LLMP_INKLING_GGUF_GATE_PARAMS("k_gate", "carry", "loop.start", 0, 1),
    LLMP_INKLING_GGUF_GATE_PARAMS("v_gate", "carry2", "loop.start", 0, 2),
    LLMP_INKLING_GGUF_GATE_PARAMS("q_gate", "stream", "loop.start", 0, 0),
    LLMP_INKLING_GGUF_GATE_PARAMS("mlp_gate", "stream", "loop.start", 0, 3),
    RequireInt("block_count", 24, false),
    ParamRule{.key = "loop.varying", .type = kBool, .value = {.flag = false}},
};

constexpr std::array kGgufUnrolledParams = {
    LLMP_INKLING_GGUF_COMMON_PARAMS("loop.core_start", "loop.core_end"),
    LLMP_INKLING_GGUF_GATE_PARAMS("k_gate", "carry", "loop.core_start", 2, 0),
    LLMP_INKLING_GGUF_GATE_PARAMS("v_gate", "carry2", "loop.core_start", 2, 1),
    LLMP_INKLING_GGUF_GATE_PARAMS("q_gate", "stream", "loop.core_start", 2, 0),
    LLMP_INKLING_GGUF_GATE_PARAMS("mlp_gate", "stream", "loop.core_start", 2, 1),
    RequireInt("block_count", 48, false),
};
#undef LLMP_INKLING_GGUF_MIX
#undef LLMP_INKLING_GGUF_GATE_PARAMS
#undef LLMP_INKLING_GGUF_COMMON_PARAMS

constexpr std::array kGgufLoopKeys{
    SourceKey{kLoopStart, "loop.start"},
    SourceKey{kLoopEnd, "loop.end"},
    SourceKey{"loop_config.num_passes", "loop.count"},
};
constexpr std::array kGgufUnrolledKeys{
    SourceKey{kLoopStart, "loop.core_start"},
    SourceKey{kLoopEnd, "loop.core_end"},
    SourceKey{"loop_config.num_passes", "num_loops"},
};

constexpr std::array kGgufRequirements{
    ScalarRequirement{.key = "feed_forward_length",
                      .equals_key = "expert_feed_forward_length",
                      .optional = true},
};

constexpr std::array kGgufLoopAuxiliary{
    kGgufAuxiliary[0],
    kGgufAuxiliary[1],
    kGgufAuxiliary[2],
    AuxiliaryNamespace{"inkling2_loop.vocab_size",
                       "the padded vocabulary stated by token_embd.weight", "token_embd.weight", 1},
};
constexpr std::array kGgufUnrolledAuxiliary{
    kGgufAuxiliary[0],
    kGgufAuxiliary[1],
    kGgufAuxiliary[2],
    AuxiliaryNamespace{"inkling2.vocab_size", "the padded vocabulary stated by token_embd.weight",
                       "token_embd.weight", 1},
};

constexpr std::array<std::string_view, 1> kInkling2SourceArchitectures{"inkling2"};

constexpr std::array kDialects{
    SourceDialect{.architecture = "inkling2_loop",
                  .container = "safetensors",
                  .key_prefix = "text_config",
                  .tensor_prefix = "model.llm.",
                  .source_key_prefix = "text_config.",
                  .auxiliary = kAuxiliary,
                  .ignored_tensor_prefixes = kIgnoredPrefixes,
                  .lists = kLists},
    SourceDialect{.architecture = "inkling2_loop",
                  .container = "gguf",
                  .layer_count_key = "block_count",
                  .layer_types = "lllllg",
                  .layer_flags_key = "attention.sliding_window_pattern",
                  .layer_flag_type = 'l',
                  .explicit_layer_rules = true,
                  .keys = kGgufLoopKeys,
                  .complete_params = true,
                  .params = kGgufLoopParams,
                  .tensors = kGgufLoopTensors,
                  .auxiliary = kGgufLoopAuxiliary,
                  .requirements = kGgufRequirements,
                  .explicit_source_semantics = true},
    SourceDialect{.architecture = "inkling2",
                  .container = "gguf",
                  .execution_architecture = "inkling2_loop",
                  .source_architectures = kInkling2SourceArchitectures,
                  .key_prefix = "inkling2",
                  .layer_count_key = "block_count",
                  .layer_types = "lllllg",
                  .layer_flags_key = "attention.sliding_window_pattern",
                  .layer_flag_type = 'l',
                  .explicit_layer_rules = true,
                  .keys = kGgufUnrolledKeys,
                  .complete_params = true,
                  .params = kGgufUnrolledParams,
                  .tensors = kGgufUnrolledTensors,
                  .auxiliary = kGgufUnrolledAuxiliary,
                  .requirements = kGgufRequirements,
                  .explicit_source_semantics = true,
                  .layer_count_is_visits = true},
};

constexpr Mapping kMapping{
    .architecture = "inkling2_loop",
    .source_architectures = kInkling2SourceArchitectures,
    .version = 1,
    .pipeline = PipelineKind::kLlm,
    .layer_count_key = kLayers,
    .layer_types = "lllllg",
    .slots = kSlots,
    .tensors = kTensors,
    .params = kParams,
    .policies = kDensePolicies,
    .serving = &kServing,
    .containers = kContainers,
    .extended_components = true,
    .dialects = kDialects,
    .schedule = {.loop_start_key = kLoopStart,
                 .loop_end_key = kLoopEnd,
                 .passes_key = "loop_config.num_passes"},
};

}  // namespace

const Mapping& InklingMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
