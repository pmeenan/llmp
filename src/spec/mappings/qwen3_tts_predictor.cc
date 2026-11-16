// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3-TTS code predictor (slice P6a-2d, one graph a frame since
// P6a-2h; written from qwen-tts 0.1.1's
// Qwen3TTSTalkerCodePredictorModelForConditionalGeneration and
// Qwen3TTSTalkerForConditionalGeneration.forward): a typed stage, imported
// from a 12 Hz talker checkpoint with `llmp import DIR --component
// predictor`, that reads the talker's post-final-norm row of each frame (a
// tap, F32 [1, F, width]), each frame's code 0 (host port 0, I32 [1, F])
// and every code's sampling row (host port 1, I32 [12, 15 F]: block g
// every frame's code g + 1, execution/sampling.h's PackSampleRow) and
// chooses codes 1..15 itself, returning F32 [1, 15 F, vocabulary + 2]:
// block g every frame's logits of code g + 1, then the code chosen and its
// status (sample.rows).
//
// Upstream's predictor is a 5-layer Qwen3 decoder whose sequence is a
// frame's own: the talker's hidden row, the talker's codec-table row of
// code 0, then the predictor's table g row of code g + 1 (g = 0..13), at
// positions 0..15, with a KV cache emptied every frame; head g reads the
// output at position g + 1. The stage unrolls those 15 steps in one graph:
// step g runs the decoder over the frame's first g + 2 rows (blocks of F
// rows, block j every frame's step j: attention within one frame,
// attention.spatial's `blocks`, under its causal mask, each row rotated by
// its step), head g reads block g + 1, code g + 1 is chosen on the device
// (sample.rows: greedy, or drawn from its key) and its table row is the
// next step's last block (lookup.chosen). No step waits on the host, so a
// frame costs one launch, not one a code (P6a-2h). Recomputing a step's
// earlier rows rather than keeping their keys reads no more weights (each
// step reads every layer once either way). A forced token in a row's
// parameters (PackSampleRow's `forced`) is taken instead of a draw: the
// teacher-forced gates score upstream's codes through the same graph.
//
// The 1.7B talkers' input projection (small_to_mtp_projection, their
// width to the predictor's) maps every row before the layers; the 0.6B's
// widths agree and it has none (upstream's Identity).

#include "spec/mappings/qwen3_tts_predictor.h"

#include <array>
#include <span>
#include <string_view>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
// config.json model_type (its architectures: Qwen3TTSForConditionalGeneration).
constexpr std::array<std::string_view, 1> kSourceArchitectures{"qwen3_tts"};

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

#define LLMP_CP(KEY) "talker_config.code_predictor_config." KEY
constexpr auto kGroups = V(LLMP_CP("num_code_groups"));
constexpr auto kVocab = V(LLMP_CP("vocab_size"));
constexpr auto kHidden = V(LLMP_CP("hidden_size"));
constexpr auto kIntermediate = V(LLMP_CP("intermediate_size"));
constexpr auto kHeads = V(LLMP_CP("num_attention_heads"));
constexpr auto kKvHeads = V(LLMP_CP("num_key_value_heads"));
constexpr auto kHeadDim = V(LLMP_CP("head_dim"));
constexpr auto kLayers = V(LLMP_CP("num_hidden_layers"));
constexpr auto kRmsEps = V(LLMP_CP("rms_norm_eps"));
constexpr auto kRopeTheta = V(LLMP_CP("rope_theta"));
constexpr auto kAttentionBias = V(LLMP_CP("attention_bias"));
constexpr auto kHiddenAct = V(LLMP_CP("hidden_act"));
constexpr auto kUseSliding = V(LLMP_CP("use_sliding_window"));
constexpr auto kSlidingWindow = V(LLMP_CP("sliding_window"));
#undef LLMP_CP
constexpr auto kTalkerWidth = V("talker_config.hidden_size");

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kFalse = B(false);
constexpr auto kTrue = B(true);
constexpr auto kAxisRows = I(1);
constexpr auto kQueryWidth = E(K::kMultiply, kHeads, kHeadDim);
constexpr auto kKeyWidth = E(K::kMultiply, kKvHeads, kHeadDim);
// silu or refused.
constexpr std::array<std::string_view, 0> kNoOthers{};
constexpr Expr kIsSilu{.kind = K::kMatchText,
                       .literal = true,
                       .name = "silu",
                       .left = &kHiddenAct,
                       .names = kNoOthers};
constexpr auto kSiluName = S("silu");
constexpr auto kSilu = ex::Select(kIsSilu, kSiluName, kSiluName);
// A sliding window is refused (sliding_window must be null, below): the
// mask sees every step of a frame.
constexpr auto kWindow = ex::Select(kUseSliding, kSlidingWindow, kZero);
// A frame's sequence is one row per codebook: its steps. The talker's
// codebooks a frame (its side rows' tables) must be the predictor's: any
// other count leaves every step's parameter absent, refusing the import.
constexpr auto kTalkerGroups = V("talker_config.num_code_groups");
constexpr auto kAbsent = ex::Absent();
constexpr auto kSameGroups = E(K::kEqual, kGroups, kTalkerGroups);
constexpr auto kFrameSteps = ex::Select(kSameGroups, kGroups, kAbsent);
constexpr auto kOutputHeads = E(K::kSubtract, kFrameSteps, kOne);

// ------------------------------------------------------------ the rows
// Code 0's row of the talker's codec table (its codes and control codes):
// host port 0, I32 [1, F], each frame's code 0.
constexpr std::string_view kCodecTable = "talker.model.codec_embedding.weight";
constexpr auto kCodecRows = TensorDim(kCodecTable, 0);
const std::array kCode0P{P("codebooks", kOne),   P("index", kZero), P("entries", kCodecRows),
                         P("dim", kTalkerWidth), P("rows", kTrue),  P("normalized", kFalse)};
const std::array kCode0W{W("table", kCodecTable)};
const RecipeNode kCode0{.name = "cp.code0",
                        .component_kind = "lookup.codebook",
                        .params = kCode0P,
                        .weights = kCode0W,
                        .input = Codes()};
const std::array kConcatP{P("axis", kAxisRows)};
const RecipeNode kFirstRows =
    Pair("cp.rows.0", "concat.spatial", kConcatP, Input(), Link("cp.code0"));
// The 1.7B talkers' projection of every row to the predictor's width: the
// first two steps' rows, then each code's row as it is appended.
constexpr auto kProjects = E(K::kNotEqual, kTalkerWidth, kHidden);
const std::array kInProjP{P("in_channels", kTalkerWidth), P("out_channels", kHidden),
                          P("bias", kTrue)};
const std::array kInProjW{W("weight", "talker.code_predictor.small_to_mtp_projection.weight"),
                          W("bias", "talker.code_predictor.small_to_mtp_projection.bias")};
const RecipeNode kInProj{.name = "cp.projected",
                         .component_kind = "projection.spatial",
                         .params = kInProjP,
                         .weights = kInProjW,
                         .input = Link("cp.rows.source")};
const std::array kInProjSteps{Node(kInProj)};
const RecipeIf kInProjIf{.condition = kProjects,
                         .then_steps = kInProjSteps,
                         .input = Link("cp.rows.0"),
                         .then_yield = "cp.projected",
                         .else_yield = "cp.rows.source",
                         .yield = "cp.in",
                         .input_name = "cp.rows.source"};
// ------------------------------------------------------------ one code a step
// Step g chooses every frame's code g + 1 from its first g + 2 rows (the
// tap, code 0, codes 1..g): a frame's sequence is g + 2 blocks of F rows.
constexpr auto kStep = Idx("g");
constexpr auto kStepRows = E(K::kAdd, kStep, kTwo);
const std::array kMaskP{P("window", kWindow), P("blocks", kStepRows)};
const RecipeNode kMask{.name = "cp.{g}.mask",
                       .component_kind = "mask.causal",
                       .params = kMaskP,
                       .input = Link("cp.{g}.in")};
// ------------------------------------------------------------ the layers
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
#define LLMP_L(TENSOR) "talker.code_predictor.model.layers.{layer}." TENSOR
const std::array kNormP{P("channels", kHidden), P("eps", kRmsEps)};
// Qwen3's per-head RMS norms of Q and K, over each head's channels.
const std::array kQNormP{P("channels", kQueryWidth), P("heads", kHeads), P("eps", kRmsEps)};
const std::array kKNormP{P("channels", kKeyWidth), P("heads", kKvHeads), P("eps", kRmsEps)};
const std::array kAttnNormW{W("weight", LLMP_L("input_layernorm.weight"))};
const std::array kMlpNormW{W("weight", LLMP_L("post_attention_layernorm.weight"))};
const std::array kQNormW{W("weight", LLMP_L("self_attn.q_norm.weight"))};
const std::array kKNormW{W("weight", LLMP_L("self_attn.k_norm.weight"))};
const std::array kQP{P("in_channels", kHidden), P("out_channels", kQueryWidth),
                     P("bias", kAttentionBias)};
const std::array kKvP{P("in_channels", kHidden), P("out_channels", kKeyWidth),
                      P("bias", kAttentionBias)};
const std::array kOP{P("in_channels", kQueryWidth), P("out_channels", kHidden),
                     P("bias", kAttentionBias)};
const std::array kQW{W("weight", LLMP_L("self_attn.q_proj.weight"))};
const std::array kKW{W("weight", LLMP_L("self_attn.k_proj.weight"))};
const std::array kVW{W("weight", LLMP_L("self_attn.v_proj.weight"))};
const std::array kOW{W("weight", LLMP_L("self_attn.o_proj.weight"))};
// Upstream's rotary embedding (Qwen3TTSRotaryEmbedding, default type):
// rotate-half over whole heads at each row's step.
const std::array kQRopeP{P("heads", kHeads), P("base", kRopeTheta), P("layout", S("sequence")),
                         P("blocks", kStepRows)};
const std::array kKRopeP{P("heads", kKvHeads), P("base", kRopeTheta), P("layout", S("sequence")),
                         P("blocks", kStepRows)};
const std::array kChannelConcatP{P("axis", kTwo)};
// transformers' scaling: head_dim^-0.5 (attention.spatial's default).
// Each frame attends only within its own steps (attention.spatial's
// `blocks`): a frame's cost does not grow with the batch's frames.
const std::array kAttendP{P("blocks", kStepRows), P("heads", kHeads), P("kv_heads", kKvHeads)};
const std::array kUpP{P("in_channels", kHidden), P("out_channels", kIntermediate)};
const std::array kDownP{P("in_channels", kIntermediate), P("out_channels", kHidden)};
const std::array kGateW{W("weight", LLMP_L("mlp.gate_proj.weight"))};
const std::array kUpW{W("weight", LLMP_L("mlp.up_proj.weight"))};
const std::array kDownW{W("weight", LLMP_L("mlp.down_proj.weight"))};
const std::array kGluP{P("activation", kSilu)};
#undef LLMP_L
constexpr RecipeNode Residual(std::string_view name, std::string_view branch,
                              std::string_view stream) {
  return {.name = name,
          .component_kind = "residual.spatial",
          .input = Link(branch),
          .auxiliary = Link(stream),
          .has_auxiliary = true};
}
const RecipeNode kAttnNorm =
    LayerNode("cp.{g}.{layer}.an", "norm.rms", kNormP, kAttnNormW, Link("cp.{g}.{layer}.in"));
const RecipeNode kQ =
    LayerNode("cp.{g}.{layer}.q", "projection.spatial", kQP, kQW, Link("cp.{g}.{layer}.an"));
const RecipeNode kK =
    LayerNode("cp.{g}.{layer}.k", "projection.spatial", kKvP, kKW, Link("cp.{g}.{layer}.an"));
const RecipeNode kV =
    LayerNode("cp.{g}.{layer}.v", "projection.spatial", kKvP, kVW, Link("cp.{g}.{layer}.an"));
const RecipeNode kQNorm =
    LayerNode("cp.{g}.{layer}.qn", "norm.rms", kQNormP, kQNormW, Link("cp.{g}.{layer}.q"));
const RecipeNode kKNorm =
    LayerNode("cp.{g}.{layer}.kn", "norm.rms", kKNormP, kKNormW, Link("cp.{g}.{layer}.k"));
const RecipeNode kQRope =
    LayerNode("cp.{g}.{layer}.qr", "rope.spatial", kQRopeP, {}, Link("cp.{g}.{layer}.qn"));
const RecipeNode kKRope =
    LayerNode("cp.{g}.{layer}.kr", "rope.spatial", kKRopeP, {}, Link("cp.{g}.{layer}.kn"));
const RecipeNode kQk = LayerPair("cp.{g}.{layer}.qk", "concat.spatial", kChannelConcatP,
                                 "cp.{g}.{layer}.qr", "cp.{g}.{layer}.kr");
const RecipeNode kQkv = LayerPair("cp.{g}.{layer}.qkv", "concat.spatial", kChannelConcatP,
                                  "cp.{g}.{layer}.qk", "cp.{g}.{layer}.v");
const RecipeNode kAttend = LayerPair("cp.{g}.{layer}.att", "attention.spatial", kAttendP,
                                     "cp.{g}.{layer}.qkv", "cp.{g}.mask");
const RecipeNode kO =
    LayerNode("cp.{g}.{layer}.o", "projection.spatial", kOP, kOW, Link("cp.{g}.{layer}.att"));
const RecipeNode kAttnRes = Residual("cp.{g}.{layer}.ar", "cp.{g}.{layer}.o", "cp.{g}.{layer}.in");
const RecipeNode kMlpNorm =
    LayerNode("cp.{g}.{layer}.mn", "norm.rms", kNormP, kMlpNormW, Link("cp.{g}.{layer}.ar"));
const RecipeNode kGate =
    LayerNode("cp.{g}.{layer}.gate", "projection.spatial", kUpP, kGateW, Link("cp.{g}.{layer}.mn"));
const RecipeNode kUp =
    LayerNode("cp.{g}.{layer}.up", "projection.spatial", kUpP, kUpW, Link("cp.{g}.{layer}.mn"));
const RecipeNode kGlu = LayerPair("cp.{g}.{layer}.glu", "glu.spatial", kGluP, "cp.{g}.{layer}.gate",
                                  "cp.{g}.{layer}.up");
const RecipeNode kDown = LayerNode("cp.{g}.{layer}.down", "projection.spatial", kDownP, kDownW,
                                   Link("cp.{g}.{layer}.glu"));
const RecipeNode kMlpRes =
    Residual("cp.{g}.{layer}.out", "cp.{g}.{layer}.down", "cp.{g}.{layer}.ar");
const std::array kLayerSteps{Node(kAttnNorm), Node(kQ),       Node(kK),      Node(kV),
                             Node(kQNorm),    Node(kKNorm),   Node(kQRope),  Node(kKRope),
                             Node(kQk),       Node(kQkv),     Node(kAttend), Node(kO),
                             Node(kAttnRes),  Node(kMlpNorm), Node(kGate),   Node(kUp),
                             Node(kGlu),      Node(kDown),    Node(kMlpRes)};
const RecipeRepeat kLayersRepeat{.index = "layer",
                                 .count = kLayers,
                                 .body = kLayerSteps,
                                 .input = Link("cp.{g}.in"),
                                 .input_name = "cp.{g}.{layer}.in",
                                 .body_yield = "cp.{g}.{layer}.out",
                                 .yield = "cp.{g}.layers"};
const std::array kFinalNormW{W("weight", "talker.code_predictor.model.norm.weight")};
const RecipeNode kFinalNorm{.name = "cp.{g}.norm",
                            .component_kind = "norm.rms",
                            .params = kNormP,
                            .weights = kFinalNormW,
                            .input = Link("cp.{g}.layers")};
// ------------------------------------------------------------ the head and choice
// Head g reads step g + 1: its block of every frame's rows.
const std::array kSliceP{P("start", E(K::kAdd, kStep, kOne)), P("rows", kOne),
                         P("blocks", kStepRows)};
const RecipeNode kSlice{.name = "cp.{g}.step",
                        .component_kind = "slice.spatial",
                        .params = kSliceP,
                        .input = Link("cp.{g}.norm")};
const std::array kHeadP{P("in_channels", kHidden), P("out_channels", kVocab)};
const std::array kHeadW{W("weight", "talker.code_predictor.lm_head.{g}.weight")};
const RecipeNode kHeadNode{.name = "cp.{g}.logits",
                           .component_kind = "projection.spatial",
                           .params = kHeadP,
                           .weights = kHeadW,
                           .input = Link("cp.{g}.step")};
// Each frame's code g + 1 chosen on the device from its row's parameters
// and key (host port 1, block g): [1, F, vocabulary + 2], the logits then
// the code and its status.
constexpr RecipeRef SampleRows() { return {.kind = RecipeRefKind::kHostPort, .port = 1}; }
const std::array kSampleP{P("block", kStep), P("blocks", kOutputHeads)};
const RecipeNode kChoice =
    Pair("cp.{g}.chosen", "sample.rows", kSampleP, Link("cp.{g}.logits"), SampleRows());
// The chosen code's row of the predictor's table g (codes 1..14: the last
// step's code feeds no step), appended as the next step's block.
const std::array kChosenP{P("channel", kVocab), P("entries", kVocab), P("dim", kTalkerWidth)};
const std::array kChosenW{W("table", "talker.code_predictor.model.codec_embedding.{g}.weight")};
const RecipeNode kChosenRow{.name = "cp.{g}.code",
                            .component_kind = "lookup.chosen",
                            .params = kChosenP,
                            .weights = kChosenW,
                            .input = Link("cp.{g}.chosen")};
const RecipeNode kCodeProj{.name = "cp.{g}.code.projected",
                           .component_kind = "projection.spatial",
                           .params = kInProjP,
                           .weights = kInProjW,
                           .input = Link("cp.{g}.code.source")};
const std::array kCodeProjSteps{Node(kCodeProj)};
const RecipeIf kCodeProjIf{.condition = kProjects,
                           .then_steps = kCodeProjSteps,
                           .input = Link("cp.{g}.code"),
                           .then_yield = "cp.{g}.code.projected",
                           .else_yield = "cp.{g}.code.source",
                           .yield = "cp.{g}.code.row",
                           .input_name = "cp.{g}.code.source"};
const RecipeNode kGrown =
    Pair("cp.{g}.grown", "concat.spatial", kConcatP, Link("cp.{g}.in"), Link("cp.{g}.code.row"));
const std::array kGrowSteps{Node(kChosenRow),
                            RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kCodeProjIf},
                            Node(kGrown)};
const RecipeIf kGrowIf{.condition = E(K::kLess, kStepRows, kFrameSteps),
                       .then_steps = kGrowSteps,
                       .input = Link("cp.{g}.in"),
                       .then_yield = "cp.{g}.grown",
                       .else_yield = "cp.{g}.kept",
                       .yield = "cp.{g}.next",
                       .input_name = "cp.{g}.kept"};
// Every step's [1, F, vocabulary + 2] rows, block g step g's (the stage's
// output, the last value emitted).
const RecipeNode kSoFar =
    Pair("cp.{g}.all", "concat.spatial", kConcatP, Link("cp.{g}.sofar"), Link("cp.{g}.chosen"));
const std::array kSoFarSteps{Node(kSoFar)};
const RecipeIf kSoFarIf{.condition = E(K::kEqual, kStep, kZero),
                        .else_steps = kSoFarSteps,
                        .input = Link("cp.{g}.chosen"),
                        .then_yield = "cp.{g}.first",
                        .else_yield = "cp.{g}.all",
                        .yield = "cp.{g}.out",
                        .input_name = "cp.{g}.first"};
const std::array kStepSteps{Node(kMask),
                            Repeat(kLayersRepeat),
                            Node(kFinalNorm),
                            Node(kSlice),
                            Node(kHeadNode),
                            Node(kChoice),
                            RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kGrowIf},
                            RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kSoFarIf}};
// The carried output starts as any value (step 0 reads none of it).
const RecipeRepeat kStepRepeat{.index = "g",
                               .count = kOutputHeads,
                               .body = kStepSteps,
                               .input = Link("cp.in"),
                               .input_name = "cp.{g}.in",
                               .body_yield = "cp.{g}.next",
                               .yield = "cp.rows.last",
                               .also_input = Link("cp.in"),
                               .also_name = "cp.{g}.sofar",
                               .also_body_yield = "cp.{g}.out",
                               .also_yield = "cp.out"};
const std::array kSteps{Node(kCode0), Node(kFirstRows),
                        RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kInProjIf},
                        Repeat(kStepRepeat)};
// The first geometry: four frames.
constexpr auto kFrames = I(4);
// A sampling row's I32 words (ir::kSampleRowWords, execution::PackSampleRow).
constexpr auto kSampleRowWords = I(12);
const RecipeSpatialOperand kPrimary{
    .shape = {.width = kOne, .height = kFrames, .channels = kTalkerWidth, .images = kOne}};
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
                                             .channels = E(K::kAdd, kVocab, kTwo),
                                             .images = kOne}};
const StageRecipe kRecipe{.name = "predictor",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kTalkerWidth,
                          .primary_input = kPrimary,
                          .host_ports = kHostPorts,
                          .steps = kSteps,
                          .expected_outputs = kOutputs};
// Keys the stage does not read, and why.
constexpr std::string_view kTalkerKeys = "the talker stage's (the qwen3_tts mapping)";
constexpr std::string_view kGeneration =
    "a transformers generation default (the speech runner chooses the codes)";
constexpr std::string_view kBookkeeping = "transformers PretrainedConfig bookkeeping";
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"assistant_token_id", kTalkerKeys},
    AuxiliaryNamespace{"im_start_token_id", kTalkerKeys},
    AuxiliaryNamespace{"im_end_token_id", kTalkerKeys},
    AuxiliaryNamespace{"tts_bos_token_id", kTalkerKeys},
    AuxiliaryNamespace{"tts_eos_token_id", kTalkerKeys},
    AuxiliaryNamespace{"tts_pad_token_id", kTalkerKeys},
    AuxiliaryNamespace{"tokenizer_type", "the codec (another component)"},
    AuxiliaryNamespace{"tts_model_size", "the checkpoint's size class"},
    AuxiliaryNamespace{"tts_model_type", "custom_voice, base or voice_design: the prompt's"},
    // The talker's own keys but its width and codebooks (read above).
    AuxiliaryNamespace{"talker_config.attention_bias", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.attention_dropout", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.codec_bos_id", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.codec_eos_token_id", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.codec_pad_id", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.codec_think_id", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.codec_nothink_id", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.codec_think_bos_id", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.codec_think_eos_id", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.codec_language_id.", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.head_dim", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.hidden_act", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.initializer_range", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.intermediate_size", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.max_position_embeddings", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.model_type", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.num_attention_heads", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.num_hidden_layers", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.num_key_value_heads", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.position_id_per_seconds", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.rms_norm_eps", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.rope_scaling.", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.rope_theta", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.sliding_window", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.spk_id.", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.spk_is_dialect.", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.text_hidden_size", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.text_vocab_size", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.use_cache", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.use_sliding_window", kTalkerKeys},
    AuxiliaryNamespace{"talker_config.vocab_size", kTalkerKeys},
    // The predictor's: transformers' generation defaults and bookkeeping
    // (the speech runner chooses its codes), all full-attention layers
    // (use_sliding_window, read), and training-only values.
    AuxiliaryNamespace{"talker_config.code_predictor_config.layer_types",
                       "every layer full attention unless use_sliding_window (read)"},
    AuxiliaryNamespace{"talker_config.code_predictor_config.max_window_layers",
                       "sliding-window layers, which use_sliding_window (read) disables"},
    AuxiliaryNamespace{"talker_config.code_predictor_config.max_position_embeddings",
                       "RoPE is computed per position, no table"},
    AuxiliaryNamespace{"talker_config.code_predictor_config.attention_dropout", "training only"},
    AuxiliaryNamespace{"talker_config.code_predictor_config.initializer_range", "training only"},
    AuxiliaryNamespace{"talker_config.code_predictor_config.use_cache",
                       "transformers generation cache default"},
    AuxiliaryNamespace{"talker_config.code_predictor_config.model_type",
                       "the predictor's transformers class"},
    AuxiliaryNamespace{"talker_config.code_predictor_config.bad_words_ids", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.begin_suppress_tokens", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.bos_token_id", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.decoder_start_token_id", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.diversity_penalty", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.do_sample", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.early_stopping", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.encoder_no_repeat_ngram_size",
                       kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.eos_token_id", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.exponential_decay_length_penalty",
                       kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.forced_bos_token_id", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.forced_eos_token_id", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.length_penalty", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.max_length", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.min_length", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.no_repeat_ngram_size", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.num_beam_groups", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.num_beams", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.num_return_sequences", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.output_attentions", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.output_hidden_states", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.output_scores", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.pad_token_id", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.remove_invalid_values", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.repetition_penalty", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.return_dict", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.return_dict_in_generate", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.sep_token_id", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.suppress_tokens", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.temperature", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.top_k", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.top_p", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config.typical_p", kGeneration},
    AuxiliaryNamespace{"talker_config.code_predictor_config._name_or_path", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.add_cross_attention", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.architectures", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.chunk_size_feed_forward", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.cross_attention_hidden_size",
                       kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.dtype", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.finetuning_task", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.id2label", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.id2label.", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.is_decoder", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.is_encoder_decoder", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.label2id", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.label2id.", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.prefix", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.problem_type", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.pruned_heads", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.task_specific_params", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.tf_legacy_loss", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.tie_encoder_decoder", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.tokenizer_class", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.torchscript", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.use_bfloat16", kBookkeeping},
    AuxiliaryNamespace{"talker_config.code_predictor_config.tie_word_embeddings",
                       "the heads are their own lm_head tensors, which the stage reads"},
    AuxiliaryNamespace{"speaker_encoder_config.",
                       "the Base checkpoints' speaker encoder, a component of its own"},
};
constexpr std::array<std::string_view, 2> kNulls{
    "talker_config.code_predictor_config.rope_scaling",
    "talker_config.code_predictor_config.sliding_window"};
// The talker's own tensors (the qwen3_tts mapping's), the last predictor
// table (code 15's row: only the talker's next frame row reads it) and
// the speaker encoder.
constexpr std::array<std::string_view, 1> kIgnoredTensors{
    "talker.code_predictor.model.codec_embedding.14.weight"};
constexpr std::array<std::string_view, 6> kIgnoredPrefixes{
    "talker.model.layers.",    "talker.model.norm.", "talker.model.text_embedding.",
    "talker.text_projection.", "talker.codec_head.", "speaker_encoder."};
const Mapping kMapping{.architecture = "qwen3_tts_predictor",
                       .source_architectures = kSourceArchitectures,
                       .version = 2,  // 2: per-frame attention (P6a-2e)
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "predictor",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kIgnoredTensors,
                       .null_semantics = kNulls,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};
}  // namespace
const Mapping& Qwen3TtsPredictorMapping() { return kMapping; }
}  // namespace llmp::spec::mappings
