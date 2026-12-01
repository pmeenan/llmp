// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Independent declarative StageRecipe and tensor-mapping specification for
// MiniMax-H3 (architecture topology, shapes and tensor names as data;
// incorporates no upstream code).

#include "spec/mappings/minimax_h3.h"

#include <array>
#include <cstdint>
#include <string_view>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::string_view kText = "text_encoder";
constexpr std::string_view kFlow = "transformer";
constexpr std::string_view kVae = "vae";
constexpr std::string_view kScheduler = "scheduler/scheduler_config.json";
constexpr std::string_view kAudioScheduler = "audio_scheduler/scheduler_config.json";

constexpr std::array<std::string_view, 1> kTextKinds{kImageTextKind};
constexpr std::array<std::string_view, 2> kFlowKinds{kImageFlowKind, kImageScheduleKind};
constexpr std::array<std::string_view, 1> kVaeKinds{kImageVaeKind};

constexpr std::array<std::string_view, 2> kTextArchitectures{"qwen3_vl",
                                                             "Qwen3VLForConditionalGeneration"};
constexpr std::array<std::string_view, 1> kFlowArchitectures{"MiniMaxH3Transformer3DModel"};
constexpr std::array<std::string_view, 1> kVaeArchitectures{"AutoencoderKLMiniMaxH3"};
constexpr std::array<std::string_view, 1> kSafetensorsContainer{"safetensors"};
constexpr std::array<std::string_view, 2> kIgnoredComponents{"audio_vae", "transformer_ref"};

using ex::B;
using ex::E;
using ex::I;
using ex::R;
using ex::S;
using ex::U;
using K = ExprKind;

constexpr RecipeValue F(std::string_view name) { return ex::V(name); }
constexpr RecipeParam P(std::string_view name, const RecipeValue& value,
                        std::string_view scalar = {}) {
  return {.name = name, .value = value, .request_scalar = scalar};
}
constexpr RecipeWeight W(std::string_view role, std::string_view tensor,
                         std::span<const RecipeValue> source_dims = {}) {
  return {.role = role, .tensor = tensor, .source_dims = source_dims};
}
constexpr RecipeRef Link(std::string_view name) {
  return {.kind = RecipeRefKind::kNamedValue, .name = name};
}
constexpr RecipeRef H(std::uint16_t port) {
  return {.kind = RecipeRefKind::kHostPort, .port = port};
}
constexpr RecipeRef StageInput() { return {.kind = RecipeRefKind::kStageInput}; }
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}

// ============================================================================
// 1. MiniMaxH3Transformer3DModel stage recipe
// ============================================================================
// Sequence layout: [1, seq_len, channels, 1] (height = sequence axis).
// StageInput:    video_rows        [1, N_video, 96, 1]      F32
// Host port 0:   audio_rows        [1, N_audio, 32, 1]      F32
// Host port 1:   text_embeds       [1, N_text, 5120, 1]     F32
// Host port 2:   timestep_sinusoid [1, N_t, 256, 1]         F32
// Host port 3:   adaln_indices     [1, seq_len, 1, 1]       I32 (tag * N_t + t_idx)
// Host port 4:   timestep_indices  [1, seq_len, 1, 1]       I32
// Host port 5:   rope_cos_sin      [1, seq_len, 192, 1]     F32 (cos[96], sin[96])
// Output:        [1, seq_len, 128, 1] F32 (ch 0..95 = video vel, ch 96..127 = audio vel)

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kFour = I(4);
constexpr auto kFive = I(5);
constexpr auto kSix = I(6);
constexpr auto kTwelve = I(12);
constexpr auto kEighteen = I(18);

constexpr auto kFlowWidth = F("image.flow_transformer.hidden_size");
constexpr auto kFlowHeads = F("image.flow_transformer.heads");
constexpr auto kFlowHeadDim = F("image.flow_transformer.head_dim");
constexpr auto kFlowAttnDim = E(K::kMultiply, kFlowHeads, kFlowHeadDim);
constexpr auto kFlowFfn = F("image.flow_transformer.ffn_dim");
constexpr auto kFlowTwoFfn = E(K::kMultiply, kTwo, kFlowFfn);
constexpr auto kFlowContext = F("image.flow_transformer.context");
constexpr auto kFlowInCh = F("image.flow_transformer.in_channels");
constexpr auto kFlowOutCh = F("image.flow_transformer.out_channels");
constexpr auto kFlowAudioCh = F("image.flow_transformer.audio_in_channels");
constexpr auto kFlowFreqDim = F("image.flow_transformer.timestep_dim");
constexpr auto kFlowTimeDim = F("image.flow_transformer.time_embed_dim");
constexpr auto kFlowBlocks = F("image.flow_transformer.blocks");
constexpr auto kFlowRefinerLayers = F("image.flow_transformer.refiner_layers");
constexpr auto kFlowEpsRaw = F("image.flow_transformer.eps");
constexpr auto kFlowEps = U(K::kFloat32, kFlowEpsRaw);
constexpr auto kFlowRopeAxes = F("image.flow_transformer.rope_axes");
constexpr auto kFlowRopeAxis0 = ex::At(kFlowRopeAxes, 0);
constexpr auto kFlowRopeAxis1 = ex::At(kFlowRopeAxes, 1);
constexpr auto kFlowRopeAxis2 = ex::At(kFlowRopeAxes, 2);
constexpr auto kFlowRopeAxis01 = E(K::kAdd, kFlowRopeAxis0, kFlowRopeAxis1);
constexpr auto kFlowRotaryDim = E(K::kAdd, kFlowRopeAxis01, kFlowRopeAxis2);

constexpr auto kTwoW = E(K::kMultiply, kTwo, kFlowWidth);
constexpr auto kThreeW = E(K::kMultiply, kThree, kFlowWidth);
constexpr auto kFourW = E(K::kMultiply, kFour, kFlowWidth);
constexpr auto kFiveW = E(K::kMultiply, kFive, kFlowWidth);
constexpr auto kSixW = E(K::kMultiply, kSix, kFlowWidth);
constexpr auto kTwelveW = E(K::kMultiply, kTwelve, kFlowWidth);
constexpr auto kEighteenW = E(K::kMultiply, kEighteen, kFlowWidth);

// Input projections
const std::array kProjInP{P("in_channels", kFlowInCh), P("out_channels", kFlowWidth),
                          P("bias", B(true))};
const std::array kProjInW{W("weight", "proj_in.weight"), W("bias", "proj_in.bias")};
const RecipeNode kProjIn{.name = "video.in",
                         .component_kind = "projection.spatial",
                         .params = kProjInP,
                         .weights = kProjInW,
                         .input = StageInput()};

const std::array kAudioInP{P("in_channels", kFlowAudioCh), P("out_channels", kFlowWidth),
                           P("bias", B(true))};
const std::array kAudioInW{W("weight", "audio_proj_in.weight"), W("bias", "audio_proj_in.bias")};
const RecipeNode kAudioIn{.name = "audio.in",
                          .component_kind = "projection.spatial",
                          .params = kAudioInP,
                          .weights = kAudioInW,
                          .input = H(0)};

const std::array kCtxInP{P("in_channels", kFlowContext), P("out_channels", kFlowWidth),
                         P("bias", B(true))};
const std::array kCtxInW{W("weight", "context_embedder.weight"),
                         W("bias", "context_embedder.bias")};
const RecipeNode kCtxIn{.name = "text.in",
                        .component_kind = "projection.spatial",
                        .params = kCtxInP,
                        .weights = kCtxInW,
                        .input = H(1)};

// Timestep embedder
const std::array kTime0P{P("in_channels", kFlowFreqDim), P("out_channels", kFlowWidth),
                         P("bias", B(true)), P("silu", B(true))};
const std::array kTime0W{W("weight", "time_embedder.linear_1.weight"),
                         W("bias", "time_embedder.linear_1.bias")};
const RecipeNode kTime0{.name = "time.0",
                        .component_kind = "projection.spatial",
                        .params = kTime0P,
                        .weights = kTime0W,
                        .input = H(2)};

const std::array kTime1P{P("in_channels", kFlowWidth), P("out_channels", kFlowTimeDim),
                         P("bias", B(true)), P("silu", B(false))};
const std::array kTime1W{W("weight", "time_embedder.linear_2.weight"),
                         W("bias", "time_embedder.linear_2.bias")};
const RecipeNode kTime1{.name = "time.1",
                        .component_kind = "projection.spatial",
                        .params = kTime1P,
                        .weights = kTime1W,
                        .input = Link("time.0")};

const std::array kSiluP{P("activation", S("silu"))};
const RecipeNode kTimeSilu{.name = "time.silu",
                           .component_kind = "activation.elementwise",
                           .params = kSiluP,
                           .input = Link("time.1")};

// Shared block parameter arrays
const std::array kRmsP{P("channels", kFlowWidth), P("eps", kFlowEps)};
const std::array kQkvP{P("in_channels", kFlowWidth), P("out_channels", kFlowAttnDim)};
const std::array kOutProjP{P("in_channels", kFlowAttnDim), P("out_channels", kFlowWidth)};
const std::array kHeadNormP{P("heads", kFlowHeads), P("head_dim", kFlowHeadDim),
                            P("eps", kFlowEps)};
const std::array kRopeTableP{P("heads", kFlowHeads), P("head_dim", kFlowHeadDim),
                             P("rotary_dim", kFlowRotaryDim)};
const std::array kAttnP{P("heads", kFlowHeads)};
const std::array kConcatSeqP{P("axis", kOne)};
const std::array kConcatChP{P("axis", kTwo)};
const std::array kFfnUpP{P("in_channels", kFlowWidth), P("out_channels", kFlowTwoFfn)};
const std::array kSwigluP{P("activation", S("silu"))};
const std::array kFfnDownP{P("in_channels", kFlowFfn), P("out_channels", kFlowWidth)};

// Token refiner block (2 plain pre-norm layers, no AdaLN, no RoPE)
const std::array kRefN1W{W("weight", "token_refiner.refiner_blocks.{layer}.norm1.weight")};
const std::array kRefQW{W("weight", "token_refiner.refiner_blocks.{layer}.attn.to_q.weight")};
const std::array kRefKW{W("weight", "token_refiner.refiner_blocks.{layer}.attn.to_k.weight")};
const std::array kRefVW{W("weight", "token_refiner.refiner_blocks.{layer}.attn.to_v.weight")};
const std::array kRefQNW{W("weight", "token_refiner.refiner_blocks.{layer}.attn.norm_q.weight")};
const std::array kRefKNW{W("weight", "token_refiner.refiner_blocks.{layer}.attn.norm_k.weight")};
const std::array kRefOW{W("weight", "token_refiner.refiner_blocks.{layer}.attn.to_out.0.weight")};
const std::array kRefN2W{W("weight", "token_refiner.refiner_blocks.{layer}.norm2.weight")};
const std::array kRefUpW{W("weight", "token_refiner.refiner_blocks.{layer}.ff.net.0.proj.weight")};
const std::array kRefDnW{W("weight", "token_refiner.refiner_blocks.{layer}.ff.net.2.weight")};

const RecipeNode kRefN1{.name = "ref.{layer}.n1",
                        .component_kind = "norm.rms",
                        .params = kRmsP,
                        .weights = kRefN1W,
                        .input = Link("ref.x")};
const RecipeNode kRefQ{.name = "ref.{layer}.q",
                       .component_kind = "projection.spatial",
                       .params = kQkvP,
                       .weights = kRefQW,
                       .input = Link("ref.{layer}.n1")};
const RecipeNode kRefK{.name = "ref.{layer}.k",
                       .component_kind = "projection.spatial",
                       .params = kQkvP,
                       .weights = kRefKW,
                       .input = Link("ref.{layer}.n1")};
const RecipeNode kRefV{.name = "ref.{layer}.v",
                       .component_kind = "projection.spatial",
                       .params = kQkvP,
                       .weights = kRefVW,
                       .input = Link("ref.{layer}.n1")};
const RecipeNode kRefQN{.name = "ref.{layer}.qn",
                        .component_kind = "norm.head",
                        .params = kHeadNormP,
                        .weights = kRefQNW,
                        .input = Link("ref.{layer}.q")};
const RecipeNode kRefKN{.name = "ref.{layer}.kn",
                        .component_kind = "norm.head",
                        .params = kHeadNormP,
                        .weights = kRefKNW,
                        .input = Link("ref.{layer}.k")};
const RecipeNode kRefQK{.name = "ref.{layer}.qk",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("ref.{layer}.qn"),
                        .auxiliary = Link("ref.{layer}.kn"),
                        .has_auxiliary = true};
const RecipeNode kRefQKV{.name = "ref.{layer}.qkv",
                         .component_kind = "concat.spatial",
                         .params = kConcatChP,
                         .input = Link("ref.{layer}.qk"),
                         .auxiliary = Link("ref.{layer}.v"),
                         .has_auxiliary = true};
const RecipeNode kRefAttn{.name = "ref.{layer}.attn",
                          .component_kind = "attention.spatial",
                          .params = kAttnP,
                          .input = Link("ref.{layer}.qkv")};
const RecipeNode kRefO{.name = "ref.{layer}.o",
                       .component_kind = "projection.spatial",
                       .params = kOutProjP,
                       .weights = kRefOW,
                       .input = Link("ref.{layer}.attn")};
const RecipeNode kRefR1{.name = "ref.{layer}.r1",
                        .component_kind = "residual.spatial",
                        .input = Link("ref.x"),
                        .auxiliary = Link("ref.{layer}.o"),
                        .has_auxiliary = true};
const RecipeNode kRefN2{.name = "ref.{layer}.n2",
                        .component_kind = "norm.rms",
                        .params = kRmsP,
                        .weights = kRefN2W,
                        .input = Link("ref.{layer}.r1")};
const RecipeNode kRefUp{.name = "ref.{layer}.up",
                        .component_kind = "projection.spatial",
                        .params = kFfnUpP,
                        .weights = kRefUpW,
                        .input = Link("ref.{layer}.n2")};
const RecipeNode kRefGlu{.name = "ref.{layer}.glu",
                         .component_kind = "glu.halves",
                         .params = kSwigluP,
                         .input = Link("ref.{layer}.up")};
const RecipeNode kRefDn{.name = "ref.{layer}.dn",
                        .component_kind = "projection.spatial",
                        .params = kFfnDownP,
                        .weights = kRefDnW,
                        .input = Link("ref.{layer}.glu")};
const RecipeNode kRefR2{.name = "ref.{layer}.r2",
                        .component_kind = "residual.spatial",
                        .input = Link("ref.{layer}.r1"),
                        .auxiliary = Link("ref.{layer}.dn"),
                        .has_auxiliary = true};

const std::array kRefBody{
    Node(kRefN1), Node(kRefQ),   Node(kRefK),    Node(kRefV),  Node(kRefQN), Node(kRefKN),
    Node(kRefQK), Node(kRefQKV), Node(kRefAttn), Node(kRefO),  Node(kRefR1), Node(kRefN2),
    Node(kRefUp), Node(kRefGlu), Node(kRefDn),   Node(kRefR2),
};
const RecipeRepeat kRefLoop{.index = "layer",
                            .count = kFlowRefinerLayers,
                            .body = kRefBody,
                            .input = Link("text.in"),
                            .input_name = "ref.x",
                            .body_yield = "ref.{layer}.r2",
                            .yield = "ref.out"};

const std::array kRefFinalNormW{W("weight", "token_refiner.final_norm.weight")};
const RecipeNode kRefFinalNorm{.name = "text.refined",
                               .component_kind = "norm.rms",
                               .params = kRmsP,
                               .weights = kRefFinalNormW,
                               .input = Link("ref.out")};

// Pack sequence: [text_refined | audio_in | video_in] along height (axis = 1).
const RecipeNode kPackTA{.name = "pack.ta",
                         .component_kind = "concat.spatial",
                         .params = kConcatSeqP,
                         .input = Link("text.refined"),
                         .auxiliary = Link("audio.in"),
                         .has_auxiliary = true};
const RecipeNode kPackTAV{.name = "pack.tav",
                          .component_kind = "concat.spatial",
                          .params = kConcatSeqP,
                          .input = Link("pack.ta"),
                          .auxiliary = Link("video.in"),
                          .has_auxiliary = true};

// 50 Transformer blocks with per-(timestep, modality) AdaLN + partial 3-axis RoPE
const std::array kAdalnProjP{P("in_channels", kFlowTimeDim), P("out_channels", kEighteenW),
                             P("bias", B(true))};
const std::array kSlMod0P{P("start", kZero), P("rows", kSixW), P("axis", kTwo)};
const std::array kSlMod1P{P("start", kSixW), P("rows", kSixW), P("axis", kTwo)};
const std::array kSlMod2P{P("start", kTwelveW), P("rows", kSixW), P("axis", kTwo)};
const std::array kSlC0P{P("start", kZero), P("rows", kFlowWidth), P("axis", kTwo)};
const std::array kSlC1P{P("start", kFlowWidth), P("rows", kFlowWidth), P("axis", kTwo)};
const std::array kSlC2P{P("start", kTwoW), P("rows", kFlowWidth), P("axis", kTwo)};
const std::array kSlC3P{P("start", kThreeW), P("rows", kFlowWidth), P("axis", kTwo)};
const std::array kSlC4P{P("start", kFourW), P("rows", kFlowWidth), P("axis", kTwo)};
const std::array kSlC5P{P("start", kFiveW), P("rows", kFlowWidth), P("axis", kTwo)};
const std::array kModScaleP{P("side", S("scale"))};

const std::array kBlkAdalnW{W("weight", "transformer_blocks.{layer}.adaln_proj.linear.weight"),
                            W("bias", "transformer_blocks.{layer}.adaln_proj.linear.bias")};
const std::array kBlkN1W{W("weight", "transformer_blocks.{layer}.norm1.weight")};
const std::array kBlkQW{W("weight", "transformer_blocks.{layer}.attn.to_q.weight")};
const std::array kBlkKW{W("weight", "transformer_blocks.{layer}.attn.to_k.weight")};
const std::array kBlkVW{W("weight", "transformer_blocks.{layer}.attn.to_v.weight")};
const std::array kBlkQNW{W("weight", "transformer_blocks.{layer}.attn.norm_q.weight")};
const std::array kBlkKNW{W("weight", "transformer_blocks.{layer}.attn.norm_k.weight")};
const std::array kBlkOW{W("weight", "transformer_blocks.{layer}.attn.to_out.0.weight")};
const std::array kBlkN2W{W("weight", "transformer_blocks.{layer}.norm2.weight")};
const std::array kBlkUpW{W("weight", "transformer_blocks.{layer}.ff.net.0.proj.weight")};
const std::array kBlkDnW{W("weight", "transformer_blocks.{layer}.ff.net.2.weight")};

const RecipeNode kBlkAdaln{.name = "b.{layer}.adaln",
                           .component_kind = "projection.spatial",
                           .params = kAdalnProjP,
                           .weights = kBlkAdalnW,
                           .input = Link("time.silu")};
// Split [1, N_t, 3 * 6 * W, 1] into 3 modality blocks along channels and stack
// along rows -> [1, 3 * N_t, 6 * W, 1] (row tag * N_t + t_idx).
const RecipeNode kBlkMod0{.name = "b.{layer}.m0",
                          .component_kind = "slice.spatial",
                          .params = kSlMod0P,
                          .input = Link("b.{layer}.adaln")};
const RecipeNode kBlkMod1{.name = "b.{layer}.m1",
                          .component_kind = "slice.spatial",
                          .params = kSlMod1P,
                          .input = Link("b.{layer}.adaln")};
const RecipeNode kBlkMod2{.name = "b.{layer}.m2",
                          .component_kind = "slice.spatial",
                          .params = kSlMod2P,
                          .input = Link("b.{layer}.adaln")};
const RecipeNode kBlkMod01{.name = "b.{layer}.m01",
                           .component_kind = "concat.spatial",
                           .params = kConcatSeqP,
                           .input = Link("b.{layer}.m0"),
                           .auxiliary = Link("b.{layer}.m1"),
                           .has_auxiliary = true};
const RecipeNode kBlkModTbl{.name = "b.{layer}.mtbl",
                            .component_kind = "concat.spatial",
                            .params = kConcatSeqP,
                            .input = Link("b.{layer}.m01"),
                            .auxiliary = Link("b.{layer}.m2"),
                            .has_auxiliary = true};
const RecipeNode kBlkModGather{.name = "b.{layer}.mod",
                               .component_kind = "gather.sequence",
                               .input = Link("b.{layer}.mtbl"),
                               .auxiliary = H(3),
                               .has_auxiliary = true};
const RecipeNode kBlkShiftMsa{.name = "b.{layer}.sh_msa",
                              .component_kind = "slice.spatial",
                              .params = kSlC0P,
                              .input = Link("b.{layer}.mod")};
const RecipeNode kBlkScaleMsa{.name = "b.{layer}.sc_msa",
                              .component_kind = "slice.spatial",
                              .params = kSlC1P,
                              .input = Link("b.{layer}.mod")};
const RecipeNode kBlkGateMsa{.name = "b.{layer}.gt_msa",
                             .component_kind = "slice.spatial",
                             .params = kSlC2P,
                             .input = Link("b.{layer}.mod")};
const RecipeNode kBlkShiftMlp{.name = "b.{layer}.sh_mlp",
                              .component_kind = "slice.spatial",
                              .params = kSlC3P,
                              .input = Link("b.{layer}.mod")};
const RecipeNode kBlkScaleMlp{.name = "b.{layer}.sc_mlp",
                              .component_kind = "slice.spatial",
                              .params = kSlC4P,
                              .input = Link("b.{layer}.mod")};
const RecipeNode kBlkGateMlp{.name = "b.{layer}.gt_mlp",
                             .component_kind = "slice.spatial",
                             .params = kSlC5P,
                             .input = Link("b.{layer}.mod")};

const RecipeNode kBlkN1{.name = "b.{layer}.n1",
                        .component_kind = "norm.rms",
                        .params = kRmsP,
                        .weights = kBlkN1W,
                        .input = Link("b.x")};
const RecipeNode kBlkN1Sc{.name = "b.{layer}.n1_sc",
                          .component_kind = "modulate.scale",
                          .params = kModScaleP,
                          .input = Link("b.{layer}.n1"),
                          .auxiliary = Link("b.{layer}.sc_msa"),
                          .has_auxiliary = true};
const RecipeNode kBlkN1Mod{.name = "b.{layer}.n1_mod",
                           .component_kind = "residual.spatial",
                           .input = Link("b.{layer}.n1_sc"),
                           .auxiliary = Link("b.{layer}.sh_msa"),
                           .has_auxiliary = true};
const RecipeNode kBlkQ{.name = "b.{layer}.q",
                       .component_kind = "projection.spatial",
                       .params = kQkvP,
                       .weights = kBlkQW,
                       .input = Link("b.{layer}.n1_mod")};
const RecipeNode kBlkK{.name = "b.{layer}.k",
                       .component_kind = "projection.spatial",
                       .params = kQkvP,
                       .weights = kBlkKW,
                       .input = Link("b.{layer}.n1_mod")};
const RecipeNode kBlkV{.name = "b.{layer}.v",
                       .component_kind = "projection.spatial",
                       .params = kQkvP,
                       .weights = kBlkVW,
                       .input = Link("b.{layer}.n1_mod")};
const RecipeNode kBlkQN{.name = "b.{layer}.qn",
                        .component_kind = "norm.head",
                        .params = kHeadNormP,
                        .weights = kBlkQNW,
                        .input = Link("b.{layer}.q")};
const RecipeNode kBlkKN{.name = "b.{layer}.kn",
                        .component_kind = "norm.head",
                        .params = kHeadNormP,
                        .weights = kBlkKNW,
                        .input = Link("b.{layer}.k")};
const RecipeNode kBlkQR{.name = "b.{layer}.qr",
                        .component_kind = "rope.table",
                        .params = kRopeTableP,
                        .input = Link("b.{layer}.qn"),
                        .auxiliary = H(5),
                        .has_auxiliary = true};
const RecipeNode kBlkKR{.name = "b.{layer}.kr",
                        .component_kind = "rope.table",
                        .params = kRopeTableP,
                        .input = Link("b.{layer}.kn"),
                        .auxiliary = H(5),
                        .has_auxiliary = true};
const RecipeNode kBlkQK{.name = "b.{layer}.qk",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("b.{layer}.qr"),
                        .auxiliary = Link("b.{layer}.kr"),
                        .has_auxiliary = true};
const RecipeNode kBlkQKV{.name = "b.{layer}.qkv",
                         .component_kind = "concat.spatial",
                         .params = kConcatChP,
                         .input = Link("b.{layer}.qk"),
                         .auxiliary = Link("b.{layer}.v"),
                         .has_auxiliary = true};
const RecipeNode kBlkAttn{.name = "b.{layer}.attn",
                          .component_kind = "attention.spatial",
                          .params = kAttnP,
                          .input = Link("b.{layer}.qkv")};
const RecipeNode kBlkO{.name = "b.{layer}.o",
                       .component_kind = "projection.spatial",
                       .params = kOutProjP,
                       .weights = kBlkOW,
                       .input = Link("b.{layer}.attn")};
const RecipeNode kBlkOG{.name = "b.{layer}.og",
                        .component_kind = "mul.spatial",
                        .input = Link("b.{layer}.o"),
                        .auxiliary = Link("b.{layer}.gt_msa"),
                        .has_auxiliary = true};
const RecipeNode kBlkR1{.name = "b.{layer}.r1",
                        .component_kind = "residual.spatial",
                        .input = Link("b.x"),
                        .auxiliary = Link("b.{layer}.og"),
                        .has_auxiliary = true};

const RecipeNode kBlkN2{.name = "b.{layer}.n2",
                        .component_kind = "norm.rms",
                        .params = kRmsP,
                        .weights = kBlkN2W,
                        .input = Link("b.{layer}.r1")};
const RecipeNode kBlkN2Sc{.name = "b.{layer}.n2_sc",
                          .component_kind = "modulate.scale",
                          .params = kModScaleP,
                          .input = Link("b.{layer}.n2"),
                          .auxiliary = Link("b.{layer}.sc_mlp"),
                          .has_auxiliary = true};
const RecipeNode kBlkN2Mod{.name = "b.{layer}.n2_mod",
                           .component_kind = "residual.spatial",
                           .input = Link("b.{layer}.n2_sc"),
                           .auxiliary = Link("b.{layer}.sh_mlp"),
                           .has_auxiliary = true};
const RecipeNode kBlkUp{.name = "b.{layer}.up",
                        .component_kind = "projection.spatial",
                        .params = kFfnUpP,
                        .weights = kBlkUpW,
                        .input = Link("b.{layer}.n2_mod")};
const RecipeNode kBlkGlu{.name = "b.{layer}.glu",
                         .component_kind = "glu.halves",
                         .params = kSwigluP,
                         .input = Link("b.{layer}.up")};
const RecipeNode kBlkDn{.name = "b.{layer}.dn",
                        .component_kind = "projection.spatial",
                        .params = kFfnDownP,
                        .weights = kBlkDnW,
                        .input = Link("b.{layer}.glu")};
const RecipeNode kBlkDnG{.name = "b.{layer}.dng",
                         .component_kind = "mul.spatial",
                         .input = Link("b.{layer}.dn"),
                         .auxiliary = Link("b.{layer}.gt_mlp"),
                         .has_auxiliary = true};
const RecipeNode kBlkR2{.name = "b.{layer}.r2",
                        .component_kind = "residual.spatial",
                        .input = Link("b.{layer}.r1"),
                        .auxiliary = Link("b.{layer}.dng"),
                        .has_auxiliary = true};

const std::array kBlkBody{
    Node(kBlkAdaln),    Node(kBlkMod0),    Node(kBlkMod1),      Node(kBlkMod2),
    Node(kBlkMod01),    Node(kBlkModTbl),  Node(kBlkModGather), Node(kBlkShiftMsa),
    Node(kBlkScaleMsa), Node(kBlkGateMsa), Node(kBlkShiftMlp),  Node(kBlkScaleMlp),
    Node(kBlkGateMlp),  Node(kBlkN1),      Node(kBlkN1Sc),      Node(kBlkN1Mod),
    Node(kBlkQ),        Node(kBlkK),       Node(kBlkV),         Node(kBlkQN),
    Node(kBlkKN),       Node(kBlkQR),      Node(kBlkKR),        Node(kBlkQK),
    Node(kBlkQKV),      Node(kBlkAttn),    Node(kBlkO),         Node(kBlkOG),
    Node(kBlkR1),       Node(kBlkN2),      Node(kBlkN2Sc),      Node(kBlkN2Mod),
    Node(kBlkUp),       Node(kBlkGlu),     Node(kBlkDn),        Node(kBlkDnG),
    Node(kBlkR2),
};
const RecipeRepeat kBlkLoop{.index = "layer",
                            .count = kFlowBlocks,
                            .body = kBlkBody,
                            .input = Link("pack.tav"),
                            .input_name = "b.x",
                            .body_yield = "b.{layer}.r2",
                            .yield = "b.out"};

// Output norm + video & audio velocity heads
const std::array kNormOutLinP{P("in_channels", kFlowTimeDim), P("out_channels", kTwoW),
                              P("bias", B(true))};
const std::array kNormOutLinW{W("weight", "norm_out.linear.weight"),
                              W("bias", "norm_out.linear.bias")};
const std::array kNormOutW{W("weight", "norm_out.norm.weight")};
const RecipeNode kNormOutLin{.name = "out.mod_lin",
                             .component_kind = "projection.spatial",
                             .params = kNormOutLinP,
                             .weights = kNormOutLinW,
                             .input = Link("time.silu")};
const RecipeNode kNormOutGather{.name = "out.mod",
                                .component_kind = "gather.sequence",
                                .input = Link("out.mod_lin"),
                                .auxiliary = H(4),
                                .has_auxiliary = true};
const RecipeNode kOutShift{.name = "out.shift",
                           .component_kind = "slice.spatial",
                           .params = kSlC0P,
                           .input = Link("out.mod")};
const RecipeNode kOutScale{.name = "out.scale",
                           .component_kind = "slice.spatial",
                           .params = kSlC1P,
                           .input = Link("out.mod")};
const RecipeNode kNormOut{.name = "out.norm",
                          .component_kind = "norm.rms",
                          .params = kRmsP,
                          .weights = kNormOutW,
                          .input = Link("b.out")};
const RecipeNode kNormOutSc{.name = "out.norm_sc",
                            .component_kind = "modulate.scale",
                            .params = kModScaleP,
                            .input = Link("out.norm"),
                            .auxiliary = Link("out.scale"),
                            .has_auxiliary = true};
const RecipeNode kNormOutMod{.name = "out.norm_mod",
                             .component_kind = "residual.spatial",
                             .input = Link("out.norm_sc"),
                             .auxiliary = Link("out.shift"),
                             .has_auxiliary = true};

const std::array kProjOutP{P("in_channels", kFlowWidth), P("out_channels", kFlowOutCh),
                           P("bias", B(true))};
const std::array kProjOutW{W("weight", "proj_out.weight"), W("bias", "proj_out.bias")};
const RecipeNode kProjOut{.name = "video.out",
                          .component_kind = "projection.spatial",
                          .params = kProjOutP,
                          .weights = kProjOutW,
                          .input = Link("out.norm_mod")};

const std::array kAudioOutP{P("in_channels", kFlowWidth), P("out_channels", kFlowAudioCh),
                            P("bias", B(true))};
const std::array kAudioOutW{W("weight", "audio_proj_out.weight"), W("bias", "audio_proj_out.bias")};
const RecipeNode kAudioOut{.name = "audio.out",
                           .component_kind = "projection.spatial",
                           .params = kAudioOutP,
                           .weights = kAudioOutW,
                           .input = Link("out.norm_mod")};

const RecipeNode kJointOut{.name = "joint.out",
                           .component_kind = "concat.spatial",
                           .params = kConcatChP,
                           .input = Link("video.out"),
                           .auxiliary = Link("audio.out"),
                           .has_auxiliary = true};

const std::array kFlowSteps{
    Node(kProjIn),
    Node(kAudioIn),
    Node(kCtxIn),
    Node(kTime0),
    Node(kTime1),
    Node(kTimeSilu),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kRefLoop},
    Node(kRefFinalNorm),
    Node(kPackTA),
    Node(kPackTAV),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlkLoop},
    Node(kNormOutLin),
    Node(kNormOutGather),
    Node(kOutShift),
    Node(kOutScale),
    Node(kNormOut),
    Node(kNormOutSc),
    Node(kNormOutMod),
    Node(kProjOut),
    Node(kAudioOut),
    Node(kJointOut),
};

constexpr auto kFlowTwoRotary = E(K::kMultiply, kTwo, kFlowRotaryDim);
constexpr auto kFlowJointOutCh = E(K::kAdd, kFlowOutCh, kFlowAudioCh);

const RecipeSpatialOperand kFlowPrimary{
    .shape = {.width = kOne, .height = kOne, .channels = kFlowInCh, .images = kOne}};
const std::array kFlowHostPorts{
    // 0: audio_rows [1, N_audio, 32, 1]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kFlowAudioCh, .images = kOne}},
    // 1: text_embeds [1, N_text, 5120, 1]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kFlowContext, .images = kOne}},
    // 2: timestep_sinusoid [1, N_t, 256, 1]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kTwo, .channels = kFlowFreqDim, .images = kOne}},
    // 3: adaln_indices [1, seq_len, 1, 1] I32
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kThree, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    // 4: timestep_indices [1, seq_len, 1, 1] I32
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kThree, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    // 5: rope_cos_sin [1, seq_len, 192, 1] F32
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kThree, .channels = kFlowTwoRotary, .images = kOne}},
};
const std::array kFlowExports{Link("joint.out")};
const std::array kFlowOutputs{RecipeSpatialShape{
    .width = kOne, .height = kThree, .channels = kFlowJointOutCh, .images = kOne}};

constexpr std::array<std::int64_t, 3> kFlowPatchSize{1, 2, 2};
constexpr std::array kFlowChecks{
    RecipeCheck{.key = "patch_size", .kind = RecipeCheck::Kind::kInts, .ints = kFlowPatchSize},
};
const StageRecipe kFlowRecipe{.name = "denoiser",
                              .role = StageRole::kDenoiser,
                              .stream_width = kFlowWidth,
                              .primary_input = kFlowPrimary,
                              .host_ports = kFlowHostPorts,
                              .steps = kFlowSteps,
                              .exports = kFlowExports,
                              .expected_outputs = kFlowOutputs,
                              .checks = kFlowChecks};

// ============================================================================
// 2. AutoencoderKLMiniMaxH3 ViT3D Decoder stage recipe
// ============================================================================
// StageInput (port 0): z_tile        [1, N_patches, 24, 1]     F32
// Host port 1:         cls_zero      [1, 1, 2048, 1]           F32
// Host port 2:         rope_cos_sin  [1, N_patches + 5, 96, 1] F32 (cos[48], sin[48])
// Output:              [1, N_patches + 5, 3072, 1] F32

constexpr auto kVaeZ = F("image.vae_decoder.z_dim");
constexpr auto kVaeOutCh = F("image.vae_decoder.out_channels");
constexpr auto kVaeSpatial = F("image.vae_decoder.spatial_factor");
constexpr auto kVaeTemporal = F("image.vae_decoder.temporal_factor");
constexpr auto kVaeLayers = F("image.vae_decoder.decoder_num_layers");
constexpr auto kVaeHeads = F("image.vae_decoder.decoder_num_heads");
constexpr auto kVaeHeadDim = F("image.vae_decoder.decoder_head_dim");
constexpr auto kVaeDim = E(K::kMultiply, kVaeHeads, kVaeHeadDim);
constexpr auto kVaeReg = F("image.vae_decoder.decoder_register_tokens");
constexpr auto kVaeFfnMult = F("image.vae_decoder.decoder_ffn_mult");
constexpr auto kVaeFfn = E(K::kMultiply, kVaeDim, kVaeFfnMult);
constexpr auto kVaeTwoFfn = E(K::kMultiply, kTwo, kVaeFfn);
constexpr auto kVaeEpsRaw = F("image.vae_decoder.decoder_norm_eps");
constexpr auto kVaeEps = U(K::kFloat32, kVaeEpsRaw);
constexpr auto kVaeOutTemp = E(K::kMultiply, kVaeOutCh, kVaeTemporal);
constexpr auto kVaeSpatialSq = E(K::kMultiply, kVaeSpatial, kVaeSpatial);
constexpr auto kVaePatchDim = E(K::kMultiply, kVaeOutTemp, kVaeSpatialSq);
// 64 * 0.75 = 48 (expressed as integer 3 * head_dim / 4).
constexpr auto kVaeThreeHead = E(K::kMultiply, kThree, kVaeHeadDim);
constexpr auto kVaeRotaryDim = E(K::kDivideExact, kVaeThreeHead, kFour);

const std::array kPostQuantP{P("in_channels", kVaeZ), P("out_channels", kVaeZ), P("kernel", kOne),
                             P("padding", kZero), P("temporal_kernel", kOne)};
const std::array kPostQuantDims{kVaeZ, kVaeZ, kOne, kOne, kOne};
const std::array kPostQuantW{W("kernel", "post_quant_conv.weight", kPostQuantDims),
                             W("bias", "post_quant_conv.bias")};
const RecipeNode kVaePostQuant{.name = "vae.post_quant",
                               .component_kind = "conv.spatial",
                               .params = kPostQuantP,
                               .weights = kPostQuantW,
                               .input = StageInput()};

const std::array kVaeProjInP{P("in_channels", kVaeZ), P("out_channels", kVaeDim),
                             P("bias", B(true))};
const std::array kVaeProjInW{W("weight", "decoder.proj_in.weight"),
                             W("bias", "decoder.proj_in.bias")};
const RecipeNode kVaeProjIn{.name = "vae.proj_in",
                            .component_kind = "projection.spatial",
                            .params = kVaeProjInP,
                            .weights = kVaeProjInW,
                            .input = Link("vae.post_quant")};

const std::array kVaeRegP{P("channels", kVaeDim), P("mode", S("append")), P("count", kVaeReg)};
const std::array kVaeRegDims{kOne, kVaeReg, kVaeDim};
const std::array kVaeRegW{W("token", "decoder.register_tokens", kVaeRegDims)};
const RecipeNode kVaeAddReg{.name = "vae.add_reg",
                            .component_kind = "token.spatial",
                            .params = kVaeRegP,
                            .weights = kVaeRegW,
                            .input = Link("vae.proj_in")};

const RecipeNode kVaeAddCls{.name = "vae.add_cls",
                            .component_kind = "concat.spatial",
                            .params = kConcatSeqP,
                            .input = Link("vae.add_reg"),
                            .auxiliary = H(0),
                            .has_auxiliary = true};

const std::array kVaeRmsP{P("channels", kVaeDim), P("eps", kVaeEps)};
const std::array kVaeLinP{P("in_channels", kVaeDim), P("out_channels", kVaeDim),
                          P("bias", B(true))};
const std::array kVaeHeadNormP{P("heads", kVaeHeads), P("head_dim", kVaeHeadDim), P("eps", kVaeEps),
                               P("weightless", B(true))};
const std::array kVaeRopeP{P("heads", kVaeHeads), P("head_dim", kVaeHeadDim),
                           P("rotary_dim", kVaeRotaryDim)};
const std::array kVaeAttnP{P("heads", kVaeHeads)};
const std::array kVaeScaleP{P("channels", kVaeDim)};
const std::array kVaeUpP{P("in_channels", kVaeDim), P("out_channels", kVaeTwoFfn),
                         P("bias", B(true))};
const std::array kVaeDnP{P("in_channels", kVaeFfn), P("out_channels", kVaeDim), P("bias", B(true))};

const std::array kVaeN1W{W("weight", "decoder.transformer_blocks.{layer}.norm1.weight")};
const std::array kVaeQW{W("weight", "decoder.transformer_blocks.{layer}.attn.to_q.weight"),
                        W("bias", "decoder.transformer_blocks.{layer}.attn.to_q.bias")};
const std::array kVaeKW{W("weight", "decoder.transformer_blocks.{layer}.attn.to_k.weight"),
                        W("bias", "decoder.transformer_blocks.{layer}.attn.to_k.bias")};
const std::array kVaeVW{W("weight", "decoder.transformer_blocks.{layer}.attn.to_v.weight"),
                        W("bias", "decoder.transformer_blocks.{layer}.attn.to_v.bias")};
const std::array kVaeOW{W("weight", "decoder.transformer_blocks.{layer}.attn.to_out.0.weight"),
                        W("bias", "decoder.transformer_blocks.{layer}.attn.to_out.0.bias")};
const std::array kVaeSc1W{W("scale", "decoder.transformer_blocks.{layer}.scale1")};
const std::array kVaeN2W{W("weight", "decoder.transformer_blocks.{layer}.norm2.weight")};
const std::array kVaeUpW{W("weight", "decoder.transformer_blocks.{layer}.ff.net.0.proj.weight"),
                         W("bias", "decoder.transformer_blocks.{layer}.ff.net.0.proj.bias")};
const std::array kVaeDnW{W("weight", "decoder.transformer_blocks.{layer}.ff.net.2.weight"),
                         W("bias", "decoder.transformer_blocks.{layer}.ff.net.2.bias")};
const std::array kVaeSc2W{W("scale", "decoder.transformer_blocks.{layer}.scale2")};

const RecipeNode kVaeN1{.name = "v.{layer}.n1",
                        .component_kind = "norm.rms",
                        .params = kVaeRmsP,
                        .weights = kVaeN1W,
                        .input = Link("v.x")};
const RecipeNode kVaeQ{.name = "v.{layer}.q",
                       .component_kind = "projection.spatial",
                       .params = kVaeLinP,
                       .weights = kVaeQW,
                       .input = Link("v.{layer}.n1")};
const RecipeNode kVaeK{.name = "v.{layer}.k",
                       .component_kind = "projection.spatial",
                       .params = kVaeLinP,
                       .weights = kVaeKW,
                       .input = Link("v.{layer}.n1")};
const RecipeNode kVaeV{.name = "v.{layer}.v",
                       .component_kind = "projection.spatial",
                       .params = kVaeLinP,
                       .weights = kVaeVW,
                       .input = Link("v.{layer}.n1")};
const RecipeNode kVaeQN{.name = "v.{layer}.qn",
                        .component_kind = "norm.head",
                        .params = kVaeHeadNormP,
                        .input = Link("v.{layer}.q")};
const RecipeNode kVaeKN{.name = "v.{layer}.kn",
                        .component_kind = "norm.head",
                        .params = kVaeHeadNormP,
                        .input = Link("v.{layer}.k")};
const RecipeNode kVaeQR{.name = "v.{layer}.qr",
                        .component_kind = "rope.table",
                        .params = kVaeRopeP,
                        .input = Link("v.{layer}.qn"),
                        .auxiliary = H(1),
                        .has_auxiliary = true};
const RecipeNode kVaeKR{.name = "v.{layer}.kr",
                        .component_kind = "rope.table",
                        .params = kVaeRopeP,
                        .input = Link("v.{layer}.kn"),
                        .auxiliary = H(1),
                        .has_auxiliary = true};
const RecipeNode kVaeQK{.name = "v.{layer}.qk",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("v.{layer}.qr"),
                        .auxiliary = Link("v.{layer}.kr"),
                        .has_auxiliary = true};
const RecipeNode kVaeQKV{.name = "v.{layer}.qkv",
                         .component_kind = "concat.spatial",
                         .params = kConcatChP,
                         .input = Link("v.{layer}.qk"),
                         .auxiliary = Link("v.{layer}.v"),
                         .has_auxiliary = true};
const RecipeNode kVaeAttn{.name = "v.{layer}.attn",
                          .component_kind = "attention.spatial",
                          .params = kVaeAttnP,
                          .input = Link("v.{layer}.qkv")};
const RecipeNode kVaeO{.name = "v.{layer}.o",
                       .component_kind = "projection.spatial",
                       .params = kVaeLinP,
                       .weights = kVaeOW,
                       .input = Link("v.{layer}.attn")};
const RecipeNode kVaeOS{.name = "v.{layer}.os",
                        .component_kind = "scale.channel",
                        .params = kVaeScaleP,
                        .weights = kVaeSc1W,
                        .input = Link("v.{layer}.o")};
const RecipeNode kVaeR1{.name = "v.{layer}.r1",
                        .component_kind = "residual.spatial",
                        .input = Link("v.x"),
                        .auxiliary = Link("v.{layer}.os"),
                        .has_auxiliary = true};

const RecipeNode kVaeN2{.name = "v.{layer}.n2",
                        .component_kind = "norm.rms",
                        .params = kVaeRmsP,
                        .weights = kVaeN2W,
                        .input = Link("v.{layer}.r1")};
const RecipeNode kVaeUp{.name = "v.{layer}.up",
                        .component_kind = "projection.spatial",
                        .params = kVaeUpP,
                        .weights = kVaeUpW,
                        .input = Link("v.{layer}.n2")};
const RecipeNode kVaeGlu{.name = "v.{layer}.glu",
                         .component_kind = "glu.halves",
                         .params = kSwigluP,
                         .input = Link("v.{layer}.up")};
const RecipeNode kVaeDn{.name = "v.{layer}.dn",
                        .component_kind = "projection.spatial",
                        .params = kVaeDnP,
                        .weights = kVaeDnW,
                        .input = Link("v.{layer}.glu")};
const RecipeNode kVaeDnS{.name = "v.{layer}.dns",
                         .component_kind = "scale.channel",
                         .params = kVaeScaleP,
                         .weights = kVaeSc2W,
                         .input = Link("v.{layer}.dn")};
const RecipeNode kVaeR2{.name = "v.{layer}.r2",
                        .component_kind = "residual.spatial",
                        .input = Link("v.{layer}.r1"),
                        .auxiliary = Link("v.{layer}.dns"),
                        .has_auxiliary = true};

const std::array kVaeBody{
    Node(kVaeN1),   Node(kVaeQ),   Node(kVaeK),  Node(kVaeV),   Node(kVaeQN),
    Node(kVaeKN),   Node(kVaeQR),  Node(kVaeKR), Node(kVaeQK),  Node(kVaeQKV),
    Node(kVaeAttn), Node(kVaeO),   Node(kVaeOS), Node(kVaeR1),  Node(kVaeN2),
    Node(kVaeUp),   Node(kVaeGlu), Node(kVaeDn), Node(kVaeDnS), Node(kVaeR2),
};
const RecipeRepeat kVaeLoop{.index = "layer",
                            .count = kVaeLayers,
                            .body = kVaeBody,
                            .input = Link("vae.add_cls"),
                            .input_name = "v.x",
                            .body_yield = "v.{layer}.r2",
                            .yield = "v.out"};

const std::array kVaeNormOutP{P("width", kVaeDim), P("eps", kVaeEps), P("planes", B(true))};
const std::array kVaeNormOutW{W("bias", "decoder.norm_out.bias"),
                              W("weight", "decoder.norm_out.weight")};
const RecipeNode kVaeNormOut{.name = "vae.norm_out",
                             .component_kind = "norm.layer",
                             .params = kVaeNormOutP,
                             .weights = kVaeNormOutW,
                             .input = Link("v.out")};

const std::array kVaeProjOutP{P("in_channels", kVaeDim), P("out_channels", kVaePatchDim),
                              P("bias", B(true))};
const std::array kVaeProjOutW{W("weight", "decoder.proj_out.weight"),
                              W("bias", "decoder.proj_out.bias")};
const RecipeNode kVaeProjOut{.name = "vae.proj_out",
                             .component_kind = "projection.spatial",
                             .params = kVaeProjOutP,
                             .weights = kVaeProjOutW,
                             .input = Link("vae.norm_out")};

const std::array kVaeSteps{
    Node(kVaePostQuant),
    Node(kVaeProjIn),
    Node(kVaeAddReg),
    Node(kVaeAddCls),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoop},
    Node(kVaeNormOut),
    Node(kVaeProjOut),
};

constexpr auto kVaeTwoRotary = E(K::kMultiply, kTwo, kVaeRotaryDim);
constexpr auto kVaeCheckSeq = E(K::kAdd, kTwo, kVaeReg);

const RecipeSpatialOperand kVaePrimary{
    .shape = {.width = kOne, .height = kOne, .channels = kVaeZ, .images = kOne}};
const std::array kVaeHostPorts{
    // 0: cls_zero [1, 1, 2048, 1]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kVaeDim, .images = kOne}},
    // 1: rope_cos_sin [1, N_patches + register_tokens + 1, 96, 1]
    RecipeSpatialOperand{.shape = {.width = kOne,
                                   .height = kVaeCheckSeq,
                                   .channels = kVaeTwoRotary,
                                   .images = kOne}},
};
const std::array kVaeExports{Link("vae.proj_out")};
const std::array kVaeOutputs{RecipeSpatialShape{
    .width = kOne, .height = kVaeCheckSeq, .channels = kVaePatchDim, .images = kOne}};

constexpr std::array kVaeChecks{
    RecipeCheck{.key = "in_channels", .kind = RecipeCheck::Kind::kInt, .integer = 3},
    RecipeCheck{
        .key = "spatial_downsample_factors", .kind = RecipeCheck::Kind::kIntProduct, .integer = 16},
    RecipeCheck{
        .key = "temporal_downsample_factors", .kind = RecipeCheck::Kind::kIntProduct, .integer = 4},
};
const StageRecipe kVaeRecipe{.name = "vae",
                             .role = StageRole::kVae,
                             .stream_width = kVaeZ,
                             .primary_input = kVaePrimary,
                             .host_ports = kVaeHostPorts,
                             .steps = kVaeSteps,
                             .exports = kVaeExports,
                             .expected_outputs = kVaeOutputs,
                             .checks = kVaeChecks};

// ============================================================================
// 2b. AutoencoderKLMiniMaxH3 Causal3D CNN Encoder stage recipe (single-frame)
// ============================================================================
// StageInput: [W, H, 3, 1] F32 (ImageNet-normalized RGB, W/H multiples of 32)
// Output:     [W/16, H/16, 48, 1] F32 (quant_conv moments: mean[24], logvar[24])
// Causal 3D conv with temporal_padding=2 on a 1-frame input reads only the last
// temporal tap of each 5-D [out, in, 3, 3, 3] kernel; spatial padding is
// reflect (symmetric 1 for resnets/conv_in/conv_out, asymmetric bottom/right 1
// for stride-2 downsamplers).

constexpr auto kThirtyTwo = I(32);
constexpr auto kEncInCh = F("in_channels");
constexpr auto kEncLatentCh = F("latent_channels");
constexpr auto kEncTwoLatentCh = E(K::kMultiply, kTwo, kEncLatentCh);
constexpr auto kEncBlockOut = F("block_out_channels");
constexpr auto kEncLayersPerBlock = F("layers_per_block");
constexpr auto kEncSpatialFactors = F("spatial_downsample_factors");
constexpr auto kEncNormGroups = F("norm_num_groups");
constexpr auto kEncNormEpsRaw = F("norm_eps");
constexpr auto kEncNormEps = U(K::kFloat32, kEncNormEpsRaw);
constexpr auto kEncLevels = ex::Size(kEncBlockOut);
constexpr auto kEncFirstCh = ex::At(kEncBlockOut, 0);
constexpr auto kEncLastCh = ex::AtBack(kEncBlockOut, 0);

constexpr auto kEncLevel = ex::Idx("level");
constexpr auto kEncResIdx = ex::Idx("residual");
constexpr auto kEncLevelZero = E(K::kEqual, kEncLevel, kZero);
constexpr auto kEncPrevCh = ex::At(kEncBlockOut, "level", -1);
constexpr auto kEncCin = ex::Select(kEncLevelZero, kEncFirstCh, kEncPrevCh);
constexpr auto kEncCout = ex::At(kEncBlockOut, "level");
constexpr auto kEncFirstRes = E(K::kEqual, kEncResIdx, kZero);
constexpr auto kEncResCin = ex::Select(kEncFirstRes, kEncCin, kEncCout);
constexpr auto kEncCinEqCout = E(K::kEqual, kEncCin, kEncCout);
constexpr auto kEncCinDiffers = U(K::kNot, kEncCinEqCout);
constexpr auto kEncNeedsShortcut = E(K::kAnd, kEncFirstRes, kEncCinDiffers);
constexpr auto kEncSpatialFactor = ex::At(kEncSpatialFactors, "level");
constexpr auto kEncHasDown = E(K::kEqual, kEncSpatialFactor, kTwo);

// conv_in: 3 -> 128, 3x3x3 causal, reflect pad 1
const std::array kEncConvInP{P("in_channels", kEncInCh),   P("out_channels", kEncFirstCh),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("reflect", B(true))};
const std::array kEncConvInDims{kEncFirstCh, kEncInCh, kThree, kThree, kThree};
const std::array kEncConvInW{W("kernel", "encoder.conv_in.weight", kEncConvInDims),
                             W("bias", "encoder.conv_in.bias")};
const RecipeNode kEncConvIn{.name = "enc.conv_in",
                            .component_kind = "conv.spatial",
                            .params = kEncConvInP,
                            .weights = kEncConvInW,
                            .input = StageInput()};

// Resnet shortcut (1x1x1 conv when residual == 0 and in_channels != out_channels)
const std::array kEncShortP{P("in_channels", kEncCin), P("out_channels", kEncCout),
                            P("kernel", kOne), P("padding", kZero), P("temporal_kernel", kOne)};
const std::array kEncShortDims{kEncCout, kEncCin, kOne, kOne, kOne};
const std::array kEncShortW{
    W("kernel", "encoder.down_blocks.{level}.resnets.{residual}.conv_shortcut.weight",
      kEncShortDims),
    W("bias", "encoder.down_blocks.{level}.resnets.{residual}.conv_shortcut.bias")};
const RecipeNode kEncShort{.name = "enc.down.{level}.{residual}.shortcut",
                           .component_kind = "conv.spatial",
                           .params = kEncShortP,
                           .weights = kEncShortW,
                           .input = Link("enc.down.{level}.{residual}.source"),
                           .group = RecipeGroupKind::kLayer,
                           .group_index = kEncLevel};
const std::array kEncShortSteps{Node(kEncShort)};
const RecipeIf kEncShortIf{.condition = kEncNeedsShortcut,
                           .then_steps = kEncShortSteps,
                           .input = Link("enc.down.{level}.{residual}.stream"),
                           .then_yield = "enc.down.{level}.{residual}.shortcut",
                           .else_yield = "enc.down.{level}.{residual}.source",
                           .yield = "enc.down.{level}.{residual}.skip",
                           .input_name = "enc.down.{level}.{residual}.source"};

// Resnet body: norm1+silu -> conv1 -> norm2+silu -> conv2 -> residual add
const std::array kEncN1P{P("channels", kEncResCin), P("groups", kEncNormGroups),
                         P("eps", kEncNormEps), P("silu", B(true))};
const std::array kEncN1W{W("weight", "encoder.down_blocks.{level}.resnets.{residual}.norm1.weight"),
                         W("bias", "encoder.down_blocks.{level}.resnets.{residual}.norm1.bias")};
const RecipeNode kEncN1{.name = "enc.down.{level}.{residual}.norm1",
                        .component_kind = "norm.group",
                        .params = kEncN1P,
                        .weights = kEncN1W,
                        .input = Link("enc.down.{level}.{residual}.stream"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = kEncLevel};

const std::array kEncC1P{P("in_channels", kEncResCin), P("out_channels", kEncCout),
                         P("kernel", kThree),          P("padding", kOne),
                         P("temporal_kernel", kThree), P("reflect", B(true))};
const std::array kEncC1Dims{kEncCout, kEncResCin, kThree, kThree, kThree};
const std::array kEncC1W{
    W("kernel", "encoder.down_blocks.{level}.resnets.{residual}.conv1.weight", kEncC1Dims),
    W("bias", "encoder.down_blocks.{level}.resnets.{residual}.conv1.bias")};
const RecipeNode kEncC1{.name = "enc.down.{level}.{residual}.conv1",
                        .component_kind = "conv.spatial",
                        .params = kEncC1P,
                        .weights = kEncC1W,
                        .input = Link("enc.down.{level}.{residual}.norm1"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = kEncLevel};

const std::array kEncN2P{P("channels", kEncCout), P("groups", kEncNormGroups),
                         P("eps", kEncNormEps), P("silu", B(true))};
const std::array kEncN2W{W("weight", "encoder.down_blocks.{level}.resnets.{residual}.norm2.weight"),
                         W("bias", "encoder.down_blocks.{level}.resnets.{residual}.norm2.bias")};
const RecipeNode kEncN2{.name = "enc.down.{level}.{residual}.norm2",
                        .component_kind = "norm.group",
                        .params = kEncN2P,
                        .weights = kEncN2W,
                        .input = Link("enc.down.{level}.{residual}.conv1"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = kEncLevel};

const std::array kEncC2P{P("in_channels", kEncCout),   P("out_channels", kEncCout),
                         P("kernel", kThree),          P("padding", kOne),
                         P("temporal_kernel", kThree), P("reflect", B(true))};
const std::array kEncC2Dims{kEncCout, kEncCout, kThree, kThree, kThree};
const std::array kEncC2W{
    W("kernel", "encoder.down_blocks.{level}.resnets.{residual}.conv2.weight", kEncC2Dims),
    W("bias", "encoder.down_blocks.{level}.resnets.{residual}.conv2.bias")};
const RecipeNode kEncC2{.name = "enc.down.{level}.{residual}.conv2",
                        .component_kind = "conv.spatial",
                        .params = kEncC2P,
                        .weights = kEncC2W,
                        .input = Link("enc.down.{level}.{residual}.norm2"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = kEncLevel};

const RecipeNode kEncResAdd{.name = "enc.down.{level}.{residual}.out",
                            .component_kind = "residual.spatial",
                            .input = Link("enc.down.{level}.{residual}.conv2"),
                            .auxiliary = Link("enc.down.{level}.{residual}.skip"),
                            .has_auxiliary = true};

const std::array kEncResBody{
    RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kEncShortIf},
    Node(kEncN1),
    Node(kEncC1),
    Node(kEncN2),
    Node(kEncC2),
    Node(kEncResAdd),
};
const RecipeRepeat kEncResLoop{.index = "residual",
                               .count = kEncLayersPerBlock,
                               .body = kEncResBody,
                               .input = Link("enc.down.{level}.in"),
                               .input_name = "enc.down.{level}.{residual}.stream",
                               .body_yield = "enc.down.{level}.{residual}.out",
                               .yield = "enc.down.{level}.resnets"};

// Downsampler: stride-2 3x3x3 causal conv with asymmetric reflect pad (0, 1, 0, 1)
const std::array kEncDownP{
    P("in_channels", kEncCout), P("out_channels", kEncCout),  P("kernel", kThree),
    P("stride", kTwo),          P("padding", kZero),          P("pad_right", kOne),
    P("pad_bottom", kOne),      P("temporal_kernel", kThree), P("reflect", B(true))};
const std::array kEncDownW{
    W("kernel", "encoder.down_blocks.{level}.downsamplers.0.conv.weight", kEncC2Dims),
    W("bias", "encoder.down_blocks.{level}.downsamplers.0.conv.bias")};
const RecipeNode kEncDownConv{.name = "enc.down.{level}.downsample",
                              .component_kind = "conv.spatial",
                              .params = kEncDownP,
                              .weights = kEncDownW,
                              .input = Link("enc.down.{level}.down_in"),
                              .group = RecipeGroupKind::kLayer,
                              .group_index = kEncLevel};
const std::array kEncDownSteps{Node(kEncDownConv)};
const RecipeIf kEncDownIf{.condition = kEncHasDown,
                          .then_steps = kEncDownSteps,
                          .input = Link("enc.down.{level}.resnets"),
                          .then_yield = "enc.down.{level}.downsample",
                          .else_yield = "enc.down.{level}.down_in",
                          .yield = "enc.down.{level}.out",
                          .input_name = "enc.down.{level}.down_in"};

const std::array kEncLevelBody{
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kEncResLoop},
    RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kEncDownIf},
};
const RecipeRepeat kEncDownLoop{.index = "level",
                                .count = kEncLevels,
                                .body = kEncLevelBody,
                                .input = Link("enc.conv_in"),
                                .input_name = "enc.down.{level}.in",
                                .body_yield = "enc.down.{level}.out",
                                .yield = "enc.down.out"};

// Tail: norm_out+silu -> conv_out (1024 -> 48) -> quant_conv (48 -> 48, 1x1x1)
const std::array kEncNormOutP{P("channels", kEncLastCh), P("groups", kEncNormGroups),
                              P("eps", kEncNormEps), P("silu", B(true))};
const std::array kEncNormOutW{W("weight", "encoder.norm_out.weight"),
                              W("bias", "encoder.norm_out.bias")};
const RecipeNode kEncNormOut{.name = "enc.norm_out",
                             .component_kind = "norm.group",
                             .params = kEncNormOutP,
                             .weights = kEncNormOutW,
                             .input = Link("enc.down.out")};

const std::array kEncConvOutP{P("in_channels", kEncLastCh), P("out_channels", kEncTwoLatentCh),
                              P("kernel", kThree),          P("padding", kOne),
                              P("temporal_kernel", kThree), P("reflect", B(true))};
const std::array kEncConvOutDims{kEncTwoLatentCh, kEncLastCh, kThree, kThree, kThree};
const std::array kEncConvOutW{W("kernel", "encoder.conv_out.weight", kEncConvOutDims),
                              W("bias", "encoder.conv_out.bias")};
const RecipeNode kEncConvOut{.name = "enc.conv_out",
                             .component_kind = "conv.spatial",
                             .params = kEncConvOutP,
                             .weights = kEncConvOutW,
                             .input = Link("enc.norm_out")};

const std::array kEncQuantP{P("in_channels", kEncTwoLatentCh), P("out_channels", kEncTwoLatentCh),
                            P("kernel", kOne), P("padding", kZero), P("temporal_kernel", kOne)};
const std::array kEncQuantDims{kEncTwoLatentCh, kEncTwoLatentCh, kOne, kOne, kOne};
const std::array kEncQuantW{W("kernel", "quant_conv.weight", kEncQuantDims),
                            W("bias", "quant_conv.bias")};
const RecipeNode kEncQuant{.name = "enc.quant_conv",
                           .component_kind = "conv.spatial",
                           .params = kEncQuantP,
                           .weights = kEncQuantW,
                           .input = Link("enc.conv_out")};

const std::array kVaeEncoderSteps{
    Node(kEncConvIn),  RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kEncDownLoop},
    Node(kEncNormOut), Node(kEncConvOut),
    Node(kEncQuant),
};
const RecipeSpatialOperand kVaeEncoderPrimary{
    .shape = {.width = kThirtyTwo, .height = kThirtyTwo, .channels = kEncInCh, .images = kOne}};
const std::array kVaeEncoderExports{Link("enc.quant_conv")};
const std::array kVaeEncoderOutputs{
    RecipeSpatialShape{.width = kTwo, .height = kTwo, .channels = kEncTwoLatentCh, .images = kOne}};

constexpr std::array kVaeEncoderChecks{
    RecipeCheck{.key = "in_channels", .kind = RecipeCheck::Kind::kInt, .integer = 3},
    RecipeCheck{
        .key = "spatial_downsample_factors", .kind = RecipeCheck::Kind::kIntProduct, .integer = 16},
    RecipeCheck{
        .key = "temporal_downsample_factors", .kind = RecipeCheck::Kind::kIntProduct, .integer = 4},
    RecipeCheck{
        .key = "spatial_padding_mode", .kind = RecipeCheck::Kind::kString, .text = "reflect"},
};
const StageRecipe kVaeEncoderRecipe{.name = "vae_encoder",
                                    .role = StageRole::kVae,
                                    .stream_width = kEncInCh,
                                    .primary_input = kVaeEncoderPrimary,
                                    .steps = kVaeEncoderSteps,
                                    .exports = kVaeEncoderExports,
                                    .expected_outputs = kVaeEncoderOutputs,
                                    .checks = kVaeEncoderChecks};

constexpr std::array<std::string_view, 2> kVaeEncoderIgnoredPrefixes{
    "decoder.",
    "post_quant_conv.",
};
constexpr std::array<AuxiliaryNamespace, 15> kVaeEncoderAuxiliary{
    AuxiliaryNamespace{"out_channels", "decoder output channels"},
    AuxiliaryNamespace{"temporal_downsample_factors", "multi-frame temporal stride"},
    AuxiliaryNamespace{"spatial_padding_mode", "checked by encoder recipe (reflect)"},
    AuxiliaryNamespace{"decoder_num_layers", "ViT3D decoder config"},
    AuxiliaryNamespace{"decoder_num_attention_heads", "ViT3D decoder config"},
    AuxiliaryNamespace{"decoder_attention_head_dim", "ViT3D decoder config"},
    AuxiliaryNamespace{"decoder_num_register_tokens", "ViT3D decoder config"},
    AuxiliaryNamespace{"decoder_ffn_mult", "ViT3D decoder config"},
    AuxiliaryNamespace{"decoder_rope_theta", "ViT3D decoder config"},
    AuxiliaryNamespace{"decoder_rope_dim_ratio", "ViT3D decoder config"},
    AuxiliaryNamespace{"decoder_norm_eps", "ViT3D decoder config"},
    AuxiliaryNamespace{"clip_length", "temporal chunking geometry"},
    AuxiliaryNamespace{"token_drop", "temporal chunking geometry"},
    AuxiliaryNamespace{"latents_mean", "host-side latent normalization"},
    AuxiliaryNamespace{"latents_std", "host-side latent normalization"},
};

// ============================================================================
// 3. Component rules, ignored tensors, auxiliary config keys, params & reqs
// ============================================================================

constexpr std::array<std::string_view, 2> kTextIgnoredTensors{
    "lm_head.weight",
    "model.language_model.norm.weight",
};
constexpr std::array<std::string_view, 15> kTextIgnoredPrefixes{
    "model.visual.",
    "model.language_model.layers.50.",
    "model.language_model.layers.51.",
    "model.language_model.layers.52.",
    "model.language_model.layers.53.",
    "model.language_model.layers.54.",
    "model.language_model.layers.55.",
    "model.language_model.layers.56.",
    "model.language_model.layers.57.",
    "model.language_model.layers.58.",
    "model.language_model.layers.59.",
    "model.language_model.layers.60.",
    "model.language_model.layers.61.",
    "model.language_model.layers.62.",
    "model.language_model.layers.63.",
};
constexpr std::array<AuxiliaryNamespace, 18> kTextAuxiliary{
    AuxiliaryNamespace{"architectures", "HF model class name"},
    AuxiliaryNamespace{"image_token_id", "vision token id for Qwen3-VL processor"},
    AuxiliaryNamespace{"video_token_id", "video token id for Qwen3-VL processor"},
    AuxiliaryNamespace{"vision_start_token_id", "vision start token id"},
    AuxiliaryNamespace{"vision_end_token_id", "vision end token id"},
    AuxiliaryNamespace{"tie_word_embeddings", "lm_head is unused"},
    AuxiliaryNamespace{"vision_config.", "vision tower config"},
    AuxiliaryNamespace{"text_config.attention_bias", "checked by requirement"},
    AuxiliaryNamespace{"text_config.attention_dropout", "training dropout"},
    AuxiliaryNamespace{"text_config.bos_token_id", "tokenizer metadata"},
    AuxiliaryNamespace{"text_config.dtype", "checkpoint weight dtype"},
    AuxiliaryNamespace{"text_config.eos_token_id", "tokenizer metadata"},
    AuxiliaryNamespace{"text_config.hidden_act", "checked by requirement"},
    AuxiliaryNamespace{"text_config.initializer_range", "training init"},
    AuxiliaryNamespace{"text_config.max_position_embeddings", "context length metadata"},
    AuxiliaryNamespace{"text_config.model_type", "nested text model_type"},
    AuxiliaryNamespace{"text_config.rope_scaling.", "M-RoPE config (1D text uses uniform pos)"},
    AuxiliaryNamespace{"text_config.use_cache", "KV cache flag (prefill-only encoder)"},
};

constexpr std::array<AuxiliaryNamespace, 4> kFlowAuxiliary{
    AuxiliaryNamespace{"patch_size", "3D patch_size (1,2,2) reflected in in/out_channels"},
    AuxiliaryNamespace{"time_embed_hidden_dim", "equals hidden_size"},
    AuxiliaryNamespace{"qk_norm_eps", "equals norm_eps"},
    AuxiliaryNamespace{"final_norm_eps", "equals norm_eps"},
};

constexpr std::array<std::string_view, 2> kVaeIgnoredPrefixes{
    "encoder.",
    "quant_conv.",
};
constexpr std::array<AuxiliaryNamespace, 8> kVaeAuxiliary{
    AuxiliaryNamespace{"in_channels", "encoder RGB channels"},
    AuxiliaryNamespace{"block_out_channels", "encoder CNN channel widths"},
    AuxiliaryNamespace{"layers_per_block", "encoder CNN resnet layers"},
    AuxiliaryNamespace{"spatial_downsample_factors", "product is spatial_factor=16"},
    AuxiliaryNamespace{"temporal_downsample_factors", "product is temporal_factor=4"},
    AuxiliaryNamespace{"norm_num_groups", "encoder GroupNorm groups"},
    AuxiliaryNamespace{"norm_eps", "encoder GroupNorm eps"},
    AuxiliaryNamespace{"spatial_padding_mode", "encoder spatial padding mode"},
};

constexpr std::array<ImageComponentRule, 3> kComponents{
    ImageComponentRule{.role = kText,
                       .stage = "text",
                       .stage_role = StageRole::kTextEncoder,
                       .kinds = kTextKinds,
                       .architectures = kTextArchitectures,
                       .containers = kSafetensorsContainer,
                       .ignored_tensors = kTextIgnoredTensors,
                       .ignored_tensor_prefixes = kTextIgnoredPrefixes,
                       .auxiliary = kTextAuxiliary},
    ImageComponentRule{.role = kFlow,
                       .stage = "denoiser",
                       .stage_role = StageRole::kDenoiser,
                       .kinds = kFlowKinds,
                       .architectures = kFlowArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kFlowRecipe,
                       .auxiliary = kFlowAuxiliary},
    ImageComponentRule{.role = kVae,
                       .stage = "vae",
                       .stage_role = StageRole::kVae,
                       .kinds = kVaeKinds,
                       .architectures = kVaeArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kVaeRecipe,
                       .ignored_tensor_prefixes = kVaeIgnoredPrefixes,
                       .auxiliary = kVaeAuxiliary},
};

// Family parameters
constexpr auto kTextLayersVal = F("text_config.num_hidden_layers");
constexpr auto kTextWidthVal = F("text_config.hidden_size");
constexpr auto kTextHeadsVal = F("text_config.num_attention_heads");
constexpr auto kTextKvHeadsVal = F("text_config.num_key_value_heads");
constexpr auto kTextHeadDimVal = F("text_config.head_dim");
constexpr auto kTextFfnVal = F("text_config.intermediate_size");
constexpr auto kTextVocabVal = F("text_config.vocab_size");
constexpr auto kTextEpsVal = F("text_config.rms_norm_eps");
constexpr auto kTextRopeVal = F("text_config.rope_theta");

constexpr auto kInChannelsKey = F("in_channels");
constexpr auto kVideoInChExpr = E(K::kMultiply, kInChannelsKey, kFour);

const std::array kParams{
    // text_encoder
    ImageParamRule{kImageTextKind, "layers", kText, {}, kTextLayersVal},
    ImageParamRule{kImageTextKind, "width", kText, {}, kTextWidthVal},
    ImageParamRule{kImageTextKind, "heads", kText, {}, kTextHeadsVal},
    ImageParamRule{kImageTextKind, "kv_heads", kText, {}, kTextKvHeadsVal},
    ImageParamRule{kImageTextKind, "head_dim", kText, {}, kTextHeadDimVal},
    ImageParamRule{kImageTextKind, "ffn", kText, {}, kTextFfnVal},
    ImageParamRule{kImageTextKind, "vocab", kText, {}, kTextVocabVal},
    ImageParamRule{kImageTextKind, "rms_eps", kText, {}, kTextEpsVal},
    ImageParamRule{kImageTextKind, "rope_theta", kText, {}, kTextRopeVal},
    ImageParamRule{kImageTextKind, "hidden_layer_stride", {}, {}, I(50)},
    ImageParamRule{kImageTextKind, "hidden_layer_count", {}, {}, I(1)},
    // transformer
    ImageParamRule{kImageFlowKind, "blocks", kFlow, {}, F("num_layers")},
    ImageParamRule{kImageFlowKind, "heads", kFlow, {}, F("num_attention_heads")},
    ImageParamRule{kImageFlowKind, "head_dim", kFlow, {}, F("attention_head_dim")},
    ImageParamRule{kImageFlowKind, "hidden_size", kFlow, {}, F("hidden_size")},
    ImageParamRule{kImageFlowKind, "ffn_dim", kFlow, {}, F("ffn_dim")},
    ImageParamRule{kImageFlowKind, "mlp_ratio", {}, {}, I(3)},
    ImageParamRule{kImageFlowKind, "in_channels", kFlow, {}, kVideoInChExpr},
    ImageParamRule{kImageFlowKind, "out_channels", kFlow, {}, kVideoInChExpr},
    ImageParamRule{kImageFlowKind, "context", kFlow, {}, F("text_dim")},
    ImageParamRule{kImageFlowKind, "timestep_dim", kFlow, {}, F("freq_dim")},
    ImageParamRule{
        kImageFlowKind,
        "rope_axes",
        {},
        {},
        Expr{.kind = ExprKind::kLiteral, .literal = std::vector<std::int64_t>{32, 32, 32}}},
    ImageParamRule{kImageFlowKind, "rope_theta", kFlow, {}, F("rope_theta")},
    ImageParamRule{kImageFlowKind, "eps", kFlow, {}, F("norm_eps")},
    ImageParamRule{kImageFlowKind, "timestep_divisor", {}, {}, R(1.0)},
    ImageParamRule{kImageFlowKind, "timestep_scale", {}, {}, R(1.0)},
    ImageParamRule{kImageFlowKind, "timestep_period", {}, {}, R(10000.0)},
    ImageParamRule{kImageFlowKind, "patch_size", {}, {}, I(2)},
    ImageParamRule{kImageFlowKind, "refiner_layers", kFlow, {}, F("num_refiner_layers")},
    ImageParamRule{kImageFlowKind, "audio_in_channels", kFlow, {}, F("audio_in_channels")},
    ImageParamRule{kImageFlowKind, "time_embed_dim", kFlow, {}, F("time_embed_dim")},
    // scheduler
    ImageParamRule{kImageScheduleKind, "train_timesteps", {}, {}, I(1000)},
    ImageParamRule{kImageScheduleKind, "base_image_seq_len", {}, {}, I(256)},
    ImageParamRule{kImageScheduleKind, "max_image_seq_len", {}, {}, I(4096)},
    ImageParamRule{kImageScheduleKind, "base_shift", {}, kScheduler, F("shift")},
    ImageParamRule{kImageScheduleKind, "max_shift", {}, kScheduler, F("shift")},
    ImageParamRule{kImageScheduleKind, "audio_shift", {}, kAudioScheduler, F("shift")},
    // vae
    ImageParamRule{kImageVaeKind, "z_dim", kVae, {}, F("latent_channels")},
    ImageParamRule{kImageVaeKind, "res_blocks", {}, {}, I(0)},
    ImageParamRule{kImageVaeKind, "out_channels", kVae, {}, F("out_channels")},
    ImageParamRule{kImageVaeKind, "spatial_factor", {}, {}, I(16)},
    ImageParamRule{kImageVaeKind, "temporal_factor", {}, {}, I(4)},
    ImageParamRule{kImageVaeKind, "latents_mean", kVae, {}, F("latents_mean")},
    ImageParamRule{kImageVaeKind, "latents_std", kVae, {}, F("latents_std")},
    ImageParamRule{kImageVaeKind, "decoder_num_layers", kVae, {}, F("decoder_num_layers")},
    ImageParamRule{kImageVaeKind, "decoder_num_heads", kVae, {}, F("decoder_num_attention_heads")},
    ImageParamRule{kImageVaeKind, "decoder_head_dim", kVae, {}, F("decoder_attention_head_dim")},
    ImageParamRule{
        kImageVaeKind, "decoder_register_tokens", kVae, {}, F("decoder_num_register_tokens")},
    ImageParamRule{kImageVaeKind, "decoder_ffn_mult", kVae, {}, F("decoder_ffn_mult")},
    ImageParamRule{kImageVaeKind, "decoder_rope_theta", kVae, {}, F("decoder_rope_theta")},
    ImageParamRule{kImageVaeKind, "decoder_rope_dim_ratio", kVae, {}, F("decoder_rope_dim_ratio")},
    ImageParamRule{kImageVaeKind, "decoder_norm_eps", kVae, {}, F("decoder_norm_eps")},
    ImageParamRule{kImageVaeKind, "clip_length", kVae, {}, F("clip_length")},
    ImageParamRule{kImageVaeKind, "token_drop", kVae, {}, F("token_drop")},
};

constexpr std::array kRequirements{
    ImageRequirement{.role = kText,
                     .key = "text_config.attention_bias",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
    ImageRequirement{.role = kText, .key = "text_config.hidden_act", .value = {.text = "silu"}},
    ImageRequirement{.role = kText,
                     .key = "text_config.rope_scaling.rope_type",
                     .value = {.text = "default"},
                     .optional = true},
    ImageRequirement{
        .role = kFlow, .key = "rope_freq_dim", .type = ValueType::kInt, .value = {.integer = 16}},
    ImageRequirement{.role = kVae,
                     .key = "decoder_rope_dim_ratio",
                     .type = ValueType::kReal,
                     .value = {.real = 0.75}},
};

constexpr PolicyRule kPolicy{.text =
                                 "max_decode_rows 16\n"
                                 "rank sm_121 llmp.gemm.bf16_lt 0\n"};

constexpr ServingRecipe kServing{
    .family = "MiniMax-H3", .name = "MiniMaxH3", .serving_rule = &kPolicy};

constexpr std::array kHostInputs{
    ImageHostInput{0, 0, ImageInputValue::kPromptIds},
    ImageHostInput{0, 1, ImageInputValue::kTextPositions},
    ImageHostInput{0, 2, ImageInputValue::kTextCausalMask},
};

}  // namespace

const ImageMapping& MiniMaxH3Mapping() {
  static constexpr ImageMapping kMapping{
      .architecture = "MiniMaxH3ModularPipeline",
      .version = 1,
      .components = kComponents,
      .ignored_components = kIgnoredComponents,
      .params = kParams,
      .requirements = kRequirements,
      .names =
          {.text = {.embedding = "model.language_model.embed_tokens.weight",
                    .layer = {"model.language_model.layers.{layer}.input_layernorm.weight",
                              "model.language_model.layers.{layer}.self_attn.q_proj.weight",
                              "model.language_model.layers.{layer}.self_attn.k_proj.weight",
                              "model.language_model.layers.{layer}.self_attn.v_proj.weight",
                              "model.language_model.layers.{layer}.self_attn.o_proj.weight",
                              "model.language_model.layers.{layer}.self_attn.q_norm.weight",
                              "model.language_model.layers.{layer}.self_attn.k_norm.weight",
                              "model.language_model.layers.{layer}.post_attention_layernorm.weight",
                              "model.language_model.layers.{layer}.mlp.gate_proj.weight",
                              "model.language_model.layers.{layer}.mlp.up_proj.weight",
                              "model.language_model.layers.{layer}.mlp.down_proj.weight"}},
           .denoiser = {},
           .vae = {}},
      .serving = &kServing,
      .tokenizer = "tokenizer/tokenizer.json",
      .prompt = "minimax_h3",
      .host_inputs = kHostInputs};
  return kMapping;
}

const StageRecipe& MiniMaxH3VaeEncoderRecipe() { return kVaeEncoderRecipe; }

const Mapping& MiniMaxH3VaeEncoderMapping() {
  static const Mapping kMapping{
      .architecture = "minimax_h3_vae_encoder",
      .source_architectures = kVaeArchitectures,
      .version = 1,
      .pipeline = PipelineKind::kImage,
      .role = StageRole::kVae,
      .stage = "vae_encoder",
      .stage_recipe = &kVaeEncoderRecipe,
      .containers = kSafetensorsContainer,
      .auxiliary = kVaeEncoderAuxiliary,
      .ignored_tensor_prefixes = kVaeEncoderIgnoredPrefixes,
  };
  return kMapping;
}

}  // namespace llmp::spec::mappings
