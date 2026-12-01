// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/ideogram4.h"

#include <array>
#include <cstdint>
#include <string_view>

#include "spec/expr.h"
#include "spec/mappings/flux2_vae.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::string_view kText = "text_encoder";
constexpr std::string_view kFlow = "transformer";
constexpr std::string_view kUncond = "unconditional_transformer";
constexpr std::string_view kVae = "vae";
constexpr std::string_view kScheduler = "scheduler/scheduler_config.json";

constexpr std::array<std::string_view, 1> kTextKinds{kImageTextKind};
constexpr std::array<std::string_view, 2> kFlowKinds{kImageFlowKind, kImageScheduleKind};
constexpr std::array<std::string_view, 1> kUncondKinds{kImageUncondFlowKind};
constexpr std::array<std::string_view, 1> kVaeKinds{kImageVaeKind};
constexpr std::array<std::string_view, 2> kTextArchitectures{"qwen3_vl", "Qwen3VLModel"};
constexpr std::array<std::string_view, 1> kFlowArchitectures{"Ideogram4Transformer2DModel"};
constexpr std::array<std::string_view, 1> kVaeArchitectures{"AutoencoderKLFlux2"};
constexpr std::array<std::string_view, 1> kSafetensorsContainer{"safetensors"};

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
constexpr RecipeWeight W(std::string_view role, std::string_view tensor) {
  return {.role = role, .tensor = tensor};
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

// --------------------------------------------------- Ideogram4Transformer2DModel shared
// expressions
constexpr auto kFlowContext = F("image.flow_transformer.context");
constexpr auto kFlowHeads = F("image.flow_transformer.heads");
constexpr auto kFlowHeadDim = F("image.flow_transformer.head_dim");
constexpr auto kFlowWidth = E(K::kMultiply, kFlowHeads, kFlowHeadDim);
constexpr auto kFlowMlp = F("image.flow_transformer.mlp_width");
constexpr auto kFlowAdalnDim = F("image.flow_transformer.adaln_dim");
constexpr auto kFlowEpsReal = F("image.flow_transformer.eps");
constexpr auto kFlowEps = U(K::kFloat32, kFlowEpsReal);
constexpr auto kFlowRopeTheta = F("image.flow_transformer.rope_theta");
constexpr auto kFlowRopeAxes = F("image.flow_transformer.rope_axes");
constexpr auto kFlowTimestepDim = F("image.flow_transformer.timestep_dim");
constexpr auto kFlowInChannels = F("image.flow_transformer.in_channels");
constexpr auto kFlowOutChannels = F("image.flow_transformer.out_channels");
constexpr auto kFlowBlocks = F("image.flow_transformer.blocks");

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kFour = I(4);
constexpr auto kTwoWidth = E(K::kMultiply, kTwo, kFlowWidth);
constexpr auto kThreeWidth = E(K::kMultiply, kThree, kFlowWidth);
constexpr auto kFourWidth = E(K::kMultiply, kFour, kFlowWidth);

// Interleaved M-RoPE sections for GGML_ROPE_TYPE_IMROPE:
// Ideogram4MRoPE interleaves axis 1 (H) at idx 1 mod 3 up to 3*sec[1],
// axis 2 (W) at idx 2 mod 3 up to 3*sec[2], and uses axis 0 (T) everywhere else
// (idx 0 mod 3 in the interleaved region and all remaining pairs >= 3*sec[1]).
// With 4 position planes [t, h, w, t], setting sections = {sec[1], sec[1], sec[2],
// head_dim/2 - (2*sec[1] + sec[2])} reproduces Ideogram4MRoPE bit-for-bit.
constexpr auto kHeadPairs = E(K::kDivideExact, kFlowHeadDim, kTwo);
constexpr auto kSecH = ex::At(kFlowRopeAxes, 1);
constexpr auto kSecW = ex::At(kFlowRopeAxes, 2);
constexpr auto kTwoSecH = E(K::kMultiply, kTwo, kSecH);
constexpr auto kSecInterleaved = E(K::kAdd, kTwoSecH, kSecW);
constexpr auto kSecTail = E(K::kSubtract, kHeadPairs, kSecInterleaved);

// 1. Timestep MLP + AdaLN bottleneck: t_sin -> mlp_in(silu) -> mlp_out -> adaln_proj(silu)
const std::array kTInP{P("in_channels", kFlowTimestepDim), P("out_channels", kFlowWidth),
                       P("bias", B(true)), P("silu", B(true))};
const std::array kTOutP{P("in_channels", kFlowWidth), P("out_channels", kFlowWidth),
                        P("bias", B(true)), P("silu", B(false))};
const std::array kAdalnProjP{P("in_channels", kFlowWidth), P("out_channels", kFlowAdalnDim),
                             P("bias", B(true)), P("silu", B(true))};
const std::array kTInW{W("weight", "t_embedding.mlp_in.weight"),
                       W("bias", "t_embedding.mlp_in.bias")};
const std::array kTOutW{W("weight", "t_embedding.mlp_out.weight"),
                        W("bias", "t_embedding.mlp_out.bias")};
const std::array kAdalnProjW{W("weight", "adaln_proj.weight"), W("bias", "adaln_proj.bias")};

const RecipeNode kTIn{.name = "t.in",
                      .component_kind = "projection.spatial",
                      .params = kTInP,
                      .weights = kTInW,
                      .input = H(1)};
const RecipeNode kTOut{.name = "t.out",
                       .component_kind = "projection.spatial",
                       .params = kTOutP,
                       .weights = kTOutW,
                       .input = Link("t.in")};
const RecipeNode kTAdaln{.name = "t.adaln",
                         .component_kind = "projection.spatial",
                         .params = kAdalnProjP,
                         .weights = kAdalnProjW,
                         .input = Link("t.out")};

// 2. Entry projections
constexpr auto kOneE6 = R(1e-6);
constexpr auto kOneE6F32 = U(K::kFloat32, kOneE6);
const std::array kTxtNormP{P("channels", kFlowContext), P("eps", kOneE6F32)};
const std::array kTxtNormW{W("weight", "llm_cond_norm.weight")};
const std::array kTxtProjP{P("in_channels", kFlowContext), P("out_channels", kFlowWidth),
                           P("bias", B(true))};
const std::array kTxtProjW{W("weight", "llm_cond_proj.weight"), W("bias", "llm_cond_proj.bias")};

const RecipeNode kTxtNorm{.name = "txt.norm",
                          .component_kind = "norm.rms",
                          .params = kTxtNormP,
                          .weights = kTxtNormW,
                          .input = StageInput()};
const RecipeNode kTxtProj{.name = "txt.proj",
                          .component_kind = "projection.spatial",
                          .params = kTxtProjP,
                          .weights = kTxtProjW,
                          .input = Link("txt.norm")};

const std::array kLatentP{P("start", kZero), P("rows", kOne, "latent_rows"),
                          P("input_rows", kOne, "latent_rows")};
const RecipeNode kLatent{
    .name = "latent", .component_kind = "slice.spatial", .params = kLatentP, .input = H(0)};
const std::array kImgProjP{P("in_channels", kFlowInChannels), P("out_channels", kFlowWidth),
                           P("bias", B(true))};
const std::array kImgProjW{W("weight", "input_proj.weight"), W("bias", "input_proj.bias")};
const RecipeNode kImgProj{.name = "img.proj",
                          .component_kind = "projection.spatial",
                          .params = kImgProjP,
                          .weights = kImgProjW,
                          .input = Link("latent")};

const std::array kConcatSeqP{P("axis", kOne)};
const std::array kConcatChP{P("axis", kTwo)};
const RecipeNode kJointCat{.name = "joint.cat",
                           .component_kind = "concat.spatial",
                           .params = kConcatSeqP,
                           .input = Link("txt.proj"),
                           .auxiliary = Link("img.proj"),
                           .has_auxiliary = true};

const std::array kIndEmbW{W("table", "embed_image_indicator.weight")};
const RecipeNode kIndEmb{
    .name = "ind.emb", .component_kind = "embedding.token", .weights = kIndEmbW, .input = H(3)};
const RecipeNode kCondInit{.name = "joint.init",
                           .component_kind = "residual.spatial",
                           .input = Link("joint.cat"),
                           .auxiliary = Link("ind.emb"),
                           .has_auxiliary = true};
const RecipeNode kUncondInit{.name = "joint.init",
                             .component_kind = "residual.spatial",
                             .input = Link("img.proj"),
                             .auxiliary = Link("ind.emb"),
                             .has_auxiliary = true};

// 3. Shared 34-layer single-stream Ideogram4TransformerBlock body
const std::array kBlockModP{P("in_channels", kFlowAdalnDim), P("out_channels", kFourWidth),
                            P("bias", B(true))};
const std::array kCond4_0P{P("quarter", I(0)), P("quarters", kFour), P("prefix_rows", kZero)};
const std::array kCond4_1P{P("quarter", I(1)), P("quarters", kFour), P("prefix_rows", kZero)};
const std::array kCond4_2P{P("quarter", I(2)), P("quarters", kFour), P("prefix_rows", kZero)};
const std::array kCond4_3P{P("quarter", I(3)), P("quarters", kFour), P("prefix_rows", kZero)};
const std::array kRmsEpsP{P("eps", kFlowEps)};
const std::array kModScaleP{P("side", S("scale"))};
const std::array kQkvP{P("in_channels", kFlowWidth), P("out_channels", kThreeWidth)};
const std::array kSliceQP{P("start", kZero), P("rows", kFlowWidth), P("input_rows", kThreeWidth),
                          P("axis", kTwo)};
const std::array kSliceKP{P("start", kFlowWidth), P("rows", kFlowWidth),
                          P("input_rows", kThreeWidth), P("axis", kTwo)};
const std::array kSliceVP{P("start", kTwoWidth), P("rows", kFlowWidth),
                          P("input_rows", kThreeWidth), P("axis", kTwo)};
const std::array kHeadNormP{P("heads", kFlowHeads), P("head_dim", kFlowHeadDim),
                            P("eps", kFlowEps)};
const std::array kAttnP{P("heads", kFlowHeads),     P("rope_axis0", kSecH),
                        P("rope_axis1", kSecH),     P("rope_axis2", kSecW),
                        P("rope_axis3", kSecTail),  P("rope_base", kFlowRopeTheta),
                        P("rope_mode", S("imrope"))};
const std::array kProjWWP{P("in_channels", kFlowWidth), P("out_channels", kFlowWidth)};
const std::array kTanhGateP{P("side", S("gate")), P("tanh", B(true))};
const std::array kW1P{P("in_channels", kFlowWidth), P("out_channels", kFlowMlp),
                      P("silu", B(true))};
const std::array kW3P{P("in_channels", kFlowWidth), P("out_channels", kFlowMlp),
                      P("silu", B(false))};
const std::array kW2P{P("in_channels", kFlowMlp), P("out_channels", kFlowWidth)};

const std::array kBModW{W("weight", "layers.{block}.adaln_modulation.weight"),
                        W("bias", "layers.{block}.adaln_modulation.bias")};
const std::array kBAn1W{W("weight", "layers.{block}.attention_norm1.weight")};
const std::array kBQkvW{W("weight", "layers.{block}.attention.qkv.weight")};
const std::array kBQnW{W("weight", "layers.{block}.attention.norm_q.weight")};
const std::array kBKnW{W("weight", "layers.{block}.attention.norm_k.weight")};
const std::array kBAoW{W("weight", "layers.{block}.attention.o.weight")};
const std::array kBAn2W{W("weight", "layers.{block}.attention_norm2.weight")};
const std::array kBFn1W{W("weight", "layers.{block}.ffn_norm1.weight")};
const std::array kBW1W{W("weight", "layers.{block}.feed_forward.w1.weight")};
const std::array kBW3W{W("weight", "layers.{block}.feed_forward.w3.weight")};
const std::array kBW2W{W("weight", "layers.{block}.feed_forward.w2.weight")};
const std::array kBFn2W{W("weight", "layers.{block}.ffn_norm2.weight")};

const RecipeNode kBMod{.name = "b.{block}.mod",
                       .component_kind = "projection.spatial",
                       .params = kBlockModP,
                       .weights = kBModW,
                       .input = Link("t.adaln"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("block")};
const RecipeNode kBSMsa{.name = "b.{block}.s_msa",
                        .component_kind = "condition.rows",
                        .params = kCond4_0P,
                        .input = Link("b.stream.{block}"),
                        .auxiliary = Link("b.{block}.mod"),
                        .has_auxiliary = true};
const RecipeNode kBGMsa{.name = "b.{block}.g_msa",
                        .component_kind = "condition.rows",
                        .params = kCond4_1P,
                        .input = Link("b.stream.{block}"),
                        .auxiliary = Link("b.{block}.mod"),
                        .has_auxiliary = true};
const RecipeNode kBSMlp{.name = "b.{block}.s_mlp",
                        .component_kind = "condition.rows",
                        .params = kCond4_2P,
                        .input = Link("b.stream.{block}"),
                        .auxiliary = Link("b.{block}.mod"),
                        .has_auxiliary = true};
const RecipeNode kBGMlp{.name = "b.{block}.g_mlp",
                        .component_kind = "condition.rows",
                        .params = kCond4_3P,
                        .input = Link("b.stream.{block}"),
                        .auxiliary = Link("b.{block}.mod"),
                        .has_auxiliary = true};

const RecipeNode kBAn1{.name = "b.{block}.an1",
                       .component_kind = "norm.rms",
                       .params = kRmsEpsP,
                       .weights = kBAn1W,
                       .input = Link("b.stream.{block}"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("block")};
const RecipeNode kBAn1m{.name = "b.{block}.an1m",
                        .component_kind = "modulate.scale",
                        .params = kModScaleP,
                        .input = Link("b.{block}.an1"),
                        .auxiliary = Link("b.{block}.s_msa"),
                        .has_auxiliary = true};
const RecipeNode kBQkv{.name = "b.{block}.qkv",
                       .component_kind = "projection.spatial",
                       .params = kQkvP,
                       .weights = kBQkvW,
                       .input = Link("b.{block}.an1m"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("block")};
const RecipeNode kBQ0{.name = "b.{block}.q0",
                      .component_kind = "slice.spatial",
                      .params = kSliceQP,
                      .input = Link("b.{block}.qkv")};
const RecipeNode kBK0{.name = "b.{block}.k0",
                      .component_kind = "slice.spatial",
                      .params = kSliceKP,
                      .input = Link("b.{block}.qkv")};
const RecipeNode kBV{.name = "b.{block}.v",
                     .component_kind = "slice.spatial",
                     .params = kSliceVP,
                     .input = Link("b.{block}.qkv")};
const RecipeNode kBQ{.name = "b.{block}.q",
                     .component_kind = "norm.head",
                     .params = kHeadNormP,
                     .weights = kBQnW,
                     .input = Link("b.{block}.q0"),
                     .group = RecipeGroupKind::kLayer,
                     .group_index = ex::Idx("block")};
const RecipeNode kBK{.name = "b.{block}.k",
                     .component_kind = "norm.head",
                     .params = kHeadNormP,
                     .weights = kBKnW,
                     .input = Link("b.{block}.k0"),
                     .group = RecipeGroupKind::kLayer,
                     .group_index = ex::Idx("block")};
const RecipeNode kBQK{.name = "b.{block}.qk",
                      .component_kind = "concat.spatial",
                      .params = kConcatChP,
                      .input = Link("b.{block}.q"),
                      .auxiliary = Link("b.{block}.k"),
                      .has_auxiliary = true};
const RecipeNode kBQKVn{.name = "b.{block}.qkv_n",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("b.{block}.qk"),
                        .auxiliary = Link("b.{block}.v"),
                        .has_auxiliary = true};
const RecipeNode kBAttn{.name = "b.{block}.attn",
                        .component_kind = "attention.spatial",
                        .params = kAttnP,
                        .input = Link("b.{block}.qkv_n"),
                        .carry = H(2),
                        .has_carry = true};
const RecipeNode kBAo{.name = "b.{block}.ao",
                      .component_kind = "projection.spatial",
                      .params = kProjWWP,
                      .weights = kBAoW,
                      .input = Link("b.{block}.attn"),
                      .group = RecipeGroupKind::kLayer,
                      .group_index = ex::Idx("block")};
const RecipeNode kBAn2{.name = "b.{block}.an2",
                       .component_kind = "norm.rms",
                       .params = kRmsEpsP,
                       .weights = kBAn2W,
                       .input = Link("b.{block}.ao"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("block")};
const RecipeNode kBH1{.name = "b.{block}.h1",
                      .component_kind = "residual.gated",
                      .params = kTanhGateP,
                      .input = Link("b.{block}.an2"),
                      .auxiliary = Link("b.{block}.g_msa"),
                      .carry = Link("b.stream.{block}"),
                      .has_auxiliary = true,
                      .has_carry = true};

const RecipeNode kBFn1{.name = "b.{block}.fn1",
                       .component_kind = "norm.rms",
                       .params = kRmsEpsP,
                       .weights = kBFn1W,
                       .input = Link("b.{block}.h1"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("block")};
const RecipeNode kBFn1m{.name = "b.{block}.fn1m",
                        .component_kind = "modulate.scale",
                        .params = kModScaleP,
                        .input = Link("b.{block}.fn1"),
                        .auxiliary = Link("b.{block}.s_mlp"),
                        .has_auxiliary = true};
const RecipeNode kBW1{.name = "b.{block}.w1",
                      .component_kind = "projection.spatial",
                      .params = kW1P,
                      .weights = kBW1W,
                      .input = Link("b.{block}.fn1m"),
                      .group = RecipeGroupKind::kLayer,
                      .group_index = ex::Idx("block")};
const RecipeNode kBW3{.name = "b.{block}.w3",
                      .component_kind = "projection.spatial",
                      .params = kW3P,
                      .weights = kBW3W,
                      .input = Link("b.{block}.fn1m"),
                      .group = RecipeGroupKind::kLayer,
                      .group_index = ex::Idx("block")};
const RecipeNode kBGlu{.name = "b.{block}.glu",
                       .component_kind = "mul.spatial",
                       .input = Link("b.{block}.w1"),
                       .auxiliary = Link("b.{block}.w3"),
                       .has_auxiliary = true};
const RecipeNode kBW2{.name = "b.{block}.w2",
                      .component_kind = "projection.spatial",
                      .params = kW2P,
                      .weights = kBW2W,
                      .input = Link("b.{block}.glu"),
                      .group = RecipeGroupKind::kLayer,
                      .group_index = ex::Idx("block")};
const RecipeNode kBFn2{.name = "b.{block}.fn2",
                       .component_kind = "norm.rms",
                       .params = kRmsEpsP,
                       .weights = kBFn2W,
                       .input = Link("b.{block}.w2"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("block")};
const RecipeNode kBOut{.name = "b.{block}.out",
                       .component_kind = "residual.gated",
                       .params = kTanhGateP,
                       .input = Link("b.{block}.fn2"),
                       .auxiliary = Link("b.{block}.g_mlp"),
                       .carry = Link("b.{block}.h1"),
                       .has_auxiliary = true,
                       .has_carry = true};

const std::array kBlockSteps{
    Node(kBMod),  Node(kBSMsa), Node(kBGMsa), Node(kBSMlp), Node(kBGMlp), Node(kBAn1), Node(kBAn1m),
    Node(kBQkv),  Node(kBQ0),   Node(kBK0),   Node(kBV),    Node(kBQ),    Node(kBK),   Node(kBQK),
    Node(kBQKVn), Node(kBAttn), Node(kBAo),   Node(kBAn2),  Node(kBH1),   Node(kBFn1), Node(kBFn1m),
    Node(kBW1),   Node(kBW3),   Node(kBGlu),  Node(kBW2),   Node(kBFn2),  Node(kBOut),
};
const RecipeRepeat kBlockRepeat{.index = "block",
                                .count = kFlowBlocks,
                                .body = kBlockSteps,
                                .input = Link("joint.init"),
                                .input_name = "b.stream.{block}",
                                .body_yield = "b.{block}.out",
                                .yield = "stream.body"};

// 4. Final layer: silu(adaln_input) -> final_layer.adaln_modulation -> LayerNorm(1e-6)*(1+scale) ->
// linear
const std::array kSliceImgP{P("start", kOne, "text_rows"), P("rows", kOne, "latent_rows"),
                            P("input_rows", kTwo, "joint_rows")};
const RecipeNode kOutImgSlice{.name = "out.img",
                              .component_kind = "slice.spatial",
                              .params = kSliceImgP,
                              .input = Link("stream.body")};
const std::array kSiluP{P("activation", S("silu"))};
const RecipeNode kOutCSilu{.name = "out.c_silu",
                           .component_kind = "activation.elementwise",
                           .params = kSiluP,
                           .input = Link("t.adaln")};
const std::array kOutModP{P("in_channels", kFlowAdalnDim), P("out_channels", kFlowWidth),
                          P("bias", B(true))};
const std::array kOutModW{W("weight", "final_layer.adaln_modulation.weight"),
                          W("bias", "final_layer.adaln_modulation.bias")};
const RecipeNode kOutMod{.name = "out.mod",
                         .component_kind = "projection.spatial",
                         .params = kOutModP,
                         .weights = kOutModW,
                         .input = Link("out.c_silu")};
const std::array kCond1_0P{P("quarter", I(0)), P("quarters", kOne), P("prefix_rows", kZero)};
const RecipeNode kCondOutScale{.name = "out.scale",
                               .component_kind = "condition.rows",
                               .params = kCond1_0P,
                               .input = Link("out.img"),
                               .auxiliary = Link("out.mod"),
                               .has_auxiliary = true};
const RecipeNode kUncondOutScale{.name = "out.scale",
                                 .component_kind = "condition.rows",
                                 .params = kCond1_0P,
                                 .input = Link("stream.body"),
                                 .auxiliary = Link("out.mod"),
                                 .has_auxiliary = true};
const std::array kFinalAdaptiveP{P("side", S("scale")), P("eps", kOneE6F32)};
const RecipeNode kCondOutNorm{.name = "out.norm",
                              .component_kind = "norm.adaptive",
                              .params = kFinalAdaptiveP,
                              .input = Link("out.img"),
                              .auxiliary = Link("out.scale"),
                              .has_auxiliary = true};
const RecipeNode kUncondOutNorm{.name = "out.norm",
                                .component_kind = "norm.adaptive",
                                .params = kFinalAdaptiveP,
                                .input = Link("stream.body"),
                                .auxiliary = Link("out.scale"),
                                .has_auxiliary = true};
const std::array kOutLinP{P("in_channels", kFlowWidth), P("out_channels", kFlowOutChannels),
                          P("bias", B(true))};
const std::array kOutLinW{W("weight", "final_layer.linear.weight"),
                          W("bias", "final_layer.linear.bias")};
const RecipeNode kOutLin{.name = "out.linear",
                         .component_kind = "projection.spatial",
                         .params = kOutLinP,
                         .weights = kOutLinW,
                         .input = Link("out.norm")};

// Unconditional CFG + Euler update:
//   z1 = z + (gw * delta) * pos_v
//   z_next = z1 + ((1 - gw) * delta) * neg_v
const RecipeNode kCfgPos{.name = "cfg.pos",
                         .component_kind = "residual.scaled",
                         .input = StageInput(),
                         .auxiliary = H(4),
                         .carry = Link("latent"),
                         .has_auxiliary = true,
                         .has_carry = true};
const RecipeNode kEulerNext{.name = "euler.next",
                            .component_kind = "residual.scaled",
                            .input = Link("out.linear"),
                            .auxiliary = H(5),
                            .carry = Link("cfg.pos"),
                            .has_auxiliary = true,
                            .has_carry = true};

// Conditional transformer stage recipe (outputs pos_v)
const std::array kCondSteps{
    Node(kTIn),
    Node(kTOut),
    Node(kTAdaln),
    Node(kTxtNorm),
    Node(kTxtProj),
    Node(kLatent),
    Node(kImgProj),
    Node(kJointCat),
    Node(kIndEmb),
    Node(kCondInit),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlockRepeat},
    Node(kOutImgSlice),
    Node(kOutCSilu),
    Node(kOutMod),
    Node(kCondOutScale),
    Node(kCondOutNorm),
    Node(kOutLin),
};
const std::array kCondExports{Link("out.linear")};
const RecipeSpatialOperand kCondPrimary{
    .shape = {.width = kOne, .height = kOne, .channels = kFlowContext, .images = kOne}};
const std::array kCondHostPorts{
    // 0: latent [1, latent_rows, 128, images]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kFlowInChannels, .images = kOne}},
    // 1: timestep sinusoid [1, 1, 4608, 1]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kFlowTimestepDim, .images = kOne}},
    // 2: joint interleaved M-RoPE positions [joint_rows * images, 4, 1, 1] I32
    RecipeSpatialOperand{
        .shape = {.width = kTwo, .height = kFour, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    // 3: token indicator [1, joint_rows, 1, images] I32
    RecipeSpatialOperand{.shape = {.width = kOne, .height = kTwo, .channels = kOne, .images = kOne},
                         .encoding = format::Encoding::kI32},
};
const std::array kCondExpectedOutputs{
    RecipeSpatialShape{.width = kOne, .height = kOne, .channels = kFlowOutChannels, .images = kOne},
};
const StageRecipe kCondFlowRecipe{.name = "flow",
                                  .role = StageRole::kDenoiser,
                                  .stream_width = kFlowWidth,
                                  .primary_input = kCondPrimary,
                                  .host_ports = kCondHostPorts,
                                  .steps = kCondSteps,
                                  .exports = kCondExports,
                                  .expected_outputs = kCondExpectedOutputs};

// Unconditional transformer stage recipe (takes pos_v on primary, writes updated z)
const std::array kUncondSteps{
    Node(kTIn),
    Node(kTOut),
    Node(kTAdaln),
    Node(kLatent),
    Node(kImgProj),
    Node(kIndEmb),
    Node(kUncondInit),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlockRepeat},
    Node(kOutCSilu),
    Node(kOutMod),
    Node(kUncondOutScale),
    Node(kUncondOutNorm),
    Node(kOutLin),
    Node(kCfgPos),
    Node(kEulerNext),
};
const std::array kUncondExports{Link("euler.next")};
const RecipeSpatialOperand kUncondPrimary{
    .shape = {.width = kOne, .height = kOne, .channels = kFlowOutChannels, .images = kOne}};
const std::array kUncondHostPorts{
    // 0: latent [1, latent_rows, 128, images]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kFlowInChannels, .images = kOne}},
    // 1: timestep sinusoid [1, 1, 4608, 1]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kFlowTimestepDim, .images = kOne}},
    // 2: image-only interleaved M-RoPE positions [latent_rows * images, 4, 1, 1] I32
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kFour, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    // 3: image-only token indicator [1, latent_rows, 1, images] I32
    RecipeSpatialOperand{.shape = {.width = kOne, .height = kOne, .channels = kOne, .images = kOne},
                         .encoding = format::Encoding::kI32},
    // 4: gw * delta [1, 1, 1, 1] F32
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kOne, .images = kOne}},
    // 5: (1 - gw) * delta [1, 1, 1, 1] F32
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kOne, .images = kOne}},
};
const std::array kUncondExpectedOutputs{
    RecipeSpatialShape{.width = kOne, .height = kOne, .channels = kFlowInChannels, .images = kOne},
};
const StageRecipe kUncondFlowRecipe{.name = "uncond_flow",
                                    .role = StageRole::kDenoiser,
                                    .stream_width = kFlowWidth,
                                    .primary_input = kUncondPrimary,
                                    .host_ports = kUncondHostPorts,
                                    .steps = kUncondSteps,
                                    .exports = kUncondExports,
                                    .expected_outputs = kUncondExpectedOutputs};

// --------------------------------------------------- Component config classification & ignored
// tensors
constexpr std::array<std::string_view, 1> kTextIgnored{"language_model.norm.weight"};
constexpr std::array<std::string_view, 1> kTextIgnoredPrefixes{"visual."};
constexpr std::array kTextAuxiliary{
    AuxiliaryNamespace{"vision_config.", "vision tower not used in text-to-image"},
    AuxiliaryNamespace{"image_token_id", "vision token id unused in text-to-image"},
    AuxiliaryNamespace{"video_token_id", "video token id unused in text-to-image"},
    AuxiliaryNamespace{"vision_start_token_id", "vision token id unused in text-to-image"},
    AuxiliaryNamespace{"vision_end_token_id", "vision token id unused in text-to-image"},
    AuxiliaryNamespace{"tie_word_embeddings", "text encoder has no lm_head"},
    AuxiliaryNamespace{"ideogram_fp8_weight_only",
                       "weight-only per-row FP8 quantization marker read by hf_quant"},
    AuxiliaryNamespace{"text_config.attention_dropout", "training dropout; inference is zero"},
    AuxiliaryNamespace{"text_config.bos_token_id", "tokenizer special id; prompt framing fixed"},
    AuxiliaryNamespace{"text_config.eos_token_id", "tokenizer special id; prompt framing fixed"},
    AuxiliaryNamespace{"text_config.initializer_range", "training weight initialization scale"},
    AuxiliaryNamespace{"text_config.max_position_embeddings", "training context limit"},
    AuxiliaryNamespace{"text_config.model_type", "sub-config architecture tag"},
    AuxiliaryNamespace{"text_config.use_cache", "HF KV-cache flag; text encoder runs stateless"},
    AuxiliaryNamespace{"text_config.dtype", "source storage dtype"},
    AuxiliaryNamespace{"text_config.rope_parameters.mrope_interleaved",
                       "text positions are identical across axes, reducing to 1D NeoX RoPE"},
    AuxiliaryNamespace{"text_config.rope_parameters.mrope_section",
                       "text positions are identical across axes, reducing to 1D NeoX RoPE"},
};
constexpr std::array<std::string_view, 1> kTextNullKeys{"text_config.pad_token_id"};

constexpr std::array<std::string_view, 4> kUncondIgnored{
    "llm_cond_norm.weight",
    "llm_cond_proj.weight",
    "llm_cond_proj.weight_scale",
    "llm_cond_proj.bias",
};
constexpr std::array kUncondAuxiliary{
    AuxiliaryNamespace{"adaln_dim", "shared with conditional transformer"},
    AuxiliaryNamespace{"attention_head_dim", "shared with conditional transformer"},
    AuxiliaryNamespace{"in_channels", "shared with conditional transformer"},
    AuxiliaryNamespace{"intermediate_size", "shared with conditional transformer"},
    AuxiliaryNamespace{"llm_features_dim", "unused in image-only unconditional branch"},
    AuxiliaryNamespace{"mrope_section", "shared with conditional transformer"},
    AuxiliaryNamespace{"norm_eps", "shared with conditional transformer"},
    AuxiliaryNamespace{"num_attention_heads", "shared with conditional transformer"},
    AuxiliaryNamespace{"rope_theta", "shared with conditional transformer"},
};

constexpr std::array<ImageComponentRule, 4> kComponents{{
    ImageComponentRule{.role = kText,
                       .stage = "text",
                       .stage_role = StageRole::kTextEncoder,
                       .kinds = kTextKinds,
                       .architectures = kTextArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = nullptr,
                       .ignored_tensors = kTextIgnored,
                       .ignored_tensor_prefixes = kTextIgnoredPrefixes,
                       .auxiliary = kTextAuxiliary,
                       .null_keys = kTextNullKeys},
    ImageComponentRule{.role = kFlow,
                       .stage = "flow",
                       .stage_role = StageRole::kDenoiser,
                       .kinds = kFlowKinds,
                       .architectures = kFlowArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kCondFlowRecipe},
    ImageComponentRule{.role = kUncond,
                       .stage = "uncond_flow",
                       .stage_role = StageRole::kDenoiser,
                       .kinds = kUncondKinds,
                       .architectures = kFlowArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kUncondFlowRecipe,
                       .ignored_tensors = kUncondIgnored,
                       .auxiliary = kUncondAuxiliary},
    ImageComponentRule{.role = kVae,
                       .stage = "decoder",
                       .stage_role = StageRole::kVae,
                       .kinds = kVaeKinds,
                       .architectures = kVaeArchitectures,
                       .containers = kSafetensorsContainer,
                       .mapping = &Ideogram4VaeMapping},
}};

// --------------------------------------------------- Family parameters
constexpr auto kVaePatchList = ex::V("patch_size");
constexpr auto kVaePatch0 = ex::At(kVaePatchList, 0);
constexpr auto kFlowHeadsKey = ex::V("num_attention_heads");
constexpr auto kFlowHeadDimKey = ex::V("attention_head_dim");
constexpr auto kFlowWidthExpr = E(K::kMultiply, kFlowHeadsKey, kFlowHeadDimKey);

constexpr std::array<ImageParamRule, 41> kParams{{
    // text_encoder/config.json: Qwen3VLModel (text_config.*)
    {kImageTextKind, "layers", kText, {}, ex::V("text_config.num_hidden_layers")},
    {kImageTextKind, "width", kText, {}, ex::V("text_config.hidden_size")},
    {kImageTextKind, "heads", kText, {}, ex::V("text_config.num_attention_heads")},
    {kImageTextKind, "kv_heads", kText, {}, ex::V("text_config.num_key_value_heads")},
    {kImageTextKind, "head_dim", kText, {}, ex::V("text_config.head_dim")},
    {kImageTextKind, "ffn", kText, {}, ex::V("text_config.intermediate_size")},
    {kImageTextKind, "vocab", kText, {}, ex::V("text_config.vocab_size")},
    {kImageTextKind, "rms_eps", kText, {}, ex::V("text_config.rms_norm_eps")},
    {kImageTextKind, "rope_theta", kText, {}, ex::V("text_config.rope_parameters.rope_theta")},
    // 13 interleaved layer taps: 1-based {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36}
    {kImageTextKind, "hidden_layer_first", {}, {}, I(1)},
    {kImageTextKind, "hidden_layer_stride", {}, {}, I(3)},
    {kImageTextKind, "hidden_layer_count", {}, {}, I(13)},
    {kImageTextKind, "hidden_layer_last", {}, {}, I(36)},
    {kImageTextKind, "hidden_layer_interleave", {}, {}, I(1)},
    // transformer/config.json: Ideogram4Transformer2DModel
    {kImageFlowKind, "blocks", kFlow, {}, ex::V("num_layers")},
    {kImageFlowKind, "heads", kFlow, {}, ex::V("num_attention_heads")},
    {kImageFlowKind, "head_dim", kFlow, {}, ex::V("attention_head_dim")},
    {kImageFlowKind, "mlp_width", kFlow, {}, ex::V("intermediate_size")},
    {kImageFlowKind, "adaln_dim", kFlow, {}, ex::V("adaln_dim")},
    {kImageFlowKind, "in_channels", kFlow, {}, ex::V("in_channels")},
    {kImageFlowKind, "out_channels", kFlow, {}, ex::V("in_channels")},
    {kImageFlowKind, "context", kFlow, {}, ex::V("llm_features_dim")},
    {kImageFlowKind, "timestep_dim", kFlow, {}, kFlowWidthExpr},
    {kImageFlowKind, "rope_axes", kFlow, {}, ex::V("mrope_section")},
    {kImageFlowKind, "rope_theta", kFlow, {}, ex::V("rope_theta")},
    {kImageFlowKind, "eps", kFlow, {}, ex::V("norm_eps")},
    {kImageFlowKind, "timestep_divisor", {}, {}, R(1.0)},
    {kImageFlowKind, "timestep_scale", {}, {}, R(10000.0)},
    {kImageFlowKind, "timestep_period", {}, {}, R(10000.0)},
    // unconditional_transformer/config.json
    {kImageUncondFlowKind, "blocks", kUncond, {}, ex::V("num_layers")},
    // scheduler/scheduler_config.json
    {kImageScheduleKind, "train_timesteps", {}, kScheduler, ex::V("num_train_timesteps")},
    {kImageScheduleKind, "base_image_seq_len", {}, kScheduler, ex::V("base_image_seq_len")},
    {kImageScheduleKind, "max_image_seq_len", {}, kScheduler, ex::V("max_image_seq_len")},
    {kImageScheduleKind, "base_shift", {}, kScheduler, ex::V("base_shift")},
    {kImageScheduleKind, "max_shift", {}, kScheduler, ex::V("max_shift")},
    // vae/config.json: AutoencoderKLFlux2
    {kImageVaeKind, "z_dim", kVae, {}, ex::V("latent_channels")},
    {kImageVaeKind, "block_out_channels", kVae, {}, ex::V("block_out_channels")},
    {kImageVaeKind, "res_blocks", kVae, {}, ex::V("layers_per_block")},
    {kImageVaeKind, "out_channels", kVae, {}, ex::V("out_channels")},
    {kImageVaeKind, "spatial_factor", {}, {}, I(16)},
    {kImageVaeKind, "patch_size", kVae, {}, kVaePatch0},
}};

constexpr std::array<ImageRequirement, 7> kRequirements{{
    {.role = kText,
     .key = "text_config.attention_bias",
     .type = ValueType::kBool,
     .value = {.flag = false}},
    {.role = kText, .key = "text_config.hidden_act", .value = {.text = "silu"}},
    {.role = kText,
     .key = "text_config.rope_parameters.rope_type",
     .value = {.text = "default"},
     .optional = true},
    {.role = kVae, .key = "act_fn", .value = {.text = "silu"}},
    {.role = kVae,
     .key = "mid_block_add_attention",
     .type = ValueType::kBool,
     .value = {.flag = true}},
    {.role = kVae, .key = "use_post_quant_conv", .type = ValueType::kBool, .value = {.flag = true}},
    {.role = kVae, .key = "norm_num_groups", .type = ValueType::kInt, .value = {.integer = 32}},
}};

constexpr model::ImageNames kNames{
    .text =
        {
            .embedding = "language_model.embed_tokens.weight",
            .layer =
                {
                    "language_model.layers.{layer}.input_layernorm.weight",
                    "language_model.layers.{layer}.self_attn.q_proj.weight",
                    "language_model.layers.{layer}.self_attn.k_proj.weight",
                    "language_model.layers.{layer}.self_attn.v_proj.weight",
                    "language_model.layers.{layer}.self_attn.o_proj.weight",
                    "language_model.layers.{layer}.self_attn.q_norm.weight",
                    "language_model.layers.{layer}.self_attn.k_norm.weight",
                    "language_model.layers.{layer}.post_attention_layernorm.weight",
                    "language_model.layers.{layer}.mlp.gate_proj.weight",
                    "language_model.layers.{layer}.mlp.up_proj.weight",
                    "language_model.layers.{layer}.mlp.down_proj.weight",
                },
        },
    .denoiser = {},
    .vae = {},
};

constexpr PolicyRule kPolicy{.text =
                                 "max_decode_rows 16\n"
                                 "rank sm_121 llmp.gemm.bf16_lt 0\n"};
constexpr ServingRecipe kServing{
    .family = "Ideogram", .name = "Ideogram4", .serving_rule = &kPolicy};

constexpr std::array<ImageHostInput, 12> kHostInputs{{
    {.stage = 0, .slot = 0, .value = ImageInputValue::kPromptIds},
    {.stage = 0, .slot = 1, .value = ImageInputValue::kTextPositions},
    {.stage = 0, .slot = 2, .value = ImageInputValue::kTextCausalMask},
    {.stage = 1, .slot = 2, .value = ImageInputValue::kTimestepSinusoid},
    {.stage = 1, .slot = 3, .value = ImageInputValue::kJointPositions},
    {.stage = 1, .slot = 4, .value = ImageInputValue::kTokenIndicator},
    {.stage = 2, .slot = 2, .value = ImageInputValue::kTimestepSinusoid},
    {.stage = 2, .slot = 3, .value = ImageInputValue::kJointPositions},
    {.stage = 2, .slot = 4, .value = ImageInputValue::kTokenIndicator},
    {.stage = 2, .slot = 5, .value = ImageInputValue::kEulerDelta},
    {.stage = 2, .slot = 6, .value = ImageInputValue::kEulerDeltaUncond},
    {.stage = 3, .slot = 1, .value = ImageInputValue::kLatentAffine},
}};

}  // namespace

const ImageMapping& Ideogram4Mapping() {
  static constexpr ImageMapping kMapping{.architecture = "Ideogram4Pipeline",
                                         .version = 1,
                                         .components = kComponents,
                                         .params = kParams,
                                         .requirements = kRequirements,
                                         .names = kNames,
                                         .serving = &kServing,
                                         .tokenizer = "tokenizer/tokenizer.json",
                                         .prompt = "ideogram_4",
                                         .host_inputs = kHostInputs};
  return kMapping;
}

}  // namespace llmp::spec::mappings
