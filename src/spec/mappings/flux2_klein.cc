// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/flux2_klein.h"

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
constexpr std::string_view kVae = "vae";
constexpr std::string_view kScheduler = "scheduler/scheduler_config.json";

constexpr std::array<std::string_view, 1> kTextKinds{kImageTextKind};
constexpr std::array<std::string_view, 2> kFlowKinds{kImageFlowKind, kImageScheduleKind};
constexpr std::array<std::string_view, 1> kVaeKinds{kImageVaeKind};
constexpr std::array<std::string_view, 2> kTextArchitectures{"qwen3", "Qwen3ForCausalLM"};
constexpr std::array<std::string_view, 1> kFlowArchitectures{"Flux2Transformer2DModel"};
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

// --------------------------------------------------- Flux2Transformer2DModel recipe
constexpr auto kFlowContext = F("image.flow_transformer.context");
constexpr auto kFlowHeads = F("image.flow_transformer.heads");
constexpr auto kFlowHeadDim = F("image.flow_transformer.head_dim");
constexpr auto kFlowWidth = E(K::kMultiply, kFlowHeads, kFlowHeadDim);
constexpr auto kFlowMlpRatio = F("image.flow_transformer.mlp_ratio");
constexpr auto kFlowMlp = E(K::kMultiply, kFlowWidth, kFlowMlpRatio);
constexpr auto kFlowEpsReal = F("image.flow_transformer.eps");
constexpr auto kFlowEps = U(K::kFloat32, kFlowEpsReal);
constexpr auto kFlowRopeTheta = F("image.flow_transformer.rope_theta");
constexpr auto kFlowRopeAxes = F("image.flow_transformer.rope_axes");
constexpr auto kFlowTimestepDim = F("image.flow_transformer.timestep_dim");
constexpr auto kFlowInChannels = F("image.flow_transformer.in_channels");
constexpr auto kFlowOutChannels = F("image.flow_transformer.out_channels");
constexpr auto kFlowBlocks = F("image.flow_transformer.blocks");
constexpr auto kFlowSingleBlocks = F("image.flow_transformer.single_blocks");

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kSix = I(6);
constexpr auto kTwoWidth = E(K::kMultiply, kTwo, kFlowWidth);
constexpr auto kThreeWidth = E(K::kMultiply, kThree, kFlowWidth);
constexpr auto kSixWidth = E(K::kMultiply, kSix, kFlowWidth);
constexpr auto kTwoMlp = E(K::kMultiply, kTwo, kFlowMlp);
constexpr auto kSingleProjOut = E(K::kAdd, kThreeWidth, kTwoMlp);
constexpr auto kSingleOutIn = E(K::kAdd, kFlowWidth, kFlowMlp);

constexpr auto kRopeAxis0 = ex::At(kFlowRopeAxes, 0);
constexpr auto kRopeAxis1 = ex::At(kFlowRopeAxes, 1);
constexpr auto kRopeAxis2 = ex::At(kFlowRopeAxes, 2);
constexpr auto kRopeAxis3 = ex::At(kFlowRopeAxes, 3);

// 1. Timestep embedder & shared modulations (host port 1 = timestep sinusoid [1, 2, 256, 1])
const std::array kT0P{P("in_channels", kFlowTimestepDim), P("out_channels", kFlowWidth),
                      P("silu", B(true))};
const std::array kT1P{P("in_channels", kFlowWidth), P("out_channels", kFlowWidth),
                      P("silu", B(false))};
const std::array kSiluP{P("activation", S("silu"))};
const std::array kModDoubleP{P("in_channels", kFlowWidth), P("out_channels", kSixWidth),
                             P("silu", B(false))};
const std::array kModSingleP{P("in_channels", kFlowWidth), P("out_channels", kThreeWidth),
                             P("silu", B(false))};
const std::array kModOutP{P("in_channels", kFlowWidth), P("out_channels", kTwoWidth),
                          P("silu", B(false))};
const std::array kT0W{W("weight", "time_guidance_embed.timestep_embedder.linear_1.weight")};
const std::array kT1W{W("weight", "time_guidance_embed.timestep_embedder.linear_2.weight")};
const std::array kModImgW{W("weight", "double_stream_modulation_img.linear.weight")};
const std::array kModTxtW{W("weight", "double_stream_modulation_txt.linear.weight")};
const std::array kModSingleW{W("weight", "single_stream_modulation.linear.weight")};
const std::array kModOutW{W("weight", "norm_out.linear.weight")};

const RecipeNode kT0{.name = "time.0",
                     .component_kind = "projection.spatial",
                     .params = kT0P,
                     .weights = kT0W,
                     .input = H(1)};
const RecipeNode kT1{.name = "time.1",
                     .component_kind = "projection.spatial",
                     .params = kT1P,
                     .weights = kT1W,
                     .input = Link("time.0")};
const RecipeNode kTSilu{.name = "time.silu",
                        .component_kind = "activation.elementwise",
                        .params = kSiluP,
                        .input = Link("time.1")};
const RecipeNode kModImg{.name = "mod.img",
                         .component_kind = "projection.spatial",
                         .params = kModDoubleP,
                         .weights = kModImgW,
                         .input = Link("time.silu")};
const RecipeNode kModTxt{.name = "mod.txt",
                         .component_kind = "projection.spatial",
                         .params = kModDoubleP,
                         .weights = kModTxtW,
                         .input = Link("time.silu")};
const RecipeNode kModSingle{.name = "mod.single",
                            .component_kind = "projection.spatial",
                            .params = kModSingleP,
                            .weights = kModSingleW,
                            .input = Link("time.silu")};
const RecipeNode kModOut{.name = "mod.out",
                         .component_kind = "projection.spatial",
                         .params = kModOutP,
                         .weights = kModOutW,
                         .input = Link("time.silu")};

// 2. Input projections: context_embedder (text) and x_embedder (latent from host port 0)
const std::array kTxtInP{P("in_channels", kFlowContext), P("out_channels", kFlowWidth)};
const std::array kTxtInW{W("weight", "context_embedder.weight")};
const RecipeNode kTxtIn{.name = "txt.in",
                        .component_kind = "projection.spatial",
                        .params = kTxtInP,
                        .weights = kTxtInW,
                        .input = StageInput()};

const std::array kLatentP{P("start", kZero), P("rows", kOne, "latent_rows"),
                          P("input_rows", kOne, "latent_rows")};
const RecipeNode kLatent{
    .name = "latent", .component_kind = "slice.spatial", .params = kLatentP, .input = H(0)};
const std::array kImgInP{P("in_channels", kFlowInChannels), P("out_channels", kFlowWidth)};
const std::array kImgInW{W("weight", "x_embedder.weight")};
const RecipeNode kImgIn{.name = "img.in",
                        .component_kind = "projection.spatial",
                        .params = kImgInP,
                        .weights = kImgInW,
                        .input = Link("latent")};

const std::array kConcatSeqP{P("axis", kOne)};
const std::array kConcatChP{P("axis", kTwo)};
const RecipeNode kJointInit{.name = "joint.init",
                            .component_kind = "concat.spatial",
                            .params = kConcatSeqP,
                            .input = Link("txt.in"),
                            .auxiliary = Link("img.in"),
                            .has_auxiliary = true};

// 3. Expanded modulation slices (broadcast across each stream's rows via condition.rows)
const std::array kCond6_0P{P("quarter", I(0)), P("quarters", kSix), P("prefix_rows", kZero)};
const std::array kCond6_1P{P("quarter", I(1)), P("quarters", kSix), P("prefix_rows", kZero)};
const std::array kCond6_2P{P("quarter", I(2)), P("quarters", kSix), P("prefix_rows", kZero)};
const std::array kCond6_3P{P("quarter", I(3)), P("quarters", kSix), P("prefix_rows", kZero)};
const std::array kCond6_4P{P("quarter", I(4)), P("quarters", kSix), P("prefix_rows", kZero)};
const std::array kCond6_5P{P("quarter", I(5)), P("quarters", kSix), P("prefix_rows", kZero)};
const std::array kCond3_0P{P("quarter", I(0)), P("quarters", kThree), P("prefix_rows", kZero)};
const std::array kCond3_1P{P("quarter", I(1)), P("quarters", kThree), P("prefix_rows", kZero)};
const std::array kCond3_2P{P("quarter", I(2)), P("quarters", kThree), P("prefix_rows", kZero)};
const std::array kCond2_0P{P("quarter", I(0)), P("quarters", kTwo), P("prefix_rows", kZero)};
const std::array kCond2_1P{P("quarter", I(1)), P("quarters", kTwo), P("prefix_rows", kZero)};

const RecipeNode kImgShiftMsa{.name = "c.img.shift_msa",
                              .component_kind = "condition.rows",
                              .params = kCond6_0P,
                              .input = Link("img.in"),
                              .auxiliary = Link("mod.img"),
                              .has_auxiliary = true};
const RecipeNode kImgScaleMsa{.name = "c.img.scale_msa",
                              .component_kind = "condition.rows",
                              .params = kCond6_1P,
                              .input = Link("img.in"),
                              .auxiliary = Link("mod.img"),
                              .has_auxiliary = true};
const RecipeNode kImgGateMsa{.name = "c.img.gate_msa",
                             .component_kind = "condition.rows",
                             .params = kCond6_2P,
                             .input = Link("img.in"),
                             .auxiliary = Link("mod.img"),
                             .has_auxiliary = true};
const RecipeNode kImgShiftMlp{.name = "c.img.shift_mlp",
                              .component_kind = "condition.rows",
                              .params = kCond6_3P,
                              .input = Link("img.in"),
                              .auxiliary = Link("mod.img"),
                              .has_auxiliary = true};
const RecipeNode kImgScaleMlp{.name = "c.img.scale_mlp",
                              .component_kind = "condition.rows",
                              .params = kCond6_4P,
                              .input = Link("img.in"),
                              .auxiliary = Link("mod.img"),
                              .has_auxiliary = true};
const RecipeNode kImgGateMlp{.name = "c.img.gate_mlp",
                             .component_kind = "condition.rows",
                             .params = kCond6_5P,
                             .input = Link("img.in"),
                             .auxiliary = Link("mod.img"),
                             .has_auxiliary = true};

const RecipeNode kTxtShiftMsa{.name = "c.txt.shift_msa",
                              .component_kind = "condition.rows",
                              .params = kCond6_0P,
                              .input = Link("txt.in"),
                              .auxiliary = Link("mod.txt"),
                              .has_auxiliary = true};
const RecipeNode kTxtScaleMsa{.name = "c.txt.scale_msa",
                              .component_kind = "condition.rows",
                              .params = kCond6_1P,
                              .input = Link("txt.in"),
                              .auxiliary = Link("mod.txt"),
                              .has_auxiliary = true};
const RecipeNode kTxtGateMsa{.name = "c.txt.gate_msa",
                             .component_kind = "condition.rows",
                             .params = kCond6_2P,
                             .input = Link("txt.in"),
                             .auxiliary = Link("mod.txt"),
                             .has_auxiliary = true};
const RecipeNode kTxtShiftMlp{.name = "c.txt.shift_mlp",
                              .component_kind = "condition.rows",
                              .params = kCond6_3P,
                              .input = Link("txt.in"),
                              .auxiliary = Link("mod.txt"),
                              .has_auxiliary = true};
const RecipeNode kTxtScaleMlp{.name = "c.txt.scale_mlp",
                              .component_kind = "condition.rows",
                              .params = kCond6_4P,
                              .input = Link("txt.in"),
                              .auxiliary = Link("mod.txt"),
                              .has_auxiliary = true};
const RecipeNode kTxtGateMlp{.name = "c.txt.gate_mlp",
                             .component_kind = "condition.rows",
                             .params = kCond6_5P,
                             .input = Link("txt.in"),
                             .auxiliary = Link("mod.txt"),
                             .has_auxiliary = true};

const RecipeNode kSinShift{.name = "c.sin.shift",
                           .component_kind = "condition.rows",
                           .params = kCond3_0P,
                           .input = Link("joint.init"),
                           .auxiliary = Link("mod.single"),
                           .has_auxiliary = true};
const RecipeNode kSinScale{.name = "c.sin.scale",
                           .component_kind = "condition.rows",
                           .params = kCond3_1P,
                           .input = Link("joint.init"),
                           .auxiliary = Link("mod.single"),
                           .has_auxiliary = true};
const RecipeNode kSinGate{.name = "c.sin.gate",
                          .component_kind = "condition.rows",
                          .params = kCond3_2P,
                          .input = Link("joint.init"),
                          .auxiliary = Link("mod.single"),
                          .has_auxiliary = true};

// AdaLayerNormContinuous: chunk 0 = scale, chunk 1 = shift
const RecipeNode kOutScale{.name = "c.out.scale",
                           .component_kind = "condition.rows",
                           .params = kCond2_0P,
                           .input = Link("img.in"),
                           .auxiliary = Link("mod.out"),
                           .has_auxiliary = true};
const RecipeNode kOutShift{.name = "c.out.shift",
                           .component_kind = "condition.rows",
                           .params = kCond2_1P,
                           .input = Link("img.in"),
                           .auxiliary = Link("mod.out"),
                           .has_auxiliary = true};

// Shared block parameter arrays
const std::array kAdaptiveP{P("side", S("scale")), P("eps", kFlowEps)};
const std::array kLinearGateP{P("side", S("gate")), P("tanh", B(false))};
const std::array kProjWWP{P("in_channels", kFlowWidth), P("out_channels", kFlowWidth)};
const std::array kHeadNormP{P("heads", kFlowHeads), P("head_dim", kFlowHeadDim),
                            P("eps", kFlowEps)};
const std::array kJointAttnP{P("heads", kFlowHeads),      P("rope_axis0", kRopeAxis0),
                             P("rope_axis1", kRopeAxis1), P("rope_axis2", kRopeAxis2),
                             P("rope_axis3", kRopeAxis3), P("rope_base", kFlowRopeTheta)};
const std::array kFfInP{P("in_channels", kFlowWidth), P("out_channels", kTwoMlp)};
const std::array kFfOutP{P("in_channels", kFlowMlp), P("out_channels", kFlowWidth)};
const std::array kSwiGluP{P("activation", S("swiglu"))};
const std::array kSliceTxtP{P("start", kZero), P("rows", kOne, "text_rows"),
                            P("input_rows", kTwo, "joint_rows")};
const std::array kSliceImgP{P("start", kOne, "text_rows"), P("rows", kOne, "latent_rows"),
                            P("input_rows", kTwo, "joint_rows")};

// 4. Double-stream block body (repeated `num_layers` = 8 times)
const std::array kDImgQW{W("weight", "transformer_blocks.{block}.attn.to_q.weight")};
const std::array kDImgKW{W("weight", "transformer_blocks.{block}.attn.to_k.weight")};
const std::array kDImgVW{W("weight", "transformer_blocks.{block}.attn.to_v.weight")};
const std::array kDImgQNW{W("weight", "transformer_blocks.{block}.attn.norm_q.weight")};
const std::array kDImgKNW{W("weight", "transformer_blocks.{block}.attn.norm_k.weight")};
const std::array kDImgOutW{W("weight", "transformer_blocks.{block}.attn.to_out.0.weight")};
const std::array kDTxtQW{W("weight", "transformer_blocks.{block}.attn.add_q_proj.weight")};
const std::array kDTxtKW{W("weight", "transformer_blocks.{block}.attn.add_k_proj.weight")};
const std::array kDTxtVW{W("weight", "transformer_blocks.{block}.attn.add_v_proj.weight")};
const std::array kDTxtQNW{W("weight", "transformer_blocks.{block}.attn.norm_added_q.weight")};
const std::array kDTxtKNW{W("weight", "transformer_blocks.{block}.attn.norm_added_k.weight")};
const std::array kDTxtOutW{W("weight", "transformer_blocks.{block}.attn.to_add_out.weight")};
const std::array kDImgFfInW{W("weight", "transformer_blocks.{block}.ff.linear_in.weight")};
const std::array kDImgFfOutW{W("weight", "transformer_blocks.{block}.ff.linear_out.weight")};
const std::array kDTxtFfInW{W("weight", "transformer_blocks.{block}.ff_context.linear_in.weight")};
const std::array kDTxtFfOutW{
    W("weight", "transformer_blocks.{block}.ff_context.linear_out.weight")};

const RecipeNode kDTxtSlice{.name = "d.{block}.txt",
                            .component_kind = "slice.spatial",
                            .params = kSliceTxtP,
                            .input = Link("d.stream.{block}")};
const RecipeNode kDImgSlice{.name = "d.{block}.img",
                            .component_kind = "slice.spatial",
                            .params = kSliceImgP,
                            .input = Link("d.stream.{block}")};

const RecipeNode kDImgN1a{.name = "d.{block}.img.n1a",
                          .component_kind = "norm.adaptive",
                          .params = kAdaptiveP,
                          .input = Link("d.{block}.img"),
                          .auxiliary = Link("c.img.scale_msa"),
                          .has_auxiliary = true};
const RecipeNode kDImgN1{.name = "d.{block}.img.n1",
                         .component_kind = "residual.spatial",
                         .input = Link("d.{block}.img.n1a"),
                         .auxiliary = Link("c.img.shift_msa"),
                         .has_auxiliary = true};
const RecipeNode kDTxtN1a{.name = "d.{block}.txt.n1a",
                          .component_kind = "norm.adaptive",
                          .params = kAdaptiveP,
                          .input = Link("d.{block}.txt"),
                          .auxiliary = Link("c.txt.scale_msa"),
                          .has_auxiliary = true};
const RecipeNode kDTxtN1{.name = "d.{block}.txt.n1",
                         .component_kind = "residual.spatial",
                         .input = Link("d.{block}.txt.n1a"),
                         .auxiliary = Link("c.txt.shift_msa"),
                         .has_auxiliary = true};

const RecipeNode kDImgQ0{.name = "d.{block}.img.q0",
                         .component_kind = "projection.spatial",
                         .params = kProjWWP,
                         .weights = kDImgQW,
                         .input = Link("d.{block}.img.n1"),
                         .group = RecipeGroupKind::kLayer,
                         .group_index = ex::Idx("block")};
const RecipeNode kDImgQ{.name = "d.{block}.img.q",
                        .component_kind = "norm.head",
                        .params = kHeadNormP,
                        .weights = kDImgQNW,
                        .input = Link("d.{block}.img.q0"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("block")};
const RecipeNode kDImgK0{.name = "d.{block}.img.k0",
                         .component_kind = "projection.spatial",
                         .params = kProjWWP,
                         .weights = kDImgKW,
                         .input = Link("d.{block}.img.n1"),
                         .group = RecipeGroupKind::kLayer,
                         .group_index = ex::Idx("block")};
const RecipeNode kDImgK{.name = "d.{block}.img.k",
                        .component_kind = "norm.head",
                        .params = kHeadNormP,
                        .weights = kDImgKNW,
                        .input = Link("d.{block}.img.k0"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("block")};
const RecipeNode kDImgV{.name = "d.{block}.img.v",
                        .component_kind = "projection.spatial",
                        .params = kProjWWP,
                        .weights = kDImgVW,
                        .input = Link("d.{block}.img.n1"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("block")};

const RecipeNode kDTxtQ0{.name = "d.{block}.txt.q0",
                         .component_kind = "projection.spatial",
                         .params = kProjWWP,
                         .weights = kDTxtQW,
                         .input = Link("d.{block}.txt.n1"),
                         .group = RecipeGroupKind::kLayer,
                         .group_index = ex::Idx("block")};
const RecipeNode kDTxtQ{.name = "d.{block}.txt.q",
                        .component_kind = "norm.head",
                        .params = kHeadNormP,
                        .weights = kDTxtQNW,
                        .input = Link("d.{block}.txt.q0"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("block")};
const RecipeNode kDTxtK0{.name = "d.{block}.txt.k0",
                         .component_kind = "projection.spatial",
                         .params = kProjWWP,
                         .weights = kDTxtKW,
                         .input = Link("d.{block}.txt.n1"),
                         .group = RecipeGroupKind::kLayer,
                         .group_index = ex::Idx("block")};
const RecipeNode kDTxtK{.name = "d.{block}.txt.k",
                        .component_kind = "norm.head",
                        .params = kHeadNormP,
                        .weights = kDTxtKNW,
                        .input = Link("d.{block}.txt.k0"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("block")};
const RecipeNode kDTxtV{.name = "d.{block}.txt.v",
                        .component_kind = "projection.spatial",
                        .params = kProjWWP,
                        .weights = kDTxtVW,
                        .input = Link("d.{block}.txt.n1"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("block")};

const RecipeNode kDQ{.name = "d.{block}.q",
                     .component_kind = "concat.spatial",
                     .params = kConcatSeqP,
                     .input = Link("d.{block}.txt.q"),
                     .auxiliary = Link("d.{block}.img.q"),
                     .has_auxiliary = true};
const RecipeNode kDK{.name = "d.{block}.k",
                     .component_kind = "concat.spatial",
                     .params = kConcatSeqP,
                     .input = Link("d.{block}.txt.k"),
                     .auxiliary = Link("d.{block}.img.k"),
                     .has_auxiliary = true};
const RecipeNode kDV{.name = "d.{block}.v",
                     .component_kind = "concat.spatial",
                     .params = kConcatSeqP,
                     .input = Link("d.{block}.txt.v"),
                     .auxiliary = Link("d.{block}.img.v"),
                     .has_auxiliary = true};
const RecipeNode kDQK{.name = "d.{block}.qk",
                      .component_kind = "concat.spatial",
                      .params = kConcatChP,
                      .input = Link("d.{block}.q"),
                      .auxiliary = Link("d.{block}.k"),
                      .has_auxiliary = true};
const RecipeNode kDQKV{.name = "d.{block}.qkv",
                       .component_kind = "concat.spatial",
                       .params = kConcatChP,
                       .input = Link("d.{block}.qk"),
                       .auxiliary = Link("d.{block}.v"),
                       .has_auxiliary = true};
const RecipeNode kDAttn{.name = "d.{block}.attn",
                        .component_kind = "attention.spatial",
                        .params = kJointAttnP,
                        .input = Link("d.{block}.qkv"),
                        .carry = H(2),
                        .has_carry = true};

const RecipeNode kDAttnTxtS{.name = "d.{block}.attn.txts",
                            .component_kind = "slice.spatial",
                            .params = kSliceTxtP,
                            .input = Link("d.{block}.attn")};
const RecipeNode kDAttnImgS{.name = "d.{block}.attn.imgs",
                            .component_kind = "slice.spatial",
                            .params = kSliceImgP,
                            .input = Link("d.{block}.attn")};
const RecipeNode kDAttnTxt{.name = "d.{block}.attn.txt",
                           .component_kind = "projection.spatial",
                           .params = kProjWWP,
                           .weights = kDTxtOutW,
                           .input = Link("d.{block}.attn.txts"),
                           .group = RecipeGroupKind::kLayer,
                           .group_index = ex::Idx("block")};
const RecipeNode kDAttnImg{.name = "d.{block}.attn.img",
                           .component_kind = "projection.spatial",
                           .params = kProjWWP,
                           .weights = kDImgOutW,
                           .input = Link("d.{block}.attn.imgs"),
                           .group = RecipeGroupKind::kLayer,
                           .group_index = ex::Idx("block")};

const RecipeNode kDImg1{.name = "d.{block}.img.1",
                        .component_kind = "residual.gated",
                        .params = kLinearGateP,
                        .input = Link("d.{block}.attn.img"),
                        .auxiliary = Link("c.img.gate_msa"),
                        .carry = Link("d.{block}.img"),
                        .has_auxiliary = true,
                        .has_carry = true};
const RecipeNode kDImgN2a{.name = "d.{block}.img.n2a",
                          .component_kind = "norm.adaptive",
                          .params = kAdaptiveP,
                          .input = Link("d.{block}.img.1"),
                          .auxiliary = Link("c.img.scale_mlp"),
                          .has_auxiliary = true};
const RecipeNode kDImgN2{.name = "d.{block}.img.n2",
                         .component_kind = "residual.spatial",
                         .input = Link("d.{block}.img.n2a"),
                         .auxiliary = Link("c.img.shift_mlp"),
                         .has_auxiliary = true};
const RecipeNode kDImgFf0{.name = "d.{block}.img.ff0",
                          .component_kind = "projection.spatial",
                          .params = kFfInP,
                          .weights = kDImgFfInW,
                          .input = Link("d.{block}.img.n2"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = ex::Idx("block")};
const RecipeNode kDImgFf1{.name = "d.{block}.img.ff1",
                          .component_kind = "glu.halves",
                          .params = kSwiGluP,
                          .input = Link("d.{block}.img.ff0")};
const RecipeNode kDImgFf2{.name = "d.{block}.img.ff2",
                          .component_kind = "projection.spatial",
                          .params = kFfOutP,
                          .weights = kDImgFfOutW,
                          .input = Link("d.{block}.img.ff1"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = ex::Idx("block")};
const RecipeNode kDImgOut{.name = "d.{block}.img.out",
                          .component_kind = "residual.gated",
                          .params = kLinearGateP,
                          .input = Link("d.{block}.img.ff2"),
                          .auxiliary = Link("c.img.gate_mlp"),
                          .carry = Link("d.{block}.img.1"),
                          .has_auxiliary = true,
                          .has_carry = true};

const RecipeNode kDTxt1{.name = "d.{block}.txt.1",
                        .component_kind = "residual.gated",
                        .params = kLinearGateP,
                        .input = Link("d.{block}.attn.txt"),
                        .auxiliary = Link("c.txt.gate_msa"),
                        .carry = Link("d.{block}.txt"),
                        .has_auxiliary = true,
                        .has_carry = true};
const RecipeNode kDTxtN2a{.name = "d.{block}.txt.n2a",
                          .component_kind = "norm.adaptive",
                          .params = kAdaptiveP,
                          .input = Link("d.{block}.txt.1"),
                          .auxiliary = Link("c.txt.scale_mlp"),
                          .has_auxiliary = true};
const RecipeNode kDTxtN2{.name = "d.{block}.txt.n2",
                         .component_kind = "residual.spatial",
                         .input = Link("d.{block}.txt.n2a"),
                         .auxiliary = Link("c.txt.shift_mlp"),
                         .has_auxiliary = true};
const RecipeNode kDTxtFf0{.name = "d.{block}.txt.ff0",
                          .component_kind = "projection.spatial",
                          .params = kFfInP,
                          .weights = kDTxtFfInW,
                          .input = Link("d.{block}.txt.n2"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = ex::Idx("block")};
const RecipeNode kDTxtFf1{.name = "d.{block}.txt.ff1",
                          .component_kind = "glu.halves",
                          .params = kSwiGluP,
                          .input = Link("d.{block}.txt.ff0")};
const RecipeNode kDTxtFf2{.name = "d.{block}.txt.ff2",
                          .component_kind = "projection.spatial",
                          .params = kFfOutP,
                          .weights = kDTxtFfOutW,
                          .input = Link("d.{block}.txt.ff1"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = ex::Idx("block")};
const RecipeNode kDTxtOut{.name = "d.{block}.txt.out",
                          .component_kind = "residual.gated",
                          .params = kLinearGateP,
                          .input = Link("d.{block}.txt.ff2"),
                          .auxiliary = Link("c.txt.gate_mlp"),
                          .carry = Link("d.{block}.txt.1"),
                          .has_auxiliary = true,
                          .has_carry = true};

const RecipeNode kDNext{.name = "d.next.{block}",
                        .component_kind = "concat.spatial",
                        .params = kConcatSeqP,
                        .input = Link("d.{block}.txt.out"),
                        .auxiliary = Link("d.{block}.img.out"),
                        .has_auxiliary = true};

const std::array kDoubleSteps{
    Node(kDTxtSlice), Node(kDImgSlice), Node(kDImgN1a),   Node(kDImgN1),    Node(kDTxtN1a),
    Node(kDTxtN1),    Node(kDImgQ0),    Node(kDImgQ),     Node(kDImgK0),    Node(kDImgK),
    Node(kDImgV),     Node(kDTxtQ0),    Node(kDTxtQ),     Node(kDTxtK0),    Node(kDTxtK),
    Node(kDTxtV),     Node(kDQ),        Node(kDK),        Node(kDV),        Node(kDQK),
    Node(kDQKV),      Node(kDAttn),     Node(kDAttnTxtS), Node(kDAttnImgS), Node(kDAttnTxt),
    Node(kDAttnImg),  Node(kDImg1),     Node(kDImgN2a),   Node(kDImgN2),    Node(kDImgFf0),
    Node(kDImgFf1),   Node(kDImgFf2),   Node(kDImgOut),   Node(kDTxt1),     Node(kDTxtN2a),
    Node(kDTxtN2),    Node(kDTxtFf0),   Node(kDTxtFf1),   Node(kDTxtFf2),   Node(kDTxtOut),
    Node(kDNext),
};
const RecipeRepeat kDoubleRepeat{.index = "block",
                                 .count = kFlowBlocks,
                                 .body = kDoubleSteps,
                                 .input = Link("joint.init"),
                                 .input_name = "d.stream.{block}",
                                 .body_yield = "d.next.{block}",
                                 .yield = "stream.double"};

// 5. Single-stream parallel block body (repeated `num_single_layers` = 24 times)
constexpr auto kSBlockIdx = ex::Idx("sblock");
constexpr auto kSBlockGroup = E(K::kAdd, kSBlockIdx, kFlowBlocks);
const std::array kSProjP{P("in_channels", kFlowWidth), P("out_channels", kSingleProjOut)};
const std::array kSOutP{P("in_channels", kSingleOutIn), P("out_channels", kFlowWidth)};
const std::array kSliceQP{P("start", kZero), P("rows", kFlowWidth), P("input_rows", kSingleProjOut),
                          P("axis", kTwo)};
const std::array kSliceKP{P("start", kFlowWidth), P("rows", kFlowWidth),
                          P("input_rows", kSingleProjOut), P("axis", kTwo)};
const std::array kSliceVP{P("start", kTwoWidth), P("rows", kFlowWidth),
                          P("input_rows", kSingleProjOut), P("axis", kTwo)};
const std::array kSliceMlpP{P("start", kThreeWidth), P("rows", kTwoMlp),
                            P("input_rows", kSingleProjOut), P("axis", kTwo)};

const std::array kSProjW{
    W("weight", "single_transformer_blocks.{sblock}.attn.to_qkv_mlp_proj.weight")};
const std::array kSQNW{W("weight", "single_transformer_blocks.{sblock}.attn.norm_q.weight")};
const std::array kSKNW{W("weight", "single_transformer_blocks.{sblock}.attn.norm_k.weight")};
const std::array kSOutW{W("weight", "single_transformer_blocks.{sblock}.attn.to_out.weight")};

const RecipeNode kSN1a{.name = "s.{sblock}.n1a",
                       .component_kind = "norm.adaptive",
                       .params = kAdaptiveP,
                       .input = Link("s.stream.{sblock}"),
                       .auxiliary = Link("c.sin.scale"),
                       .has_auxiliary = true};
const RecipeNode kSN1{.name = "s.{sblock}.n1",
                      .component_kind = "residual.spatial",
                      .input = Link("s.{sblock}.n1a"),
                      .auxiliary = Link("c.sin.shift"),
                      .has_auxiliary = true};
const RecipeNode kSProj{.name = "s.{sblock}.proj",
                        .component_kind = "projection.spatial",
                        .params = kSProjP,
                        .weights = kSProjW,
                        .input = Link("s.{sblock}.n1"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = kSBlockGroup};
const RecipeNode kSQ0{.name = "s.{sblock}.q0",
                      .component_kind = "slice.spatial",
                      .params = kSliceQP,
                      .input = Link("s.{sblock}.proj")};
const RecipeNode kSQ{.name = "s.{sblock}.q",
                     .component_kind = "norm.head",
                     .params = kHeadNormP,
                     .weights = kSQNW,
                     .input = Link("s.{sblock}.q0"),
                     .group = RecipeGroupKind::kLayer,
                     .group_index = kSBlockGroup};
const RecipeNode kSK0{.name = "s.{sblock}.k0",
                      .component_kind = "slice.spatial",
                      .params = kSliceKP,
                      .input = Link("s.{sblock}.proj")};
const RecipeNode kSK{.name = "s.{sblock}.k",
                     .component_kind = "norm.head",
                     .params = kHeadNormP,
                     .weights = kSKNW,
                     .input = Link("s.{sblock}.k0"),
                     .group = RecipeGroupKind::kLayer,
                     .group_index = kSBlockGroup};
const RecipeNode kSV{.name = "s.{sblock}.v",
                     .component_kind = "slice.spatial",
                     .params = kSliceVP,
                     .input = Link("s.{sblock}.proj")};
const RecipeNode kSQK{.name = "s.{sblock}.qk",
                      .component_kind = "concat.spatial",
                      .params = kConcatChP,
                      .input = Link("s.{sblock}.q"),
                      .auxiliary = Link("s.{sblock}.k"),
                      .has_auxiliary = true};
const RecipeNode kSQKV{.name = "s.{sblock}.qkv",
                       .component_kind = "concat.spatial",
                       .params = kConcatChP,
                       .input = Link("s.{sblock}.qk"),
                       .auxiliary = Link("s.{sblock}.v"),
                       .has_auxiliary = true};
const RecipeNode kSAttn{.name = "s.{sblock}.attn",
                        .component_kind = "attention.spatial",
                        .params = kJointAttnP,
                        .input = Link("s.{sblock}.qkv"),
                        .carry = H(2),
                        .has_carry = true};
const RecipeNode kSMlpIn{.name = "s.{sblock}.mlp_in",
                         .component_kind = "slice.spatial",
                         .params = kSliceMlpP,
                         .input = Link("s.{sblock}.proj")};
const RecipeNode kSMlpOut{.name = "s.{sblock}.mlp_out",
                          .component_kind = "glu.halves",
                          .params = kSwiGluP,
                          .input = Link("s.{sblock}.mlp_in")};
const RecipeNode kSJoined{.name = "s.{sblock}.joined",
                          .component_kind = "concat.spatial",
                          .params = kConcatChP,
                          .input = Link("s.{sblock}.attn"),
                          .auxiliary = Link("s.{sblock}.mlp_out"),
                          .has_auxiliary = true};
const RecipeNode kSOut{.name = "s.{sblock}.out",
                       .component_kind = "projection.spatial",
                       .params = kSOutP,
                       .weights = kSOutW,
                       .input = Link("s.{sblock}.joined"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = kSBlockGroup};
const RecipeNode kSNext{.name = "s.next.{sblock}",
                        .component_kind = "residual.gated",
                        .params = kLinearGateP,
                        .input = Link("s.{sblock}.out"),
                        .auxiliary = Link("c.sin.gate"),
                        .carry = Link("s.stream.{sblock}"),
                        .has_auxiliary = true,
                        .has_carry = true};

const std::array kSingleSteps{
    Node(kSN1a),    Node(kSN1),     Node(kSProj), Node(kSQ0),   Node(kSQ),    Node(kSK0),
    Node(kSK),      Node(kSV),      Node(kSQK),   Node(kSQKV),  Node(kSAttn), Node(kSMlpIn),
    Node(kSMlpOut), Node(kSJoined), Node(kSOut),  Node(kSNext),
};
const RecipeRepeat kSingleRepeat{.index = "sblock",
                                 .count = kFlowSingleBlocks,
                                 .body = kSingleSteps,
                                 .input = Link("stream.double"),
                                 .input_name = "s.stream.{sblock}",
                                 .body_yield = "s.next.{sblock}",
                                 .yield = "stream.single"};

// 6. Output head & Euler step
const RecipeNode kSliceOut{.name = "image.out",
                           .component_kind = "slice.spatial",
                           .params = kSliceImgP,
                           .input = Link("stream.single")};
const RecipeNode kNormOutA{.name = "image.norm.a",
                           .component_kind = "norm.adaptive",
                           .params = kAdaptiveP,
                           .input = Link("image.out"),
                           .auxiliary = Link("c.out.scale"),
                           .has_auxiliary = true};
const RecipeNode kNormOut{.name = "image.norm",
                          .component_kind = "residual.spatial",
                          .input = Link("image.norm.a"),
                          .auxiliary = Link("c.out.shift"),
                          .has_auxiliary = true};
const std::array kProjectOutP{P("in_channels", kFlowWidth), P("out_channels", kFlowOutChannels)};
const std::array kProjectOutW{W("weight", "proj_out.weight")};
const RecipeNode kProjectOut{.name = "noise",
                             .component_kind = "projection.spatial",
                             .params = kProjectOutP,
                             .weights = kProjectOutW,
                             .input = Link("image.norm")};
const RecipeNode kEuler{.name = "euler",
                        .component_kind = "residual.scaled",
                        .input = Link("noise"),
                        .auxiliary = H(3),
                        .carry = Link("latent"),
                        .has_auxiliary = true,
                        .has_carry = true};

const std::array kFlowSteps{
    Node(kT0),
    Node(kT1),
    Node(kTSilu),
    Node(kModImg),
    Node(kModTxt),
    Node(kModSingle),
    Node(kModOut),
    Node(kTxtIn),
    Node(kLatent),
    Node(kImgIn),
    Node(kJointInit),
    Node(kImgShiftMsa),
    Node(kImgScaleMsa),
    Node(kImgGateMsa),
    Node(kImgShiftMlp),
    Node(kImgScaleMlp),
    Node(kImgGateMlp),
    Node(kTxtShiftMsa),
    Node(kTxtScaleMsa),
    Node(kTxtGateMsa),
    Node(kTxtShiftMlp),
    Node(kTxtScaleMlp),
    Node(kTxtGateMlp),
    Node(kSinShift),
    Node(kSinScale),
    Node(kSinGate),
    Node(kOutScale),
    Node(kOutShift),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kDoubleRepeat},
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kSingleRepeat},
    Node(kSliceOut),
    Node(kNormOutA),
    Node(kNormOut),
    Node(kProjectOut),
    Node(kEuler),
};
const std::array kFlowExports{Link("noise"), Link("euler")};
const RecipeSpatialOperand kFlowPrimary{
    .shape = {.width = kOne, .height = kOne, .channels = kFlowContext, .images = kOne}};
const std::array kFlowHostPorts{
    // 0: latent [1, latent_rows, 128, images]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kFlowInChannels, .images = kOne}},
    // 1: timestep sinusoid [1, 2, 256, 1]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kTwo, .channels = kFlowTimestepDim, .images = kOne}},
    // 2: 4-axis joint positions I32 [joint_rows, 4, 1, 1]
    RecipeSpatialOperand{.shape = {.width = kTwo, .height = I(4), .channels = kOne, .images = kOne},
                         .encoding = format::Encoding::kI32},
    // 3: Euler delta [1, 1, 1, 1]
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kOne, .channels = kOne, .images = kOne}},
};
const RecipeSpatialShape kFlowOutput{
    .width = kOne, .height = kOne, .channels = kFlowInChannels, .images = kOne};
const std::array kFlowOutputShapes{kFlowOutput, kFlowOutput};
const StageRecipe kFlowRecipe{.name = "flow",
                              .role = StageRole::kDenoiser,
                              .stream_width = kFlowWidth,
                              .primary_input = kFlowPrimary,
                              .host_ports = kFlowHostPorts,
                              .steps = kFlowSteps,
                              .exports = kFlowExports,
                              .expected_outputs = kFlowOutputShapes};

// --------------------------------------------------- component rules & config classification
// Qwen3ForCausalLM text encoder: Flux2Klein extracts layers (9, 18, 27) = after 0-indexed
// layers 8, 17, 26; layers 27..35, model.norm, and lm_head are never read.
constexpr std::array<std::string_view, 2> kTextIgnored{"lm_head.weight", "model.norm.weight"};
constexpr std::array<std::string_view, 9> kTextIgnoredPrefixes{
    "model.layers.27.", "model.layers.28.", "model.layers.29.",
    "model.layers.30.", "model.layers.31.", "model.layers.32.",
    "model.layers.33.", "model.layers.34.", "model.layers.35.",
};
constexpr std::array kTextAuxiliary{
    AuxiliaryNamespace{"attention_dropout", "training dropout; inference is deterministic"},
    AuxiliaryNamespace{"bos_token_id", "generation BOS token ID; encoder uses chat template"},
    AuxiliaryNamespace{"eos_token_id", "generation EOS token ID; encoder uses chat template"},
    AuxiliaryNamespace{"initializer_range", "training weight initialization"},
    AuxiliaryNamespace{"layer_types", "all full_attention layers"},
    AuxiliaryNamespace{"max_position_embeddings", "trained context; encoder pads to 512"},
    AuxiliaryNamespace{"max_window_layers", "sliding window unused (use_sliding_window=false)"},
    AuxiliaryNamespace{"tie_word_embeddings", "output head tying; encoder has no output head"},
    AuxiliaryNamespace{"use_cache", "decoder KV cache; text encoder is stateless"},
};
constexpr std::array<std::string_view, 2> kTextNullKeys{"rope_scaling", "sliding_window"};
constexpr std::array<std::string_view, 1> kFlowNullKeys{"out_channels"};

constexpr std::array kComponents{
    ImageComponentRule{.role = kText,
                       .stage = "text_encoder",
                       .stage_role = StageRole::kTextEncoder,
                       .kinds = kTextKinds,
                       .architectures = kTextArchitectures,
                       .containers = kSafetensorsContainer,
                       .ignored_tensors = kTextIgnored,
                       .ignored_tensor_prefixes = kTextIgnoredPrefixes,
                       .auxiliary = kTextAuxiliary,
                       .null_keys = kTextNullKeys},
    ImageComponentRule{.role = kFlow,
                       .stage = "denoiser",
                       .stage_role = StageRole::kDenoiser,
                       .kinds = kFlowKinds,
                       .architectures = kFlowArchitectures,
                       .containers = kSafetensorsContainer,
                       .recipe = &kFlowRecipe,
                       .null_keys = kFlowNullKeys},
    ImageComponentRule{.role = kVae,
                       .stage = "vae",
                       .stage_role = StageRole::kVae,
                       .kinds = kVaeKinds,
                       .architectures = kVaeArchitectures,
                       .containers = kSafetensorsContainer,
                       .mapping = &Flux2VaeMapping},
};

constexpr ImageParamRule Text(std::string_view param, std::string_view key) {
  return {.kind = kImageTextKind, .param = param, .role = kText, .value = ex::V(key)};
}
constexpr ImageParamRule TextConstant(std::string_view param, const RecipeValue& value) {
  return {.kind = kImageTextKind, .param = param, .value = value};
}
constexpr ImageParamRule Flow(std::string_view param, std::string_view key) {
  return {.kind = kImageFlowKind, .param = param, .role = kFlow, .value = ex::V(key)};
}
constexpr ImageParamRule FlowConstant(std::string_view param, const RecipeValue& value) {
  return {.kind = kImageFlowKind, .param = param, .value = value};
}
constexpr ImageParamRule Schedule(std::string_view param, std::string_view key) {
  return {.kind = kImageScheduleKind, .param = param, .file = kScheduler, .value = ex::V(key)};
}
constexpr ImageParamRule ScheduleConstant(std::string_view param, const RecipeValue& value) {
  return {.kind = kImageScheduleKind, .param = param, .value = value};
}
constexpr ImageParamRule Vae(std::string_view param, const RecipeValue& value) {
  return {.kind = kImageVaeKind, .param = param, .role = kVae, .value = value};
}
constexpr ImageParamRule VaeConstant(std::string_view param, const RecipeValue& value) {
  return {.kind = kImageVaeKind, .param = param, .value = value};
}

constexpr auto kVaePatchList = ex::V("patch_size");
constexpr auto kVaePatch0 = ex::At(kVaePatchList, 0);

constexpr std::array kParams{
    // text_encoder/config.json: Qwen3ForCausalLM
    Text("layers", "num_hidden_layers"),
    Text("width", "hidden_size"),
    Text("heads", "num_attention_heads"),
    Text("kv_heads", "num_key_value_heads"),
    Text("head_dim", "head_dim"),
    Text("ffn", "intermediate_size"),
    Text("vocab", "vocab_size"),
    Text("rms_eps", "rms_norm_eps"),
    Text("rope_theta", "rope_theta"),
    // Flux2KleinPipeline fixed text-encoding constants: 512 right-padded with <|endoftext|>,
    // hidden states from layers (9, 18, 27) = stride 9, 3 taps.
    TextConstant("max_sequence_length", I(512)),
    TextConstant("pad_token_id", I(151643)),
    TextConstant("hidden_layer_stride", I(9)),
    TextConstant("hidden_layer_count", I(3)),
    // transformer/config.json: Flux2Transformer2DModel
    Flow("blocks", "num_layers"),
    Flow("single_blocks", "num_single_layers"),
    Flow("heads", "num_attention_heads"),
    Flow("head_dim", "attention_head_dim"),
    Flow("mlp_ratio", "mlp_ratio"),
    Flow("in_channels", "in_channels"),
    Flow("out_channels", "in_channels"),  // out_channels is null -> defaults to in_channels
    Flow("context", "joint_attention_dim"),
    Flow("timestep_dim", "timestep_guidance_channels"),
    Flow("rope_axes", "axes_dims_rope"),
    Flow("rope_theta", "rope_theta"),
    Flow("eps", "eps"),
    FlowConstant("timestep_period", R(10000.0)),
    FlowConstant("timestep_scale", R(1000.0)),
    FlowConstant("timestep_divisor", R(1000.0)),
    // scheduler/scheduler_config.json: FlowMatchEulerDiscreteScheduler (empirical mu, no terminal
    // stretch)
    Schedule("train_timesteps", "num_train_timesteps"),
    Schedule("base_image_seq_len", "base_image_seq_len"),
    Schedule("max_image_seq_len", "max_image_seq_len"),
    Schedule("base_shift", "base_shift"),
    Schedule("max_shift", "max_shift"),
    ScheduleConstant("empirical_mu", I(1)),
    // vae/config.json: AutoencoderKLFlux2
    Vae("z_dim", ex::V("latent_channels")),
    Vae("block_out_channels", ex::V("block_out_channels")),
    Vae("res_blocks", ex::V("layers_per_block")),
    Vae("out_channels", ex::V("out_channels")),
    Vae("patch_size", kVaePatch0),
    Vae("norm_groups", ex::V("norm_num_groups")),
    Vae("batch_norm_eps", ex::V("batch_norm_eps")),
    // 8x VAE spatial compression * 2x2 patchify = 16x
    VaeConstant("spatial_factor", I(16)),
};

constexpr std::array kRequirements{
    ImageRequirement{.role = kText, .key = "hidden_act", .value = {.text = "silu"}},
    ImageRequirement{
        .role = kText, .key = "attention_bias", .type = ValueType::kBool, .value = {.flag = false}},
    ImageRequirement{.role = kText,
                     .key = "use_sliding_window",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
    ImageRequirement{
        .role = kFlow, .key = "patch_size", .type = ValueType::kInt, .value = {.integer = 1}},
    ImageRequirement{.role = kFlow,
                     .key = "guidance_embeds",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
    ImageRequirement{.role = kVae, .key = "act_fn", .value = {.text = "silu"}},
    ImageRequirement{.role = kVae,
                     .key = "mid_block_add_attention",
                     .type = ValueType::kBool,
                     .value = {.flag = true}},
    ImageRequirement{.role = kVae,
                     .key = "use_post_quant_conv",
                     .type = ValueType::kBool,
                     .value = {.flag = true}},
    ImageRequirement{
        .file = kScheduler, .key = "time_shift_type", .value = {.text = "exponential"}},
    ImageRequirement{.file = kScheduler,
                     .key = "use_dynamic_shifting",
                     .type = ValueType::kBool,
                     .value = {.flag = true}},
    ImageRequirement{.file = kScheduler,
                     .key = "invert_sigmas",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
    ImageRequirement{.file = kScheduler,
                     .key = "stochastic_sampling",
                     .type = ValueType::kBool,
                     .value = {.flag = false}},
};

constexpr PolicyRule kPolicy{.text =
                                 "max_decode_rows 16\n"
                                 "rank sm_121 llmp.gemm.bf16_lt 0\n"};

constexpr ServingRecipe kServing{
    .family = "FLUX.2", .name = "Flux2Klein", .serving_rule = &kPolicy};

constexpr std::array kHostInputs{
    ImageHostInput{0, 0, ImageInputValue::kPromptIds},
    ImageHostInput{0, 1, ImageInputValue::kTextPositions},
    ImageHostInput{0, 2, ImageInputValue::kTextCausalMask},
    ImageHostInput{1, 2, ImageInputValue::kTimestepSinusoid},
    ImageHostInput{1, 3, ImageInputValue::kJointPositions},
    ImageHostInput{1, 4, ImageInputValue::kEulerDelta},
};

}  // namespace

const ImageMapping& Flux2KleinMapping() {
  static constexpr ImageMapping kMapping{
      .architecture = "Flux2KleinPipeline",
      .version = 1,
      .components = kComponents,
      .params = kParams,
      .requirements = kRequirements,
      .names = {.text = {.embedding = "model.embed_tokens.weight",
                         .layer = {"model.layers.{layer}.input_layernorm.weight",
                                   "model.layers.{layer}.self_attn.q_proj.weight",
                                   "model.layers.{layer}.self_attn.k_proj.weight",
                                   "model.layers.{layer}.self_attn.v_proj.weight",
                                   "model.layers.{layer}.self_attn.o_proj.weight",
                                   "model.layers.{layer}.self_attn.q_norm.weight",
                                   "model.layers.{layer}.self_attn.k_norm.weight",
                                   "model.layers.{layer}.post_attention_layernorm.weight",
                                   "model.layers.{layer}.mlp.gate_proj.weight",
                                   "model.layers.{layer}.mlp.up_proj.weight",
                                   "model.layers.{layer}.mlp.down_proj.weight"}},
                .denoiser = {},
                .vae = {}},
      .serving = &kServing,
      .tokenizer = "tokenizer/tokenizer.json",
      .prompt = "flux2_klein",
      .host_inputs = kHostInputs};
  return kMapping;
}

}  // namespace llmp::spec::mappings
