// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Independent declarative StageRecipe and tensor-mapping specification for
// LTX-2.5 (architecture topology, shapes and tensor names as data;
// incorporates no upstream code).

#include "spec/mappings/ltx25.h"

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

constexpr std::array<std::string_view, 1> kTextKinds{kImageTextKind};
constexpr std::array<std::string_view, 2> kFlowKinds{kImageFlowKind, kImageScheduleKind};
constexpr std::array<std::string_view, 1> kVaeKinds{kImageVaeKind};

constexpr std::array<std::string_view, 1> kTextArchitectures{"gemma4_unified"};
constexpr std::array<std::string_view, 1> kFlowArchitectures{"AVTransformer3DModel"};
constexpr std::array<std::string_view, 1> kVaeArchitectures{"CausalVideoAutoencoder"};
constexpr std::array<std::string_view, 1> kSafetensorsContainer{"safetensors"};

using ex::B;
using ex::E;
using ex::I;
using ex::R;
using ex::S;
using ex::U;
using K = ExprKind;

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

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kFour = I(4);
constexpr auto kSix = I(6);
constexpr auto kNine = I(9);
constexpr auto kRealZero = R(0.0);
constexpr auto kRealOne = R(1.0);
constexpr auto kRealTwo = R(2.0);
constexpr auto kRealZeroF32 = U(K::kFloat32, kRealZero);
constexpr auto kRealOneF32 = U(K::kFloat32, kRealOne);
constexpr auto kRealTwoF32 = U(K::kFloat32, kRealTwo);
constexpr auto kOneE6 = R(1e-6);
constexpr auto kOneE6F32 = U(K::kFloat32, kOneE6);
constexpr auto kOneE8 = R(1e-8);
constexpr auto kOneE8F32 = U(K::kFloat32, kOneE8);
constexpr auto kConcatSeqP = std::array{P("axis", kOne)};
constexpr auto kConcatChP = std::array{P("axis", kTwo)};

// ============================================================================
// Stage 0: Gemma 4 12B Text Encoder + 49-layer Per-Token RMSNorm + Aggregate
// ============================================================================
constexpr auto kTeWidth = I(3840);
constexpr auto kTeFfn = I(15360);
constexpr auto kTeHeads = I(16);
constexpr auto kTeSlideKvHeads = I(8);
constexpr auto kTeSlideHeadDim = I(256);
constexpr auto kTeSlideQDim = I(4096);
constexpr auto kTeSlideKvDim = I(2048);
constexpr auto kTeFullKvHeads = I(1);
constexpr auto kTeFullHeadDim = I(512);
constexpr auto kTeFullQDim = I(8192);
constexpr auto kTeFullKvDim = I(512);
constexpr auto kTeAggIn = I(188160);  // 49 * 3840
constexpr auto kTeAggOut = I(4096);
// sqrt(3840.0) = 61.96773353931867, sqrt(4096.0 / 3840.0) = 1.0327955589886444
constexpr auto kGemmaEmbScale = R(61.96773353931867);
constexpr auto kLtxVidAggScale = R(1.0327955589886444);

const std::array kTeEmbScaleP{P("scale", U(K::kFloat32, kGemmaEmbScale)), P("bias", kRealZeroF32)};
const std::array kTeEmbW{W("table", "model.embed_tokens.weight")};
const RecipeNode kTeEmbRaw{.name = "te.emb_raw",
                           .component_kind = "embedding.token",
                           .weights = kTeEmbW,
                           .input = StageInput(),
                           .group = RecipeGroupKind::kTable};
const RecipeNode kTeEmb{.name = "te.emb",
                        .component_kind = "affine.scalar",
                        .params = kTeEmbScaleP,
                        .input = Link("te.emb_raw")};

const std::array kTeTapNormP{P("eps", kOneE6F32)};
const std::array kTeTapScaleP{P("scale", U(K::kFloat32, kLtxVidAggScale)), P("bias", kRealZeroF32)};
const RecipeNode kTeTap0Norm{.name = "te.tap0.norm",
                             .component_kind = "norm.pixel",
                             .params = kTeTapNormP,
                             .input = Link("te.emb")};
const RecipeNode kTeTap0{.name = "te.tap0",
                         .component_kind = "affine.scalar",
                         .params = kTeTapScaleP,
                         .input = Link("te.tap0.norm")};

// Shared per-layer params for Gemma 4 12B
const std::array kTeRmsP{P("channels", kTeWidth), P("eps", kOneE6F32)};
const std::array kTeSlideQP{P("in_channels", kTeWidth), P("out_channels", kTeSlideQDim)};
const std::array kTeSlideKP{P("in_channels", kTeWidth), P("out_channels", kTeSlideKvDim)};
const std::array kTeSlideOP{P("in_channels", kTeSlideQDim), P("out_channels", kTeWidth)};
const std::array kTeSlideQNormP{P("heads", kTeHeads), P("head_dim", kTeSlideHeadDim),
                                P("eps", kOneE6F32)};
const std::array kTeSlideKNormP{P("heads", kTeSlideKvHeads), P("head_dim", kTeSlideHeadDim),
                                P("eps", kOneE6F32)};
const std::array kTeSlideVNormP{P("heads", kTeSlideKvHeads), P("head_dim", kTeSlideHeadDim),
                                P("eps", kOneE6F32), P("weightless", B(true))};
const std::array kTeSlideQRopeP{P("heads", kTeHeads)};
const std::array kTeSlideKRopeP{P("heads", kTeSlideKvHeads)};
const std::array kTeSlideAttnP{P("heads", kTeHeads), P("kv_heads", kTeSlideKvHeads),
                               P("scale", kRealOneF32)};

const std::array kTeFullQP{P("in_channels", kTeWidth), P("out_channels", kTeFullQDim)};
const std::array kTeFullKP{P("in_channels", kTeWidth), P("out_channels", kTeFullKvDim)};
const std::array kTeFullOP{P("in_channels", kTeFullQDim), P("out_channels", kTeWidth)};
const std::array kTeFullQNormP{P("heads", kTeHeads), P("head_dim", kTeFullHeadDim),
                               P("eps", kOneE6F32)};
const std::array kTeFullKNormP{P("heads", kTeFullKvHeads), P("head_dim", kTeFullHeadDim),
                               P("eps", kOneE6F32)};
const std::array kTeFullVNormP{P("heads", kTeFullKvHeads), P("head_dim", kTeFullHeadDim),
                               P("eps", kOneE6F32), P("weightless", B(true))};
const std::array kTeFullQRopeP{P("heads", kTeHeads)};
const std::array kTeFullKRopeP{P("heads", kTeFullKvHeads)};
const std::array kTeFullAttnP{P("heads", kTeHeads), P("kv_heads", kTeFullKvHeads),
                              P("scale", kRealOneF32)};

const std::array kTeGateP{P("in_channels", kTeWidth), P("out_channels", kTeFfn),
                          P("gelu", B(true))};
const std::array kTeUpP{P("in_channels", kTeWidth), P("out_channels", kTeFfn)};
const std::array kTeDownP{P("in_channels", kTeFfn), P("out_channels", kTeWidth)};

const std::array kTeLInNormW{W("weight", "model.layers.{layer}.input_layernorm.weight")};
const std::array kTeLQW{W("weight", "model.layers.{layer}.self_attn.q_proj.weight")};
const std::array kTeLKW{W("weight", "model.layers.{layer}.self_attn.k_proj.weight")};
const std::array kTeLVW{W("weight", "model.layers.{layer}.self_attn.v_proj.weight")};
const std::array kTeLOW{W("weight", "model.layers.{layer}.self_attn.o_proj.weight")};
const std::array kTeLQNormW{W("weight", "model.layers.{layer}.self_attn.q_norm.weight")};
const std::array kTeLKNormW{W("weight", "model.layers.{layer}.self_attn.k_norm.weight")};
const std::array kTeLPostAttnW{W("weight", "model.layers.{layer}.post_attention_layernorm.weight")};
const std::array kTeLPreFfnW{W("weight", "model.layers.{layer}.pre_feedforward_layernorm.weight")};
const std::array kTeLGateW{W("weight", "model.layers.{layer}.mlp.gate_proj.weight")};
const std::array kTeLUpW{W("weight", "model.layers.{layer}.mlp.up_proj.weight")};
const std::array kTeLDownW{W("weight", "model.layers.{layer}.mlp.down_proj.weight")};
const std::array kTeLPostFfnW{
    W("weight", "model.layers.{layer}.post_feedforward_layernorm.weight")};
const std::array kTeLScalarW{W("weight", "model.layers.{layer}.layer_scalar")};

// Sliding attention branch
const RecipeNode kTeSq{.name = "te.{layer}.sq",
                       .component_kind = "projection.spatial",
                       .params = kTeSlideQP,
                       .weights = kTeLQW,
                       .input = Link("te.{layer}.norm1"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("layer")};
const RecipeNode kTeSk{.name = "te.{layer}.sk",
                       .component_kind = "projection.spatial",
                       .params = kTeSlideKP,
                       .weights = kTeLKW,
                       .input = Link("te.{layer}.norm1"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("layer")};
const RecipeNode kTeSv{.name = "te.{layer}.sv",
                       .component_kind = "projection.spatial",
                       .params = kTeSlideKP,
                       .weights = kTeLVW,
                       .input = Link("te.{layer}.norm1"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("layer")};
const RecipeNode kTeSqn{.name = "te.{layer}.sqn",
                        .component_kind = "norm.head",
                        .params = kTeSlideQNormP,
                        .weights = kTeLQNormW,
                        .input = Link("te.{layer}.sq"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("layer")};
const RecipeNode kTeSkn{.name = "te.{layer}.skn",
                        .component_kind = "norm.head",
                        .params = kTeSlideKNormP,
                        .weights = kTeLKNormW,
                        .input = Link("te.{layer}.sk"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("layer")};
const RecipeNode kTeSvn{.name = "te.{layer}.svn",
                        .component_kind = "norm.head",
                        .params = kTeSlideVNormP,
                        .input = Link("te.{layer}.sv")};
const RecipeNode kTeSqr{.name = "te.{layer}.sqr",
                        .component_kind = "rope.split_table",
                        .params = kTeSlideQRopeP,
                        .input = Link("te.{layer}.sqn"),
                        .auxiliary = H(0),
                        .has_auxiliary = true};
const RecipeNode kTeSkr{.name = "te.{layer}.skr",
                        .component_kind = "rope.split_table",
                        .params = kTeSlideKRopeP,
                        .input = Link("te.{layer}.skn"),
                        .auxiliary = H(1),
                        .has_auxiliary = true};
const RecipeNode kTeSqk{.name = "te.{layer}.sqk",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("te.{layer}.sqr"),
                        .auxiliary = Link("te.{layer}.skr"),
                        .has_auxiliary = true};
const RecipeNode kTeSqkv{.name = "te.{layer}.sqkv",
                         .component_kind = "concat.spatial",
                         .params = kConcatChP,
                         .input = Link("te.{layer}.sqk"),
                         .auxiliary = Link("te.{layer}.svn"),
                         .has_auxiliary = true};
const RecipeNode kTeSattn{.name = "te.{layer}.sattn",
                          .component_kind = "attention.spatial",
                          .params = kTeSlideAttnP,
                          .input = Link("te.{layer}.sqkv"),
                          .auxiliary = H(4),
                          .has_auxiliary = true};
const RecipeNode kTeSo{.name = "te.{layer}.so",
                       .component_kind = "projection.spatial",
                       .params = kTeSlideOP,
                       .weights = kTeLOW,
                       .input = Link("te.{layer}.sattn"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("layer")};
const std::array kTeSlideSteps{Node(kTeSq),  Node(kTeSk),   Node(kTeSv),    Node(kTeSqn),
                               Node(kTeSkn), Node(kTeSvn),  Node(kTeSqr),   Node(kTeSkr),
                               Node(kTeSqk), Node(kTeSqkv), Node(kTeSattn), Node(kTeSo)};

// Full attention branch (k_eq_v = true: raw k_proj is also V before v_norm)
const RecipeNode kTeFq{.name = "te.{layer}.fq",
                       .component_kind = "projection.spatial",
                       .params = kTeFullQP,
                       .weights = kTeLQW,
                       .input = Link("te.{layer}.attn_in"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("layer")};
const RecipeNode kTeFk{.name = "te.{layer}.fk",
                       .component_kind = "projection.spatial",
                       .params = kTeFullKP,
                       .weights = kTeLKW,
                       .input = Link("te.{layer}.attn_in"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("layer")};
const RecipeNode kTeFqn{.name = "te.{layer}.fqn",
                        .component_kind = "norm.head",
                        .params = kTeFullQNormP,
                        .weights = kTeLQNormW,
                        .input = Link("te.{layer}.fq"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("layer")};
const RecipeNode kTeFkn{.name = "te.{layer}.fkn",
                        .component_kind = "norm.head",
                        .params = kTeFullKNormP,
                        .weights = kTeLKNormW,
                        .input = Link("te.{layer}.fk"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("layer")};
const RecipeNode kTeFvn{.name = "te.{layer}.fvn",
                        .component_kind = "norm.head",
                        .params = kTeFullVNormP,
                        .input = Link("te.{layer}.fk")};
const RecipeNode kTeFqr{.name = "te.{layer}.fqr",
                        .component_kind = "rope.split_table",
                        .params = kTeFullQRopeP,
                        .input = Link("te.{layer}.fqn"),
                        .auxiliary = H(2),
                        .has_auxiliary = true};
const RecipeNode kTeFkr{.name = "te.{layer}.fkr",
                        .component_kind = "rope.split_table",
                        .params = kTeFullKRopeP,
                        .input = Link("te.{layer}.fkn"),
                        .auxiliary = H(3),
                        .has_auxiliary = true};
const RecipeNode kTeFqk{.name = "te.{layer}.fqk",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("te.{layer}.fqr"),
                        .auxiliary = Link("te.{layer}.fkr"),
                        .has_auxiliary = true};
const RecipeNode kTeFqkv{.name = "te.{layer}.fqkv",
                         .component_kind = "concat.spatial",
                         .params = kConcatChP,
                         .input = Link("te.{layer}.fqk"),
                         .auxiliary = Link("te.{layer}.fvn"),
                         .has_auxiliary = true};
const RecipeNode kTeFattn{.name = "te.{layer}.fattn",
                          .component_kind = "attention.spatial",
                          .params = kTeFullAttnP,
                          .input = Link("te.{layer}.fqkv"),
                          .auxiliary = H(4),
                          .has_auxiliary = true};
const RecipeNode kTeFo{.name = "te.{layer}.fo",
                       .component_kind = "projection.spatial",
                       .params = kTeFullOP,
                       .weights = kTeLOW,
                       .input = Link("te.{layer}.fattn"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("layer")};
const std::array kTeFullSteps{Node(kTeFq),   Node(kTeFk),    Node(kTeFqn), Node(kTeFkn),
                              Node(kTeFvn),  Node(kTeFqr),   Node(kTeFkr), Node(kTeFqk),
                              Node(kTeFqkv), Node(kTeFattn), Node(kTeFo)};

constexpr auto kLayerIdx = ex::Idx("layer");
constexpr auto kLayerPlus1 = E(K::kAdd, kLayerIdx, kOne);
constexpr auto kLayerDiv6 = E(K::kDivideFloor, kLayerPlus1, kSix);
constexpr auto kLayerMul6 = E(K::kMultiply, kLayerDiv6, kSix);
constexpr auto kIsFullLayer = E(K::kEqual, kLayerPlus1, kLayerMul6);

const RecipeNode kTeLNorm1{.name = "te.{layer}.norm1",
                           .component_kind = "norm.rms",
                           .params = kTeRmsP,
                           .weights = kTeLInNormW,
                           .input = Link("te.h"),
                           .group = RecipeGroupKind::kLayer,
                           .group_index = ex::Idx("layer")};
const RecipeIf kTeAttnIf{.condition = kIsFullLayer,
                         .then_steps = kTeFullSteps,
                         .else_steps = kTeSlideSteps,
                         .input = Link("te.{layer}.norm1"),
                         .then_yield = "te.{layer}.fo",
                         .else_yield = "te.{layer}.so",
                         .yield = "te.{layer}.attn_o",
                         .input_name = "te.{layer}.attn_in"};
const RecipeNode kTeLPostAttn{.name = "te.{layer}.post_attn",
                              .component_kind = "norm.rms",
                              .params = kTeRmsP,
                              .weights = kTeLPostAttnW,
                              .input = Link("te.{layer}.attn_o"),
                              .group = RecipeGroupKind::kLayer,
                              .group_index = ex::Idx("layer")};
const RecipeNode kTeLRes1{.name = "te.{layer}.res1",
                          .component_kind = "residual.spatial",
                          .input = Link("te.h"),
                          .auxiliary = Link("te.{layer}.post_attn"),
                          .has_auxiliary = true};
const RecipeNode kTeLPreFfn{.name = "te.{layer}.pre_ffn",
                            .component_kind = "norm.rms",
                            .params = kTeRmsP,
                            .weights = kTeLPreFfnW,
                            .input = Link("te.{layer}.res1"),
                            .group = RecipeGroupKind::kLayer,
                            .group_index = ex::Idx("layer")};
const RecipeNode kTeLGate{.name = "te.{layer}.gate",
                          .component_kind = "projection.spatial",
                          .params = kTeGateP,
                          .weights = kTeLGateW,
                          .input = Link("te.{layer}.pre_ffn"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = ex::Idx("layer")};
const RecipeNode kTeLUp{.name = "te.{layer}.up",
                        .component_kind = "projection.spatial",
                        .params = kTeUpP,
                        .weights = kTeLUpW,
                        .input = Link("te.{layer}.pre_ffn"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("layer")};
const RecipeNode kTeLMul{.name = "te.{layer}.mul",
                         .component_kind = "mul.spatial",
                         .input = Link("te.{layer}.gate"),
                         .auxiliary = Link("te.{layer}.up"),
                         .has_auxiliary = true};
const RecipeNode kTeLDown{.name = "te.{layer}.down",
                          .component_kind = "projection.spatial",
                          .params = kTeDownP,
                          .weights = kTeLDownW,
                          .input = Link("te.{layer}.mul"),
                          .group = RecipeGroupKind::kLayer,
                          .group_index = ex::Idx("layer")};
const RecipeNode kTeLPostFfn{.name = "te.{layer}.post_ffn",
                             .component_kind = "norm.rms",
                             .params = kTeRmsP,
                             .weights = kTeLPostFfnW,
                             .input = Link("te.{layer}.down"),
                             .group = RecipeGroupKind::kLayer,
                             .group_index = ex::Idx("layer")};
const RecipeNode kTeLRes2{.name = "te.{layer}.res2",
                          .component_kind = "residual.spatial",
                          .input = Link("te.{layer}.res1"),
                          .auxiliary = Link("te.{layer}.post_ffn"),
                          .has_auxiliary = true};
const RecipeNode kTeLOut{.name = "te.{layer}.out",
                         .component_kind = "scale.learned",
                         .weights = kTeLScalarW,
                         .input = Link("te.{layer}.res2"),
                         .group = RecipeGroupKind::kLayer,
                         .group_index = ex::Idx("layer")};
const RecipeNode kTeLTapNorm{.name = "te.{layer}.tap_n",
                             .component_kind = "norm.pixel",
                             .params = kTeTapNormP,
                             .input = Link("te.{layer}.out")};
const RecipeNode kTeLTap{.name = "te.{layer}.tap",
                         .component_kind = "affine.scalar",
                         .params = kTeTapScaleP,
                         .input = Link("te.{layer}.tap_n")};
const RecipeNode kTeLTapCat{.name = "te.{layer}.taps",
                            .component_kind = "concat.spatial",
                            .params = kConcatChP,
                            .input = Link("te.taps"),
                            .auxiliary = Link("te.{layer}.tap"),
                            .has_auxiliary = true};

const std::array kTeLoopBody{
    Node(kTeLNorm1),    RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kTeAttnIf},
    Node(kTeLPostAttn), Node(kTeLRes1),
    Node(kTeLPreFfn),   Node(kTeLGate),
    Node(kTeLUp),       Node(kTeLMul),
    Node(kTeLDown),     Node(kTeLPostFfn),
    Node(kTeLRes2),     Node(kTeLOut),
    Node(kTeLTapNorm),  Node(kTeLTap),
    Node(kTeLTapCat),
};
const RecipeRepeat kTeLoop47{.index = "layer",
                             .count = I(47),
                             .start = I(0),
                             .body = kTeLoopBody,
                             .input = Link("te.emb"),
                             .input_name = "te.h",
                             .body_yield = "te.{layer}.out",
                             .yield = "te.h47",
                             .also_input = Link("te.tap0"),
                             .also_name = "te.taps",
                             .also_body_yield = "te.{layer}.taps",
                             .also_yield = "te.taps47"};

// Final layer (layer 47, full attention) + model.norm + tap 48
const RecipeNode kTeL47Norm1{.name = "te.{layer}.norm1",
                             .component_kind = "norm.rms",
                             .params = kTeRmsP,
                             .weights = kTeLInNormW,
                             .input = Link("te.h47_in"),
                             .group = RecipeGroupKind::kLayer,
                             .group_index = ex::Idx("layer")};
const RecipeNode kTeL47Res1{.name = "te.{layer}.res1",
                            .component_kind = "residual.spatial",
                            .input = Link("te.h47_in"),
                            .auxiliary = Link("te.{layer}.post_attn"),
                            .has_auxiliary = true};
const std::array kTeFinalBody{
    Node(kTeL47Norm1),  RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kTeAttnIf},
    Node(kTeLPostAttn), Node(kTeL47Res1),
    Node(kTeLPreFfn),   Node(kTeLGate),
    Node(kTeLUp),       Node(kTeLMul),
    Node(kTeLDown),     Node(kTeLPostFfn),
    Node(kTeLRes2),     Node(kTeLOut),
};
const RecipeRepeat kTeLayer47{.index = "layer",
                              .count = I(1),
                              .start = I(47),
                              .body = kTeFinalBody,
                              .input = Link("te.h47"),
                              .input_name = "te.h47_in",
                              .body_yield = "te.{layer}.out",
                              .yield = "te.h48_raw"};
const std::array kTeFinalNormW{W("weight", "model.norm.weight")};
const RecipeNode kTeFinalNorm{.name = "te.h48",
                              .component_kind = "norm.rms",
                              .params = kTeRmsP,
                              .weights = kTeFinalNormW,
                              .input = Link("te.h48_raw")};
const RecipeNode kTeTap48Norm{.name = "te.tap48.norm",
                              .component_kind = "norm.pixel",
                              .params = kTeTapNormP,
                              .input = Link("te.h48")};
const RecipeNode kTeTap48{.name = "te.tap48",
                          .component_kind = "affine.scalar",
                          .params = kTeTapScaleP,
                          .input = Link("te.tap48.norm")};
const RecipeNode kTeTapsAll{.name = "te.taps_all",
                            .component_kind = "concat.spatial",
                            .params = kConcatChP,
                            .input = Link("te.taps47"),
                            .auxiliary = Link("te.tap48"),
                            .has_auxiliary = true};
const std::array kTeInterleaveP{P("interleave_groups", I(49))};
const RecipeNode kTeInterleave{.name = "te.interleaved",
                               .component_kind = "reshape.spatial",
                               .params = kTeInterleaveP,
                               .input = Link("te.taps_all")};
const std::array kTeAggP{P("in_channels", kTeAggIn), P("out_channels", kTeAggOut),
                         P("bias", B(true))};
const std::array kTeAggW{W("weight", "text_embedding_projection.video_aggregate_embed.weight"),
                         W("bias", "text_embedding_projection.video_aggregate_embed.bias")};
const RecipeNode kTeAgg{.name = "te.out",
                        .component_kind = "projection.spatial",
                        .params = kTeAggP,
                        .weights = kTeAggW,
                        .input = Link("te.interleaved")};

const std::array kTeSteps{
    Node(kTeEmbRaw),
    Node(kTeEmb),
    Node(kTeTap0Norm),
    Node(kTeTap0),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kTeLoop47},
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kTeLayer47},
    Node(kTeFinalNorm),
    Node(kTeTap48Norm),
    Node(kTeTap48),
    Node(kTeTapsAll),
    Node(kTeInterleave),
    Node(kTeAgg),
};
const std::array<RecipeSpatialOperand, 5> kTeHostPorts{{
    {.shape = {kOne, kOne, kTeSlideQDim, kOne}},
    {.shape = {kOne, kOne, kTeSlideKvDim, kOne}},
    {.shape = {kOne, kOne, kTeFullQDim, kOne}},
    {.shape = {kOne, kOne, kTeFullKvDim, kOne}},
    {.shape = {kOne, kOne, kOne, kOne}},
}};
const std::array<RecipeSpatialShape, 1> kTeExpectedOut{{{kOne, kOne, kTeAggOut, kOne}}};
constexpr std::array<std::string_view, 6> kTeLayerPattern{
    "sliding_attention", "sliding_attention", "sliding_attention",
    "sliding_attention", "sliding_attention", "full_attention",
};
constexpr std::array kTeChecks{
    RecipeCheck{
        .key = "text_config.num_hidden_layers", .kind = RecipeCheck::Kind::kInt, .integer = 48},
    RecipeCheck{.key = "text_config.hidden_size", .kind = RecipeCheck::Kind::kInt, .integer = 3840},
    RecipeCheck{
        .key = "text_config.num_attention_heads", .kind = RecipeCheck::Kind::kInt, .integer = 16},
    RecipeCheck{
        .key = "text_config.num_key_value_heads", .kind = RecipeCheck::Kind::kInt, .integer = 8},
    RecipeCheck{.key = "text_config.head_dim", .kind = RecipeCheck::Kind::kInt, .integer = 256},
    RecipeCheck{
        .key = "text_config.intermediate_size", .kind = RecipeCheck::Kind::kInt, .integer = 15360},
    RecipeCheck{
        .key = "text_config.global_head_dim", .kind = RecipeCheck::Kind::kInt, .integer = 512},
    RecipeCheck{.key = "text_config.num_global_key_value_heads",
                .kind = RecipeCheck::Kind::kInt,
                .integer = 1},
    RecipeCheck{
        .key = "text_config.use_double_wide_mlp", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{
        .key = "text_config.attention_k_eq_v", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{
        .key = "text_config.enable_moe_block", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "text_config.hidden_size_per_layer_input",
                .kind = RecipeCheck::Kind::kInt,
                .integer = 0},
    RecipeCheck{
        .key = "text_config.num_kv_shared_layers", .kind = RecipeCheck::Kind::kInt, .integer = 0},
    RecipeCheck{
        .key = "text_config.sliding_window", .kind = RecipeCheck::Kind::kInt, .integer = 1024},
    RecipeCheck{.key = "text_config.rms_norm_eps", .kind = RecipeCheck::Kind::kReal, .real = 1e-6},
    RecipeCheck{.key = "text_config.rope_parameters.sliding_attention.rope_theta",
                .kind = RecipeCheck::Kind::kReal,
                .real = 10000.0},
    RecipeCheck{.key = "text_config.rope_parameters.full_attention.rope_theta",
                .kind = RecipeCheck::Kind::kReal,
                .real = 1000000.0},
    RecipeCheck{.key = "text_config.rope_parameters.full_attention.partial_rotary_factor",
                .kind = RecipeCheck::Kind::kReal,
                .real = 0.25},
    RecipeCheck{.key = "text_config.layer_types",
                .kind = RecipeCheck::Kind::kRepeatingStrings,
                .strings = kTeLayerPattern},
};
const StageRecipe kTextRecipe{
    .name = "text_encoder",
    .role = StageRole::kTextEncoder,
    .artifact = 0,
    .stream_width = kTeWidth,
    .primary_input = {.shape = {kOne, kOne, kOne, kOne}, .encoding = format::Encoding::kI32},
    .host_ports = kTeHostPorts,
    .steps = kTeSteps,
    .expected_outputs = kTeExpectedOut,
    .checks = kTeChecks,
};

// ============================================================================
// Stage 1: LTX-2.5 Video Embeddings Connector (8 layers, 1D split RoPE, gated)
// ============================================================================
constexpr auto kDim = I(4096);
constexpr auto kFfnDim = I(16384);
constexpr auto kHeads = I(32);
constexpr auto kLatCh = I(128);
constexpr auto kTimeDim = I(256);
constexpr auto kAda9Dim = I(36864);  // 9 * 4096
constexpr auto kAda2Dim = I(8192);   // 2 * 4096

const std::array kConnRegW{
    W("table", "model.diffusion_model.video_embeddings_connector.learnable_registers")};
const RecipeNode kConnRegs{
    .name = "conn.regs", .component_kind = "embedding.token", .weights = kConnRegW, .input = H(0)};
const RecipeNode kConnInit{.name = "conn.init",
                           .component_kind = "concat.spatial",
                           .params = kConcatSeqP,
                           .input = StageInput(),
                           .auxiliary = Link("conn.regs"),
                           .has_auxiliary = true};

const std::array kRms4096P{P("channels", kDim), P("eps", kOneE6F32)};
const std::array kProj4096BiasP{P("in_channels", kDim), P("out_channels", kDim),
                                P("bias", B(true))};
const std::array kGateProjP{P("in_channels", kDim), P("out_channels", kHeads), P("bias", B(true))};
const std::array kRope32P{P("heads", kHeads)};
const std::array kAttn32P{P("heads", kHeads)};
const std::array kGate32P{P("heads", kHeads), P("scale", kRealTwoF32)};
const std::array kConnFf1P{P("in_channels", kDim), P("out_channels", kFfnDim), P("bias", B(true)),
                           P("gelu", B(true))};
const std::array kConnFf2P{P("in_channels", kFfnDim), P("out_channels", kDim), P("bias", B(true))};

const std::array kCQW{W("weight",
                        "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{c}"
                        ".attn1.to_q.weight"),
                      W("bias",
                        "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{c}"
                        ".attn1.to_q.bias")};
const std::array kCKW{W("weight",
                        "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{c}"
                        ".attn1.to_k.weight"),
                      W("bias",
                        "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{c}"
                        ".attn1.to_k.bias")};
const std::array kCVW{W("weight",
                        "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{c}"
                        ".attn1.to_v.weight"),
                      W("bias",
                        "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{c}"
                        ".attn1.to_v.bias")};
const std::array kCQNw{W("weight",
                         "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{"
                         "c}.attn1.q_norm.weight")};
const std::array kCKNw{W("weight",
                         "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{"
                         "c}.attn1.k_norm.weight")};
const std::array kCGateW{W("weight",
                           "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks."
                           "{c}.attn1.to_gate_logits.weight"),
                         W("bias",
                           "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks."
                           "{c}.attn1.to_gate_logits.bias")};
const std::array kCOutW{W("weight",
                          "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{"
                          "c}.attn1.to_out.0.weight"),
                        W("bias",
                          "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{"
                          "c}.attn1.to_out.0.bias")};
const std::array kCFf1W{W("weight",
                          "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{"
                          "c}.ff.net.0.proj.weight"),
                        W("bias",
                          "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{"
                          "c}.ff.net.0.proj.bias")};
const std::array kCFf2W{
    W("weight",
      "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{c}.ff.net.2.weight"),
    W("bias",
      "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.{c}.ff.net.2.bias")};

const RecipeNode kCN1{.name = "c.{c}.n1",
                      .component_kind = "norm.pixel",
                      .params = kTeTapNormP,
                      .input = Link("c.x")};
const RecipeNode kCQ{.name = "c.{c}.q",
                     .component_kind = "projection.spatial",
                     .params = kProj4096BiasP,
                     .weights = kCQW,
                     .input = Link("c.{c}.n1")};
const RecipeNode kCK{.name = "c.{c}.k",
                     .component_kind = "projection.spatial",
                     .params = kProj4096BiasP,
                     .weights = kCKW,
                     .input = Link("c.{c}.n1")};
const RecipeNode kCV{.name = "c.{c}.v",
                     .component_kind = "projection.spatial",
                     .params = kProj4096BiasP,
                     .weights = kCVW,
                     .input = Link("c.{c}.n1")};
const RecipeNode kCQN{.name = "c.{c}.qn",
                      .component_kind = "norm.rms",
                      .params = kRms4096P,
                      .weights = kCQNw,
                      .input = Link("c.{c}.q")};
const RecipeNode kCKN{.name = "c.{c}.kn",
                      .component_kind = "norm.rms",
                      .params = kRms4096P,
                      .weights = kCKNw,
                      .input = Link("c.{c}.k")};
const RecipeNode kCQR{.name = "c.{c}.qr",
                      .component_kind = "rope.split_table",
                      .params = kRope32P,
                      .input = Link("c.{c}.qn"),
                      .auxiliary = H(1),
                      .has_auxiliary = true};
const RecipeNode kCKR{.name = "c.{c}.kr",
                      .component_kind = "rope.split_table",
                      .params = kRope32P,
                      .input = Link("c.{c}.kn"),
                      .auxiliary = H(1),
                      .has_auxiliary = true};
const RecipeNode kCQK{.name = "c.{c}.qk",
                      .component_kind = "concat.spatial",
                      .params = kConcatChP,
                      .input = Link("c.{c}.qr"),
                      .auxiliary = Link("c.{c}.kr"),
                      .has_auxiliary = true};
const RecipeNode kCQKV{.name = "c.{c}.qkv",
                       .component_kind = "concat.spatial",
                       .params = kConcatChP,
                       .input = Link("c.{c}.qk"),
                       .auxiliary = Link("c.{c}.v"),
                       .has_auxiliary = true};
const RecipeNode kCAttn{.name = "c.{c}.attn",
                        .component_kind = "attention.spatial",
                        .params = kAttn32P,
                        .input = Link("c.{c}.qkv")};
const RecipeNode kCGL{.name = "c.{c}.gl",
                      .component_kind = "projection.spatial",
                      .params = kGateProjP,
                      .weights = kCGateW,
                      .input = Link("c.{c}.n1")};
const RecipeNode kCG{.name = "c.{c}.g",
                     .component_kind = "gate.heads",
                     .params = kGate32P,
                     .input = Link("c.{c}.attn"),
                     .auxiliary = Link("c.{c}.gl"),
                     .has_auxiliary = true};
const RecipeNode kCO{.name = "c.{c}.o",
                     .component_kind = "projection.spatial",
                     .params = kProj4096BiasP,
                     .weights = kCOutW,
                     .input = Link("c.{c}.g")};
const RecipeNode kCR1{.name = "c.{c}.r1",
                      .component_kind = "residual.spatial",
                      .input = Link("c.x"),
                      .auxiliary = Link("c.{c}.o"),
                      .has_auxiliary = true};
const RecipeNode kCN2{.name = "c.{c}.n2",
                      .component_kind = "norm.pixel",
                      .params = kTeTapNormP,
                      .input = Link("c.{c}.r1")};
const RecipeNode kCF1{.name = "c.{c}.f1",
                      .component_kind = "projection.spatial",
                      .params = kConnFf1P,
                      .weights = kCFf1W,
                      .input = Link("c.{c}.n2")};
const RecipeNode kCF2{.name = "c.{c}.f2",
                      .component_kind = "projection.spatial",
                      .params = kConnFf2P,
                      .weights = kCFf2W,
                      .input = Link("c.{c}.f1")};
const RecipeNode kCR2{.name = "c.{c}.r2",
                      .component_kind = "residual.spatial",
                      .input = Link("c.{c}.r1"),
                      .auxiliary = Link("c.{c}.f2"),
                      .has_auxiliary = true};

const std::array kConnBody{Node(kCN1),   Node(kCQ),  Node(kCK),  Node(kCV),  Node(kCQN),
                           Node(kCKN),   Node(kCQR), Node(kCKR), Node(kCQK), Node(kCQKV),
                           Node(kCAttn), Node(kCGL), Node(kCG),  Node(kCO),  Node(kCR1),
                           Node(kCN2),   Node(kCF1), Node(kCF2), Node(kCR2)};
const RecipeRepeat kConnLoop{.index = "c",
                             .count = I(8),
                             .start = I(0),
                             .body = kConnBody,
                             .input = Link("conn.init"),
                             .input_name = "c.x",
                             .body_yield = "c.{c}.r2",
                             .yield = "conn.h8"};
const RecipeNode kConnOut{.name = "conn.out",
                          .component_kind = "norm.pixel",
                          .params = kTeTapNormP,
                          .input = Link("conn.h8")};

const std::array kConnSteps{Node(kConnRegs), Node(kConnInit),
                            RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kConnLoop},
                            Node(kConnOut)};
const std::array<RecipeSpatialOperand, 2> kConnHostPorts{{
    {.shape = {kOne, I(127), kOne, kOne}, .encoding = format::Encoding::kI32},
    {.shape = {kOne, I(128), kDim, kOne}},
}};
const std::array<RecipeSpatialShape, 1> kConnExpectedOut{{{kOne, I(128), kDim, kOne}}};
const StageRecipe kConnectorRecipe{
    .name = "connector",
    .role = StageRole::kDenoiser,
    .artifact = 0,
    .stream_width = kDim,
    .primary_input = {.shape = {kOne, kOne, kDim, kOne}},
    .host_ports = kConnHostPorts,
    .steps = kConnSteps,
    .expected_outputs = kConnExpectedOut,
};

// ============================================================================
// Stage 2: LTX-2.5 48-layer Video DiT (AVTransformer3DModel video stream)
// ============================================================================
const std::array kPatchInP{P("in_channels", kLatCh), P("out_channels", kDim), P("bias", B(true))};
const std::array kPatchInW{W("weight", "model.diffusion_model.patchify_proj.weight"),
                           W("bias", "model.diffusion_model.patchify_proj.bias")};
const RecipeNode kPatchIn{.name = "dit.in",
                          .component_kind = "projection.spatial",
                          .params = kPatchInP,
                          .weights = kPatchInW,
                          .input = H(0)};

// adaln_single: 256 -> 4096 (silu) -> 4096 -> (silu) -> 36864
const std::array kT1P{P("in_channels", kTimeDim), P("out_channels", kDim), P("bias", B(true)),
                      P("silu", B(true))};
const std::array kT2P{P("in_channels", kDim), P("out_channels", kDim), P("bias", B(true))};
const std::array kSiluActP{P("activation", S("silu"))};
const std::array kAda9ProjP{P("in_channels", kDim), P("out_channels", kAda9Dim),
                            P("bias", B(true))};
const std::array kAda2ProjP{P("in_channels", kDim), P("out_channels", kAda2Dim),
                            P("bias", B(true))};

const std::array kAda1W{
    W("weight", "model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.weight"),
    W("bias", "model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.bias")};
const std::array kAda2W{
    W("weight", "model.diffusion_model.adaln_single.emb.timestep_embedder.linear_2.weight"),
    W("bias", "model.diffusion_model.adaln_single.emb.timestep_embedder.linear_2.bias")};
const std::array kAdaLinW{W("weight", "model.diffusion_model.adaln_single.linear.weight"),
                          W("bias", "model.diffusion_model.adaln_single.linear.bias")};
const std::array kPAda1W{
    W("weight", "model.diffusion_model.prompt_adaln_single.emb.timestep_embedder.linear_1.weight"),
    W("bias", "model.diffusion_model.prompt_adaln_single.emb.timestep_embedder.linear_1.bias")};
const std::array kPAda2W{
    W("weight", "model.diffusion_model.prompt_adaln_single.emb.timestep_embedder.linear_2.weight"),
    W("bias", "model.diffusion_model.prompt_adaln_single.emb.timestep_embedder.linear_2.bias")};
const std::array kPAdaLinW{W("weight", "model.diffusion_model.prompt_adaln_single.linear.weight"),
                           W("bias", "model.diffusion_model.prompt_adaln_single.linear.bias")};

const RecipeNode kDT1{.name = "dit.t1",
                      .component_kind = "projection.spatial",
                      .params = kT1P,
                      .weights = kAda1W,
                      .input = H(1)};
const RecipeNode kDT2{.name = "dit.t2",
                      .component_kind = "projection.spatial",
                      .params = kT2P,
                      .weights = kAda2W,
                      .input = Link("dit.t1")};
const RecipeNode kDT2s{.name = "dit.t2s",
                       .component_kind = "activation.elementwise",
                       .params = kSiluActP,
                       .input = Link("dit.t2")};
const RecipeNode kDTem{.name = "dit.temb",
                       .component_kind = "projection.spatial",
                       .params = kAda9ProjP,
                       .weights = kAdaLinW,
                       .input = Link("dit.t2s")};

const std::array kSliceRow0P{P("start", kZero), P("rows", kOne), P("axis", kOne)};
const RecipeNode kDPTSlice{
    .name = "dit.pt0", .component_kind = "slice.spatial", .params = kSliceRow0P, .input = H(1)};
const RecipeNode kDPT1{.name = "dit.pt1",
                       .component_kind = "projection.spatial",
                       .params = kT1P,
                       .weights = kPAda1W,
                       .input = Link("dit.pt0")};
const RecipeNode kDPT2{.name = "dit.pt2",
                       .component_kind = "projection.spatial",
                       .params = kT2P,
                       .weights = kPAda2W,
                       .input = Link("dit.pt1")};
const RecipeNode kDPT2s{.name = "dit.pt2s",
                        .component_kind = "activation.elementwise",
                        .params = kSiluActP,
                        .input = Link("dit.pt2")};
const RecipeNode kDPTem{.name = "dit.ptemb",
                        .component_kind = "projection.spatial",
                        .params = kAda2ProjP,
                        .weights = kPAdaLinW,
                        .input = Link("dit.pt2s")};

// Per-block params (48 blocks)
const std::array kBias9P{P("cols", kDim), P("rows", kNine)};
const std::array kBias2P{P("cols", kDim), P("rows", kTwo)};
const std::array kC9_0{P("quarter", I(0)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC9_1{P("quarter", I(1)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC9_2{P("quarter", I(2)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC9_3{P("quarter", I(3)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC9_4{P("quarter", I(4)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC9_5{P("quarter", I(5)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC9_6{P("quarter", I(6)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC9_7{P("quarter", I(7)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC9_8{P("quarter", I(8)), P("quarters", kNine),
                       P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kC2_0{P("quarter", I(0)), P("quarters", kTwo), P("prefix_rows", kZero)};
const std::array kC2_1{P("quarter", I(1)), P("quarters", kTwo), P("prefix_rows", kZero)};
const std::array kOutC2_0{P("quarter", I(0)), P("quarters", kTwo),
                          P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kOutC2_1{P("quarter", I(1)), P("quarters", kTwo),
                          P("prefix_rows", kZero, "condition_prefix_rows")};
const std::array kAdaptP{P("side", S("scale")), P("eps", kOneE6F32)};
const std::array kModScaleP{P("side", S("scale"))};
const std::array kGateResP{P("side", S("gate")), P("tanh", B(false))};
const std::array kCrossAttnP{P("heads", kHeads)};
const std::array kDitFf1P{P("in_channels", kDim), P("out_channels", kFfnDim), P("bias", B(false)),
                          P("gelu", B(true))};
const std::array kDitFf2P{P("in_channels", kFfnDim), P("out_channels", kDim), P("bias", B(false))};

const std::array kBSstW{
    W("bias", "model.diffusion_model.transformer_blocks.{b}.scale_shift_table")};
const std::array kBPsstW{
    W("bias", "model.diffusion_model.transformer_blocks.{b}.prompt_scale_shift_table")};
const std::array kBA1QW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn1.to_q.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn1.to_q.bias")};
const std::array kBA1KW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn1.to_k.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn1.to_k.bias")};
const std::array kBA1VW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn1.to_v.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn1.to_v.bias")};
const std::array kBA1QNw{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn1.q_norm.weight")};
const std::array kBA1KNw{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn1.k_norm.weight")};
const std::array kBA1GW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn1.to_gate_logits.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn1.to_gate_logits.bias")};
const std::array kBA1OW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn1.to_out.0.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn1.to_out.0.bias")};
const std::array kBA2QW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn2.to_q.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn2.to_q.bias")};
const std::array kBA2KW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn2.to_k.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn2.to_k.bias")};
const std::array kBA2VW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn2.to_v.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn2.to_v.bias")};
const std::array kBA2QNw{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn2.q_norm.weight")};
const std::array kBA2KNw{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn2.k_norm.weight")};
const std::array kBA2GW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn2.to_gate_logits.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn2.to_gate_logits.bias")};
const std::array kBA2OW{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.attn2.to_out.0.weight"),
    W("bias", "model.diffusion_model.transformer_blocks.{b}.attn2.to_out.0.bias")};
const std::array kBFf1W{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.ff.net.0.proj.weight")};
const std::array kBFf2W{
    W("weight", "model.diffusion_model.transformer_blocks.{b}.ff.net.2.weight")};

const RecipeNode kBAda{.name = "b.{b}.ada",
                       .component_kind = "bias.add",
                       .params = kBias9P,
                       .weights = kBSstW,
                       .input = Link("dit.temb"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBPAda{.name = "b.{b}.pada",
                        .component_kind = "bias.add",
                        .params = kBias2P,
                        .weights = kBPsstW,
                        .input = Link("dit.ptemb"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("b")};

const RecipeNode kBSh1{.name = "b.{b}.sh1",
                       .component_kind = "condition.rows",
                       .params = kC9_0,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBSc1{.name = "b.{b}.sc1",
                       .component_kind = "condition.rows",
                       .params = kC9_1,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBGa1{.name = "b.{b}.ga1",
                       .component_kind = "condition.rows",
                       .params = kC9_2,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBSh3{.name = "b.{b}.sh3",
                       .component_kind = "condition.rows",
                       .params = kC9_3,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBSc3{.name = "b.{b}.sc3",
                       .component_kind = "condition.rows",
                       .params = kC9_4,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBGa3{.name = "b.{b}.ga3",
                       .component_kind = "condition.rows",
                       .params = kC9_5,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBSh2{.name = "b.{b}.sh2",
                       .component_kind = "condition.rows",
                       .params = kC9_6,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBSc2{.name = "b.{b}.sc2",
                       .component_kind = "condition.rows",
                       .params = kC9_7,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBGa2{.name = "b.{b}.ga2",
                       .component_kind = "condition.rows",
                       .params = kC9_8,
                       .input = Link("b.x"),
                       .auxiliary = Link("b.{b}.ada"),
                       .has_auxiliary = true};
const RecipeNode kBPSh{.name = "b.{b}.psh",
                       .component_kind = "condition.rows",
                       .params = kC2_0,
                       .input = StageInput(),
                       .auxiliary = Link("b.{b}.pada"),
                       .has_auxiliary = true};
const RecipeNode kBPSc{.name = "b.{b}.psc",
                       .component_kind = "condition.rows",
                       .params = kC2_1,
                       .input = StageInput(),
                       .auxiliary = Link("b.{b}.pada"),
                       .has_auxiliary = true};

// 1. Self-attention (RMSNorm -> modulate.scale -> residual shift)
const RecipeNode kBN1r{.name = "b.{b}.n1r",
                       .component_kind = "norm.pixel",
                       .params = kTeTapNormP,
                       .input = Link("b.x")};
const RecipeNode kBN1s{.name = "b.{b}.n1s",
                       .component_kind = "modulate.scale",
                       .params = kModScaleP,
                       .input = Link("b.{b}.n1r"),
                       .auxiliary = Link("b.{b}.sc1"),
                       .has_auxiliary = true};
const RecipeNode kBN1{.name = "b.{b}.n1",
                      .component_kind = "residual.spatial",
                      .input = Link("b.{b}.n1s"),
                      .auxiliary = Link("b.{b}.sh1"),
                      .has_auxiliary = true};
const RecipeNode kBA1Q{.name = "b.{b}.a1q",
                       .component_kind = "projection.spatial",
                       .params = kProj4096BiasP,
                       .weights = kBA1QW,
                       .input = Link("b.{b}.n1"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBA1K{.name = "b.{b}.a1k",
                       .component_kind = "projection.spatial",
                       .params = kProj4096BiasP,
                       .weights = kBA1KW,
                       .input = Link("b.{b}.n1"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBA1V{.name = "b.{b}.a1v",
                       .component_kind = "projection.spatial",
                       .params = kProj4096BiasP,
                       .weights = kBA1VW,
                       .input = Link("b.{b}.n1"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBA1QN{.name = "b.{b}.a1qn",
                        .component_kind = "norm.rms",
                        .params = kRms4096P,
                        .weights = kBA1QNw,
                        .input = Link("b.{b}.a1q"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("b")};
const RecipeNode kBA1KN{.name = "b.{b}.a1kn",
                        .component_kind = "norm.rms",
                        .params = kRms4096P,
                        .weights = kBA1KNw,
                        .input = Link("b.{b}.a1k"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("b")};
const RecipeNode kBA1QR{.name = "b.{b}.a1qr",
                        .component_kind = "rope.split_table",
                        .params = kRope32P,
                        .input = Link("b.{b}.a1qn"),
                        .auxiliary = H(2),
                        .has_auxiliary = true};
const RecipeNode kBA1KR{.name = "b.{b}.a1kr",
                        .component_kind = "rope.split_table",
                        .params = kRope32P,
                        .input = Link("b.{b}.a1kn"),
                        .auxiliary = H(2),
                        .has_auxiliary = true};
const RecipeNode kBA1QK{.name = "b.{b}.a1qk",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("b.{b}.a1qr"),
                        .auxiliary = Link("b.{b}.a1kr"),
                        .has_auxiliary = true};
const RecipeNode kBA1QKV{.name = "b.{b}.a1qkv",
                         .component_kind = "concat.spatial",
                         .params = kConcatChP,
                         .input = Link("b.{b}.a1qk"),
                         .auxiliary = Link("b.{b}.a1v"),
                         .has_auxiliary = true};
const RecipeNode kBA1A{.name = "b.{b}.a1a",
                       .component_kind = "attention.spatial",
                       .params = kAttn32P,
                       .input = Link("b.{b}.a1qkv")};
const RecipeNode kBA1GL{.name = "b.{b}.a1gl",
                        .component_kind = "projection.spatial",
                        .params = kGateProjP,
                        .weights = kBA1GW,
                        .input = Link("b.{b}.n1"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("b")};
const RecipeNode kBA1G{.name = "b.{b}.a1g",
                       .component_kind = "gate.heads",
                       .params = kGate32P,
                       .input = Link("b.{b}.a1a"),
                       .auxiliary = Link("b.{b}.a1gl"),
                       .has_auxiliary = true};
const RecipeNode kBA1O{.name = "b.{b}.a1o",
                       .component_kind = "projection.spatial",
                       .params = kProj4096BiasP,
                       .weights = kBA1OW,
                       .input = Link("b.{b}.a1g"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBR1{.name = "b.{b}.r1",
                      .component_kind = "residual.gated",
                      .params = kGateResP,
                      .input = Link("b.{b}.a1o"),
                      .auxiliary = Link("b.{b}.ga1"),
                      .carry = Link("b.x"),
                      .has_auxiliary = true,
                      .has_carry = true};

// 2. Video-Text cross-attention (RMSNorm -> modulate.scale -> residual shift)
const RecipeNode kBN2r{.name = "b.{b}.n2r",
                       .component_kind = "norm.pixel",
                       .params = kTeTapNormP,
                       .input = Link("b.{b}.r1")};
const RecipeNode kBN2s{.name = "b.{b}.n2s",
                       .component_kind = "modulate.scale",
                       .params = kModScaleP,
                       .input = Link("b.{b}.n2r"),
                       .auxiliary = Link("b.{b}.sc2"),
                       .has_auxiliary = true};
const RecipeNode kBN2{.name = "b.{b}.n2",
                      .component_kind = "residual.spatial",
                      .input = Link("b.{b}.n2s"),
                      .auxiliary = Link("b.{b}.sh2"),
                      .has_auxiliary = true};
const RecipeNode kBCtxS{.name = "b.{b}.ctxs",
                        .component_kind = "modulate.scale",
                        .params = kModScaleP,
                        .input = StageInput(),
                        .auxiliary = Link("b.{b}.psc"),
                        .has_auxiliary = true};
const RecipeNode kBCtx{.name = "b.{b}.ctx",
                       .component_kind = "residual.spatial",
                       .input = Link("b.{b}.ctxs"),
                       .auxiliary = Link("b.{b}.psh"),
                       .has_auxiliary = true};
const RecipeNode kBA2Q{.name = "b.{b}.a2q",
                       .component_kind = "projection.spatial",
                       .params = kProj4096BiasP,
                       .weights = kBA2QW,
                       .input = Link("b.{b}.n2"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBA2K{.name = "b.{b}.a2k",
                       .component_kind = "projection.spatial",
                       .params = kProj4096BiasP,
                       .weights = kBA2KW,
                       .input = Link("b.{b}.ctx"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBA2V{.name = "b.{b}.a2v",
                       .component_kind = "projection.spatial",
                       .params = kProj4096BiasP,
                       .weights = kBA2VW,
                       .input = Link("b.{b}.ctx"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBA2QN{.name = "b.{b}.a2qn",
                        .component_kind = "norm.rms",
                        .params = kRms4096P,
                        .weights = kBA2QNw,
                        .input = Link("b.{b}.a2q"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("b")};
const RecipeNode kBA2KN{.name = "b.{b}.a2kn",
                        .component_kind = "norm.rms",
                        .params = kRms4096P,
                        .weights = kBA2KNw,
                        .input = Link("b.{b}.a2k"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("b")};
const RecipeNode kBA2KV{.name = "b.{b}.a2kv",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("b.{b}.a2kn"),
                        .auxiliary = Link("b.{b}.a2v"),
                        .has_auxiliary = true};
const RecipeNode kBA2A{.name = "b.{b}.a2a",
                       .component_kind = "attention.cross",
                       .params = kCrossAttnP,
                       .input = Link("b.{b}.a2qn"),
                       .auxiliary = Link("b.{b}.a2kv"),
                       .has_auxiliary = true};
const RecipeNode kBA2GL{.name = "b.{b}.a2gl",
                        .component_kind = "projection.spatial",
                        .params = kGateProjP,
                        .weights = kBA2GW,
                        .input = Link("b.{b}.n2"),
                        .group = RecipeGroupKind::kLayer,
                        .group_index = ex::Idx("b")};
const RecipeNode kBA2G{.name = "b.{b}.a2g",
                       .component_kind = "gate.heads",
                       .params = kGate32P,
                       .input = Link("b.{b}.a2a"),
                       .auxiliary = Link("b.{b}.a2gl"),
                       .has_auxiliary = true};
const RecipeNode kBA2O{.name = "b.{b}.a2o",
                       .component_kind = "projection.spatial",
                       .params = kProj4096BiasP,
                       .weights = kBA2OW,
                       .input = Link("b.{b}.a2g"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = ex::Idx("b")};
const RecipeNode kBR2{.name = "b.{b}.r2",
                      .component_kind = "residual.gated",
                      .params = kGateResP,
                      .input = Link("b.{b}.a2o"),
                      .auxiliary = Link("b.{b}.ga2"),
                      .carry = Link("b.{b}.r1"),
                      .has_auxiliary = true,
                      .has_carry = true};

// 3. Feedforward (RMSNorm -> modulate.scale -> residual shift)
const RecipeNode kBN3r{.name = "b.{b}.n3r",
                       .component_kind = "norm.pixel",
                       .params = kTeTapNormP,
                       .input = Link("b.{b}.r2")};
const RecipeNode kBN3s{.name = "b.{b}.n3s",
                       .component_kind = "modulate.scale",
                       .params = kModScaleP,
                       .input = Link("b.{b}.n3r"),
                       .auxiliary = Link("b.{b}.sc3"),
                       .has_auxiliary = true};
const RecipeNode kBN3{.name = "b.{b}.n3",
                      .component_kind = "residual.spatial",
                      .input = Link("b.{b}.n3s"),
                      .auxiliary = Link("b.{b}.sh3"),
                      .has_auxiliary = true};
const RecipeNode kBF1{.name = "b.{b}.f1",
                      .component_kind = "projection.spatial",
                      .params = kDitFf1P,
                      .weights = kBFf1W,
                      .input = Link("b.{b}.n3"),
                      .group = RecipeGroupKind::kLayer,
                      .group_index = ex::Idx("b")};
const RecipeNode kBF2{.name = "b.{b}.f2",
                      .component_kind = "projection.spatial",
                      .params = kDitFf2P,
                      .weights = kBFf2W,
                      .input = Link("b.{b}.f1"),
                      .group = RecipeGroupKind::kLayer,
                      .group_index = ex::Idx("b")};
const RecipeNode kBR3{.name = "b.{b}.r3",
                      .component_kind = "residual.gated",
                      .params = kGateResP,
                      .input = Link("b.{b}.f2"),
                      .auxiliary = Link("b.{b}.ga3"),
                      .carry = Link("b.{b}.r2"),
                      .has_auxiliary = true,
                      .has_carry = true};

const std::array kDitBody{
    Node(kBAda),   Node(kBPAda), Node(kBSh1),  Node(kBSc1),  Node(kBGa1),  Node(kBSh3),
    Node(kBSc3),   Node(kBGa3),  Node(kBSh2),  Node(kBSc2),  Node(kBGa2),  Node(kBPSh),
    Node(kBPSc),   Node(kBN1r),  Node(kBN1s),  Node(kBN1),   Node(kBA1Q),  Node(kBA1K),
    Node(kBA1V),   Node(kBA1QN), Node(kBA1KN), Node(kBA1QR), Node(kBA1KR), Node(kBA1QK),
    Node(kBA1QKV), Node(kBA1A),  Node(kBA1GL), Node(kBA1G),  Node(kBA1O),  Node(kBR1),
    Node(kBN2r),   Node(kBN2s),  Node(kBN2),   Node(kBCtxS), Node(kBCtx),  Node(kBA2Q),
    Node(kBA2K),   Node(kBA2V),  Node(kBA2QN), Node(kBA2KN), Node(kBA2KV), Node(kBA2A),
    Node(kBA2GL),  Node(kBA2G),  Node(kBA2O),  Node(kBR2),   Node(kBN3r),  Node(kBN3s),
    Node(kBN3),    Node(kBF1),   Node(kBF2),   Node(kBR3),
};
const RecipeRepeat kDitLoop{.index = "b",
                            .count = I(48),
                            .start = I(0),
                            .body = kDitBody,
                            .input = Link("dit.in"),
                            .input_name = "b.x",
                            .body_yield = "b.{b}.r3",
                            .yield = "dit.h48"};

// Output layer + Euler update
const std::array kOutSstW{W("bias", "model.diffusion_model.scale_shift_table")};
const std::array kProjOutP{P("in_channels", kDim), P("out_channels", kLatCh), P("bias", B(true))};
const std::array kProjOutW{W("weight", "model.diffusion_model.proj_out.weight"),
                           W("bias", "model.diffusion_model.proj_out.bias")};
const RecipeNode kOutT2Cat{.name = "dit.t2_2",
                           .component_kind = "concat.spatial",
                           .params = kConcatChP,
                           .input = Link("dit.t2"),
                           .auxiliary = Link("dit.t2"),
                           .has_auxiliary = true};
const RecipeNode kOutAda{.name = "dit.out_ada",
                         .component_kind = "bias.add",
                         .params = kBias2P,
                         .weights = kOutSstW,
                         .input = Link("dit.t2_2")};
const RecipeNode kOutSh{.name = "dit.out_sh",
                        .component_kind = "condition.rows",
                        .params = kOutC2_0,
                        .input = Link("dit.h48"),
                        .auxiliary = Link("dit.out_ada"),
                        .has_auxiliary = true};
const RecipeNode kOutSc{.name = "dit.out_sc",
                        .component_kind = "condition.rows",
                        .params = kOutC2_1,
                        .input = Link("dit.h48"),
                        .auxiliary = Link("dit.out_ada"),
                        .has_auxiliary = true};
const RecipeNode kOutNs{.name = "dit.out_ns",
                        .component_kind = "norm.adaptive",
                        .params = kAdaptP,
                        .input = Link("dit.h48"),
                        .auxiliary = Link("dit.out_sc"),
                        .has_auxiliary = true};
const RecipeNode kOutN{.name = "dit.out_n",
                       .component_kind = "residual.spatial",
                       .input = Link("dit.out_ns"),
                       .auxiliary = Link("dit.out_sh"),
                       .has_auxiliary = true};
const RecipeNode kOutVel{.name = "dit.vel",
                         .component_kind = "projection.spatial",
                         .params = kProjOutP,
                         .weights = kProjOutW,
                         .input = Link("dit.out_n")};
const RecipeNode kOutEuler{.name = "dit.out",
                           .component_kind = "residual.scaled",
                           .input = Link("dit.vel"),
                           .auxiliary = H(3),
                           .carry = H(0),
                           .has_auxiliary = true,
                           .has_carry = true};

const std::array kDitSteps{
    Node(kPatchIn),
    Node(kDT1),
    Node(kDT2),
    Node(kDT2s),
    Node(kDTem),
    Node(kDPTSlice),
    Node(kDPT1),
    Node(kDPT2),
    Node(kDPT2s),
    Node(kDPTem),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kDitLoop},
    Node(kOutT2Cat),
    Node(kOutAda),
    Node(kOutSh),
    Node(kOutSc),
    Node(kOutNs),
    Node(kOutN),
    Node(kOutVel),
    Node(kOutEuler),
};
const std::array<RecipeSpatialOperand, 4> kDitHostPorts{{
    {.shape = {kOne, kOne, kLatCh, kOne}},
    {.shape = {kOne, kOne, kTimeDim, kOne}},
    {.shape = {kOne, kOne, kDim, kOne}},
    {.shape = {kOne, kOne, kOne, kOne}},
}};
const std::array<RecipeSpatialShape, 1> kDitExpectedOut{{{kOne, kOne, kLatCh, kOne}}};
const StageRecipe kDenoiserRecipe{
    .name = "denoiser",
    .role = StageRole::kDenoiser,
    .artifact = 0,
    .stream_width = kDim,
    .primary_input = {.shape = {kOne, I(128), kDim, kOne}},
    .host_ports = kDitHostPorts,
    .steps = kDitSteps,
    .expected_outputs = kDitExpectedOut,
};

// Combined import recipe for `transformer` artifact: binds both connector & DiT weights.
const RecipeNode kImpConnRegs{
    .name = "conn.regs", .component_kind = "embedding.token", .weights = kConnRegW, .input = H(4)};
const RecipeNode kImpConnInit{.name = "conn.init",
                              .component_kind = "concat.spatial",
                              .params = kConcatSeqP,
                              .input = StageInput(),
                              .auxiliary = Link("conn.regs"),
                              .has_auxiliary = true};
const RecipeNode kImpCQR{.name = "c.{c}.qr",
                         .component_kind = "rope.split_table",
                         .params = kRope32P,
                         .input = Link("c.{c}.qn"),
                         .auxiliary = H(5),
                         .has_auxiliary = true};
const RecipeNode kImpCKR{.name = "c.{c}.kr",
                         .component_kind = "rope.split_table",
                         .params = kRope32P,
                         .input = Link("c.{c}.kn"),
                         .auxiliary = H(5),
                         .has_auxiliary = true};
const std::array kImpConnBody{Node(kCN1),   Node(kCQ),     Node(kCK),     Node(kCV),  Node(kCQN),
                              Node(kCKN),   Node(kImpCQR), Node(kImpCKR), Node(kCQK), Node(kCQKV),
                              Node(kCAttn), Node(kCGL),    Node(kCG),     Node(kCO),  Node(kCR1),
                              Node(kCN2),   Node(kCF1),    Node(kCF2),    Node(kCR2)};
const RecipeRepeat kImpConnLoop{.index = "c",
                                .count = I(8),
                                .start = I(0),
                                .body = kImpConnBody,
                                .input = Link("conn.init"),
                                .input_name = "c.x",
                                .body_yield = "c.{c}.r2",
                                .yield = "conn.h8"};
const RecipeNode kImpBPSh{.name = "b.{b}.psh",
                          .component_kind = "condition.rows",
                          .params = kC2_0,
                          .input = Link("conn.out"),
                          .auxiliary = Link("b.{b}.pada"),
                          .has_auxiliary = true};
const RecipeNode kImpBPSc{.name = "b.{b}.psc",
                          .component_kind = "condition.rows",
                          .params = kC2_1,
                          .input = Link("conn.out"),
                          .auxiliary = Link("b.{b}.pada"),
                          .has_auxiliary = true};
const RecipeNode kImpBCtxS{.name = "b.{b}.ctxs",
                           .component_kind = "modulate.scale",
                           .params = kModScaleP,
                           .input = Link("conn.out"),
                           .auxiliary = Link("b.{b}.psc"),
                           .has_auxiliary = true};
const std::array kImpDitBody{
    Node(kBAda),    Node(kBPAda), Node(kBSh1),  Node(kBSc1),     Node(kBGa1),  Node(kBSh3),
    Node(kBSc3),    Node(kBGa3),  Node(kBSh2),  Node(kBSc2),     Node(kBGa2),  Node(kImpBPSh),
    Node(kImpBPSc), Node(kBN1r),  Node(kBN1s),  Node(kBN1),      Node(kBA1Q),  Node(kBA1K),
    Node(kBA1V),    Node(kBA1QN), Node(kBA1KN), Node(kBA1QR),    Node(kBA1KR), Node(kBA1QK),
    Node(kBA1QKV),  Node(kBA1A),  Node(kBA1GL), Node(kBA1G),     Node(kBA1O),  Node(kBR1),
    Node(kBN2r),    Node(kBN2s),  Node(kBN2),   Node(kImpBCtxS), Node(kBCtx),  Node(kBA2Q),
    Node(kBA2K),    Node(kBA2V),  Node(kBA2QN), Node(kBA2KN),    Node(kBA2KV), Node(kBA2A),
    Node(kBA2GL),   Node(kBA2G),  Node(kBA2O),  Node(kBR2),      Node(kBN3r),  Node(kBN3s),
    Node(kBN3),     Node(kBF1),   Node(kBF2),   Node(kBR3),
};
const RecipeRepeat kImpDitLoop{.index = "b",
                               .count = I(48),
                               .start = I(0),
                               .body = kImpDitBody,
                               .input = Link("dit.in"),
                               .input_name = "b.x",
                               .body_yield = "b.{b}.r3",
                               .yield = "dit.h48"};
const std::array kImpTransformerSteps{
    Node(kImpConnRegs),
    Node(kImpConnInit),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kImpConnLoop},
    Node(kConnOut),
    Node(kPatchIn),
    Node(kDT1),
    Node(kDT2),
    Node(kDT2s),
    Node(kDTem),
    Node(kDPTSlice),
    Node(kDPT1),
    Node(kDPT2),
    Node(kDPT2s),
    Node(kDPTem),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kImpDitLoop},
    Node(kOutT2Cat),
    Node(kOutAda),
    Node(kOutSh),
    Node(kOutSc),
    Node(kOutNs),
    Node(kOutN),
    Node(kOutVel),
    Node(kOutEuler),
};
const std::array<RecipeSpatialOperand, 6> kImpTransformerHostPorts{{
    {.shape = {kOne, kOne, kLatCh, kOne}},
    {.shape = {kOne, kOne, kTimeDim, kOne}},
    {.shape = {kOne, kOne, kDim, kOne}},
    {.shape = {kOne, kOne, kOne, kOne}},
    {.shape = {kOne, I(127), kOne, kOne}, .encoding = format::Encoding::kI32},
    {.shape = {kOne, I(128), kDim, kOne}},
}};
constexpr std::array kTransformerChecks{
    RecipeCheck{
        .key = "activation_fn", .kind = RecipeCheck::Kind::kString, .text = "gelu-approximate"},
    RecipeCheck{.key = "apply_gated_attention", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{.key = "attention_bias", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{
        .key = "caption_proj_before_connector", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{.key = "caption_proj_input_norm", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{
        .key = "caption_projection_first_linear", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{
        .key = "caption_projection_second_linear", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{
        .key = "causal_temporal_positioning", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{
        .key = "connector_apply_gated_attention", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{
        .key = "connector_attention_head_dim", .kind = RecipeCheck::Kind::kInt, .integer = 128},
    RecipeCheck{.key = "connector_norm_output", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{
        .key = "connector_num_attention_heads", .kind = RecipeCheck::Kind::kInt, .integer = 32},
    RecipeCheck{.key = "connector_num_layers", .kind = RecipeCheck::Kind::kInt, .integer = 8},
    RecipeCheck{.key = "connector_num_learnable_registers",
                .kind = RecipeCheck::Kind::kInt,
                .integer = 128},
    RecipeCheck{.key = "cross_attention_adaln", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{.key = "cross_attention_norm", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{.key = "double_self_attention", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "ff_bias", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "norm_elementwise_affine", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "only_cross_attention", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{
        .key = "positional_embedding_type", .kind = RecipeCheck::Kind::kString, .text = "rope"},
    RecipeCheck{.key = "qk_norm", .kind = RecipeCheck::Kind::kString, .text = "rms_norm"},
    RecipeCheck{.key = "rope_type", .kind = RecipeCheck::Kind::kString, .text = "split"},
    RecipeCheck{.key = "share_ff", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{
        .key = "standardization_norm", .kind = RecipeCheck::Kind::kString, .text = "rms_norm"},
    RecipeCheck{.key = "text_encoder_norm_type",
                .kind = RecipeCheck::Kind::kString,
                .text = "PER_TOKEN_RMS"},
    RecipeCheck{
        .key = "timestep_scale_multiplier", .kind = RecipeCheck::Kind::kInt, .integer = 1000},
    RecipeCheck{.key = "use_embeddings_connector", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{.key = "use_middle_indices_grid", .kind = RecipeCheck::Kind::kBool, .flag = true},
};
const StageRecipe kTransformerImportRecipe{
    .name = "transformer",
    .role = StageRole::kDenoiser,
    .artifact = 0,
    .stream_width = kDim,
    .primary_input = {.shape = {kOne, kOne, kDim, kOne}},
    .host_ports = kImpTransformerHostPorts,
    .steps = kImpTransformerSteps,
    .expected_outputs = kDitExpectedOut,
    .checks = kTransformerChecks,
};

// ============================================================================
// Stage 3: LTX-2.5 Conv 3D Video VAE Decoder (CausalVideoAutoencoder)
// ============================================================================
const std::array kVaeUnpackP{
    RecipeParam{.name = "width", .value = kOne, .request_scalar = "latent_width"},
    RecipeParam{.name = "height", .value = kOne, .request_scalar = "latent_height"},
    P("unpack_temporal", B(true)),
};
const RecipeNode kVaeUnpack{.name = "vae.unpack",
                            .component_kind = "reshape.spatial",
                            .params = kVaeUnpackP,
                            .input = StageInput()};
const std::array kVaeDenormP{P("channels", kLatCh)};
const std::array kVaeDenormW{W("mean", "per_channel_statistics.mean-of-means"),
                             W("std", "per_channel_statistics.std-of-means")};
const RecipeNode kVaeDenorm{.name = "vae.denorm",
                            .component_kind = "denorm.stats",
                            .params = kVaeDenormP,
                            .weights = kVaeDenormW,
                            .input = Link("vae.unpack")};

const std::array kVaePixelSiluP{P("eps", kOneE8F32), P("silu", B(true))};
const std::array kConv3dInP{P("in_channels", I(128)),     P("out_channels", I(1024)),
                            P("kernel", kThree),          P("padding", kOne),
                            P("temporal_kernel", kThree), P("temporal_conv", B(true))};
const std::array kConv3dInW{W("kernel", "decoder.conv_in.conv.weight"),
                            W("bias", "decoder.conv_in.conv.bias")};
const RecipeNode kVaeConvIn{.name = "vae.in",
                            .component_kind = "conv.spatial",
                            .params = kConv3dInP,
                            .weights = kConv3dInW,
                            .input = Link("vae.denorm")};

// Helper macro for 3D ResNet block loops (up_blocks.{0,2,4,6,8})
#define LTX_RES_BLOCK(ID, BLOCK_IDX, CH, COUNT, IN_LINK, YIELD_NAME)                        \
  const std::array kVaeC##ID##P{P("in_channels", I(CH)),      P("out_channels", I(CH)),     \
                                P("kernel", kThree),          P("padding", kOne),           \
                                P("temporal_kernel", kThree), P("temporal_conv", B(true))}; \
  const std::array kVaeC1##ID##W{                                                           \
      W("kernel", "decoder.up_blocks." #BLOCK_IDX ".res_blocks.{r}.conv1.conv.weight"),     \
      W("bias", "decoder.up_blocks." #BLOCK_IDX ".res_blocks.{r}.conv1.conv.bias")};        \
  const std::array kVaeC2##ID##W{                                                           \
      W("kernel", "decoder.up_blocks." #BLOCK_IDX ".res_blocks.{r}.conv2.conv.weight"),     \
      W("bias", "decoder.up_blocks." #BLOCK_IDX ".res_blocks.{r}.conv2.conv.bias")};        \
  const RecipeNode kVaeN1##ID{.name = "v." #ID ".{r}.n1",                                   \
                              .component_kind = "norm.pixel",                               \
                              .params = kVaePixelSiluP,                                     \
                              .input = Link("v." #ID ".x")};                                \
  const RecipeNode kVaeC1##ID{.name = "v." #ID ".{r}.c1",                                   \
                              .component_kind = "conv.spatial",                             \
                              .params = kVaeC##ID##P,                                       \
                              .weights = kVaeC1##ID##W,                                     \
                              .input = Link("v." #ID ".{r}.n1")};                           \
  const RecipeNode kVaeN2##ID{.name = "v." #ID ".{r}.n2",                                   \
                              .component_kind = "norm.pixel",                               \
                              .params = kVaePixelSiluP,                                     \
                              .input = Link("v." #ID ".{r}.c1")};                           \
  const RecipeNode kVaeC2##ID{.name = "v." #ID ".{r}.c2",                                   \
                              .component_kind = "conv.spatial",                             \
                              .params = kVaeC##ID##P,                                       \
                              .weights = kVaeC2##ID##W,                                     \
                              .input = Link("v." #ID ".{r}.n2")};                           \
  const RecipeNode kVaeR##ID{.name = "v." #ID ".{r}.out",                                   \
                             .component_kind = "residual.spatial",                          \
                             .input = Link("v." #ID ".x"),                                  \
                             .auxiliary = Link("v." #ID ".{r}.c2"),                         \
                             .has_auxiliary = true};                                        \
  const std::array kVaeBody##ID{Node(kVaeN1##ID), Node(kVaeC1##ID), Node(kVaeN2##ID),       \
                                Node(kVaeC2##ID), Node(kVaeR##ID)};                         \
  const RecipeRepeat kVaeLoop##ID{.index = "r",                                             \
                                  .count = I(COUNT),                                        \
                                  .start = I(0),                                            \
                                  .body = kVaeBody##ID,                                     \
                                  .input = Link(IN_LINK),                                   \
                                  .input_name = "v." #ID ".x",                              \
                                  .body_yield = "v." #ID ".{r}.out",                        \
                                  .yield = (YIELD_NAME)};

LTX_RES_BLOCK(U0, 0, 1024, 2, "vae.in", "vae.u0")

const std::array kVaeU1ConvP{P("in_channels", I(1024)),    P("out_channels", I(4096)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true))};
const std::array kVaeU1ConvW{W("kernel", "decoder.up_blocks.1.conv.conv.weight"),
                             W("bias", "decoder.up_blocks.1.conv.conv.bias")};
const std::array kD2sAllP{P("stride_t", kTwo), P("stride_h", kTwo), P("stride_w", kTwo),
                          P("trim_t", kOne)};
const RecipeNode kVaeU1Conv{.name = "vae.u1.c",
                            .component_kind = "conv.spatial",
                            .params = kVaeU1ConvP,
                            .weights = kVaeU1ConvW,
                            .input = Link("vae.u0")};
const RecipeNode kVaeU1D2s{.name = "vae.u1",
                           .component_kind = "upsample.depth_to_space_3d",
                           .params = kD2sAllP,
                           .input = Link("vae.u1.c")};

LTX_RES_BLOCK(U2, 2, 512, 2, "vae.u1", "vae.u2")

const std::array kVaeU3ConvP{P("in_channels", I(512)),     P("out_channels", I(4096)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true))};
const std::array kVaeU3ConvW{W("kernel", "decoder.up_blocks.3.conv.conv.weight"),
                             W("bias", "decoder.up_blocks.3.conv.conv.bias")};
const RecipeNode kVaeU3Conv{.name = "vae.u3.c",
                            .component_kind = "conv.spatial",
                            .params = kVaeU3ConvP,
                            .weights = kVaeU3ConvW,
                            .input = Link("vae.u2")};
const RecipeNode kVaeU3D2s{.name = "vae.u3",
                           .component_kind = "upsample.depth_to_space_3d",
                           .params = kD2sAllP,
                           .input = Link("vae.u3.c")};

LTX_RES_BLOCK(U4, 4, 512, 4, "vae.u3", "vae.u4")

const std::array kVaeU5ConvP{P("in_channels", I(512)),     P("out_channels", I(512)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true))};
const std::array kVaeU5ConvW{W("kernel", "decoder.up_blocks.5.conv.conv.weight"),
                             W("bias", "decoder.up_blocks.5.conv.conv.bias")};
const std::array kD2sTimeP{P("stride_t", kTwo), P("stride_h", kOne), P("stride_w", kOne),
                           P("trim_t", kOne)};
const RecipeNode kVaeU5Conv{.name = "vae.u5.c",
                            .component_kind = "conv.spatial",
                            .params = kVaeU5ConvP,
                            .weights = kVaeU5ConvW,
                            .input = Link("vae.u4")};
const RecipeNode kVaeU5D2s{.name = "vae.u5",
                           .component_kind = "upsample.depth_to_space_3d",
                           .params = kD2sTimeP,
                           .input = Link("vae.u5.c")};

LTX_RES_BLOCK(U6, 6, 256, 6, "vae.u5", "vae.u6")

const std::array kVaeU7ConvP{P("in_channels", I(256)),     P("out_channels", I(512)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true))};
const std::array kVaeU7ConvW{W("kernel", "decoder.up_blocks.7.conv.conv.weight"),
                             W("bias", "decoder.up_blocks.7.conv.conv.bias")};
const std::array kD2sSpaceP{P("stride_t", kOne), P("stride_h", kTwo), P("stride_w", kTwo),
                            P("trim_t", kZero)};
const RecipeNode kVaeU7Conv{.name = "vae.u7.c",
                            .component_kind = "conv.spatial",
                            .params = kVaeU7ConvP,
                            .weights = kVaeU7ConvW,
                            .input = Link("vae.u6")};
const RecipeNode kVaeU7D2s{.name = "vae.u7",
                           .component_kind = "upsample.depth_to_space_3d",
                           .params = kD2sSpaceP,
                           .input = Link("vae.u7.c")};

LTX_RES_BLOCK(U8, 8, 128, 4, "vae.u7", "vae.u8")
#undef LTX_RES_BLOCK

const RecipeNode kVaeNormOut{.name = "vae.n_out",
                             .component_kind = "norm.pixel",
                             .params = kVaePixelSiluP,
                             .input = Link("vae.u8")};
const std::array kVaeConvOutP{P("in_channels", I(128)),     P("out_channels", I(48)),
                              P("kernel", kThree),          P("padding", kOne),
                              P("temporal_kernel", kThree), P("temporal_conv", B(true))};
const std::array kVaeConvOutW{W("kernel", "decoder.conv_out.conv.weight"),
                              W("bias", "decoder.conv_out.conv.bias")};
const RecipeNode kVaeConvOut{.name = "vae.c_out",
                             .component_kind = "conv.spatial",
                             .params = kVaeConvOutP,
                             .weights = kVaeConvOutW,
                             .input = Link("vae.n_out")};
const std::array kVaeUnpatchP{P("stride_t", kOne), P("stride_h", kFour), P("stride_w", kFour),
                              P("trim_t", kZero), P("swap_hw", B(true))};
const RecipeNode kVaeOut{.name = "vae.out",
                         .component_kind = "upsample.depth_to_space_3d",
                         .params = kVaeUnpatchP,
                         .input = Link("vae.c_out")};

const std::array kVaeSteps{
    Node(kVaeUnpack),
    Node(kVaeDenorm),
    Node(kVaeConvIn),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU0},
    Node(kVaeU1Conv),
    Node(kVaeU1D2s),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU2},
    Node(kVaeU3Conv),
    Node(kVaeU3D2s),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU4},
    Node(kVaeU5Conv),
    Node(kVaeU5D2s),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU6},
    Node(kVaeU7Conv),
    Node(kVaeU7D2s),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU8},
    Node(kVaeNormOut),
    Node(kVaeConvOut),
    Node(kVaeOut),
};
const std::array<RecipeSpatialShape, 1> kVaeExpectedOut{{{I(32), I(32), kThree, kOne}}};
const StageRecipe kVaeRecipe{
    .name = "vae",
    .role = StageRole::kVae,
    .artifact = 0,
    .stream_width = kLatCh,
    .primary_input = {.shape = {kOne, kOne, kLatCh, kOne}},
    .steps = kVaeSteps,
    .expected_outputs = kVaeExpectedOut,
};

// ============================================================================
// Stage 3b: LTX-2.5 Conv 3D Video VAE Encoder (CausalVideoAutoencoder)
// ============================================================================
const std::array kVaeEncPatchP{P("stride_t", kOne), P("stride_h", kFour), P("stride_w", kFour),
                               P("swap_hw", B(true))};
const RecipeNode kVaeEncPatch{.name = "vae.enc.patch",
                              .component_kind = "downsample.space_to_depth_3d",
                              .params = kVaeEncPatchP,
                              .input = StageInput()};
const std::array kVaeEncInP{P("in_channels", I(48)),      P("out_channels", I(128)),
                            P("kernel", kThree),          P("padding", kOne),
                            P("temporal_kernel", kThree), P("temporal_conv", B(true)),
                            P("temporal_causal", B(true))};
const std::array kVaeEncInW{W("kernel", "encoder.conv_in.conv.weight"),
                            W("bias", "encoder.conv_in.conv.bias")};
const RecipeNode kVaeEncConvIn{.name = "vae.enc.in",
                               .component_kind = "conv.spatial",
                               .params = kVaeEncInP,
                               .weights = kVaeEncInW,
                               .input = Link("vae.enc.patch")};

#define LTX_ENC_RES_BLOCK(ID, BLOCK_IDX, CH, COUNT, IN_LINK, YIELD_NAME)                   \
  const std::array kVaeE##ID##P{P("in_channels", I(CH)),      P("out_channels", I(CH)),    \
                                P("kernel", kThree),          P("padding", kOne),          \
                                P("temporal_kernel", kThree), P("temporal_conv", B(true)), \
                                P("temporal_causal", B(true))};                            \
  const std::array kVaeE1##ID##W{                                                          \
      W("kernel", "encoder.down_blocks." #BLOCK_IDX ".res_blocks.{r}.conv1.conv.weight"),  \
      W("bias", "encoder.down_blocks." #BLOCK_IDX ".res_blocks.{r}.conv1.conv.bias")};     \
  const std::array kVaeE2##ID##W{                                                          \
      W("kernel", "encoder.down_blocks." #BLOCK_IDX ".res_blocks.{r}.conv2.conv.weight"),  \
      W("bias", "encoder.down_blocks." #BLOCK_IDX ".res_blocks.{r}.conv2.conv.bias")};     \
  const RecipeNode kVaeEN1##ID{.name = "ve." #ID ".{r}.n1",                                \
                               .component_kind = "norm.pixel",                             \
                               .params = kVaePixelSiluP,                                   \
                               .input = Link("ve." #ID ".x")};                             \
  const RecipeNode kVaeEC1##ID{.name = "ve." #ID ".{r}.c1",                                \
                               .component_kind = "conv.spatial",                           \
                               .params = kVaeE##ID##P,                                     \
                               .weights = kVaeE1##ID##W,                                   \
                               .input = Link("ve." #ID ".{r}.n1")};                        \
  const RecipeNode kVaeEN2##ID{.name = "ve." #ID ".{r}.n2",                                \
                               .component_kind = "norm.pixel",                             \
                               .params = kVaePixelSiluP,                                   \
                               .input = Link("ve." #ID ".{r}.c1")};                        \
  const RecipeNode kVaeEC2##ID{.name = "ve." #ID ".{r}.c2",                                \
                               .component_kind = "conv.spatial",                           \
                               .params = kVaeE##ID##P,                                     \
                               .weights = kVaeE2##ID##W,                                   \
                               .input = Link("ve." #ID ".{r}.n2")};                        \
  const RecipeNode kVaeER##ID{.name = "ve." #ID ".{r}.out",                                \
                              .component_kind = "residual.spatial",                        \
                              .input = Link("ve." #ID ".x"),                               \
                              .auxiliary = Link("ve." #ID ".{r}.c2"),                      \
                              .has_auxiliary = true};                                      \
  const std::array kVaeEBody##ID{Node(kVaeEN1##ID), Node(kVaeEC1##ID), Node(kVaeEN2##ID),  \
                                 Node(kVaeEC2##ID), Node(kVaeER##ID)};                     \
  const RecipeRepeat kVaeELoop##ID{.index = "r",                                           \
                                   .count = I(COUNT),                                      \
                                   .start = I(0),                                          \
                                   .body = kVaeEBody##ID,                                  \
                                   .input = Link(IN_LINK),                                 \
                                   .input_name = "ve." #ID ".x",                           \
                                   .body_yield = "ve." #ID ".{r}.out",                     \
                                   .yield = (YIELD_NAME)};

LTX_ENC_RES_BLOCK(D0, 0, 128, 4, "vae.enc.in", "vae.enc.d0")

// down_blocks.1: compress_space_res (multiplier=2, stride=(1,2,2), 128 -> 256, conv 128->64, g=2)
const std::array kS2dSpaceP{P("stride_t", kOne), P("stride_h", kTwo), P("stride_w", kTwo)};
const std::array kS2dSpaceG2P{P("stride_t", kOne), P("stride_h", kTwo), P("stride_w", kTwo),
                              P("group_mean", kTwo)};
const std::array kVaeD1ConvP{P("in_channels", I(128)),     P("out_channels", I(64)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true)),
                             P("temporal_causal", B(true))};
const std::array kVaeD1ConvW{W("kernel", "encoder.down_blocks.1.conv.conv.weight"),
                             W("bias", "encoder.down_blocks.1.conv.conv.bias")};
const RecipeNode kVaeD1Res{.name = "vae.enc.d1.res",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dSpaceG2P,
                           .input = Link("vae.enc.d0")};
const RecipeNode kVaeD1Conv{.name = "vae.enc.d1.c",
                            .component_kind = "conv.spatial",
                            .params = kVaeD1ConvP,
                            .weights = kVaeD1ConvW,
                            .input = Link("vae.enc.d0")};
const RecipeNode kVaeD1S2d{.name = "vae.enc.d1.s2d",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dSpaceP,
                           .input = Link("vae.enc.d1.c")};
const RecipeNode kVaeD1{.name = "vae.enc.d1",
                        .component_kind = "residual.spatial",
                        .input = Link("vae.enc.d1.s2d"),
                        .auxiliary = Link("vae.enc.d1.res"),
                        .has_auxiliary = true};

LTX_ENC_RES_BLOCK(D2, 2, 256, 6, "vae.enc.d1", "vae.enc.d2")

// down_blocks.3: compress_time_res (multiplier=2, stride=(2,1,1), 256 -> 512, conv 256->256, g=1)
const std::array kS2dPadT1P{P("stride_t", kOne), P("stride_h", kOne), P("stride_w", kOne),
                            P("pad_t", kOne)};
const std::array kS2dTimeP{P("stride_t", kTwo), P("stride_h", kOne), P("stride_w", kOne)};
const std::array kVaeD3ConvP{P("in_channels", I(256)),     P("out_channels", I(256)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true)),
                             P("temporal_causal", B(true))};
const std::array kVaeD3ConvW{W("kernel", "encoder.down_blocks.3.conv.conv.weight"),
                             W("bias", "encoder.down_blocks.3.conv.conv.bias")};
const RecipeNode kVaeD3Pad{.name = "vae.enc.d3.pad",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dPadT1P,
                           .input = Link("vae.enc.d2")};
const RecipeNode kVaeD3Res{.name = "vae.enc.d3.res",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dTimeP,
                           .input = Link("vae.enc.d3.pad")};
const RecipeNode kVaeD3Conv{.name = "vae.enc.d3.c",
                            .component_kind = "conv.spatial",
                            .params = kVaeD3ConvP,
                            .weights = kVaeD3ConvW,
                            .input = Link("vae.enc.d3.pad")};
const RecipeNode kVaeD3S2d{.name = "vae.enc.d3.s2d",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dTimeP,
                           .input = Link("vae.enc.d3.c")};
const RecipeNode kVaeD3{.name = "vae.enc.d3",
                        .component_kind = "residual.spatial",
                        .input = Link("vae.enc.d3.s2d"),
                        .auxiliary = Link("vae.enc.d3.res"),
                        .has_auxiliary = true};

LTX_ENC_RES_BLOCK(D4, 4, 512, 4, "vae.enc.d3", "vae.enc.d4")

// down_blocks.5: compress_all_res (multiplier=2, stride=(2,2,2), 512 -> 1024, conv 512->128, g=4)
const std::array kS2dAllP{P("stride_t", kTwo), P("stride_h", kTwo), P("stride_w", kTwo)};
const std::array kS2dAllG4P{P("stride_t", kTwo), P("stride_h", kTwo), P("stride_w", kTwo),
                            P("group_mean", kFour)};
const std::array kVaeD5ConvP{P("in_channels", I(512)),     P("out_channels", I(128)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true)),
                             P("temporal_causal", B(true))};
const std::array kVaeD5ConvW{W("kernel", "encoder.down_blocks.5.conv.conv.weight"),
                             W("bias", "encoder.down_blocks.5.conv.conv.bias")};
const RecipeNode kVaeD5Pad{.name = "vae.enc.d5.pad",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dPadT1P,
                           .input = Link("vae.enc.d4")};
const RecipeNode kVaeD5Res{.name = "vae.enc.d5.res",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dAllG4P,
                           .input = Link("vae.enc.d5.pad")};
const RecipeNode kVaeD5Conv{.name = "vae.enc.d5.c",
                            .component_kind = "conv.spatial",
                            .params = kVaeD5ConvP,
                            .weights = kVaeD5ConvW,
                            .input = Link("vae.enc.d5.pad")};
const RecipeNode kVaeD5S2d{.name = "vae.enc.d5.s2d",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dAllP,
                           .input = Link("vae.enc.d5.c")};
const RecipeNode kVaeD5{.name = "vae.enc.d5",
                        .component_kind = "residual.spatial",
                        .input = Link("vae.enc.d5.s2d"),
                        .auxiliary = Link("vae.enc.d5.res"),
                        .has_auxiliary = true};

LTX_ENC_RES_BLOCK(D6, 6, 1024, 2, "vae.enc.d5", "vae.enc.d6")

// down_blocks.7: compress_all_res (multiplier=1, stride=(2,2,2), 1024 -> 1024, conv 1024->128, g=8)
const std::array kS2dAllG8P{P("stride_t", kTwo), P("stride_h", kTwo), P("stride_w", kTwo),
                            P("group_mean", I(8))};
const std::array kVaeD7ConvP{P("in_channels", I(1024)),    P("out_channels", I(128)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true)),
                             P("temporal_causal", B(true))};
const std::array kVaeD7ConvW{W("kernel", "encoder.down_blocks.7.conv.conv.weight"),
                             W("bias", "encoder.down_blocks.7.conv.conv.bias")};
const RecipeNode kVaeD7Pad{.name = "vae.enc.d7.pad",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dPadT1P,
                           .input = Link("vae.enc.d6")};
const RecipeNode kVaeD7Res{.name = "vae.enc.d7.res",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dAllG8P,
                           .input = Link("vae.enc.d7.pad")};
const RecipeNode kVaeD7Conv{.name = "vae.enc.d7.c",
                            .component_kind = "conv.spatial",
                            .params = kVaeD7ConvP,
                            .weights = kVaeD7ConvW,
                            .input = Link("vae.enc.d7.pad")};
const RecipeNode kVaeD7S2d{.name = "vae.enc.d7.s2d",
                           .component_kind = "downsample.space_to_depth_3d",
                           .params = kS2dAllP,
                           .input = Link("vae.enc.d7.c")};
const RecipeNode kVaeD7{.name = "vae.enc.d7",
                        .component_kind = "residual.spatial",
                        .input = Link("vae.enc.d7.s2d"),
                        .auxiliary = Link("vae.enc.d7.res"),
                        .has_auxiliary = true};

LTX_ENC_RES_BLOCK(D8, 8, 1024, 2, "vae.enc.d7", "vae.enc.d8")
#undef LTX_ENC_RES_BLOCK

const RecipeNode kVaeEncNormOut{.name = "vae.enc.n_out",
                                .component_kind = "norm.pixel",
                                .params = kVaePixelSiluP,
                                .input = Link("vae.enc.d8")};
const std::array kVaeEncOutP{P("in_channels", I(1024)),    P("out_channels", I(129)),
                             P("kernel", kThree),          P("padding", kOne),
                             P("temporal_kernel", kThree), P("temporal_conv", B(true)),
                             P("temporal_causal", B(true))};
const std::array kVaeEncOutW{W("kernel", "encoder.conv_out.conv.weight"),
                             W("bias", "encoder.conv_out.conv.bias")};
const RecipeNode kVaeEncConvOut{.name = "vae.enc.c_out",
                                .component_kind = "conv.spatial",
                                .params = kVaeEncOutP,
                                .weights = kVaeEncOutW,
                                .input = Link("vae.enc.n_out")};
const std::array kVaeEncMeanSliceP{P("start", kZero), P("rows", kLatCh), P("axis", kTwo)};
const RecipeNode kVaeEncMean{.name = "vae.enc.mean",
                             .component_kind = "slice.spatial",
                             .params = kVaeEncMeanSliceP,
                             .input = Link("vae.enc.c_out")};
const std::array kVaeEncNormP{P("channels", kLatCh), P("invert", B(true))};
const RecipeNode kVaeEncOut{.name = "vae.enc.out",
                            .component_kind = "denorm.stats",
                            .params = kVaeEncNormP,
                            .weights = kVaeDenormW,
                            .input = Link("vae.enc.mean")};

const std::array kVaeEncSteps{
    Node(kVaeEncPatch),
    Node(kVaeEncConvIn),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD0},
    Node(kVaeD1Res),
    Node(kVaeD1Conv),
    Node(kVaeD1S2d),
    Node(kVaeD1),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD2},
    Node(kVaeD3Pad),
    Node(kVaeD3Res),
    Node(kVaeD3Conv),
    Node(kVaeD3S2d),
    Node(kVaeD3),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD4},
    Node(kVaeD5Pad),
    Node(kVaeD5Res),
    Node(kVaeD5Conv),
    Node(kVaeD5S2d),
    Node(kVaeD5),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD6},
    Node(kVaeD7Pad),
    Node(kVaeD7Res),
    Node(kVaeD7Conv),
    Node(kVaeD7S2d),
    Node(kVaeD7),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD8},
    Node(kVaeEncNormOut),
    Node(kVaeEncConvOut),
    Node(kVaeEncMean),
    Node(kVaeEncOut),
};
const std::array<RecipeSpatialShape, 1> kVaeEncExpectedOut{{{kOne, kOne, kLatCh, kOne}}};
const StageRecipe kVaeEncoderRecipe{
    .name = "vae_encoder",
    .role = StageRole::kVae,
    .artifact = 0,
    .stream_width = kLatCh,
    .primary_input = {.shape = {I(32), I(32), kThree, kOne}},
    .steps = kVaeEncSteps,
    .expected_outputs = kVaeEncExpectedOut,
};

// Combined import recipe for `vae` artifact: binds both encoder & decoder weights.
const RecipeNode kVaeImpUnpack{.name = "vae.unpack",
                               .component_kind = "reshape.spatial",
                               .params = kVaeUnpackP,
                               .input = Link("vae.enc.out")};
const std::array kVaeImportSteps{
    Node(kVaeEncPatch),
    Node(kVaeEncConvIn),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD0},
    Node(kVaeD1Res),
    Node(kVaeD1Conv),
    Node(kVaeD1S2d),
    Node(kVaeD1),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD2},
    Node(kVaeD3Pad),
    Node(kVaeD3Res),
    Node(kVaeD3Conv),
    Node(kVaeD3S2d),
    Node(kVaeD3),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD4},
    Node(kVaeD5Pad),
    Node(kVaeD5Res),
    Node(kVaeD5Conv),
    Node(kVaeD5S2d),
    Node(kVaeD5),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD6},
    Node(kVaeD7Pad),
    Node(kVaeD7Res),
    Node(kVaeD7Conv),
    Node(kVaeD7S2d),
    Node(kVaeD7),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeELoopD8},
    Node(kVaeEncNormOut),
    Node(kVaeEncConvOut),
    Node(kVaeEncMean),
    Node(kVaeEncOut),
    Node(kVaeImpUnpack),
    Node(kVaeDenorm),
    Node(kVaeConvIn),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU0},
    Node(kVaeU1Conv),
    Node(kVaeU1D2s),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU2},
    Node(kVaeU3Conv),
    Node(kVaeU3D2s),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU4},
    Node(kVaeU5Conv),
    Node(kVaeU5D2s),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU6},
    Node(kVaeU7Conv),
    Node(kVaeU7D2s),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kVaeLoopU8},
    Node(kVaeNormOut),
    Node(kVaeConvOut),
    Node(kVaeOut),
};
constexpr std::array kVaeChecks{
    RecipeCheck{.key = "causal_decoder", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "decoder_base_channels", .kind = RecipeCheck::Kind::kInt, .integer = 128},
    RecipeCheck{.key = "dims", .kind = RecipeCheck::Kind::kInt, .integer = 3},
    RecipeCheck{.key = "encoder_base_channels", .kind = RecipeCheck::Kind::kInt, .integer = 128},
    RecipeCheck{.key = "in_channels", .kind = RecipeCheck::Kind::kInt, .integer = 3},
    RecipeCheck{.key = "latent_log_var", .kind = RecipeCheck::Kind::kString, .text = "uniform"},
    RecipeCheck{.key = "norm_layer", .kind = RecipeCheck::Kind::kString, .text = "pixel_norm"},
    RecipeCheck{
        .key = "normalize_latent_channels", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "scaling_factor", .kind = RecipeCheck::Kind::kReal, .real = 1.0},
    RecipeCheck{.key = "spatial_padding_mode", .kind = RecipeCheck::Kind::kString, .text = "zeros"},
    RecipeCheck{.key = "timestep_conditioning", .kind = RecipeCheck::Kind::kBool, .flag = false},
    RecipeCheck{.key = "use_quant_conv", .kind = RecipeCheck::Kind::kBool, .flag = false},
};
const StageRecipe kVaeImportRecipe{
    .name = "vae",
    .role = StageRole::kVae,
    .artifact = 0,
    .stream_width = kLatCh,
    .primary_input = {.shape = {I(32), I(32), kThree, kOne}},
    .steps = kVaeImportSteps,
    .expected_outputs = kVaeExpectedOut,
    .checks = kVaeChecks,
};

// ============================================================================
// Component rules, ignored weights, config classification, family parameters
// ============================================================================
constexpr std::array<std::string_view, 5> kTextIgnoredTensors{
    "tokenizer_json",
    "hf_asset__chat_template.jinja",
    "hf_asset__generation_config.json",
    "hf_asset__processor_config.json",
    "hf_asset__tokenizer_config.json",
};
constexpr std::array<std::string_view, 4> kTextIgnoredPrefixes{
    "audio_projector.", "multi_modal_projector.", "vision_model.",
    "text_embedding_projection.audio_aggregate_embed."};
constexpr std::array<AuxiliaryNamespace, 37> kTextAux{{
    {"audio_config.", "audio encoder unused for text-to-video"},
    {"vision_config.", "vision encoder unused for text-to-video"},
    {"gemma_version", "checkpoint version tag"},
    {"audio_token_id", "multimodal token id"},
    {"boa_token_id", "multimodal token id"},
    {"boi_token_id", "multimodal token id"},
    {"dtype", "storage dtype"},
    {"eoa_token_index", "multimodal token id"},
    {"eoi_token_id", "multimodal token id"},
    {"eos_token_id", "generation stop token"},
    {"image_token_id", "multimodal token id"},
    {"initializer_range", "training init"},
    {"text_config.attention_dropout", "training dropout"},
    {"text_config.attention_k_eq_v", "fixed true for LTX-2.5 Gemma 4 12B"},
    {"text_config.bos_token_id", "tokenizer metadata"},
    {"text_config.dtype", "storage dtype"},
    {"text_config.enable_moe_block", "dense model"},
    {"text_config.eos_token_id", "generation stop token"},
    {"text_config.final_logit_softcapping", "lm_head unused"},
    {"text_config.global_head_dim", "fixed 512 for LTX-2.5 Gemma 4 12B"},
    {"text_config.hidden_size_per_layer_input", "unused (0)"},
    {"text_config.initializer_range", "training init"},
    {"text_config.layer_types", "fixed 5:1 sliding/full pattern"},
    {"text_config.max_position_embeddings", "context cap"},
    {"text_config.model_type", "sub-config tag"},
    {"text_config.num_global_key_value_heads", "fixed 1 for LTX-2.5 Gemma 4 12B"},
    {"text_config.num_kv_shared_layers", "unused (0)"},
    {"text_config.pad_token_id", "tokenizer metadata"},
    {"text_config.rope_parameters.", "fixed sliding/full RoPE tables"},
    {"text_config.sliding_window", "sliding window size"},
    {"text_config.tie_word_embeddings", "lm_head unused"},
    {"text_config.use_bidirectional_attention", "vision-only bidirectional setting"},
    {"text_config.use_cache", "KV cache inference setting"},
    {"text_config.use_double_wide_mlp", "fixed false"},
    {"text_config.vocab_size_per_layer_input", "unused (PLE off)"},
    {"tie_word_embeddings", "lm_head unused"},
    {"video_token_id", "multimodal token id"},
}};
constexpr std::array<std::string_view, 3> kTextNullKeys{
    "text_config.moe_intermediate_size", "text_config.num_experts", "text_config.top_k_experts"};

constexpr std::array<std::string_view, 58> kFlowIgnoredTensors{
    "model.diffusion_model.audio_scale_shift_table",
    "model.diffusion_model.keyframes_abs_pos_embedding",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.k_norm.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.q_norm.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_gate_logits.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_gate_logits.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_k.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_k.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_out.0.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_out.0.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_q.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_q.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_v.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn1.to_v.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.k_norm.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.q_norm.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_gate_logits.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_gate_logits.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_k.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_k.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_out.0.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_out.0.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_q.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_q.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_v.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_attn2.to_v.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_ff.net.0.proj.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_ff.net.0.proj.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_ff.net.2.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_ff.net.2.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_prompt_scale_shift_table",
    "model.diffusion_model.transformer_blocks.{layer}.audio_scale_shift_table",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.k_norm.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.q_norm.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_gate_logits.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_gate_logits.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_k.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_k.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_out.0.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_out.0.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_q.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_q.weight",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_v.bias",
    "model.diffusion_model.transformer_blocks.{layer}.audio_to_video_attn.to_v.weight",
    "model.diffusion_model.transformer_blocks.{layer}.scale_shift_table_a2v_ca_audio",
    "model.diffusion_model.transformer_blocks.{layer}.scale_shift_table_a2v_ca_video",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.k_norm.weight",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.q_norm.weight",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_gate_logits.bias",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_gate_logits.weight",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_k.bias",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_k.weight",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_out.0.bias",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_out.0.weight",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_q.bias",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_q.weight",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_v.bias",
    "model.diffusion_model.transformer_blocks.{layer}.video_to_audio_attn.to_v.weight",
};
constexpr std::array<std::string_view, 9> kFlowIgnoredPrefixes{
    "model.diffusion_model.audio_adaln_single.",
    "model.diffusion_model.audio_embeddings_connector.",
    "model.diffusion_model.audio_patchify_proj.",
    "model.diffusion_model.audio_proj_out.",
    "model.diffusion_model.audio_prompt_adaln_single.",
    "model.diffusion_model.av_ca_a2v_gate_adaln_single.",
    "model.diffusion_model.av_ca_audio_scale_shift_adaln_single.",
    "model.diffusion_model.av_ca_v2a_gate_adaln_single.",
    "model.diffusion_model.av_ca_video_scale_shift_adaln_single.",
};
constexpr std::array<AuxiliaryNamespace, 49> kFlowAuxAll{{
    {"activation_fn", "fixed gelu-approximate"},
    {"apply_gated_attention", "fixed true"},
    {"attention_bias", "fixed true"},
    {"attention_type", "default SDPA"},
    {"audio_attention_head_dim", "audio track out of scope"},
    {"audio_connector_attention_head_dim", "audio track out of scope"},
    {"audio_connector_num_attention_heads", "audio track out of scope"},
    {"audio_cross_attention_dim", "audio track out of scope"},
    {"audio_num_attention_heads", "audio track out of scope"},
    {"audio_out_channels", "audio track out of scope"},
    {"audio_positional_embedding_max_pos", "audio track out of scope"},
    {"av_ca_timestep_scale_multiplier", "audio track out of scope"},
    {"av_cross_ada_norm", "audio track out of scope"},
    {"caption_channels", "text encoder width"},
    {"caption_proj_before_connector", "fixed true"},
    {"caption_proj_input_norm", "fixed false"},
    {"caption_projection_first_linear", "fixed false"},
    {"caption_projection_second_linear", "fixed false"},
    {"causal_temporal_positioning", "fixed true"},
    {"connector_apply_gated_attention", "fixed true"},
    {"connector_attention_head_dim", "fixed 128"},
    {"connector_learnable_registers_std", "training init"},
    {"connector_norm_output", "fixed true"},
    {"connector_num_attention_heads", "fixed 32"},
    {"connector_num_layers", "fixed 8"},
    {"connector_num_learnable_registers", "fixed 128"},
    {"connector_positional_embedding_max_pos", "fixed [4096]"},
    {"cross_attention_adaln", "fixed true"},
    {"cross_attention_norm", "fixed true"},
    {"double_self_attention", "fixed false"},
    {"dropout", "inference dropout 0"},
    {"ff_bias", "fixed false"},
    {"frequencies_precision", "fixed float64"},
    {"norm_elementwise_affine", "fixed false"},
    {"norm_num_groups", "unused by DiT"},
    {"num_embeds_ada_norm", "train timesteps metadata"},
    {"only_cross_attention", "fixed false"},
    {"positional_embedding_type", "fixed rope"},
    {"qk_norm", "fixed rms_norm"},
    {"rope_type", "fixed split"},
    {"share_ff", "fixed false"},
    {"standardization_norm", "fixed rms_norm"},
    {"text_encoder_norm_type", "fixed PER_TOKEN_RMS"},
    {"timestep_scale_multiplier", "fixed 1000"},
    {"upcast_attention", "fixed false"},
    {"use_audio_video_cross_attention", "video-only isolated mode"},
    {"use_embeddings_connector", "fixed true"},
    {"use_keyframes_abs_pos_embedding", "i2v keyframes unused"},
    {"use_middle_indices_grid", "fixed true"},
}};
constexpr std::array<std::string_view, 1> kFlowNullKeys{"num_vector_embeds"};

constexpr std::array<AuxiliaryNamespace, 14> kVaeAuxAll{{
    {"causal_decoder", "fixed false"},
    {"decoder_base_channels", "fixed 128"},
    {"decoder_blocks", "fixed 9-block conv decoder"},
    {"dims", "fixed 3"},
    {"encoder_base_channels", "fixed 128"},
    {"encoder_blocks", "fixed 9-block conv encoder"},
    {"in_channels", "fixed 3"},
    {"latent_log_var", "fixed uniform (mean channels 0..127)"},
    {"norm_layer", "fixed pixel_norm"},
    {"normalize_latent_channels", "fixed false"},
    {"scaling_factor", "fixed 1.0"},
    {"spatial_padding_mode", "fixed zeros"},
    {"timestep_conditioning", "fixed false"},
    {"use_quant_conv", "fixed false"},
}};

constexpr std::array<ImageComponentRule, 3> kComponents{{
    {.role = kText,
     .stage = "text_encoder",
     .stage_role = StageRole::kTextEncoder,
     .kinds = kTextKinds,
     .architectures = kTextArchitectures,
     .containers = kSafetensorsContainer,
     .recipe = &kTextRecipe,
     .ignored_tensors = kTextIgnoredTensors,
     .ignored_tensor_prefixes = kTextIgnoredPrefixes,
     .auxiliary = kTextAux,
     .null_keys = kTextNullKeys},
    {.role = kFlow,
     .stage = "transformer",
     .stage_role = StageRole::kDenoiser,
     .kinds = kFlowKinds,
     .architectures = kFlowArchitectures,
     .containers = kSafetensorsContainer,
     .recipe = &kTransformerImportRecipe,
     .ignored_tensors = kFlowIgnoredTensors,
     .ignored_tensor_prefixes = kFlowIgnoredPrefixes,
     .auxiliary = kFlowAuxAll,
     .null_keys = kFlowNullKeys},
    {.role = kVae,
     .stage = "vae",
     .stage_role = StageRole::kVae,
     .kinds = kVaeKinds,
     .architectures = kVaeArchitectures,
     .containers = kSafetensorsContainer,
     .recipe = &kVaeImportRecipe,
     .auxiliary = kVaeAuxAll},
}};

constexpr std::array<ImageParamRule, 33> kParams{{
    // text_encoder: Gemma 4 12B
    {kImageTextKind, "layers", kText, {}, ex::V("text_config.num_hidden_layers")},
    {kImageTextKind, "width", kText, {}, ex::V("text_config.hidden_size")},
    {kImageTextKind, "heads", kText, {}, ex::V("text_config.num_attention_heads")},
    {kImageTextKind, "kv_heads", kText, {}, ex::V("text_config.num_key_value_heads")},
    {kImageTextKind, "head_dim", kText, {}, ex::V("text_config.head_dim")},
    {kImageTextKind, "ffn", kText, {}, ex::V("text_config.intermediate_size")},
    {kImageTextKind, "vocab", kText, {}, ex::V("text_config.vocab_size")},
    {kImageTextKind, "rms_eps", kText, {}, ex::V("text_config.rms_norm_eps")},
    {kImageTextKind, "rope_theta", {}, {}, R(10000.0)},
    // transformer: AVTransformer3DModel
    {kImageFlowKind, "blocks", kFlow, {}, ex::V("num_layers")},
    {kImageFlowKind, "heads", kFlow, {}, ex::V("num_attention_heads")},
    {kImageFlowKind, "head_dim", kFlow, {}, ex::V("attention_head_dim")},
    {kImageFlowKind, "mlp_ratio", {}, {}, I(4)},
    {kImageFlowKind, "in_channels", kFlow, {}, ex::V("in_channels")},
    {kImageFlowKind, "out_channels", kFlow, {}, ex::V("out_channels")},
    {kImageFlowKind, "context", kFlow, {}, ex::V("cross_attention_dim")},
    {kImageFlowKind, "timestep_dim", {}, {}, I(256)},
    {kImageFlowKind, "rope_axes", kFlow, {}, ex::V("positional_embedding_max_pos")},
    {kImageFlowKind, "rope_theta", kFlow, {}, ex::V("positional_embedding_theta")},
    {kImageFlowKind, "eps", kFlow, {}, ex::V("norm_eps")},
    {kImageFlowKind, "timestep_divisor", {}, {}, R(1.0)},
    {kImageFlowKind, "timestep_scale", {}, {}, R(1000.0)},
    {kImageFlowKind, "timestep_period", {}, {}, R(10000.0)},
    // schedule (distilled 8-step)
    {kImageScheduleKind, "train_timesteps", {}, {}, I(1000)},
    {kImageScheduleKind, "base_image_seq_len", {}, {}, I(1024)},
    {kImageScheduleKind, "max_image_seq_len", {}, {}, I(4096)},
    {kImageScheduleKind, "base_shift", {}, {}, R(0.95)},
    {kImageScheduleKind, "max_shift", {}, {}, R(2.05)},
    // vae: CausalVideoAutoencoder
    {kImageVaeKind, "z_dim", kVae, {}, ex::V("latent_channels")},
    {kImageVaeKind, "res_blocks", {}, {}, I(4)},
    {kImageVaeKind, "out_channels", kVae, {}, ex::V("out_channels")},
    {kImageVaeKind, "spatial_factor", {}, {}, I(32)},
    {kImageVaeKind, "patch_size", kVae, {}, ex::V("patch_size")},
}};

constexpr std::array<ImageRequirement, 4> kRequirements{{
    {.role = kText,
     .key = "text_config.attention_bias",
     .type = ValueType::kBool,
     .value = {.flag = false}},
    {.role = kText, .key = "text_config.hidden_activation", .value = {.text = "gelu_pytorch_tanh"}},
    {.role = kFlow,
     .key = "use_linear_projection",
     .type = ValueType::kBool,
     .value = {.flag = false}},
    {.role = kVae, .key = "causal_decoder", .type = ValueType::kBool, .value = {.flag = false}},
}};

constexpr PolicyRule kPolicy{.text =
                                 "max_decode_rows 16\n"
                                 "rank sm_121 llmp.gemm.bf16_lt 0\n"};
constexpr ServingRecipe kServing{.family = "LTX", .name = "LTX25", .serving_rule = &kPolicy};

constexpr std::array<ImageHostInput, 1> kHostInputs{{
    {.stage = 0, .slot = 0, .value = ImageInputValue::kPromptIds},
}};

}  // namespace

const StageRecipe& Ltx25ConnectorRecipe() { return kConnectorRecipe; }
const StageRecipe& Ltx25DenoiserRecipe() { return kDenoiserRecipe; }
const StageRecipe& Ltx25VaeEncoderRecipe() { return kVaeEncoderRecipe; }
const StageRecipe& Ltx25VaeDecoderRecipe() { return kVaeRecipe; }

const ImageMapping& Ltx25Mapping() {
  static constexpr ImageMapping kMapping{.architecture = "LTX25Pipeline",
                                         .version = 1,
                                         .components = kComponents,
                                         .params = kParams,
                                         .requirements = kRequirements,
                                         .names = {},
                                         .serving = &kServing,
                                         .tokenizer = "tokenizer/tokenizer.json",
                                         .prompt = "ltx_25",
                                         .host_inputs = kHostInputs,
                                         .video = true};
  return kMapping;
}

}  // namespace llmp::spec::mappings
