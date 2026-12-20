// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Inkling 2 vision encoder + 2x2 spatial-merge GELU MLP projector
// (thinkingmachines/Inkling-2-Mini@ed40e7da safetensors), as an encoder stage
// over shared vision components (D-107):
//
// - image.input: dynamic resolution (align = native_patch_size *
//   adapter_merge_size = 40, min_pixels = 40^2, max_pixels = 4096 * 40^2,
//   mean = 0.5, std = 0.5, bicubic resize, causal in LLM via
//   `span_layers = "none"`, wrapped by `<|content_image|>` ... `<|end_message|>`).
// - conv.spatial (flat_kernel=true, channel_last=true): bias-free 20x20 patch
//   projection from [1024, 1200] (HWC flattened).
// - embedding.position (side = posemb_grid_size = 32, corners = "half_pixel"):
//   bilinear align_corners=False interpolation of 32x32 learned position grid
//   to the dynamic (W_p, H_p) patch grid.
// - token.spatial (mode = "prepend", count = 1, with_position = true):
//   prepends `class_embedding + cls_position_embedding` before patch tokens.
// - norm.layer (`ln_pre`): pre-backbone LayerNorm.
// - `num_hidden_layers` (23) pre-LayerNorm transformer blocks with LayerScale:
//   separate biased Q/K/V projections concatenated for 2-D axial RoPE
//   (`layout = "axes_normal"`, `qkv = true`, `prefix_tokens = 1`, dynamic
//   `(W_p, H_p)` from `patches`: CLS at `(0, 0)`, patches at 1-based
//   `(x+1, y+1)`), bidirectional multi-head attention, biased `out_proj`,
//   `scale.channel` (`ls_1.gamma`), residual; pre-LayerNorm, biased `c_fc` +
//   exact `gelu_erf` + biased `c_proj`, `scale.channel` (`ls_2.gamma`),
//   residual.
// - slice.spatial (axis = 1, start = 1, rows = 0): drops CLS token dynamically.
// - reshape.spatial (width = 0, height = 0, auxiliary = patches): restores
//   the dynamic 2-D patch grid [W_p, H_p, 1024, 1].
// - merge.spatial (kernel = adapter_merge_size = 2, order = "row"): 2x2
//   spatial merge into [W_p/2, H_p/2, 4096, 1].
// - merger projector: bias-free `proj_in` -> exact `gelu_erf` -> bias-free
//   `proj_out` into `vision_config.text_hidden_size` (2304).

#include "spec/mappings/vision_inkling.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kSourceArchitectures{"inkling2_loop"};

using ex::B;
using ex::E;
using ex::I;
using ex::R;
using ex::S;
using ex::U;
using K = ExprKind;

constexpr RecipeValue Key(std::string_view key) { return ex::V(key); }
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
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}

std::vector<std::int64_t> Utf8(std::string_view text) {
  std::vector<std::int64_t> out;
  out.reserve(text.size());
  for (const char ch : text) out.push_back(static_cast<unsigned char>(ch));
  return out;
}

// Geometry from config.json.
constexpr auto kWidth = Key("vision_config.hidden_size");
constexpr auto kBlocks = Key("vision_config.num_hidden_layers");
constexpr auto kHeads = Key("vision_config.num_attention_heads");
constexpr auto kPatch = Key("vision_config.native_patch_size");
constexpr auto kMerge = Key("vision_config.adapter_merge_size");
constexpr auto kPosGrid = Key("vision_config.posemb_grid_size");
constexpr auto kProjHidden = Key("vision_config.projection_hidden_dim");
constexpr auto kOutWidth = Key("vision_config.text_hidden_size");
constexpr auto kEpsReal = Key("vision_config.layer_norm_eps");
constexpr auto kEps = U(K::kFloat32, kEpsReal);

constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kDefaultCells = I(12);  // 12 * 40 = 480 default square geometry
constexpr auto kMaxCells = I(4096);    // up to 2560x2560 (64x64 cells) dynamic serving bound

constexpr auto kAlign = E(K::kMultiply, kPatch, kMerge);
constexpr auto kDefaultSide = E(K::kMultiply, kAlign, kDefaultCells);
constexpr auto kMinPixels = E(K::kMultiply, kAlign, kAlign);
constexpr auto kMaxPixels = E(K::kMultiply, kMinPixels, kMaxCells);
constexpr auto kPositions = E(K::kMultiply, kPosGrid, kPosGrid);
constexpr auto kMlpHidden = ex::TensorDim("model.visual.backbone.layers.0.mlp.c_fc.weight", 0);
constexpr auto kMergeSq = E(K::kMultiply, kMerge, kMerge);
constexpr auto kMergedWidth = E(K::kMultiply, kWidth, kMergeSq);

// ------------------------------------------------------------ input & patch embed
const RecipeValue kBeginText{.literal = Utf8("<|content_image|>")};
const RecipeValue kEndText{.literal = Utf8("<|end_message|>")};
const std::array kInputP{P("width", kDefaultSide),
                         P("height", kDefaultSide),
                         P("mean_r", R(0.5)),
                         P("mean_g", R(0.5)),
                         P("mean_b", R(0.5)),
                         P("std_r", R(0.5)),
                         P("std_g", R(0.5)),
                         P("std_b", R(0.5)),
                         P("filter", S("bicubic")),
                         P("pad", S("none")),
                         P("pad_r", I(0)),
                         P("pad_g", I(0)),
                         P("pad_b", I(0)),
                         P("media_begin", kBeginText),
                         P("media_end", kEndText),
                         P("align", kAlign),
                         P("min_pixels", kMinPixels),
                         P("max_pixels", kMaxPixels),
                         P("span_layers", S("none"))};
const RecipeNode kInput{
    .name = "input", .component_kind = "image.input", .params = kInputP, .input = Input()};

const std::array kPatchP{P("in_channels", kThree),  P("out_channels", kWidth),
                         P("kernel", kPatch),       P("stride", kPatch),
                         P("padding", I(0)),        P("flat_kernel", B(true)),
                         P("channel_last", B(true))};
const std::array kPatchW{W("kernel", "model.visual.backbone.embeddings.patch_embedding.weight")};
const RecipeNode kPatches{.name = "patches",
                          .component_kind = "conv.spatial",
                          .params = kPatchP,
                          .weights = kPatchW,
                          .input = Link("input")};

const std::array kPositionP{P("channels", kWidth), P("positions", kPositions), P("side", kPosGrid),
                            P("corners", S("half_pixel"))};
const std::array kPositionW{W("table", "model.visual.backbone.embeddings.position_embedding")};
const RecipeNode kPosition{.name = "positioned",
                           .component_kind = "embedding.position",
                           .params = kPositionP,
                           .weights = kPositionW,
                           .input = Link("patches")};

const std::array kClsP{P("channels", kWidth), P("mode", S("prepend")), P("count", kOne),
                       P("with_position", B(true))};
const std::array kClsW{W("token", "model.visual.backbone.embeddings.class_embedding"),
                       W("position", "model.visual.backbone.embeddings.cls_position_embedding")};
const RecipeNode kCls{.name = "with_cls",
                      .component_kind = "token.spatial",
                      .params = kClsP,
                      .weights = kClsW,
                      .input = Link("positioned")};

const std::array kLayerNormP{P("width", kWidth), P("eps", kEps), P("planes", B(true))};
const std::array kLnPreW{W("weight", "model.visual.backbone.ln_pre.weight"),
                         W("bias", "model.visual.backbone.ln_pre.bias")};
const RecipeNode kLnPre{.name = "ln_pre",
                        .component_kind = "norm.layer",
                        .params = kLayerNormP,
                        .weights = kLnPreW,
                        .input = Link("with_cls")};

// ------------------------------------------------------------ transformer blocks
constexpr auto kBlock = ex::Idx("block");
constexpr RecipeNode LayerNode(std::string_view name, std::string_view kind,
                               std::span<const RecipeParam> params,
                               std::span<const RecipeWeight> weights, RecipeRef input) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .weights = weights,
          .input = input,
          .group = RecipeGroupKind::kLayer,
          .group_index = kBlock};
}

const std::array kLn1W{W("weight", "model.visual.backbone.layers.{block}.ln_1.weight"),
                       W("bias", "model.visual.backbone.layers.{block}.ln_1.bias")};
const std::array kLn2W{W("weight", "model.visual.backbone.layers.{block}.ln_2.weight"),
                       W("bias", "model.visual.backbone.layers.{block}.ln_2.bias")};
const std::array kSquareP{P("in_channels", kWidth), P("out_channels", kWidth), P("bias", B(true))};
const std::array kQW{W("weight", "model.visual.backbone.layers.{block}.self_attn.q_proj.weight"),
                     W("bias", "model.visual.backbone.layers.{block}.self_attn.q_proj.bias")};
const std::array kKW{W("weight", "model.visual.backbone.layers.{block}.self_attn.k_proj.weight"),
                     W("bias", "model.visual.backbone.layers.{block}.self_attn.k_proj.bias")};
const std::array kVW{W("weight", "model.visual.backbone.layers.{block}.self_attn.v_proj.weight"),
                     W("bias", "model.visual.backbone.layers.{block}.self_attn.v_proj.bias")};
const std::array kOW{W("weight", "model.visual.backbone.layers.{block}.self_attn.out_proj.weight"),
                     W("bias", "model.visual.backbone.layers.{block}.self_attn.out_proj.bias")};
const std::array kChannelsP{P("axis", kTwo)};
const std::array kRopeP{P("heads", kHeads), P("base", R(10000.0)), P("layout", S("axes_normal")),
                        P("qkv", B(true)), P("prefix_tokens", kOne)};
const std::array kHeadsP{P("heads", kHeads)};
const std::array kScaleP{P("channels", kWidth)};
const std::array kLs1W{W("scale", "model.visual.backbone.layers.{block}.ls_1.gamma")};
const std::array kLs2W{W("scale", "model.visual.backbone.layers.{block}.ls_2.gamma")};
const std::array kFc1P{P("in_channels", kWidth), P("out_channels", kMlpHidden), P("bias", B(true))};
const std::array kFc1W{W("weight", "model.visual.backbone.layers.{block}.mlp.c_fc.weight"),
                       W("bias", "model.visual.backbone.layers.{block}.mlp.c_fc.bias")};
const std::array kGeluErfP{P("activation", S("gelu_erf"))};
const std::array kFc2P{P("in_channels", kMlpHidden), P("out_channels", kWidth), P("bias", B(true))};
const std::array kFc2W{W("weight", "model.visual.backbone.layers.{block}.mlp.c_proj.weight"),
                       W("bias", "model.visual.backbone.layers.{block}.mlp.c_proj.bias")};

const RecipeNode kLn1 =
    LayerNode("ln1.{block}", "norm.layer", kLayerNormP, kLn1W, Link("stream.{block}"));
const RecipeNode kQ =
    LayerNode("q.{block}", "projection.spatial", kSquareP, kQW, Link("ln1.{block}"));
const RecipeNode kK =
    LayerNode("k.{block}", "projection.spatial", kSquareP, kKW, Link("ln1.{block}"));
const RecipeNode kV =
    LayerNode("v.{block}", "projection.spatial", kSquareP, kVW, Link("ln1.{block}"));
const RecipeNode kQk{.name = "qk.{block}",
                     .component_kind = "concat.spatial",
                     .params = kChannelsP,
                     .input = Link("q.{block}"),
                     .auxiliary = Link("k.{block}"),
                     .has_auxiliary = true};
const RecipeNode kQkv{.name = "qkv.{block}",
                      .component_kind = "concat.spatial",
                      .params = kChannelsP,
                      .input = Link("qk.{block}"),
                      .auxiliary = Link("v.{block}"),
                      .has_auxiliary = true};
const RecipeNode kRope{.name = "rope.{block}",
                       .component_kind = "rope.spatial",
                       .params = kRopeP,
                       .input = Link("qkv.{block}"),
                       .auxiliary = Link("patches"),
                       .has_auxiliary = true};
const RecipeNode kAttend{.name = "attended.{block}",
                         .component_kind = "attention.spatial",
                         .params = kHeadsP,
                         .input = Link("rope.{block}")};
const RecipeNode kO =
    LayerNode("o.{block}", "projection.spatial", kSquareP, kOW, Link("attended.{block}"));
const RecipeNode kLs1 =
    LayerNode("ls1.{block}", "scale.channel", kScaleP, kLs1W, Link("o.{block}"));
const RecipeNode kRes1{.name = "res1.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("ls1.{block}"),
                       .auxiliary = Link("stream.{block}"),
                       .has_auxiliary = true};
const RecipeNode kLn2 =
    LayerNode("ln2.{block}", "norm.layer", kLayerNormP, kLn2W, Link("res1.{block}"));
const RecipeNode kFc1 =
    LayerNode("fc1.{block}", "projection.spatial", kFc1P, kFc1W, Link("ln2.{block}"));
const RecipeNode kGelu{.name = "gelu.{block}",
                       .component_kind = "activation.elementwise",
                       .params = kGeluErfP,
                       .input = Link("fc1.{block}")};
const RecipeNode kFc2 =
    LayerNode("fc2.{block}", "projection.spatial", kFc2P, kFc2W, Link("gelu.{block}"));
const RecipeNode kLs2 =
    LayerNode("ls2.{block}", "scale.channel", kScaleP, kLs2W, Link("fc2.{block}"));
const RecipeNode kRes2{.name = "next.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("ls2.{block}"),
                       .auxiliary = Link("res1.{block}"),
                       .has_auxiliary = true};

const std::array kBlockSteps{Node(kLn1),  Node(kQ),    Node(kK),      Node(kV),    Node(kQk),
                             Node(kQkv),  Node(kRope), Node(kAttend), Node(kO),    Node(kLs1),
                             Node(kRes1), Node(kLn2),  Node(kFc1),    Node(kGelu), Node(kFc2),
                             Node(kLs2),  Node(kRes2)};
const RecipeRepeat kBlocksRepeat{.index = "block",
                                 .count = kBlocks,
                                 .body = kBlockSteps,
                                 .input = Link("ln_pre"),
                                 .input_name = "stream.{block}",
                                 .body_yield = "next.{block}",
                                 .yield = "blocks"};

// ------------------------------------------------------------ merger projector
const std::array kDropClsP{P("axis", kOne), P("start", kOne), P("rows", I(0))};
const RecipeNode kDropCls{.name = "spatial_tokens",
                          .component_kind = "slice.spatial",
                          .params = kDropClsP,
                          .input = Link("blocks")};

const std::array kGridP{P("width", I(0)), P("height", I(0))};
const RecipeNode kGrid{.name = "grid",
                       .component_kind = "reshape.spatial",
                       .params = kGridP,
                       .input = Link("spatial_tokens"),
                       .auxiliary = Link("patches"),
                       .has_auxiliary = true};

const std::array kMergeP{P("kernel", kMerge), P("order", S("row"))};
const RecipeNode kMerged{
    .name = "merged", .component_kind = "merge.spatial", .params = kMergeP, .input = Link("grid")};

const std::array kProjInP{P("in_channels", kMergedWidth), P("out_channels", kProjHidden)};
const std::array kProjInW{W("weight", "model.visual.proj_in.weight")};
const RecipeNode kProjIn{.name = "proj_in",
                         .component_kind = "projection.spatial",
                         .params = kProjInP,
                         .weights = kProjInW,
                         .input = Link("merged")};

const RecipeNode kProjAct{.name = "proj_act",
                          .component_kind = "activation.elementwise",
                          .params = kGeluErfP,
                          .input = Link("proj_in")};

const std::array kProjOutP{P("in_channels", kProjHidden), P("out_channels", kOutWidth)};
const std::array kProjOutW{W("weight", "model.visual.proj_out.weight")};
const RecipeNode kProjOut{.name = "embeddings",
                          .component_kind = "projection.spatial",
                          .params = kProjOutP,
                          .weights = kProjOutW,
                          .input = Link("proj_act")};

const std::array kSteps{
    Node(kInput),    Node(kPatches),
    Node(kPosition), Node(kCls),
    Node(kLnPre),    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlocksRepeat},
    Node(kDropCls),  Node(kGrid),
    Node(kMerged),   Node(kProjIn),
    Node(kProjAct),  Node(kProjOut),
};

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kDefaultSide, .height = kDefaultSide, .channels = kThree, .images = kOne}};
const std::array kOutputs{RecipeSpatialShape{
    .width = kDefaultCells, .height = kDefaultCells, .channels = kOutWidth, .images = kOne}};
const StageRecipe kRecipe{.name = "vision",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kThree,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"text_config.", "the language model is another stage"},
    AuxiliaryNamespace{"mtp_config.", "the DFlare drafter is another stage"},
    AuxiliaryNamespace{"quantization_config.", "checkpoint quantization metadata (text model's)"},
    AuxiliaryNamespace{"quantization.", "checkpoint quantization metadata (text model's)"},
    AuxiliaryNamespace{"vision_config.model_type",
                       "vision encoder family identifier (inkling2_vision)"},
    AuxiliaryNamespace{"vision_config.mlp_ratio", "c_fc.weight states exact MLP hidden width"},
    AuxiliaryNamespace{"vision_config.projector_bias", "false; bias-free merger bound by recipe"},
    AuxiliaryNamespace{"vision_config.temporal_patch_size",
                       "video temporal patch size (unused in image stage)"},
};

constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"model.llm."};

const Mapping kMapping{.architecture = "inkling2_vision",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "vision",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace

const Mapping& VisionInklingMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
