// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3-Omni DeepStack vision tower (HF Qwen3OmniMoeVisionEncoder,
// `thinker.visual.*` in `qwen3_omni_moe` safetensors checkpoints such as
// Cloudflare/clef-omni):
//
// - image.input: dynamic resolution (align = patch_size * spatial_merge_size = 32,
//   bicubic resize, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], causal in LLM
//   `span_layers = "none"`, wrapped by `<|vision_start|>` ... `<|vision_end|>`,
//   `deepstack_layers = [0, 1, 2]`).
// - conv.spatial (temporal_kernel = 2, temporal_sum = true): 3D patch embed
//   [out, 3, 2, 16, 16] summed across temporal kernel for single images.
// - embedding.position: bilinear align_corners=True interpolation of the
//   learned 48x48 (2304 x 1152) position table.
// - `depth` (27) pre-LayerNorm (eps = 1e-6) transformer blocks: fused biased
//   QKV projection, 2D vision RoPE (base 10000), full bidirectional multi-head
//   attention, biased output projection + residual; pre-LayerNorm, biased
//   GELU-tanh MLP (linear_fc1 -> linear_fc2) + residual.
// - Three DeepStack mergers (`merger_list.{0,1,2}`) tapped after blocks
//   `deepstack_visual_indexes` ([8, 16, 24]): post-shuffle LayerNorm
//   (merge 2x2 -> LN(4608) -> linear(4608->4608) -> gelu_erf -> linear(4608->2048)).
// - Final main merger (`merger`): pre-shuffle LayerNorm
//   (LN(1152) -> merge 2x2 -> linear(4608->4608) -> gelu_erf -> linear(4608->2048)).
// - Channel concatenation (`concat.spatial`, axis=2):
//   [embeddings, deepstack_0, deepstack_1, deepstack_2] -> [w_m, h_m, 4 * out_hidden_size, 1].

#include "spec/mappings/vision_qwen_omni.h"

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
constexpr std::array<std::string_view, 1> kSourceArchitectures{"qwen3_omni_moe"};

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

std::vector<std::int64_t> Utf8(std::string_view text) { return {text.begin(), text.end()}; }

// Geometry from thinker_config.vision_config in config.json.
constexpr auto kWidth = Key("thinker_config.vision_config.hidden_size");
constexpr auto kHidden = Key("thinker_config.vision_config.intermediate_size");
constexpr auto kBlocks = Key("thinker_config.vision_config.depth");
constexpr auto kHeads = Key("thinker_config.vision_config.num_heads");
constexpr auto kChannels = Key("thinker_config.vision_config.in_channels");
constexpr auto kPatch = Key("thinker_config.vision_config.patch_size");
constexpr auto kTemporalPatch = Key("thinker_config.vision_config.temporal_patch_size");
constexpr auto kMerge = Key("thinker_config.vision_config.spatial_merge_size");
constexpr auto kImageSize = Key("thinker_config.vision_config.image_size");
constexpr auto kOutWidth = Key("thinker_config.vision_config.out_hidden_size");
constexpr auto kDsIndexes = Key("thinker_config.vision_config.deepstack_visual_indexes");

constexpr auto kOne = I(1);
constexpr auto kThree = I(3);
constexpr auto kFour = I(4);
constexpr auto kSixteen = I(16);

// Position embedding grid: image_size / patch_size (768 / 16 = 48 -> 2304).
constexpr auto kPosSide = E(K::kDivideExact, kImageSize, kPatch);
constexpr auto kPositions = E(K::kMultiply, kPosSide, kPosSide);

// Dynamic geometry alignment cell: patch_size * spatial_merge_size = 32.
constexpr auto kCell = E(K::kMultiply, kPatch, kMerge);
constexpr auto kCellPixels = E(K::kMultiply, kCell, kCell);
constexpr auto kLeastCells = I(4);    // 4 cells = 4096 px (~min_pixels 3136)
constexpr auto kMostCells = I(2304);  // 48x48 cells (matches qwen3vl_merger GB10 bound)
constexpr auto kMinPixels = E(K::kMultiply, kLeastCells, kCellPixels);
constexpr auto kMaxPixels = E(K::kMultiply, kMostCells, kCellPixels);
constexpr auto kFirstSide = E(K::kMultiply, kSixteen, kCell);  // 512x512 warmup geometry
constexpr auto kOutSide = E(K::kDivideExact, kFirstSide, kCell);

// LayerNorm epsilon (HF Qwen3OmniMoeVisionEncoder uses nn.LayerNorm(..., eps=1e-6)).
constexpr auto kEpsReal = R(1e-6);
constexpr auto kEps = U(K::kFloat32, kEpsReal);

// Merged width: width * spatial_merge^2 = 1152 * 4 = 4608.
constexpr auto kMergeArea = E(K::kMultiply, kMerge, kMerge);
constexpr auto kMergedWidth = E(K::kMultiply, kWidth, kMergeArea);
constexpr auto kQkvWidth = E(K::kMultiply, kThree, kWidth);
// 4 channel slices: [embeddings, deepstack_0, deepstack_1, deepstack_2].
constexpr auto kTotalOutWidth = E(K::kMultiply, kFour, kOutWidth);

// DeepStack split indices from deepstack_visual_indexes = [8, 16, 24]:
//   seg0: [0 .. ds0]          (count = ds0 + 1)
//   seg1: [ds0 + 1 .. ds1]    (count = ds1 - ds0)
//   seg2: [ds1 + 1 .. ds2]    (count = ds2 - ds1)
//   seg3: [ds2 + 1 .. depth-1](count = depth - 1 - ds2)
constexpr auto kDs0 = ex::At(kDsIndexes, 0);
constexpr auto kDs1 = ex::At(kDsIndexes, 1);
constexpr auto kDs2 = ex::At(kDsIndexes, 2);
constexpr auto kSeg0Count = E(K::kAdd, kDs0, kOne);
constexpr auto kSeg1Start = E(K::kAdd, kDs0, kOne);
constexpr auto kSeg1Count = E(K::kSubtract, kDs1, kDs0);
constexpr auto kSeg2Start = E(K::kAdd, kDs1, kOne);
constexpr auto kSeg2Count = E(K::kSubtract, kDs2, kDs1);
constexpr auto kSeg3Start = E(K::kAdd, kDs2, kOne);
constexpr auto kBlocksMinusOne = E(K::kSubtract, kBlocks, kOne);
constexpr auto kSeg3Count = E(K::kSubtract, kBlocksMinusOne, kDs2);

// ------------------------------------------------------------ image input
const RecipeValue kBeginText{.literal = Utf8("<|vision_start|>")};
const RecipeValue kEndText{.literal = Utf8("<|vision_end|>")};
const RecipeValue kDeepstackTargetLayers{.literal = std::vector<std::int64_t>{0, 1, 2}};

const std::array kInputP{P("width", kFirstSide),
                         P("height", kFirstSide),
                         P("mean_r", R(0.5)),
                         P("mean_g", R(0.5)),
                         P("mean_b", R(0.5)),
                         P("std_r", R(0.5)),
                         P("std_g", R(0.5)),
                         P("std_b", R(0.5)),
                         P("filter", S("bicubic")),
                         P("pad", S("ceil")),
                         P("pad_r", I(0)),
                         P("pad_g", I(0)),
                         P("pad_b", I(0)),
                         P("media_begin", kBeginText),
                         P("media_end", kEndText),
                         P("align", kCell),
                         P("min_pixels", kMinPixels),
                         P("max_pixels", kMaxPixels),
                         P("span_layers", S("none")),
                         P("deepstack_layers", kDeepstackTargetLayers)};
const RecipeNode kInput{
    .name = "input", .component_kind = "image.input", .params = kInputP, .input = Input()};

const std::array kPatchP{P("in_channels", kChannels), P("out_channels", kWidth),
                         P("kernel", kPatch),         P("stride", kPatch),
                         P("padding", I(0)),          P("temporal_kernel", kTemporalPatch),
                         P("temporal_sum", B(true))};
const std::array kPatchW{W("kernel", "thinker.visual.patch_embed.proj.weight"),
                         W("bias", "thinker.visual.patch_embed.proj.bias")};
const RecipeNode kPatches{.name = "patches",
                          .component_kind = "conv.spatial",
                          .params = kPatchP,
                          .weights = kPatchW,
                          .input = Link("input")};

const std::array kPosP{P("channels", kWidth), P("positions", kPositions), P("side", kPosSide)};
const std::array kPosW{W("table", "thinker.visual.pos_embed.weight")};
const RecipeNode kPosition{.name = "positioned",
                           .component_kind = "embedding.position",
                           .params = kPosP,
                           .weights = kPosW,
                           .input = Link("patches")};

// ------------------------------------------------------------ transformer blocks
constexpr auto kBlock = ex::Idx("block");
constexpr std::span<const RecipeWeight> kNoWeights{};
const std::array kLnP{P("width", kWidth), P("eps", kEps), P("planes", B(true))};
const std::array kLn1W{W("weight", "thinker.visual.blocks.{block}.norm1.weight"),
                       W("bias", "thinker.visual.blocks.{block}.norm1.bias")};
const std::array kLn2W{W("weight", "thinker.visual.blocks.{block}.norm2.weight"),
                       W("bias", "thinker.visual.blocks.{block}.norm2.bias")};
const std::array kQkvP{P("in_channels", kWidth), P("out_channels", kQkvWidth), P("bias", B(true))};
const std::array kQkvW{W("weight", "thinker.visual.blocks.{block}.attn.qkv.weight"),
                       W("bias", "thinker.visual.blocks.{block}.attn.qkv.bias")};
const std::array kRopeP{P("heads", kHeads), P("base", R(10000.0)), P("layout", S("vision")),
                        P("qkv", B(true))};
const std::array kAttnP{P("heads", kHeads)};
const std::array kProjP{P("in_channels", kWidth), P("out_channels", kWidth), P("bias", B(true))};
const std::array kProjW{W("weight", "thinker.visual.blocks.{block}.attn.proj.weight"),
                        W("bias", "thinker.visual.blocks.{block}.attn.proj.bias")};
const std::array kFc1P{P("in_channels", kWidth), P("out_channels", kHidden), P("bias", B(true)),
                       P("gelu", B(true))};
const std::array kFc1W{W("weight", "thinker.visual.blocks.{block}.mlp.linear_fc1.weight"),
                       W("bias", "thinker.visual.blocks.{block}.mlp.linear_fc1.bias")};
const std::array kFc2P{P("in_channels", kHidden), P("out_channels", kWidth), P("bias", B(true))};
const std::array kFc2W{W("weight", "thinker.visual.blocks.{block}.mlp.linear_fc2.weight"),
                       W("bias", "thinker.visual.blocks.{block}.mlp.linear_fc2.bias")};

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

const RecipeNode kLn1 = LayerNode("ln1.{block}", "norm.layer", kLnP, kLn1W, Link("stream.{block}"));
const RecipeNode kQkv =
    LayerNode("qkv.{block}", "projection.spatial", kQkvP, kQkvW, Link("ln1.{block}"));
const RecipeNode kRope =
    LayerNode("rotated.{block}", "rope.spatial", kRopeP, kNoWeights, Link("qkv.{block}"));
const RecipeNode kAttend{.name = "attended.{block}",
                         .component_kind = "attention.spatial",
                         .params = kAttnP,
                         .input = Link("rotated.{block}")};
const RecipeNode kProj =
    LayerNode("proj.{block}", "projection.spatial", kProjP, kProjW, Link("attended.{block}"));
const RecipeNode kRes1{.name = "res1.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("proj.{block}"),
                       .auxiliary = Link("stream.{block}"),
                       .has_auxiliary = true};
const RecipeNode kLn2 = LayerNode("ln2.{block}", "norm.layer", kLnP, kLn2W, Link("res1.{block}"));
const RecipeNode kFc1 =
    LayerNode("fc1.{block}", "projection.spatial", kFc1P, kFc1W, Link("ln2.{block}"));
const RecipeNode kFc2 =
    LayerNode("fc2.{block}", "projection.spatial", kFc2P, kFc2W, Link("fc1.{block}"));
const RecipeNode kRes2{.name = "next.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("fc2.{block}"),
                       .auxiliary = Link("res1.{block}"),
                       .has_auxiliary = true};

const std::array kBlockSteps{Node(kLn1),  Node(kQkv), Node(kRope), Node(kAttend), Node(kProj),
                             Node(kRes1), Node(kLn2), Node(kFc1),  Node(kFc2),    Node(kRes2)};

const RecipeRepeat kSeg0{.index = "block",
                         .count = kSeg0Count,
                         .body = kBlockSteps,
                         .input = Link("positioned"),
                         .input_name = "stream.{block}",
                         .body_yield = "next.{block}",
                         .yield = "seg0"};
const RecipeRepeat kSeg1{.index = "block",
                         .count = kSeg1Count,
                         .start = kSeg1Start,
                         .body = kBlockSteps,
                         .input = Link("seg0"),
                         .input_name = "stream.{block}",
                         .body_yield = "next.{block}",
                         .yield = "seg1"};
const RecipeRepeat kSeg2{.index = "block",
                         .count = kSeg2Count,
                         .start = kSeg2Start,
                         .body = kBlockSteps,
                         .input = Link("seg1"),
                         .input_name = "stream.{block}",
                         .body_yield = "next.{block}",
                         .yield = "seg2"};
const RecipeRepeat kSeg3{.index = "block",
                         .count = kSeg3Count,
                         .start = kSeg3Start,
                         .body = kBlockSteps,
                         .input = Link("seg2"),
                         .input_name = "stream.{block}",
                         .body_yield = "next.{block}",
                         .yield = "blocks"};

// ------------------------------------------------------------ DeepStack & main mergers
const std::array kMergeP{P("kernel", kMerge)};
const std::array kMergedLnP{P("width", kMergedWidth), P("eps", kEps), P("planes", B(true))};
const std::array kMergerFc1P{P("in_channels", kMergedWidth), P("out_channels", kMergedWidth),
                             P("bias", B(true))};
const std::array kGeluErfP{P("activation", S("gelu_erf"))};
const std::array kMergerFc2P{P("in_channels", kMergedWidth), P("out_channels", kOutWidth),
                             P("bias", B(true))};
const std::array kCatAxisP{P("axis", I(2))};

// DeepStack merger 0 (after block 8; use_postshuffle_norm = True)
const std::array kDs0LnW{W("weight", "thinker.visual.merger_list.0.ln_q.weight"),
                         W("bias", "thinker.visual.merger_list.0.ln_q.bias")};
const std::array kDs0Fc1W{W("weight", "thinker.visual.merger_list.0.mlp.0.weight"),
                          W("bias", "thinker.visual.merger_list.0.mlp.0.bias")};
const std::array kDs0Fc2W{W("weight", "thinker.visual.merger_list.0.mlp.2.weight"),
                          W("bias", "thinker.visual.merger_list.0.mlp.2.bias")};
const RecipeNode kDs0Merge{.name = "ds0.merge",
                           .component_kind = "merge.spatial",
                           .params = kMergeP,
                           .input = Link("seg0")};
const RecipeNode kDs0Ln{.name = "ds0.ln",
                        .component_kind = "norm.layer",
                        .params = kMergedLnP,
                        .weights = kDs0LnW,
                        .input = Link("ds0.merge")};
const RecipeNode kDs0Fc1{.name = "ds0.fc1",
                         .component_kind = "projection.spatial",
                         .params = kMergerFc1P,
                         .weights = kDs0Fc1W,
                         .input = Link("ds0.ln")};
const RecipeNode kDs0Act{.name = "ds0.act",
                         .component_kind = "activation.elementwise",
                         .params = kGeluErfP,
                         .input = Link("ds0.fc1")};
const RecipeNode kDs0Fc2{.name = "ds0",
                         .component_kind = "projection.spatial",
                         .params = kMergerFc2P,
                         .weights = kDs0Fc2W,
                         .input = Link("ds0.act")};

// DeepStack merger 1 (after block 16; use_postshuffle_norm = True)
const std::array kDs1LnW{W("weight", "thinker.visual.merger_list.1.ln_q.weight"),
                         W("bias", "thinker.visual.merger_list.1.ln_q.bias")};
const std::array kDs1Fc1W{W("weight", "thinker.visual.merger_list.1.mlp.0.weight"),
                          W("bias", "thinker.visual.merger_list.1.mlp.0.bias")};
const std::array kDs1Fc2W{W("weight", "thinker.visual.merger_list.1.mlp.2.weight"),
                          W("bias", "thinker.visual.merger_list.1.mlp.2.bias")};
const RecipeNode kDs1Merge{.name = "ds1.merge",
                           .component_kind = "merge.spatial",
                           .params = kMergeP,
                           .input = Link("seg1")};
const RecipeNode kDs1Ln{.name = "ds1.ln",
                        .component_kind = "norm.layer",
                        .params = kMergedLnP,
                        .weights = kDs1LnW,
                        .input = Link("ds1.merge")};
const RecipeNode kDs1Fc1{.name = "ds1.fc1",
                         .component_kind = "projection.spatial",
                         .params = kMergerFc1P,
                         .weights = kDs1Fc1W,
                         .input = Link("ds1.ln")};
const RecipeNode kDs1Act{.name = "ds1.act",
                         .component_kind = "activation.elementwise",
                         .params = kGeluErfP,
                         .input = Link("ds1.fc1")};
const RecipeNode kDs1Fc2{.name = "ds1",
                         .component_kind = "projection.spatial",
                         .params = kMergerFc2P,
                         .weights = kDs1Fc2W,
                         .input = Link("ds1.act")};

// DeepStack merger 2 (after block 24; use_postshuffle_norm = True)
const std::array kDs2LnW{W("weight", "thinker.visual.merger_list.2.ln_q.weight"),
                         W("bias", "thinker.visual.merger_list.2.ln_q.bias")};
const std::array kDs2Fc1W{W("weight", "thinker.visual.merger_list.2.mlp.0.weight"),
                          W("bias", "thinker.visual.merger_list.2.mlp.0.bias")};
const std::array kDs2Fc2W{W("weight", "thinker.visual.merger_list.2.mlp.2.weight"),
                          W("bias", "thinker.visual.merger_list.2.mlp.2.bias")};
const RecipeNode kDs2Merge{.name = "ds2.merge",
                           .component_kind = "merge.spatial",
                           .params = kMergeP,
                           .input = Link("seg2")};
const RecipeNode kDs2Ln{.name = "ds2.ln",
                        .component_kind = "norm.layer",
                        .params = kMergedLnP,
                        .weights = kDs2LnW,
                        .input = Link("ds2.merge")};
const RecipeNode kDs2Fc1{.name = "ds2.fc1",
                         .component_kind = "projection.spatial",
                         .params = kMergerFc1P,
                         .weights = kDs2Fc1W,
                         .input = Link("ds2.ln")};
const RecipeNode kDs2Act{.name = "ds2.act",
                         .component_kind = "activation.elementwise",
                         .params = kGeluErfP,
                         .input = Link("ds2.fc1")};
const RecipeNode kDs2Fc2{.name = "ds2",
                         .component_kind = "projection.spatial",
                         .params = kMergerFc2P,
                         .weights = kDs2Fc2W,
                         .input = Link("ds2.act")};

// Final main merger (after block 26; use_postshuffle_norm = False: LN before merge)
const std::array kMainLnW{W("weight", "thinker.visual.merger.ln_q.weight"),
                          W("bias", "thinker.visual.merger.ln_q.bias")};
const std::array kMainFc1W{W("weight", "thinker.visual.merger.mlp.0.weight"),
                           W("bias", "thinker.visual.merger.mlp.0.bias")};
const std::array kMainFc2W{W("weight", "thinker.visual.merger.mlp.2.weight"),
                           W("bias", "thinker.visual.merger.mlp.2.bias")};
const RecipeNode kMainLn{.name = "main.ln",
                         .component_kind = "norm.layer",
                         .params = kLnP,
                         .weights = kMainLnW,
                         .input = Link("blocks")};
const RecipeNode kMainMerge{.name = "main.merge",
                            .component_kind = "merge.spatial",
                            .params = kMergeP,
                            .input = Link("main.ln")};
const RecipeNode kMainFc1{.name = "main.fc1",
                          .component_kind = "projection.spatial",
                          .params = kMergerFc1P,
                          .weights = kMainFc1W,
                          .input = Link("main.merge")};
const RecipeNode kMainAct{.name = "main.act",
                          .component_kind = "activation.elementwise",
                          .params = kGeluErfP,
                          .input = Link("main.fc1")};
const RecipeNode kMainFc2{.name = "embeddings",
                          .component_kind = "projection.spatial",
                          .params = kMergerFc2P,
                          .weights = kMainFc2W,
                          .input = Link("main.act")};

// Channel concatenation: [embeddings, ds0, ds1, ds2] -> [w_m, h_m, 4 * out_width, 1].
const RecipeNode kCat0{.name = "cat0",
                       .component_kind = "concat.spatial",
                       .params = kCatAxisP,
                       .input = Link("embeddings"),
                       .auxiliary = Link("ds0"),
                       .has_auxiliary = true};
const RecipeNode kCat1{.name = "cat1",
                       .component_kind = "concat.spatial",
                       .params = kCatAxisP,
                       .input = Link("cat0"),
                       .auxiliary = Link("ds1"),
                       .has_auxiliary = true};
const RecipeNode kCat2{.name = "packed",
                       .component_kind = "concat.spatial",
                       .params = kCatAxisP,
                       .input = Link("cat1"),
                       .auxiliary = Link("ds2"),
                       .has_auxiliary = true};

const std::array kSteps{
    Node(kInput),    Node(kPatches),
    Node(kPosition), RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kSeg0},
    Node(kDs0Merge), Node(kDs0Ln),
    Node(kDs0Fc1),   Node(kDs0Act),
    Node(kDs0Fc2),   RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kSeg1},
    Node(kDs1Merge), Node(kDs1Ln),
    Node(kDs1Fc1),   Node(kDs1Act),
    Node(kDs1Fc2),   RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kSeg2},
    Node(kDs2Merge), Node(kDs2Ln),
    Node(kDs2Fc1),   Node(kDs2Act),
    Node(kDs2Fc2),   RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kSeg3},
    Node(kMainLn),   Node(kMainMerge),
    Node(kMainFc1),  Node(kMainAct),
    Node(kMainFc2),  Node(kCat0),
    Node(kCat1),     Node(kCat2),
};

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kFirstSide, .height = kFirstSide, .channels = kChannels, .images = kOne}};
const std::array kOutputs{RecipeSpatialShape{
    .width = kOutSide, .height = kOutSide, .channels = kTotalOutWidth, .images = kOne}};
constexpr std::array kChecks{
    RecipeCheck{.key = "thinker_config.vision_config.apply_vit_abs_pos_embed",
                .kind = RecipeCheck::Kind::kBool,
                .flag = true},
    RecipeCheck{.key = "thinker_config.vision_config.hidden_act",
                .kind = RecipeCheck::Kind::kString,
                .text = "gelu_pytorch_tanh"},
};
const StageRecipe kRecipe{.name = "vision",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kChannels,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kChecks};

constexpr std::string_view kControl = "omni prompt/audio/vision control token id";
constexpr std::string_view kHfDefault = "transformers PretrainedConfig default";

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"talker_config.", "talker sub-model outside this vision import"},
    AuxiliaryNamespace{"code2wav_config.", "code2wav vocoder outside this vision import"},
    AuxiliaryNamespace{"thinker_config.text_config.", "thinker LLM outside this vision import"},
    AuxiliaryNamespace{"thinker_config.audio_config.", "audio tower outside this vision import"},
    AuxiliaryNamespace{"enable_audio_output", "talker audio output switch"},
    AuxiliaryNamespace{"assistant_token_id", kControl},
    AuxiliaryNamespace{"im_start_token_id", kControl},
    AuxiliaryNamespace{"im_end_token_id", kControl},
    AuxiliaryNamespace{"system_token_id", kControl},
    AuxiliaryNamespace{"user_token_id", kControl},
    AuxiliaryNamespace{"tts_bos_token_id", kControl},
    AuxiliaryNamespace{"tts_eos_token_id", kControl},
    AuxiliaryNamespace{"tts_pad_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.audio_end_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.audio_start_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.audio_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.dtype", "thinker checkpoint dtype"},
    AuxiliaryNamespace{"thinker_config.image_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.initializer_range", "training weight init"},
    AuxiliaryNamespace{"thinker_config.model_type", "thinker family identifier"},
    AuxiliaryNamespace{"thinker_config.position_id_per_seconds", "timed media grid rate"},
    AuxiliaryNamespace{"thinker_config.seconds_per_chunk", "timed media chunk size"},
    AuxiliaryNamespace{"thinker_config.user_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.video_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.vision_end_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.vision_start_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.vision_config._name_or_path", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.add_cross_attention", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.apply_vit_abs_pos_embed",
                       "true; pos_embed bound by recipe"},
    AuxiliaryNamespace{"thinker_config.vision_config.architectures", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.bad_words_ids", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.begin_suppress_tokens", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.bos_token_id", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.chunk_size_feed_forward", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.cross_attention_hidden_size", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.decoder_start_token_id", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.diversity_penalty", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.do_sample", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.dtype", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.early_stopping", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.encoder_no_repeat_ngram_size", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.eos_token_id", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.exponential_decay_length_penalty", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.finetuning_task", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.forced_bos_token_id", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.forced_eos_token_id", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.hidden_act",
                       "gelu_pytorch_tanh bound by recipe"},
    AuxiliaryNamespace{"thinker_config.vision_config.id2label.", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.in_chans", "duplicated in in_channels"},
    AuxiliaryNamespace{"thinker_config.vision_config.initializer_range", "training weight init"},
    AuxiliaryNamespace{"thinker_config.vision_config.is_decoder", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.is_encoder_decoder", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.label2id.", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.length_penalty", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.max_length", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.min_length", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.model_type",
                       "vision encoder family identifier"},
    AuxiliaryNamespace{"thinker_config.vision_config.no_repeat_ngram_size", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.num_beam_groups", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.num_beams", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.num_return_sequences", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.output_attentions", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.output_hidden_states", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.output_scores", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.pad_token_id", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.prefix", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.problem_type", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.pruned_heads.", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.remove_invalid_values", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.repetition_penalty", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.return_dict", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.return_dict_in_generate", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.sep_token_id", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.spatial_patch_size",
                       "duplicated in patch_size"},
    AuxiliaryNamespace{"thinker_config.vision_config.suppress_tokens", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.task_specific_params", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.temperature", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.tf_legacy_loss", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.tie_encoder_decoder", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.tie_word_embeddings", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.tokenizer_class", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.tokens_per_second", "video rate"},
    AuxiliaryNamespace{"thinker_config.vision_config.top_k", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.top_p", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.torchscript", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.typical_p", kHfDefault},
    AuxiliaryNamespace{"thinker_config.vision_config.use_bfloat16", kHfDefault},
};

constexpr std::array<std::string_view, 5> kIgnoredPrefixes{
    "talker.", "code2wav.", "thinker.audio_tower.", "thinker.lm_head.", "thinker.model.",
};

const Mapping kMapping{.architecture = "qwen3_omni_vision",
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

const Mapping& VisionQwenOmniMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
