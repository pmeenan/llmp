// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The vision towers of GGUF mmproj checkpoints (llama.cpp's `clip`
// architecture), as an encoder stage over shared components (slice P3a;
// docs/engine-components.md, "Vision encoders"). One mapping reads every
// such checkpoint; its projector type selects the tower's topology:
//
// - gemma3 (Gemma 3's SigLIP so400m, llama.cpp tools/mtmd/models/siglip.cpp
//   with PROJECTOR_TYPE_GEMMA3): the image normalized by its mean and std,
//   14x14 patches, learned absolute positions, `block_count` pre-norm
//   transformer blocks (the shared norm.layer, biased Q/K/V/O projections,
//   full bidirectional multi-head attention, a biased GELU-tanh MLP), the
//   post-LayerNorm, a 4x4 average pool of the patch grid, an RMS norm and
//   the projection into the language model's width (GGML ne [2560, 1152], out innermost: PyTorch's
//   [in, out]).
//
// Any other projector type is refused at import. The host's resize (the
// reference processor's: bilinear, aspect kept, centred on black) rides on
// image.input's parameters.

#include "spec/mappings/vision_siglip.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::array<std::string_view, 1> kContainers{"gguf"};

using ex::B;
using ex::E;
using ex::I;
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

// The checkpoint's geometry (llama.cpp clip.cpp's KEY_* names).
constexpr auto kWidth = Key("clip.vision.embedding_length");
constexpr auto kHidden = Key("clip.vision.feed_forward_length");
constexpr auto kBlocks = Key("clip.vision.block_count");
constexpr auto kHeads = Key("clip.vision.attention.head_count");
constexpr auto kEpsReal = Key("clip.vision.attention.layer_norm_epsilon");
constexpr auto kEps = U(K::kFloat32, kEpsReal);
constexpr auto kImageSize = Key("clip.vision.image_size");
constexpr auto kPatch = Key("clip.vision.patch_size");
constexpr auto kOutWidth = Key("clip.vision.projection_dim");
constexpr auto kMean = Key("clip.vision.image_mean");
constexpr auto kStd = Key("clip.vision.image_std");
constexpr auto kSide = E(K::kDivideExact, kImageSize, kPatch);
constexpr auto kPositions = E(K::kMultiply, kSide, kSide);
// Gemma 3's pool (mtmd's n_merge 4 unless the checkpoint states another).
constexpr auto kMergeKey = Key("clip.vision.projector.scale_factor");
constexpr auto kFour = I(4);
constexpr auto kMerge = ex::First(kMergeKey, kFour);
constexpr auto kMerged = E(K::kDivideExact, kSide, kMerge);
// The projector type, of which only gemma3's topology is mapped: another
// value is refused (kMatchText).
constexpr auto kProjector = Key("clip.projector_type");
constexpr Expr kIsGemma3{
    .kind = K::kMatchText, .literal = true, .name = "gemma3", .left = &kProjector};
constexpr auto kThree = I(3);
constexpr auto kOne = I(1);

// ------------------------------------------------------------ the input
// The text around an image's rows in a prompt, llama.cpp mtmd's
// (tools/mtmd/mtmd.cpp, PROJECTOR_TYPE_GEMMA3): <start_of_image> (the
// image's rows) <end_of_image>, as UTF-8 bytes (a spec string is a name).
std::vector<std::int64_t> Utf8(std::string_view text) {
  return std::vector<std::int64_t>(text.begin(), text.end());
}
const RecipeValue kBeginText{.literal = Utf8("<start_of_image>")};
const RecipeValue kEndText{.literal = Utf8("<end_of_image>")};
const std::array kInputP{P("width", kImageSize),
                         P("height", kImageSize),
                         P("mean_r", ex::At(kMean, 0)),
                         P("mean_g", ex::At(kMean, 1)),
                         P("mean_b", ex::At(kMean, 2)),
                         P("std_r", ex::At(kStd, 0)),
                         P("std_g", ex::At(kStd, 1)),
                         P("std_b", ex::At(kStd, 2)),
                         P("filter", S("bilinear")),
                         P("pad", S("ceil")),
                         P("pad_r", I(0)),
                         P("pad_g", I(0)),
                         P("pad_b", I(0)),
                         P("media_begin", kBeginText),
                         P("media_end", kEndText)};
const RecipeNode kInput{
    .name = "input", .component_kind = "image.input", .params = kInputP, .input = Input()};
const std::array kPatchP{P("in_channels", kThree), P("out_channels", kWidth), P("kernel", kPatch),
                         P("stride", kPatch), P("padding", I(0))};
const std::array kPatchW{W("kernel", "v.patch_embd.weight"), W("bias", "v.patch_embd.bias")};
const RecipeNode kPatches{.name = "patches",
                          .component_kind = "conv.spatial",
                          .params = kPatchP,
                          .weights = kPatchW,
                          .input = Link("input")};
const std::array kPositionP{P("channels", kWidth), P("positions", kPositions)};
const std::array kPositionW{W("table", "v.position_embd.weight")};
const RecipeNode kPosition{.name = "positioned",
                           .component_kind = "embedding.position",
                           .params = kPositionP,
                           .weights = kPositionW,
                           .input = Link("patches")};

// ------------------------------------------------------------ a block
constexpr auto kBlock = ex::Idx("block");
// The shared LayerNorm (norm.layer) over each patch's channels.
const std::array kLayerNormP{P("width", kWidth), P("eps", kEps), P("planes", B(true))};
const std::array kLn1W{W("weight", "v.blk.{block}.ln1.weight"),
                       W("bias", "v.blk.{block}.ln1.bias")};
const std::array kLn2W{W("weight", "v.blk.{block}.ln2.weight"),
                       W("bias", "v.blk.{block}.ln2.bias")};
const std::array kSquareP{P("in_channels", kWidth), P("out_channels", kWidth), P("bias", B(true))};
const std::array kQW{W("weight", "v.blk.{block}.attn_q.weight"),
                     W("bias", "v.blk.{block}.attn_q.bias")};
const std::array kKW{W("weight", "v.blk.{block}.attn_k.weight"),
                     W("bias", "v.blk.{block}.attn_k.bias")};
const std::array kVW{W("weight", "v.blk.{block}.attn_v.weight"),
                     W("bias", "v.blk.{block}.attn_v.bias")};
const std::array kOW{W("weight", "v.blk.{block}.attn_out.weight"),
                     W("bias", "v.blk.{block}.attn_out.bias")};
const std::array kUpP{P("in_channels", kWidth), P("out_channels", kHidden), P("bias", B(true)),
                      P("gelu", B(true))};
const std::array kUpW{W("weight", "v.blk.{block}.ffn_up.weight"),
                      W("bias", "v.blk.{block}.ffn_up.bias")};
const std::array kDownP{P("in_channels", kHidden), P("out_channels", kWidth), P("bias", B(true))};
const std::array kDownW{W("weight", "v.blk.{block}.ffn_down.weight"),
                        W("bias", "v.blk.{block}.ffn_down.bias")};
const std::array kChannelsP{P("axis", I(2))};
const std::array kHeadsP{P("heads", kHeads)};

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
const RecipeNode kAttend{.name = "attended.{block}",
                         .component_kind = "attention.spatial",
                         .params = kHeadsP,
                         .input = Link("qkv.{block}")};
const RecipeNode kO =
    LayerNode("o.{block}", "projection.spatial", kSquareP, kOW, Link("attended.{block}"));
const RecipeNode kRes1{.name = "res1.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("o.{block}"),
                       .auxiliary = Link("stream.{block}"),
                       .has_auxiliary = true};
const RecipeNode kLn2 =
    LayerNode("ln2.{block}", "norm.layer", kLayerNormP, kLn2W, Link("res1.{block}"));
const RecipeNode kUp =
    LayerNode("up.{block}", "projection.spatial", kUpP, kUpW, Link("ln2.{block}"));
const RecipeNode kDown =
    LayerNode("down.{block}", "projection.spatial", kDownP, kDownW, Link("up.{block}"));
const RecipeNode kRes2{.name = "next.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("down.{block}"),
                       .auxiliary = Link("res1.{block}"),
                       .has_auxiliary = true};
const std::array kBlockSteps{Node(kLn1), Node(kQ),      Node(kK),   Node(kV),    Node(kQk),
                             Node(kQkv), Node(kAttend), Node(kO),   Node(kRes1), Node(kLn2),
                             Node(kUp),  Node(kDown),   Node(kRes2)};
const RecipeRepeat kBlocksRepeat{.index = "block",
                                 .count = kBlocks,
                                 .body = kBlockSteps,
                                 .input = Link("positioned"),
                                 .input_name = "stream.{block}",
                                 .body_yield = "next.{block}",
                                 .yield = "blocks"};

// ------------------------------------------------------------ the head
const std::array kPostW{W("weight", "v.post_ln.weight"), W("bias", "v.post_ln.bias")};
const RecipeNode kPost{.name = "post",
                       .component_kind = "norm.layer",
                       .params = kLayerNormP,
                       .weights = kPostW,
                       .input = Link("blocks")};
const std::array kPoolP{P("kernel", kMerge)};
const RecipeNode kPool{
    .name = "pooled", .component_kind = "pool.average", .params = kPoolP, .input = Link("post")};
const std::array kSoftP{P("channels", kWidth), P("eps", kEps)};
const std::array kSoftW{W("weight", "mm.soft_emb_norm.weight")};
const RecipeNode kSoft{.name = "soft",
                       .component_kind = "norm.rms",
                       .params = kSoftP,
                       .weights = kSoftW,
                       .input = Link("pooled")};
const std::array kProjectP{P("in_channels", kWidth), P("out_channels", kOutWidth),
                           P("transposed", B(true))};
const std::array kProjectW{W("weight", "mm.input_projection.weight")};
const RecipeNode kProject{.name = "embeddings",
                          .component_kind = "projection.spatial",
                          .params = kProjectP,
                          .weights = kProjectW,
                          .input = Link("soft")};

const std::array kGemma3Steps{
    Node(kInput),    Node(kPatches),
    Node(kPosition), RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlocksRepeat},
    Node(kPost),     Node(kPool),
    Node(kSoft),     Node(kProject)};
const RecipeIf kByProjector{.condition = kIsGemma3,
                            .then_steps = kGemma3Steps,
                            .input = Input(),
                            .then_yield = "embeddings",
                            // Never taken: another projector type is refused
                            // by the condition itself (kMatchText).
                            .else_yield = "image",
                            .yield = "tower",
                            .input_name = "image"};
const std::array kSteps{RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByProjector}};
// The image's pixels as rows (image.input), the stage's stream three
// channels wide (a request edge's input takes the stream's width).
constexpr auto kPixels = E(K::kMultiply, kImageSize, kImageSize);
const RecipeSpatialOperand kPrimary{
    .shape = {.width = kOne, .height = kPixels, .channels = kThree, .images = kOne}};
const std::array kOutputs{
    RecipeSpatialShape{.width = kMerged, .height = kMerged, .channels = kOutWidth, .images = kOne}};
const StageRecipe kRecipe{.name = "vision",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kThree,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs};

// Keys the topology does not read, and why.
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"clip.has_vision_encoder", "the mmproj's modality flag (vision only here)"},
    AuxiliaryNamespace{"clip.use_gelu",
                       "the MLP's activation, fixed to GELU-tanh by the projector's topology"},
};

const Mapping kMapping{.architecture = "clip",
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "vision",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary};

}  // namespace

const Mapping& VisionClipMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
