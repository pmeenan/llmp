// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Muse Glimmer 1.5 30B ViT-G/14 vision & video encoder stage (D-107):
// - 50 blocks, width 1536, FFN 8960, 16 heads (head_dim 96), LayerNorm(1e-5),
//   exact gelu_erf, ln_pre before blocks, ln_post after.
// - Layer schedule from vision_config.layer_types: [W, W, W, G] * 12 + [W, G]
//   (37 non-overlapping 32x32 window.spatial layers + 13 full attention.spatial
//   layers at 3, 7, ..., 47, 49).
// - Bias-free flat temporal patch embedding [1536, 1176] (T=2, C=3, 14x14)
//   via conv.spatial(flat_kernel=true, temporal_kernel=2, temporal_sum=true).
// - Learned 32x32 position_embedding_table [1024, 1536] resized bilinearly
//   with corners="half_pixel", padding="zeros", and width-first 1-indexed
//   rotate-half 2D axial RoPE (rope.spatial: layout="axes_neox",
//   one_indexed=true, theta=10000.0).
// - 2x2 spatial merge (6144) -> adapter fc1 (6144->4096) -> gelu_erf ->
//   adapter fc2 (4096->4096) -> gelu_erf -> vision_projection (4096->6656) ->
//   weightless perception_emb_norm (norm.rms with text_config.rms_norm_eps).
// - Video parameters: patch_temporal=2, video_compression_ratio=4, fps=2.0,
//   max_frames=600, max_video_frame_tokens=256.

#include "spec/mappings/vision_muse_glimmer.h"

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
constexpr std::array<std::string_view, 2> kSourceArchitectures{
    "muse_glimmer", "MuseGlimmerForConditionalGeneration"};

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

constexpr auto kWidth = Key("vision_config.hidden_size");
constexpr auto kFfn = Key("vision_config.intermediate_size");
constexpr auto kBlocksRaw = Key("vision_config.num_hidden_layers");
constexpr auto kHeads = Key("vision_config.num_attention_heads");
constexpr auto kPatch = Key("vision_config.patch_size");
constexpr auto kTemporal = Key("vision_config.patch_temporal");
constexpr auto kMerge = Key("vision_config.merge_size");
constexpr auto kPosW = Key("vision_config.pos_emb_width");
constexpr auto kPositions = Key("vision_config.max_position_embeddings");
constexpr auto kEpsReal = Key("vision_config.layer_norm_eps");
constexpr auto kEps = U(K::kFloat32, kEpsReal);
constexpr auto kTextEpsReal = Key("text_config.rms_norm_eps");
constexpr auto kTextEps = U(K::kFloat32, kTextEpsReal);
constexpr auto kRopeBase = Key("vision_config.rope_parameters.rope_theta");
constexpr auto kVideoRatio = Key("vision_config.video_compression_ratio");
constexpr auto kLayerTypes = Key("vision_config.layer_types");
constexpr auto kLayerTypesLen = U(K::kSize, kLayerTypes);
constexpr auto kLayerTypesLenOk = E(K::kEqual, kLayerTypesLen, kBlocksRaw);
constexpr auto kInvalidBlocks = I(-1);
constexpr auto kBlocks = ex::Select(kLayerTypesLenOk, kBlocksRaw, kInvalidBlocks);
constexpr auto kMergedWidth = Key("out_hidden_size");
constexpr auto kProjHidden = Key("projector_hidden_size");
constexpr auto kOutWidth = Key("text_config.hidden_size");

constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kWindow = I(32);
constexpr auto kMaxImageTokens = I(4096);
constexpr auto kVideoFrames = I(600);
constexpr auto kVideoCells = I(256);

constexpr auto kAlign = E(K::kMultiply, kPatch, kMerge);
constexpr auto kMinPixels = E(K::kMultiply, kAlign, kAlign);
constexpr auto kMaxPixels = E(K::kMultiply, kMinPixels, kMaxImageTokens);
// Default dynamic geometry matches the native 32x32 learned position grid (448x448).
constexpr auto kDefaultSide = E(K::kMultiply, kPosW, kPatch);
constexpr auto kOutSide = E(K::kDivideExact, kDefaultSide, kAlign);

// ------------------------------------------------------------ input & patch embed
const RecipeValue kBeginText{.literal = Utf8("<|image_start|>")};
const RecipeValue kEndText{.literal = Utf8("<|image_end|>")};
const std::array kInputP{P("width", kDefaultSide),
                         P("height", kDefaultSide),
                         P("mean_r", R(0.5)),
                         P("mean_g", R(0.5)),
                         P("mean_b", R(0.5)),
                         P("std_r", R(0.5)),
                         P("std_g", R(0.5)),
                         P("std_b", R(0.5)),
                         P("filter", S("lanczos")),
                         P("pad", S("none")),
                         P("pad_r", I(0)),
                         P("pad_g", I(0)),
                         P("pad_b", I(0)),
                         P("media_begin", kBeginText),
                         P("media_end", kEndText),
                         P("align", kAlign),
                         P("min_pixels", kMinPixels),
                         P("max_pixels", kMaxPixels),
                         P("span_layers", S("none")),
                         P("video_frames", kVideoFrames),
                         P("video_cells", kVideoCells),
                         P("video_text", S("seconds")),
                         P("video_fps", R(2.0)),
                         P("video_temporal_patch", kTemporal),
                         P("video_compression_ratio", kVideoRatio)};
const RecipeNode kInput{
    .name = "input", .component_kind = "image.input", .params = kInputP, .input = Input()};

const std::array kPatchP{P("in_channels", kThree),
                         P("out_channels", kWidth),
                         P("kernel", kPatch),
                         P("stride", kPatch),
                         P("padding", I(0)),
                         P("flat_kernel", B(true)),
                         P("temporal_kernel", kTemporal),
                         P("temporal_sum", B(true))};
const std::array kPatchW{W("kernel", "model.vision_tower.patch_embedder.patch_embedding.weight")};
const RecipeNode kPatches{.name = "patches",
                          .component_kind = "conv.spatial",
                          .params = kPatchP,
                          .weights = kPatchW,
                          .input = Link("input")};

const std::array kPosP{P("channels", kWidth),    P("positions", kPositions),
                       P("side", kPosW),         P("corners", S("half_pixel")),
                       P("padding", S("zeros")), P("swap_hw", B(true))};
const std::array kPosTableWeights{
    W("table", "model.vision_tower.patch_embedder.position_embedding_table.weight")};
const RecipeNode kPosition{.name = "positioned",
                           .component_kind = "embedding.position",
                           .params = kPosP,
                           .weights = kPosTableWeights,
                           .input = Link("patches")};

const std::array kLnP{P("width", kWidth), P("eps", kEps), P("planes", B(true))};
const std::array kLnPreW{W("weight", "model.vision_tower.ln_pre.weight"),
                         W("bias", "model.vision_tower.ln_pre.bias")};
const RecipeNode kLnPre{.name = "ln_pre",
                        .component_kind = "norm.layer",
                        .params = kLnP,
                        .weights = kLnPreW,
                        .input = Link("positioned")};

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

const std::array kLn1W{W("weight", "model.vision_tower.layers.{block}.norm1.weight"),
                       W("bias", "model.vision_tower.layers.{block}.norm1.bias")};
const std::array kLn2W{W("weight", "model.vision_tower.layers.{block}.norm2.weight"),
                       W("bias", "model.vision_tower.layers.{block}.norm2.bias")};
const std::array kSquareP{P("in_channels", kWidth), P("out_channels", kWidth), P("bias", B(true))};
const std::array kQW{W("weight", "model.vision_tower.layers.{block}.attn.q_proj.weight"),
                     W("bias", "model.vision_tower.layers.{block}.attn.q_proj.bias")};
const std::array kKW{W("weight", "model.vision_tower.layers.{block}.attn.k_proj.weight"),
                     W("bias", "model.vision_tower.layers.{block}.attn.k_proj.bias")};
const std::array kVW{W("weight", "model.vision_tower.layers.{block}.attn.v_proj.weight"),
                     W("bias", "model.vision_tower.layers.{block}.attn.v_proj.bias")};
const std::array kOW{W("weight", "model.vision_tower.layers.{block}.attn.proj.weight"),
                     W("bias", "model.vision_tower.layers.{block}.attn.proj.bias")};
const std::array kAxisChannelsP{P("axis", kTwo)};
// HF Q/K weights store rotate-half pairs (j, j + D/2), width/column first half
// and height/row second half (verified bit-exact against GGUF Q/K biases).
const std::array kRopeP{P("heads", kHeads), P("base", kRopeBase), P("layout", S("axes_neox")),
                        P("qkv", B(true)), P("one_indexed", B(true))};
const std::array kWinAttnP{P("heads", kHeads), P("window", kWindow)};
const std::array kFullAttnP{P("heads", kHeads)};
const std::array kFc1P{P("in_channels", kWidth), P("out_channels", kFfn), P("bias", B(true))};
const std::array kFc1W{W("weight", "model.vision_tower.layers.{block}.mlp.fc1.weight"),
                       W("bias", "model.vision_tower.layers.{block}.mlp.fc1.bias")};
const std::array kGeluErfP{P("activation", S("gelu_erf"))};
const std::array kFc2P{P("in_channels", kFfn), P("out_channels", kWidth), P("bias", B(true))};
const std::array kFc2W{W("weight", "model.vision_tower.layers.{block}.mlp.fc2.weight"),
                       W("bias", "model.vision_tower.layers.{block}.mlp.fc2.bias")};

const RecipeNode kLn1 = LayerNode("ln1.{block}", "norm.layer", kLnP, kLn1W, Link("stream.{block}"));
const RecipeNode kQ =
    LayerNode("q.{block}", "projection.spatial", kSquareP, kQW, Link("ln1.{block}"));
const RecipeNode kK =
    LayerNode("k.{block}", "projection.spatial", kSquareP, kKW, Link("ln1.{block}"));
const RecipeNode kV =
    LayerNode("v.{block}", "projection.spatial", kSquareP, kVW, Link("ln1.{block}"));
const RecipeNode kQk{.name = "qk.{block}",
                     .component_kind = "concat.spatial",
                     .params = kAxisChannelsP,
                     .input = Link("q.{block}"),
                     .auxiliary = Link("k.{block}"),
                     .has_auxiliary = true,
                     .group = RecipeGroupKind::kLayer,
                     .group_index = kBlock};
const RecipeNode kQkv{.name = "qkv.{block}",
                      .component_kind = "concat.spatial",
                      .params = kAxisChannelsP,
                      .input = Link("qk.{block}"),
                      .auxiliary = Link("v.{block}"),
                      .has_auxiliary = true,
                      .group = RecipeGroupKind::kLayer,
                      .group_index = kBlock};
const RecipeNode kRope = LayerNode("rope.{block}", "rope.spatial", kRopeP, {}, Link("qkv.{block}"));
const RecipeNode kWinAttend =
    LayerNode("win_att.{block}", "window.spatial", kWinAttnP, {}, Link("rope_in.{block}"));
const RecipeNode kFullAttend =
    LayerNode("full_att.{block}", "attention.spatial", kFullAttnP, {}, Link("rope_in.{block}"));
const std::array kWinSteps{Node(kWinAttend)};
const std::array kFullSteps{Node(kFullAttend)};
constexpr auto kWindowAttnName = S("window_attention");
constexpr Expr kLayerTypeAt{.kind = K::kElement, .index_name = "block", .left = &kLayerTypes};
constexpr Expr kIsWindowLayer = E(K::kEqual, kLayerTypeAt, kWindowAttnName);
const RecipeIf kAttendBranch{.condition = kIsWindowLayer,
                             .then_steps = kWinSteps,
                             .else_steps = kFullSteps,
                             .input = Link("rope.{block}"),
                             .then_yield = "win_att.{block}",
                             .else_yield = "full_att.{block}",
                             .yield = "attended.{block}",
                             .input_name = "rope_in.{block}"};
const RecipeNode kO =
    LayerNode("o.{block}", "projection.spatial", kSquareP, kOW, Link("attended.{block}"));
const RecipeNode kRes1{.name = "res1.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("o.{block}"),
                       .auxiliary = Link("stream.{block}"),
                       .has_auxiliary = true,
                       .group = RecipeGroupKind::kLayer,
                       .group_index = kBlock};
const RecipeNode kLn2 = LayerNode("ln2.{block}", "norm.layer", kLnP, kLn2W, Link("res1.{block}"));
const RecipeNode kFc1 =
    LayerNode("fc1.{block}", "projection.spatial", kFc1P, kFc1W, Link("ln2.{block}"));
const RecipeNode kGelu{.name = "gelu.{block}",
                       .component_kind = "activation.elementwise",
                       .params = kGeluErfP,
                       .input = Link("fc1.{block}"),
                       .group = RecipeGroupKind::kLayer,
                       .group_index = kBlock};
const RecipeNode kFc2 =
    LayerNode("fc2.{block}", "projection.spatial", kFc2P, kFc2W, Link("gelu.{block}"));
const RecipeNode kRes2{.name = "next.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("fc2.{block}"),
                       .auxiliary = Link("res1.{block}"),
                       .has_auxiliary = true,
                       .group = RecipeGroupKind::kLayer,
                       .group_index = kBlock};

const std::array kBlockSteps{
    Node(kLn1),  Node(kQ),
    Node(kK),    Node(kV),
    Node(kQk),   Node(kQkv),
    Node(kRope), RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kAttendBranch},
    Node(kO),    Node(kRes1),
    Node(kLn2),  Node(kFc1),
    Node(kGelu), Node(kFc2),
    Node(kRes2)};
const RecipeRepeat kBlocksRepeat{.index = "block",
                                 .count = kBlocks,
                                 .body = kBlockSteps,
                                 .input = Link("ln_pre"),
                                 .input_name = "stream.{block}",
                                 .body_yield = "next.{block}",
                                 .yield = "blocks"};

// ------------------------------------------------------------ post-norm & projector
const std::array kLnPostW{W("weight", "model.vision_tower.ln_post.weight"),
                          W("bias", "model.vision_tower.ln_post.bias")};
const RecipeNode kLnPost{.name = "ln_post",
                         .component_kind = "norm.layer",
                         .params = kLnP,
                         .weights = kLnPostW,
                         .input = Link("blocks")};
const std::array kMergeP{P("kernel", kMerge), P("order", S("unfold"))};
const RecipeNode kMerged{.name = "merged",
                         .component_kind = "merge.spatial",
                         .params = kMergeP,
                         .input = Link("ln_post")};
const std::array kAdapter1P{P("in_channels", kMergedWidth), P("out_channels", kProjHidden)};
const std::array kAdapter1W{W("weight", "model.vision_adapter.fc1.weight")};
const RecipeNode kAdapter1{.name = "adapter_fc1",
                           .component_kind = "projection.spatial",
                           .params = kAdapter1P,
                           .weights = kAdapter1W,
                           .input = Link("merged")};
const RecipeNode kAdapterGelu1{.name = "adapter_gelu1",
                               .component_kind = "activation.elementwise",
                               .params = kGeluErfP,
                               .input = Link("adapter_fc1")};
const std::array kAdapter2P{P("in_channels", kProjHidden), P("out_channels", kProjHidden)};
const std::array kAdapter2W{W("weight", "model.vision_adapter.fc2.weight")};
const RecipeNode kAdapter2{.name = "adapter_fc2",
                           .component_kind = "projection.spatial",
                           .params = kAdapter2P,
                           .weights = kAdapter2W,
                           .input = Link("adapter_gelu1")};
const RecipeNode kAdapterGelu2{.name = "adapter_gelu2",
                               .component_kind = "activation.elementwise",
                               .params = kGeluErfP,
                               .input = Link("adapter_fc2")};
const std::array kProjP{P("in_channels", kProjHidden), P("out_channels", kOutWidth)};
const std::array kProjW{W("weight", "model.vision_projection.weight")};
const RecipeNode kProj{.name = "projected",
                       .component_kind = "projection.spatial",
                       .params = kProjP,
                       .weights = kProjW,
                       .input = Link("adapter_gelu2")};
const std::array kEmbNormP{P("channels", kOutWidth), P("eps", kTextEps), P("scaled", B(false))};
const RecipeNode kEmbNorm{.name = "embeddings",
                          .component_kind = "norm.rms",
                          .params = kEmbNormP,
                          .input = Link("projected")};

const std::array kSteps{Node(kInput),
                        Node(kPatches),
                        Node(kPosition),
                        Node(kLnPre),
                        RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlocksRepeat},
                        Node(kLnPost),
                        Node(kMerged),
                        Node(kAdapter1),
                        Node(kAdapterGelu1),
                        Node(kAdapter2),
                        Node(kAdapterGelu2),
                        Node(kProj),
                        Node(kEmbNorm)};

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kDefaultSide, .height = kDefaultSide, .channels = kThree, .images = kOne}};
const std::array kOutputs{RecipeSpatialShape{
    .width = kOutSide, .height = kOutSide, .channels = kOutWidth, .images = kOne}};
constexpr std::array<std::string_view, 2> kAllowedLayerTypes{"window_attention", "full_attention"};
const std::array kChecks{
    RecipeCheck{
        .key = "vision_config.hidden_act", .kind = RecipeCheck::Kind::kString, .text = "gelu"},
    RecipeCheck{.key = "projector_hidden_act", .kind = RecipeCheck::Kind::kString, .text = "gelu"},
    RecipeCheck{
        .key = "vision_config.pos_emb_height", .kind = RecipeCheck::Kind::kInt, .integer = 32},
    RecipeCheck{
        .key = "vision_config.pos_emb_width", .kind = RecipeCheck::Kind::kInt, .integer = 32},
    RecipeCheck{
        .key = "vision_config.patch_temporal", .kind = RecipeCheck::Kind::kInt, .integer = 2},
    RecipeCheck{.key = "vision_config.video_compression_ratio",
                .kind = RecipeCheck::Kind::kInt,
                .integer = 4},
    RecipeCheck{.key = "vision_config.layer_types",
                .kind = RecipeCheck::Kind::kStringsIn,
                .strings = kAllowedLayerTypes},
};

const StageRecipe kRecipe{.name = "vision",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kThree,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kChecks};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"image_token_id", "vision image placeholder token id"},
    AuxiliaryNamespace{"video_token_id", "vision video placeholder token id"},
    AuxiliaryNamespace{"transformers_version", "transformers library provenance"},
    AuxiliaryNamespace{"text_config.", "the language model is another stage"},
    AuxiliaryNamespace{"quantization_config.", "checkpoint quantization metadata"},
    AuxiliaryNamespace{"vision_config.model_type", "vision encoder family identifier"},
    AuxiliaryNamespace{"vision_config.rope_parameters.rope_type", "default 2-D axial RoPE"},
    AuxiliaryNamespace{"vision_config.use_ij_pos_encoding",
                       "checked position table layout (direct match with GGUF)"},
    AuxiliaryNamespace{"vision_config.hidden_act", "checked gelu"},
    AuxiliaryNamespace{"projector_hidden_act", "checked gelu"},
    AuxiliaryNamespace{"vision_config.pos_emb_height", "checked 32"},
    AuxiliaryNamespace{"vision_config.pos_emb_width", "checked 32"},
    AuxiliaryNamespace{"vision_config.patch_temporal", "checked 2"},
    AuxiliaryNamespace{"vision_config.video_compression_ratio", "checked 4"},
};

constexpr std::array<std::string_view, 2> kIgnoredPrefixes{"lm_head.", "model.language_model."};

const Mapping kMapping{.architecture = "muse-glimmer-vision",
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

const Mapping& VisionMuseGlimmerMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
