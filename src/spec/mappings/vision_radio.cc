// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// C-RADIO vision encoder + InternVL-style pixel-shuffle ReLU^2 MLP projector
// (NVIDIA-Nemotron-3.5-Super-VL / NemotronH_Omni_Reasoning_V3 safetensors),
// as an encoder stage over shared vision components (D-107):
//
// - image.input: dynamic resolution (align = patch_size * 2, bicubic resize,
//   min_num_patches..max_num_patches, OpenAI CLIP mean/std), causal in LLM
//   (`span_layers = "none"`), wrapped by `<img>` ... `</img>`.
// - conv.spatial (flat_kernel=true): bias-free patch_size x patch_size patch
//   projection from [1280, 3 * patch_size^2].
// - embedding.position (side = max_img_size / patch_size, corners = "half_pixel",
//   crop_square = true): RADIO Cropped Position Embedding (CPE) — bilinear
//   align_corners=False resize to max(w, h) x max(w, h) then top-left crop.
// - token.spatial (mode = "prepend", count = num_cls_tokens + num_registers):
//   prepends learned CLS + register tokens before patch tokens.
// - `num_hidden_layers` pre-LayerNorm transformer blocks: fused QKV linear
//   with bias, bidirectional multi-head attention, biased output projection,
//   residual; pre-LayerNorm, biased fc1 + exact gelu_erf + biased fc2, residual.
// - slice.spatial (axis = 1, start = prefix_tokens, rows = 0): drops CLS +
//   register tokens dynamically.
// - optional final LayerNorm (vision_projector.vision_final_layernorm, present
//   when the language model has MTP layers).
// - reshape.spatial (width = 0, height = 0, auxiliary = patches): restores
//   the dynamic 2-D patch grid [w, h, c, 1].
// - merge.spatial (kernel = 2, order = "row"): ps_version "v2" 2x2 pixel shuffle.
// - mlp1 projector: norm.rms (eps = 1e-5) -> linear1 -> relu2 -> linear2 into
//   llm_config.hidden_size.

#include "spec/mappings/vision_radio.h"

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
constexpr std::array<std::string_view, 1> kSourceArchitectures{"nemotron_h_omni"};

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

// Geometry from config.json.
constexpr auto kWidth = Key("vision_config.hidden_size");
constexpr auto kBlocks = Key("vision_config.num_hidden_layers");
constexpr auto kHeads = Key("vision_config.num_attention_heads");
constexpr auto kChannels = Key("vision_config.num_channels");
constexpr auto kPatch = Key("vision_config.patch_size");
constexpr auto kMaxImgSize = Key("vision_config.max_img_size");
constexpr auto kMinPatches = Key("vision_config.min_num_patches");
constexpr auto kMaxPatches = Key("vision_config.max_num_patches");
constexpr auto kClsTokens = Key("vision_config.num_cls_tokens");
constexpr auto kRegisters = Key("vision_config.num_registers");
constexpr auto kEpsReal = Key("vision_config.layer_norm_eps");
constexpr auto kEps = U(K::kFloat32, kEpsReal);
constexpr auto kMean = Key("vision_config.norm_mean");
constexpr auto kStd = Key("vision_config.norm_std");
constexpr auto kForceSize = Key("force_image_size");
constexpr auto kProjectorHidden = Key("projector_hidden_size");
constexpr auto kOutWidth = Key("llm_config.hidden_size");

constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kFour = I(4);
constexpr auto kDefaultSide = I(512);
constexpr auto kFirstSide = ex::First(kForceSize, kDefaultSide);

constexpr auto kPatchArea = E(K::kMultiply, kPatch, kPatch);
constexpr auto kAlign = E(K::kMultiply, kPatch, kTwo);
constexpr auto kMinPixels = E(K::kMultiply, kMinPatches, kPatchArea);
constexpr auto kMaxPixels = E(K::kMultiply, kMaxPatches, kPatchArea);
constexpr auto kMaxSide = E(K::kDivideExact, kMaxImgSize, kPatch);
constexpr auto kPositions = E(K::kMultiply, kMaxSide, kMaxSide);
constexpr auto kPrefixTokens = E(K::kAdd, kClsTokens, kRegisters);
constexpr auto kQkvWidth = E(K::kMultiply, kWidth, kThree);
constexpr auto kMlpHidden =
    ex::TensorDim("vision_model.radio_model.model.blocks.0.mlp.fc1.weight", 0);
constexpr auto kMergedWidth = E(K::kMultiply, kWidth, kFour);
constexpr auto kOutSide = E(K::kDivideExact, kFirstSide, kAlign);

constexpr Expr kHasFinalLn{.kind = K::kTensorPresent,
                           .name = "vision_projector.vision_final_layernorm.weight"};

// ------------------------------------------------------------ input & patch embed
const RecipeValue kBeginText{.literal = Utf8("<img>")};
const RecipeValue kEndText{.literal = Utf8("</img>")};
const std::array kInputP{P("width", kFirstSide),
                         P("height", kFirstSide),
                         P("mean_r", ex::At(kMean, 0)),
                         P("mean_g", ex::At(kMean, 1)),
                         P("mean_b", ex::At(kMean, 2)),
                         P("std_r", ex::At(kStd, 0)),
                         P("std_g", ex::At(kStd, 1)),
                         P("std_b", ex::At(kStd, 2)),
                         P("filter", S("bicubic")),
                         P("pad", S("none")),
                         P("pad_r", I(0)),
                         P("pad_g", I(0)),
                         P("pad_b", I(0)),
                         P("align", kAlign),
                         P("min_pixels", kMinPixels),
                         P("max_pixels", kMaxPixels),
                         P("media_begin", kBeginText),
                         P("media_end", kEndText),
                         P("span_layers", S("none"))};
const RecipeNode kInput{
    .name = "input", .component_kind = "image.input", .params = kInputP, .input = Input()};

const std::array kPatchP{P("in_channels", kChannels), P("out_channels", kWidth),
                         P("kernel", kPatch),         P("stride", kPatch),
                         P("padding", I(0)),          P("flat_kernel", B(true))};
const std::array kPatchW{
    W("kernel", "vision_model.radio_model.model.patch_generator.embedder.weight")};
const RecipeNode kPatches{.name = "patches",
                          .component_kind = "conv.spatial",
                          .params = kPatchP,
                          .weights = kPatchW,
                          .input = Link("input")};

const std::array kPositionP{P("channels", kWidth), P("positions", kPositions), P("side", kMaxSide),
                            P("corners", S("half_pixel")), P("crop_square", B(true))};
const std::array kPositionW{W("table", "vision_model.radio_model.model.patch_generator.pos_embed")};
const RecipeNode kPosition{.name = "positioned",
                           .component_kind = "embedding.position",
                           .params = kPositionP,
                           .weights = kPositionW,
                           .input = Link("patches")};

const std::array kPrefixP{P("channels", kWidth), P("mode", S("prepend")),
                          P("count", kPrefixTokens)};
const std::array kPrefixW{
    W("token", "vision_model.radio_model.model.patch_generator.cls_token.token")};
const RecipeNode kPrefix{.name = "with_prefix",
                         .component_kind = "token.spatial",
                         .params = kPrefixP,
                         .weights = kPrefixW,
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

const std::array kLayerNormP{P("width", kWidth), P("eps", kEps), P("planes", B(true))};
const std::array kLn1W{W("weight", "vision_model.radio_model.model.blocks.{block}.norm1.weight"),
                       W("bias", "vision_model.radio_model.model.blocks.{block}.norm1.bias")};
const std::array kLn2W{W("weight", "vision_model.radio_model.model.blocks.{block}.norm2.weight"),
                       W("bias", "vision_model.radio_model.model.blocks.{block}.norm2.bias")};
const std::array kQkvP{P("in_channels", kWidth), P("out_channels", kQkvWidth), P("bias", B(true))};
const std::array kQkvW{W("weight", "vision_model.radio_model.model.blocks.{block}.attn.qkv.weight"),
                       W("bias", "vision_model.radio_model.model.blocks.{block}.attn.qkv.bias")};
const std::array kHeadsP{P("heads", kHeads)};
const std::array kProjP{P("in_channels", kWidth), P("out_channels", kWidth), P("bias", B(true))};
const std::array kProjW{
    W("weight", "vision_model.radio_model.model.blocks.{block}.attn.proj.weight"),
    W("bias", "vision_model.radio_model.model.blocks.{block}.attn.proj.bias")};
const std::array kFc1P{P("in_channels", kWidth), P("out_channels", kMlpHidden), P("bias", B(true))};
const std::array kFc1W{W("weight", "vision_model.radio_model.model.blocks.{block}.mlp.fc1.weight"),
                       W("bias", "vision_model.radio_model.model.blocks.{block}.mlp.fc1.bias")};
const std::array kGeluErfP{P("activation", S("gelu_erf"))};
const std::array kFc2P{P("in_channels", kMlpHidden), P("out_channels", kWidth), P("bias", B(true))};
const std::array kFc2W{W("weight", "vision_model.radio_model.model.blocks.{block}.mlp.fc2.weight"),
                       W("bias", "vision_model.radio_model.model.blocks.{block}.mlp.fc2.bias")};

const RecipeNode kLn1 =
    LayerNode("ln1.{block}", "norm.layer", kLayerNormP, kLn1W, Link("stream.{block}"));
const RecipeNode kQkv =
    LayerNode("qkv.{block}", "projection.spatial", kQkvP, kQkvW, Link("ln1.{block}"));
const RecipeNode kAttend{.name = "attended.{block}",
                         .component_kind = "attention.spatial",
                         .params = kHeadsP,
                         .input = Link("qkv.{block}")};
const RecipeNode kO =
    LayerNode("o.{block}", "projection.spatial", kProjP, kProjW, Link("attended.{block}"));
const RecipeNode kRes1{.name = "res1.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("o.{block}"),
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
const RecipeNode kRes2{.name = "next.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("fc2.{block}"),
                       .auxiliary = Link("res1.{block}"),
                       .has_auxiliary = true};

const std::array kBlockSteps{Node(kLn1), Node(kQkv), Node(kAttend), Node(kO),   Node(kRes1),
                             Node(kLn2), Node(kFc1), Node(kGelu),   Node(kFc2), Node(kRes2)};
const RecipeRepeat kBlocksRepeat{.index = "block",
                                 .count = kBlocks,
                                 .body = kBlockSteps,
                                 .input = Link("with_prefix"),
                                 .input_name = "stream.{block}",
                                 .body_yield = "next.{block}",
                                 .yield = "blocks"};

// ------------------------------------------------------------ projector head
const std::array kDropPrefixP{P("axis", kOne), P("start", kPrefixTokens), P("rows", I(0))};
const RecipeNode kDropPrefix{.name = "spatial_tokens",
                             .component_kind = "slice.spatial",
                             .params = kDropPrefixP,
                             .input = Link("blocks")};

const std::array kFinalLnW{W("weight", "vision_projector.vision_final_layernorm.weight"),
                           W("bias", "vision_projector.vision_final_layernorm.bias")};
const RecipeNode kFinalLn{.name = "final_ln",
                          .component_kind = "norm.layer",
                          .params = kLayerNormP,
                          .weights = kFinalLnW,
                          .input = Link("pre_ln_tokens")};
const std::array kWithFinalLnSteps{Node(kFinalLn)};
const RecipeIf kMaybeFinalLn{.condition = kHasFinalLn,
                             .then_steps = kWithFinalLnSteps,
                             .input = Link("spatial_tokens"),
                             .then_yield = "final_ln",
                             .else_yield = "pre_ln_tokens",
                             .yield = "normed_tokens",
                             .input_name = "pre_ln_tokens"};

const std::array kGridP{P("width", I(0)), P("height", I(0))};
const RecipeNode kGrid{.name = "grid",
                       .component_kind = "reshape.spatial",
                       .params = kGridP,
                       .input = Link("normed_tokens"),
                       .auxiliary = Link("patches"),
                       .has_auxiliary = true};

const std::array kMergeP{P("kernel", kTwo), P("order", S("row"))};
const RecipeNode kMerged{
    .name = "merged", .component_kind = "merge.spatial", .params = kMergeP, .input = Link("grid")};

constexpr auto kMlpEpsReal = R(1e-5);
constexpr auto kMlpEps = U(K::kFloat32, kMlpEpsReal);
const std::array kMlpNormP{P("channels", kMergedWidth), P("eps", kMlpEps)};
const std::array kMlpNormW{W("weight", "mlp1.0.weight")};
const RecipeNode kMlpNorm{.name = "mlp_norm",
                          .component_kind = "norm.rms",
                          .params = kMlpNormP,
                          .weights = kMlpNormW,
                          .input = Link("merged")};

const std::array kMlp1P{P("in_channels", kMergedWidth), P("out_channels", kProjectorHidden)};
const std::array kMlp1W{W("weight", "mlp1.1.weight")};
const RecipeNode kMlp1{.name = "mlp_fc1",
                       .component_kind = "projection.spatial",
                       .params = kMlp1P,
                       .weights = kMlp1W,
                       .input = Link("mlp_norm")};

const std::array kRelu2P{P("activation", S("relu2"))};
const RecipeNode kMlpAct{.name = "mlp_act",
                         .component_kind = "activation.elementwise",
                         .params = kRelu2P,
                         .input = Link("mlp_fc1")};

const std::array kMlp2P{P("in_channels", kProjectorHidden), P("out_channels", kOutWidth)};
const std::array kMlp2W{W("weight", "mlp1.3.weight")};
const RecipeNode kMlp2{.name = "embeddings",
                       .component_kind = "projection.spatial",
                       .params = kMlp2P,
                       .weights = kMlp2W,
                       .input = Link("mlp_act")};

const std::array kSteps{
    Node(kInput),
    Node(kPatches),
    Node(kPosition),
    Node(kPrefix),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlocksRepeat},
    Node(kDropPrefix),
    RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kMaybeFinalLn},
    Node(kGrid),
    Node(kMerged),
    Node(kMlpNorm),
    Node(kMlp1),
    Node(kMlpAct),
    Node(kMlp2),
};

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kFirstSide, .height = kFirstSide, .channels = kChannels, .images = kOne}};
const std::array kOutputs{RecipeSpatialShape{
    .width = kOutSide, .height = kOutSide, .channels = kOutWidth, .images = kOne}};
constexpr std::array kChecks{
    RecipeCheck{.key = "downsample_ratio", .kind = RecipeCheck::Kind::kReal, .real = 0.5},
    RecipeCheck{.key = "ps_version", .kind = RecipeCheck::Kind::kString, .text = "v2"},
    RecipeCheck{
        .key = "vision_config.hidden_act", .kind = RecipeCheck::Kind::kString, .text = "gelu"},
    RecipeCheck{
        .key = "vision_config.layerscale_value", .kind = RecipeCheck::Kind::kReal, .real = 1.0},
    RecipeCheck{.key = "vision_config.qkv_bias", .kind = RecipeCheck::Kind::kBool, .flag = true},
    RecipeCheck{
        .key = "vision_config.use_swiglu_ffn", .kind = RecipeCheck::Kind::kBool, .flag = false},
};
const StageRecipe kRecipe{.name = "vision",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kChannels,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kChecks};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"llm_config.", "the language model is another stage"},
    AuxiliaryNamespace{"sound_config", "the audio tower is another component"},
    AuxiliaryNamespace{"sound_config.", "the audio tower is another component"},
    AuxiliaryNamespace{"auto_map.", "transformers custom modeling class provenance"},
    AuxiliaryNamespace{"downsample_ratio",
                       "fixed 0.5 (2x2 pixel shuffle, validated by mlp1.0.weight width)"},
    AuxiliaryNamespace{"image_tag_type", "prompt image tag convention (internvl: <img>...</img>)"},
    AuxiliaryNamespace{"img_context_token", "decoder image placeholder token"},
    AuxiliaryNamespace{"img_context_token_id", "decoder image placeholder token id"},
    AuxiliaryNamespace{"norm_mean", "duplicated in vision_config.norm_mean"},
    AuxiliaryNamespace{"norm_std", "duplicated in vision_config.norm_std"},
    AuxiliaryNamespace{"patch_size", "duplicated in vision_config.patch_size"},
    AuxiliaryNamespace{"processor_class", "transformers processor provenance"},
    AuxiliaryNamespace{"ps_version", "pixel shuffle v2 (row order)"},
    AuxiliaryNamespace{"sound_context_token", "decoder audio placeholder token"},
    AuxiliaryNamespace{"sound_context_token_id", "decoder audio placeholder token id"},
    AuxiliaryNamespace{"template", "legacy conversation template identifier"},
    AuxiliaryNamespace{"tie_word_embeddings", "the language model's"},
    AuxiliaryNamespace{"use_thumbnail", "multi-tile thumbnail flag (false for dynamic resolution)"},
    AuxiliaryNamespace{"video_context_token", "decoder video placeholder token"},
    AuxiliaryNamespace{"video_context_token_id", "decoder video placeholder token id"},
    AuxiliaryNamespace{"video_pruning_rate", "video token pruning rate"},
    AuxiliaryNamespace{"video_temporal_patch_size", "video temporal patch size"},
    AuxiliaryNamespace{"vit_hidden_size", "duplicated in vision_config.hidden_size"},
    AuxiliaryNamespace{"vision_config.args.", "C-RADIO timm/teacher training metadata"},
    AuxiliaryNamespace{"vision_config.attention_probs_dropout_prob", "training dropout"},
    AuxiliaryNamespace{"vision_config.drop_path_rate", "training stochastic depth"},
    AuxiliaryNamespace{"vision_config.hidden_act", "GELU-erf fixed by recipe"},
    AuxiliaryNamespace{"vision_config.hidden_dropout_prob", "training dropout"},
    AuxiliaryNamespace{"vision_config.image_size", "base pretraining size; dynamic uses CPE"},
    AuxiliaryNamespace{"vision_config.initializer_range", "training weight init"},
    AuxiliaryNamespace{"vision_config.layerscale_value", "1.0 identity (no layerscale weights)"},
    AuxiliaryNamespace{"vision_config.mlp_ratio", "fc1.weight states exact MLP hidden width"},
    AuxiliaryNamespace{"vision_config.model_type", "vision encoder family identifier (radio)"},
    AuxiliaryNamespace{"vision_config.qkv_bias", "biased QKV projections bound by recipe"},
    AuxiliaryNamespace{"vision_config.summary_idxs", "CLS summary output unused in VLM"},
    AuxiliaryNamespace{"vision_config.use_swiglu_ffn", "false; standard GELU MLP bound by recipe"},
    AuxiliaryNamespace{"vision_config.video_temporal_patch_size",
                       "video patch projection unused in image stage"},
};

constexpr std::array<std::string_view, 3> kIgnoredPrefixes{
    "language_model.",
    "sound_encoder.",
    "sound_projection.",
};

constexpr std::array<std::string_view, 4> kIgnoredTensors{
    "vision_model.radio_model.input_conditioner.norm_mean",
    "vision_model.radio_model.input_conditioner.norm_std",
    "vision_model.radio_model.model.patch_generator.video_embedder.weight",
    "vision_model.summary_idxs",
};

const Mapping kMapping{.architecture = "radio_vision",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "vision",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kIgnoredTensors,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace

const Mapping& VisionRadioMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
