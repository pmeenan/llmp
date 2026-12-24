// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GLM-5.3-Flash temporal patch encoder, pre-norm ViT and convolutional
// merger. The input normalization and cell budgets follow processor_config.json.
#include "spec/mappings/vision_glm5.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::array<std::string_view, 2> kContainers{"safetensors", "exl3"};
constexpr std::array<std::string_view, 2> kSourceArchitectures{"Glm5NextForConditionalGeneration",
                                                               "glm5_next"};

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

constexpr auto kWidth = Key("vision_config.hidden_size");
constexpr auto kBlocks = Key("vision_config.depth");
constexpr auto kHeads = Key("vision_config.num_heads");
constexpr auto kInter = Key("vision_config.intermediate_size");
constexpr auto kPatch = Key("vision_config.patch_size");
constexpr auto kDownsample = Key("vision_config.spatial_merge_size");
constexpr auto kOutWidth = Key("vision_config.out_hidden_size");
constexpr auto kMergerWidth = Key("vision_config.projection_intermediate_size");
constexpr auto kEps = Key("vision_config.rms_norm_eps");
constexpr auto kLimit = Key("vision_config.swiglu_limit");
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kCell = E(K::kMultiply, kPatch, kDownsample);
constexpr auto kDefaultSide = Key("vision_config.image_size");
constexpr auto kDefaultCells = E(K::kDivideExact, kDefaultSide, kCell);
constexpr auto kQkvOut = E(K::kMultiply, kThree, kWidth);
constexpr auto kTwiceWidth = E(K::kMultiply, kTwo, kWidth);
const RecipeValue kBeginText{.literal = Utf8("<|begin_of_image|>")};
const RecipeValue kEndText{.literal = Utf8("<|end_of_image|>")};
const std::array kInputP{P("width", kDefaultSide),
                         P("height", kDefaultSide),
                         P("mean_r", R(0.48145466)),
                         P("mean_g", R(0.4578275)),
                         P("mean_b", R(0.40821073)),
                         P("std_r", R(0.26862954)),
                         P("std_g", R(0.26130258)),
                         P("std_b", R(0.27577711)),
                         P("filter", S("bicubic")),
                         P("pad", S("bottom_right")),
                         P("align", kCell),
                         P("min_pixels", I(12544)),
                         P("max_pixels", I(6272000)),
                         P("span_layers", S("none")),
                         P("on_demand_encoder", B(true)),
                         P("media_begin", kBeginText),
                         P("media_end", kEndText),
                         P("video_frames", I(2048)),
                         P("video_cells", I(240000)),
                         P("video_fps", R(2.0)),
                         P("video_min_frames", I(2)),
                         P("video_text", S("seconds_after")),
                         P("video_temporal_patch", kTwo),
                         P("video_begin", RecipeValue{.literal = Utf8("<|begin_of_video|>")}),
                         P("video_end", RecipeValue{.literal = Utf8("<|end_of_video|>")}),
                         P("video_min_pixels", I(25088)),
                         P("video_max_pixels", I(376320000))};
const RecipeNode kInput{
    .name = "image", .component_kind = "image.input", .params = kInputP, .input = Input()};

const std::array kPatchP{
    P("in_channels", kThree),   P("out_channels", kWidth),
    P("kernel", kPatch),        P("stride", kPatch),
    P("padding", I(0)),         P("temporal_kernel", Key("vision_config.temporal_patch_size")),
    P("temporal_sum", B(true)), P("temporal_pair", B(true))};
const std::array kPatchW{W("kernel", "model.visual.patch_embed.proj.weight"),
                         W("bias", "model.visual.patch_embed.proj.bias")};
const RecipeNode kPatches{.name = "patches",
                          .component_kind = "conv.spatial",
                          .params = kPatchP,
                          .weights = kPatchW,
                          .input = Link("image")};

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

const std::array kRmsP{P("channels", kWidth), P("eps", kEps)};
const std::array kNorm1W{W("weight", "model.visual.blocks.{block}.norm1.weight")};
const std::array kNorm2W{W("weight", "model.visual.blocks.{block}.norm2.weight")};
const std::array kQkvP{P("in_channels", kWidth), P("out_channels", kQkvOut), P("bias", B(true))};
const std::array kQkvW{W("weight", "model.visual.blocks.{block}.attn.qkv.weight"),
                       W("bias", "model.visual.blocks.{block}.attn.qkv.bias")};
const std::array kRopeP{P("heads", kHeads), P("base", R(10000.0)), P("layout", S("vision")),
                        P("qkv", B(true)), P("prefix_tokens", I(0))};
const std::array kAttnP{P("heads", kHeads)};
const std::array kWoP{P("in_channels", kWidth), P("out_channels", kWidth), P("bias", B(true))};
const std::array kWoW{W("weight", "model.visual.blocks.{block}.attn.proj.weight"),
                      W("bias", "model.visual.blocks.{block}.attn.proj.bias")};
const std::array kHeadP{P("channels", kWidth), P("heads", kHeads), P("eps", kEps)};
const std::array kAxisP{P("axis", kTwo)};
const std::array kSwigluP{P("activation", S("silu")), P("limit", kLimit)};
const RecipeNode kNorm1 =
    LayerNode("norm1.{block}", "norm.rms", kRmsP, kNorm1W, Link("stream.{block}"));
const RecipeNode kQkv =
    LayerNode("qkv.{block}", "projection.spatial", kQkvP, kQkvW, Link("norm1.{block}"));
const std::array kQP{P("axis", kTwo), P("start", I(0)), P("rows", kWidth)};
const RecipeNode kQ{.name = "q.{block}",
                    .component_kind = "slice.spatial",
                    .params = kQP,
                    .input = Link("qkv.{block}")};
const std::array kQNormW{W("weight", "model.visual.blocks.{block}.attn.q_norm.weight")};
const RecipeNode kQNorm{.name = "qn.{block}",
                        .component_kind = "norm.rms",
                        .params = kHeadP,
                        .weights = kQNormW,
                        .input = Link("q.{block}")};
const std::array kKP{P("axis", kTwo), P("start", kWidth), P("rows", kWidth)};
const RecipeNode kK{.name = "k.{block}",
                    .component_kind = "slice.spatial",
                    .params = kKP,
                    .input = Link("qkv.{block}")};
const std::array kKNormW{W("weight", "model.visual.blocks.{block}.attn.k_norm.weight")};
const RecipeNode kKNorm{.name = "kn.{block}",
                        .component_kind = "norm.rms",
                        .params = kHeadP,
                        .weights = kKNormW,
                        .input = Link("k.{block}")};
const std::array kVP{P("axis", kTwo), P("start", kTwiceWidth), P("rows", kWidth)};
const RecipeNode kV{.name = "v.{block}",
                    .component_kind = "slice.spatial",
                    .params = kVP,
                    .input = Link("qkv.{block}")};
const RecipeNode kQk{.name = "qk.{block}",
                     .component_kind = "concat.spatial",
                     .params = kAxisP,
                     .input = Link("qn.{block}"),
                     .auxiliary = Link("kn.{block}"),
                     .has_auxiliary = true};
const RecipeNode kJoined{.name = "joined.{block}",
                         .component_kind = "concat.spatial",
                         .params = kAxisP,
                         .input = Link("qk.{block}"),
                         .auxiliary = Link("v.{block}"),
                         .has_auxiliary = true};
const RecipeNode kRope{.name = "qkv_rope.{block}",
                       .component_kind = "rope.spatial",
                       .params = kRopeP,
                       .input = Link("joined.{block}")};
const RecipeNode kAttn =
    LayerNode("attn.{block}", "attention.spatial", kAttnP, {}, Link("qkv_rope.{block}"));
const RecipeNode kWo =
    LayerNode("wo.{block}", "projection.spatial", kWoP, kWoW, Link("attn.{block}"));
const RecipeNode kRes1{.name = "res1.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("wo.{block}"),
                       .auxiliary = Link("stream.{block}"),
                       .has_auxiliary = true};
const RecipeNode kNorm2 =
    LayerNode("norm2.{block}", "norm.rms", kRmsP, kNorm2W, Link("res1.{block}"));
const std::array kGateP{P("in_channels", kWidth), P("out_channels", kInter), P("bias", B(true))};
const std::array kGateW{W("weight", "model.visual.blocks.{block}.mlp.gate_proj.weight"),
                        W("bias", "model.visual.blocks.{block}.mlp.gate_proj.bias")};
const RecipeNode kGate{.name = "gate.{block}",
                       .component_kind = "projection.spatial",
                       .params = kGateP,
                       .weights = kGateW,
                       .input = Link("norm2.{block}")};
const std::array kUpP{P("in_channels", kWidth), P("out_channels", kInter), P("bias", B(true))};
const std::array kUpW{W("weight", "model.visual.blocks.{block}.mlp.up_proj.weight"),
                      W("bias", "model.visual.blocks.{block}.mlp.up_proj.bias")};
const RecipeNode kUp{.name = "up.{block}",
                     .component_kind = "projection.spatial",
                     .params = kUpP,
                     .weights = kUpW,
                     .input = Link("norm2.{block}")};
const RecipeNode kAct{.name = "act.{block}",
                      .component_kind = "glu.spatial",
                      .params = kSwigluP,
                      .input = Link("gate.{block}"),
                      .auxiliary = Link("up.{block}"),
                      .has_auxiliary = true};
const std::array kDownP{P("in_channels", kInter), P("out_channels", kWidth), P("bias", B(true))};
const std::array kDownW{W("weight", "model.visual.blocks.{block}.mlp.down_proj.weight"),
                        W("bias", "model.visual.blocks.{block}.mlp.down_proj.bias")};
const RecipeNode kDown{.name = "down.{block}",
                       .component_kind = "projection.spatial",
                       .params = kDownP,
                       .weights = kDownW,
                       .input = Link("act.{block}")};
const RecipeNode kRes2{.name = "next.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("down.{block}"),
                       .auxiliary = Link("res1.{block}"),
                       .has_auxiliary = true};

const std::array kBlockSteps{Node(kNorm1), Node(kQkv),   Node(kQ),    Node(kK),      Node(kV),
                             Node(kQNorm), Node(kKNorm), Node(kQk),   Node(kJoined), Node(kRope),
                             Node(kAttn),  Node(kWo),    Node(kRes1), Node(kNorm2),  Node(kGate),
                             Node(kUp),    Node(kAct),   Node(kDown), Node(kRes2)};
const RecipeRepeat kBlocksRepeat{.index = "block",
                                 .count = kBlocks,
                                 .body = kBlockSteps,
                                 .input = Link("patches"),
                                 .input_name = "stream.{block}",
                                 .body_yield = "next.{block}",
                                 .yield = "blocks"};

const std::array kFinalNormW{W("weight", "model.visual.post_layernorm.weight")};
const RecipeNode kFinalNorm{.name = "final_norm",
                            .component_kind = "norm.rms",
                            .params = kRmsP,
                            .weights = kFinalNormW,
                            .input = Link("blocks")};
const std::array kDownsampleP{P("in_channels", kWidth), P("out_channels", kOutWidth),
                              P("kernel", kDownsample), P("stride", kDownsample),
                              P("padding", I(0))};
const std::array kDownsampleW{W("kernel", "model.visual.downsample.weight"),
                              W("bias", "model.visual.downsample.bias")};
const RecipeNode kDownsampleNode{.name = "downsample",
                                 .component_kind = "conv.spatial",
                                 .params = kDownsampleP,
                                 .weights = kDownsampleW,
                                 .input = Link("final_norm")};
const std::array kProjectP{P("in_channels", kOutWidth), P("out_channels", kOutWidth),
                           P("bias", B(false))};
const std::array kProjectW{W("weight", "model.visual.merger.proj.weight")};
const RecipeNode kProject{.name = "project",
                          .component_kind = "projection.spatial",
                          .params = kProjectP,
                          .weights = kProjectW,
                          .input = Link("downsample")};
const std::array kPostP{P("width", kOutWidth), P("eps", R(1e-5)), P("planes", B(true))};
const std::array kPostW{W("weight", "model.visual.merger.post_projection_norm.weight"),
                        W("bias", "model.visual.merger.post_projection_norm.bias")};
const RecipeNode kPost{.name = "post",
                       .component_kind = "norm.layer",
                       .params = kPostP,
                       .weights = kPostW,
                       .input = Link("project")};
const std::array kGeluP{P("activation", S("gelu_erf"))};
const RecipeNode kGelu{.name = "gelu",
                       .component_kind = "activation.elementwise",
                       .params = kGeluP,
                       .input = Link("post")};
const std::array kMergeGateP{P("in_channels", kOutWidth), P("out_channels", kMergerWidth),
                             P("bias", B(false))};
const std::array kMergeGateW{W("weight", "model.visual.merger.gate_proj.weight")};
const RecipeNode kMergeGate{.name = "merge_gate",
                            .component_kind = "projection.spatial",
                            .params = kMergeGateP,
                            .weights = kMergeGateW,
                            .input = Link("gelu")};
const std::array kMergeUpP{P("in_channels", kOutWidth), P("out_channels", kMergerWidth),
                           P("bias", B(false))};
const std::array kMergeUpW{W("weight", "model.visual.merger.up_proj.weight")};
const RecipeNode kMergeUp{.name = "merge_up",
                          .component_kind = "projection.spatial",
                          .params = kMergeUpP,
                          .weights = kMergeUpW,
                          .input = Link("gelu")};
const RecipeNode kMergeAct{.name = "merge_act",
                           .component_kind = "glu.spatial",
                           .params = kSwigluP,
                           .input = Link("merge_gate"),
                           .auxiliary = Link("merge_up"),
                           .has_auxiliary = true};
const std::array kEmbeddingsP{P("in_channels", kMergerWidth), P("out_channels", kOutWidth),
                              P("bias", B(false))};
const std::array kEmbeddingsW{W("weight", "model.visual.merger.down_proj.weight")};
const RecipeNode kEmbeddings{.name = "embeddings",
                             .component_kind = "projection.spatial",
                             .params = kEmbeddingsP,
                             .weights = kEmbeddingsW,
                             .input = Link("merge_act")};
const std::array kSteps{Node(kInput),
                        Node(kPatches),
                        RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlocksRepeat},
                        Node(kFinalNorm),
                        Node(kDownsampleNode),
                        Node(kProject),
                        Node(kPost),
                        Node(kGelu),
                        Node(kMergeGate),
                        Node(kMergeUp),
                        Node(kMergeAct),
                        Node(kEmbeddings)};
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
    AuxiliaryNamespace{"text_config.", "language model stage"},
    AuxiliaryNamespace{"quantization_config.", "weight encoding metadata"},
    AuxiliaryNamespace{"vision_config.", "vision processor configuration"},
    AuxiliaryNamespace{"base_model_ep_plan.", "transformers export metadata"},
    AuxiliaryNamespace{"base_model_ep_plan", "transformers export metadata"},
    AuxiliaryNamespace{"chunk_size_feed_forward", "transformers export metadata"},
    AuxiliaryNamespace{"id2label.", "transformers export metadata"},
    AuxiliaryNamespace{"label2id.", "transformers export metadata"},
    AuxiliaryNamespace{"is_encoder_decoder", "transformers export metadata"},
    AuxiliaryNamespace{"output_attentions", "transformers export metadata"},
    AuxiliaryNamespace{"output_hidden_states", "transformers export metadata"},
    AuxiliaryNamespace{"problem_type", "transformers export metadata"},
    AuxiliaryNamespace{"return_dict", "transformers export metadata"},
    AuxiliaryNamespace{"_name_or_path", "transformers export metadata"},
    AuxiliaryNamespace{"image_token_id", "vision token ID"},
    AuxiliaryNamespace{"video_token_id", "video token ID"},
    AuxiliaryNamespace{"video_start_token_id", "video token ID"},
    AuxiliaryNamespace{"video_end_token_id", "video token ID"},
    AuxiliaryNamespace{"image_start_token_id", "vision token ID"},
    AuxiliaryNamespace{"image_end_token_id", "vision token ID"},
    AuxiliaryNamespace{"tie_word_embeddings", "language model embeddings"},
    AuxiliaryNamespace{"architectures", "transformers architecture"},
    AuxiliaryNamespace{"dtype", "checkpoint dtype"},
    AuxiliaryNamespace{"transformers_version", "exporter provenance"}};
constexpr std::array<std::string_view, 3> kIgnoredPrefixes{"model.language_model.", "lm_head.",
                                                           "language_model."};
const Mapping kMapping{.architecture = "glm5_next_vision",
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

const Mapping& VisionGlm5Mapping() { return kMapping; }

}  // namespace llmp::spec::mappings
