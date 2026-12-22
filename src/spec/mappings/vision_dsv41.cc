// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// DeepSeek-V4.1 BF16 vision tower + 3x3 unfold GELU aligner
// (deepseek-ai/DeepSeek-V4.1-Flash-1214 safetensors checkpoints), matching
// `inference/vision.py` and `inference/image_processor.py`:
//
// - image.input: dynamic resolution (patch_size=14, downsample_ratio=3,
//   align=42, min_pixels=295936, max_image_tokens=1024, mean=0.5, std=0.5,
//   causal in LLM via `span_layers="none"`, `on_demand_encoder=true`).
// - vision.patch_embed.proj: biased 14x14 patch embedding -> width 1024.
// - 32 RMSNorm transformer blocks (`vision.blocks.{block}.*`):
//   fused biased `attn.wqkv`, 16 heads, 2D axial RoPE (`rope_theta=10000`),
//   bidirectional attention, biased `attn.wo`, residual; RMSNorm, SwiGLU MLP
//   (`mlp.w1` [2*2816, 1024] fused gate/up sliced into gate & up, `mlp.w2`
//   [1024, 2816]), residual.
// - vision.norm: final RMSNorm (width 1024).
// - aligner: 3x3 spatial merge (`order="unfold"` matching `F.unfold` -> 9216)
//   -> biased `aligner.w1` -> exact `gelu_erf` -> biased `aligner.w2` -> LLM
//   hidden width 5120.

#include "spec/mappings/vision_dsv41.h"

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

constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 2> kSourceArchitectures{"DeepseekV41ForCausalLM",
                                                               "deepseek_v41"};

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
constexpr auto kBlocks = Key("vision_config.num_hidden_layers");
constexpr auto kHeads = Key("vision_config.num_attention_heads");
constexpr auto kInter = Key("vision_config.intermediate_size");
constexpr auto kPatch = Key("vision_config.patch_size");
constexpr auto kDownsample = Key("vision_config.downsample_ratio");
constexpr auto kRopeTheta = Key("vision_config.rope_theta");
constexpr auto kMinPixels = Key("vision_config.min_pixels");
constexpr auto kMaxImageTokens = Key("vision_config.max_image_tokens");
constexpr auto kOutWidth = Key("text_config.hidden_size");

constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kDefaultCells = I(16);  // 16 * 42 = 672
constexpr auto kCell = E(K::kMultiply, kPatch, kDownsample);
constexpr auto kCellSq = E(K::kMultiply, kCell, kCell);
constexpr auto kDefaultSide = E(K::kMultiply, kCell, kDefaultCells);
constexpr auto kMaxPixels = E(K::kMultiply, kCellSq, kMaxImageTokens);
constexpr auto kDownsampleSq = E(K::kMultiply, kDownsample, kDownsample);
constexpr auto kAlignerIn = E(K::kMultiply, kWidth, kDownsampleSq);
constexpr auto kQkvOut = E(K::kMultiply, kThree, kWidth);
constexpr auto kMlpW1Out = E(K::kMultiply, kTwo, kInter);
constexpr auto kEps = R(1e-6);

// Fullwidth vertical bar U+FF5C (<｜deepseek_image｜>, token ID 129264).
const RecipeValue kBeginText{.literal = Utf8("<\xEF\xBD\x9C"
                                             "deepseek_image\xEF\xBD\x9C>")};
const RecipeValue kEndText{.literal = Utf8("<\xEF\xBD\x9C"
                                           "deepseek_image\xEF\xBD\x9C>")};
const std::array kInputP{
    P("width", kDefaultSide),     P("height", kDefaultSide),   P("mean_r", R(0.5)),
    P("mean_g", R(0.5)),          P("mean_b", R(0.5)),         P("std_r", R(0.5)),
    P("std_g", R(0.5)),           P("std_b", R(0.5)),          P("filter", S("bicubic")),
    P("pad", S("none")),          P("align", kCell),           P("min_pixels", kMinPixels),
    P("max_pixels", kMaxPixels),  P("span_layers", S("none")), P("on_demand_encoder", B(true)),
    P("media_begin", kBeginText), P("media_end", kEndText)};
const RecipeNode kInput{
    .name = "image", .component_kind = "image.input", .params = kInputP, .input = Input()};

const std::array kPatchP{P("in_channels", kThree), P("out_channels", kWidth),
                         P("kernel", kPatch),      P("stride", kPatch),
                         P("padding", I(0)),       P("flat_kernel", B(true))};
const std::array kPatchW{W("kernel", "vision.patch_embed.proj.weight"),
                         W("bias", "vision.patch_embed.proj.bias")};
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
const std::array kNorm1W{W("weight", "vision.blocks.{block}.norm1.weight")};
const std::array kNorm2W{W("weight", "vision.blocks.{block}.norm2.weight")};
const std::array kQkvP{P("in_channels", kWidth), P("out_channels", kQkvOut), P("bias", B(true))};
const std::array kQkvW{W("weight", "vision.blocks.{block}.attn.wqkv.weight"),
                       W("bias", "vision.blocks.{block}.attn.wqkv.bias")};
const std::array kRopeP{P("heads", kHeads), P("base", kRopeTheta), P("layout", S("vision")),
                        P("qkv", B(true)), P("prefix_tokens", I(0))};
const std::array kAttnP{P("heads", kHeads)};
const std::array kWoP{P("in_channels", kWidth), P("out_channels", kWidth), P("bias", B(true))};
const std::array kWoW{W("weight", "vision.blocks.{block}.attn.wo.weight"),
                      W("bias", "vision.blocks.{block}.attn.wo.bias")};
const std::array kMlpW1P{P("in_channels", kWidth), P("out_channels", kMlpW1Out),
                         P("bias", B(false))};
const std::array kMlpW1W{W("weight", "vision.blocks.{block}.mlp.w1.weight")};
const std::array kGateSliceP{P("axis", kTwo), P("start", I(0)), P("rows", kInter)};
const std::array kUpSliceP{P("axis", kTwo), P("start", kInter), P("rows", kInter)};
const std::array kSwigluP{P("activation", S("silu"))};
const std::array kMlpW2P{P("in_channels", kInter), P("out_channels", kWidth), P("bias", B(false))};
const std::array kMlpW2W{W("weight", "vision.blocks.{block}.mlp.w2.weight")};

const RecipeNode kNorm1 =
    LayerNode("norm1.{block}", "norm.rms", kRmsP, kNorm1W, Link("stream.{block}"));
const RecipeNode kQkv =
    LayerNode("qkv.{block}", "projection.spatial", kQkvP, kQkvW, Link("norm1.{block}"));
const RecipeNode kRope{.name = "qkv_rope.{block}",
                       .component_kind = "rope.spatial",
                       .params = kRopeP,
                       .input = Link("qkv.{block}")};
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
const RecipeNode kMlpW1 =
    LayerNode("mlp_w1.{block}", "projection.spatial", kMlpW1P, kMlpW1W, Link("norm2.{block}"));
const RecipeNode kGateSlice{.name = "mlp_gate.{block}",
                            .component_kind = "slice.spatial",
                            .params = kGateSliceP,
                            .input = Link("mlp_w1.{block}")};
const RecipeNode kUpSlice{.name = "mlp_up.{block}",
                          .component_kind = "slice.spatial",
                          .params = kUpSliceP,
                          .input = Link("mlp_w1.{block}")};
const RecipeNode kMlpAct{.name = "mlp_act.{block}",
                         .component_kind = "glu.spatial",
                         .params = kSwigluP,
                         .input = Link("mlp_gate.{block}"),
                         .auxiliary = Link("mlp_up.{block}"),
                         .has_auxiliary = true};
const RecipeNode kMlpW2 =
    LayerNode("mlp_w2.{block}", "projection.spatial", kMlpW2P, kMlpW2W, Link("mlp_act.{block}"));
const RecipeNode kRes2{.name = "next.{block}",
                       .component_kind = "residual.spatial",
                       .input = Link("mlp_w2.{block}"),
                       .auxiliary = Link("res1.{block}"),
                       .has_auxiliary = true};

const std::array kBlockSteps{Node(kNorm1),     Node(kQkv),     Node(kRope),   Node(kAttn),
                             Node(kWo),        Node(kRes1),    Node(kNorm2),  Node(kMlpW1),
                             Node(kGateSlice), Node(kUpSlice), Node(kMlpAct), Node(kMlpW2),
                             Node(kRes2)};
const RecipeRepeat kBlocksRepeat{.index = "block",
                                 .count = kBlocks,
                                 .body = kBlockSteps,
                                 .input = Link("patches"),
                                 .input_name = "stream.{block}",
                                 .body_yield = "next.{block}",
                                 .yield = "blocks"};

// ------------------------------------------------------------ 3x3 unfold aligner
const std::array kFinalNormW{W("weight", "vision.norm.weight")};
const RecipeNode kFinalNorm{.name = "final_norm",
                            .component_kind = "norm.rms",
                            .params = kRmsP,
                            .weights = kFinalNormW,
                            .input = Link("blocks")};

const std::array kMergeP{P("kernel", kDownsample), P("order", S("unfold"))};
const RecipeNode kMerged{.name = "merged",
                         .component_kind = "merge.spatial",
                         .params = kMergeP,
                         .input = Link("final_norm")};

const std::array kAlignerW1P{P("in_channels", kAlignerIn), P("out_channels", kOutWidth),
                             P("bias", B(true))};
const std::array kAlignerW1W{W("weight", "aligner.w1.weight"), W("bias", "aligner.w1.bias")};
const RecipeNode kAlignerW1{.name = "aligner_w1",
                            .component_kind = "projection.spatial",
                            .params = kAlignerW1P,
                            .weights = kAlignerW1W,
                            .input = Link("merged")};

const std::array kGeluErfP{P("activation", S("gelu_erf"))};
const RecipeNode kAlignerAct{.name = "aligner_act",
                             .component_kind = "activation.elementwise",
                             .params = kGeluErfP,
                             .input = Link("aligner_w1")};

const std::array kAlignerW2P{P("in_channels", kOutWidth), P("out_channels", kOutWidth),
                             P("bias", B(true))};
const std::array kAlignerW2W{W("weight", "aligner.w2.weight"), W("bias", "aligner.w2.bias")};
const RecipeNode kAlignerW2{.name = "embeddings",
                            .component_kind = "projection.spatial",
                            .params = kAlignerW2P,
                            .weights = kAlignerW2W,
                            .input = Link("aligner_act")};

const std::array kSteps{
    Node(kInput),
    Node(kPatches),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlocksRepeat},
    Node(kFinalNorm),
    Node(kMerged),
    Node(kAlignerW1),
    Node(kAlignerAct),
    Node(kAlignerW2),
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
    AuxiliaryNamespace{"bos_token_id", "tokenizer bos token id"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"pad_token_id", "tokenizer pad token id"},
    AuxiliaryNamespace{"image_token_id", "placeholder token id for image spans"},
    AuxiliaryNamespace{"transformers_version", "checkpoint exporter provenance"},
    AuxiliaryNamespace{"text_config.", "the language model is another stage"},
    AuxiliaryNamespace{"quantization_config.", "text stage quantization metadata"},
    AuxiliaryNamespace{"vision_config.model_type", "vision encoder family identifier"},
    AuxiliaryNamespace{"vision_config.max_wh_ratio", "optional aspect clamp"},
};

constexpr std::array<std::string_view, 5> kIgnoredPrefixes{"layers.", "mtp.", "embed.", "head.",
                                                           "norm."};

const Mapping kMapping{.architecture = "deepseek_v41_vision",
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

const Mapping& VisionDsv41Mapping() { return kMapping; }

Dsv41ImagePlan Dsv41PlanImageGrid(std::uint32_t width, std::uint32_t height,
                                  std::uint32_t patch_size, std::uint32_t downsample_ratio,
                                  std::uint32_t max_image_tokens, std::uint32_t min_pixels,
                                  std::uint32_t max_wh_ratio) {
  auto ceil_div = [](std::uint32_t a, std::uint32_t b) { return (a + b - 1) / b; };
  std::uint32_t w = width;
  std::uint32_t h = height;
  if (max_wh_ratio != 0 && w > h * max_wh_ratio) {
    w = h * max_wh_ratio;
  }
  const std::uint64_t area = std::uint64_t{w} * h;
  if (area > 0 && area < min_pixels) {
    const double ratio = std::sqrt(static_cast<double>(min_pixels) / static_cast<double>(area));
    w = static_cast<std::uint32_t>(static_cast<double>(w) * ratio);
    h = static_cast<std::uint32_t>(static_cast<double>(h) * ratio);
  }
  if (w == 0) w = 1;
  if (h == 0) h = 1;
  std::uint32_t best_w = ceil_div(w, patch_size) * patch_size;
  std::uint32_t best_h = ceil_div(h, patch_size) * patch_size;
  std::uint32_t llm_h = ceil_div(best_h / patch_size, downsample_ratio);
  std::uint32_t llm_w = ceil_div(best_w / patch_size, downsample_ratio);

  if (Dsv41NumImageTokens(llm_h, llm_w) > max_image_tokens) {
    const double r = static_cast<double>(h) / static_cast<double>(w);
    const double max_w_f = std::sqrt((static_cast<double>(max_image_tokens - 2) / r) + 0.25) - 0.5;
    const double max_h_f = max_w_f * r;
    const std::uint32_t cell = patch_size * downsample_ratio;
    if (max_w_f < 1.0) {
      best_h = ((max_image_tokens - 2) / 2) * cell;
      best_w = cell;
    } else if (max_h_f < 1.0) {
      best_h = cell;
      best_w = (max_image_tokens - 3) * cell;
    } else {
      const double beta =
          std::min(std::floor(max_w_f) * static_cast<double>(cell) / static_cast<double>(w),
                   std::floor(max_h_f) * static_cast<double>(cell) / static_cast<double>(h));
      best_h = static_cast<std::uint32_t>(
                   std::floor(static_cast<double>(h) * beta / static_cast<double>(patch_size))) *
               patch_size;
      best_w = static_cast<std::uint32_t>(
                   std::floor(static_cast<double>(w) * beta / static_cast<double>(patch_size))) *
               patch_size;
    }
    if (best_h < patch_size) best_h = patch_size;
    if (best_w < patch_size) best_w = patch_size;
    llm_h = ceil_div(best_h / patch_size, downsample_ratio);
    llm_w = ceil_div(best_w / patch_size, downsample_ratio);
  }
  return {.llm_h = llm_h,
          .llm_w = llm_w,
          .vit_h = best_h / patch_size,
          .vit_w = best_w / patch_size,
          .best_height = best_h,
          .best_width = best_w};
}

std::vector<Dsv41ImageTokenType> Dsv41BuildImageTokenTypes(std::uint32_t llm_h,
                                                           std::uint32_t llm_w) {
  std::vector<Dsv41ImageTokenType> out;
  out.reserve(Dsv41NumImageTokens(llm_h, llm_w));
  out.push_back(Dsv41ImageTokenType::kImageStart);
  for (std::uint32_t r = 0; r < llm_h; ++r) {
    for (std::uint32_t c = 0; c < llm_w; ++c) out.push_back(Dsv41ImageTokenType::kImage);
    out.push_back(Dsv41ImageTokenType::kImageNewline);
  }
  out.push_back(Dsv41ImageTokenType::kImageEnd);
  return out;
}

}  // namespace llmp::spec::mappings
