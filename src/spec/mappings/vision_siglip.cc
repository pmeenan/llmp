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
// - gemma4v (Gemma 4 26B-A4B's and 31B's tower, llama.cpp
//   tools/mtmd/models/gemma4v.cpp with clip.cpp's build_vit, the same as HF
//   transformers' Gemma4VisionModel and Gemma4MultimodalEmbedder): a dynamic
//   geometry (each image fitted to its own grid of 48-pixel cells, 70 to 1120
//   soft tokens: mtmd's set_limit_image_tokens, bicubic, aspect kept on
//   black), the pixels scaled to 2x - 1, 16x16 patches without a bias, a
//   two-axis learned position table (x and y rows added), `block_count`
//   sandwich-normed blocks (RMS norms; Q/K/V projections without bias,
//   per-head RMS norms of Q and K with weights and of V without, the axial
//   2-D NEOX rotation of Q and K at base 100, attention at scale 1, the
//   output projection, its post norm and the residual; the gated MLP's gate
//   and up projections, GELU-tanh, the down projection, its post norm and
//   the residual), a 3x3 average pool scaled by sqrt(width), the
//   standardization (std_bias, std_scale), an RMS norm without weight and
//   the projection into the language model's width. Gemma 4 E2B's and E4B's
//   towers (slice AUDIO-3) are the same topology with every block linear
//   clipped (HF Gemma4ClippableLinear: the mmproj's `<linear>.input_min` ..
//   `.output_max`, read as the projection's parameters) and without the
//   standardization (no std_bias/std_scale; vision_config standardize
//   false); their image rows are causal in the LLM. Their mmproj's audio
//   tower (`a.`, `mm.a.`) is another component's (audio_conformer.cc).
//
// Any other projector type is refused at import. The host's resize (the
// reference processor's) rides on image.input's parameters.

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
// A parameter that is a source tensor's one value (absent, or infinite on
// its open side: left out), as the audio tower's clipped linears read theirs
// (audio_conformer.cc). A lower bound is open below, an upper one above.
constexpr RecipeParam T(std::string_view name, std::string_view tensor, std::int8_t open) {
  return {.name = name, .value = ex::R(0.0), .tensor_value = tensor, .open = open};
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
// The projector type (the vision tower's own key, else the file's), of
// which gemma3, gemma4v, qwen3vl_merger, pixtral and llama4 are mapped:
// another value is refused (kMatchText).
constexpr auto kVisionProjectorKey = Key("clip.vision.projector_type");
constexpr auto kFileProjectorKey = Key("clip.projector_type");
constexpr auto kProjector = ex::First(kVisionProjectorKey, kFileProjectorKey);
constexpr std::array<std::string_view, 5> kOtherProjectors{"gemma4v", "qwen3vl_merger", "pixtral",
                                                           "llama4", "muse-glimmer-1.5"};
constexpr Expr kMatchGemma3{.kind = K::kMatchText,
                            .literal = true,
                            .name = "gemma3",
                            .left = &kProjector,
                            .names = kOtherProjectors};
constexpr auto kFalse = B(false);
constexpr auto kIsGemma3 = ex::First(kMatchGemma3, kFalse);
constexpr std::array<std::string_view, 5> kNotQwen3vl{"gemma3", "gemma4v", "pixtral", "llama4",
                                                      "muse-glimmer-1.5"};
constexpr Expr kMatchQwen3vl{.kind = K::kMatchText,
                             .literal = true,
                             .name = "qwen3vl_merger",
                             .left = &kProjector,
                             .names = kNotQwen3vl};
constexpr auto kIsQwen3vl = ex::First(kMatchQwen3vl, kFalse);
constexpr std::array<std::string_view, 5> kNotPixtral{"gemma3", "gemma4v", "qwen3vl_merger",
                                                      "llama4", "muse-glimmer-1.5"};
constexpr Expr kMatchPixtral{.kind = K::kMatchText,
                             .literal = true,
                             .name = "pixtral",
                             .left = &kProjector,
                             .names = kNotPixtral};
constexpr auto kIsPixtral = ex::First(kMatchPixtral, kFalse);
constexpr std::array<std::string_view, 5> kNotLlama4{"gemma3", "gemma4v", "qwen3vl_merger",
                                                     "pixtral", "muse-glimmer-1.5"};
constexpr Expr kMatchLlama4{.kind = K::kMatchText,
                            .literal = true,
                            .name = "llama4",
                            .left = &kProjector,
                            .names = kNotLlama4};
constexpr auto kIsLlama4 = ex::First(kMatchLlama4, kFalse);
constexpr std::array<std::string_view, 5> kNotMuse15{"gemma3", "gemma4v", "qwen3vl_merger",
                                                     "pixtral", "llama4"};
constexpr Expr kMatchMuse15{.kind = K::kMatchText,
                            .literal = true,
                            .name = "muse-glimmer-1.5",
                            .left = &kProjector,
                            .names = kNotMuse15};
constexpr auto kIsMuse15 = ex::First(kMatchMuse15, kFalse);
constexpr auto kThree = I(3);
constexpr auto kOne = I(1);

// ------------------------------------------------------------ the input
// The text around an image's rows in a prompt, llama.cpp mtmd's
// (tools/mtmd/mtmd.cpp, PROJECTOR_TYPE_GEMMA3): <start_of_image> (the
// image's rows) <end_of_image>, as UTF-8 bytes (a spec string is a name).
std::vector<std::int64_t> Utf8(std::string_view text) {
  std::vector<std::int64_t> bytes;
  for (char ch : text) bytes.push_back(static_cast<unsigned char>(ch));
  return bytes;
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
// ------------------------------------------------------------ gemma4v
// Constants of the topology that its mmproj does not state (llama.cpp
// clip.cpp's PROJECTOR_TYPE_GEMMA4V hparams; HF's vision_config): the
// rotation's base 100 (rope_theta), the pool's 3 (pooling_kernel_size,
// unless the checkpoint states clip.vision.projector.scale_factor), the
// soft tokens an image 70 to 1120 (set_limit_image_tokens), the bicubic
// resize, and the first geometry mtmd warms up with (256 tokens: 16 x 16
// cells, 768 x 768 pixels).
constexpr auto kG4Merge = ex::First(kMergeKey, kThree);
constexpr auto kG4Cell = E(K::kMultiply, kPatch, kG4Merge);
constexpr auto kG4CellPixels = E(K::kMultiply, kG4Cell, kG4Cell);
constexpr auto kG4LeastCells = I(70);
constexpr auto kG4MostCells = I(1120);
constexpr auto kG4MinPixels = E(K::kMultiply, kG4LeastCells, kG4CellPixels);
constexpr auto kG4MaxPixels = E(K::kMultiply, kG4MostCells, kG4CellPixels);
constexpr auto kG4Sixteen = I(16);
constexpr auto kG4Side = E(K::kMultiply, kG4Sixteen, kG4Cell);
// How the LLM's layers see an image's rows. The mmproj states no such rule;
// llama.cpp mtmd (mtmd_decode_use_non_causal, PROJECTOR_TYPE_GEMMA4V)
// decodes them causally for an LLM 1536 or 2560 wide (E2B, E4B: their
// releases' text_config.use_bidirectional_attention is null) and otherwise
// bidirectionally on the sliding layers only (the 26B-A4B and 31B releases'
// "vision"; llama.cpp gemma4's non_causal_type SWA_ONLY). The mapping takes
// mtmd's rule, the projection's width being the LLM's; every archived
// Gemma 4 release's config agrees with it.
constexpr auto kG4E2bWidth = I(1536);
constexpr auto kG4E4bWidth = I(2560);
constexpr auto kG4IsE2b = E(K::kEqual, kOutWidth, kG4E2bWidth);
constexpr auto kG4IsE4b = E(K::kEqual, kOutWidth, kG4E4bWidth);
constexpr auto kG4Causal = E(K::kOr, kG4IsE2b, kG4IsE4b);
constexpr auto kG4None = S("none");
constexpr auto kG4Windowed = S("windowed");
constexpr auto kG4SpanLayers = ex::Select(kG4Causal, kG4None, kG4Windowed);
// Video as frames (slice P5): the 26B-A4B and 31B releases'
// processor_config.json video_processor (Gemma4VideoProcessor, transformers
// 5.22.1): num_frames 32 sampled uniformly, max_soft_tokens 70 a frame,
// each frame "MM:SS " then its image wrap, joined by spaces. The mmproj
// states none of it.
constexpr auto kG4VideoFrames = I(32);
constexpr auto kG4VideoCells = I(70);
const RecipeValue kG4BeginText{.literal = Utf8("<|image>")};
const RecipeValue kG4EndText{.literal = Utf8("<image|>")};
const std::array kG4InputP{P("width", kG4Side),
                           P("height", kG4Side),
                           P("mean_r", ex::At(kMean, 0)),
                           P("mean_g", ex::At(kMean, 1)),
                           P("mean_b", ex::At(kMean, 2)),
                           P("std_r", ex::At(kStd, 0)),
                           P("std_g", ex::At(kStd, 1)),
                           P("std_b", ex::At(kStd, 2)),
                           P("filter", S("bicubic")),
                           P("pad", S("ceil")),
                           P("pad_r", I(0)),
                           P("pad_g", I(0)),
                           P("pad_b", I(0)),
                           P("media_begin", kG4BeginText),
                           P("media_end", kG4EndText),
                           P("align", kG4Cell),
                           P("min_pixels", kG4MinPixels),
                           P("max_pixels", kG4MaxPixels),
                           P("span_layers", kG4SpanLayers),
                           P("video_frames", kG4VideoFrames),
                           P("video_cells", kG4VideoCells),
                           P("video_text", S("mmss"))};
const RecipeNode kG4Input{
    .name = "input", .component_kind = "image.input", .params = kG4InputP, .input = Input()};
// patches = 2 (patches - 0.5) (llama.cpp's ggml_scale_bias(2, -1)).
const std::array kG4ScaledP{P("scale", R(2.0)), P("bias", R(-1.0))};
const RecipeNode kG4Scaled{.name = "scaled",
                           .component_kind = "affine.scalar",
                           .params = kG4ScaledP,
                           .input = Link("input")};
const std::array kG4PatchW{W("kernel", "v.patch_embd.weight")};
const RecipeNode kG4Patches{.name = "patches",
                            .component_kind = "conv.spatial",
                            .params = kPatchP,
                            .weights = kG4PatchW,
                            .input = Link("scaled")};
constexpr auto kG4Positions = ex::TensorDim("v.position_embd.weight", 1);
const std::array kG4PositionP{P("channels", kWidth), P("positions", kG4Positions), P("axes", I(2))};
const RecipeNode kG4Position{.name = "positioned",
                             .component_kind = "embedding.position",
                             .params = kG4PositionP,
                             .weights = kPositionW,
                             .input = Link("patches")};

const std::array kG4NormP{P("channels", kWidth), P("eps", kEps)};
const std::array kG4HeadNormP{P("channels", kWidth), P("eps", kEps), P("heads", kHeads)};
const std::array kG4BareHeadNormP{P("channels", kWidth), P("eps", kEps), P("heads", kHeads),
                                  P("scaled", B(false))};
const std::array kG4BareNormP{P("channels", kWidth), P("eps", kEps), P("scaled", B(false))};
// Each linear's clamps (HF Gemma4ClippableLinear, use_clipped_linears: the
// E2B and E4B towers; llama.cpp gemma4v's clamp_info_map): the mmproj's
// one-element `<linear>.input_min` .. `.output_max`, read at import as the
// projection's parameters. A tower without them (26B-A4B, 31B) leaves the
// parameters out, its stage unchanged.
#define LLMP_G4_CLIPPED(NAME, IN, OUT, TENSOR)                      \
  const std::array NAME {                                           \
    P("in_channels", IN), P("out_channels", OUT),                   \
        T("input_min", "v.blk.{block}." TENSOR ".input_min", -1),   \
        T("input_max", "v.blk.{block}." TENSOR ".input_max", 1),    \
        T("output_min", "v.blk.{block}." TENSOR ".output_min", -1), \
        T("output_max", "v.blk.{block}." TENSOR ".output_max", 1)   \
  }
LLMP_G4_CLIPPED(kG4QP, kWidth, kWidth, "attn_q");
LLMP_G4_CLIPPED(kG4KP, kWidth, kWidth, "attn_k");
LLMP_G4_CLIPPED(kG4VP, kWidth, kWidth, "attn_v");
LLMP_G4_CLIPPED(kG4OP, kWidth, kWidth, "attn_out");
LLMP_G4_CLIPPED(kG4GateP, kWidth, kHidden, "ffn_gate");
LLMP_G4_CLIPPED(kG4UpP, kWidth, kHidden, "ffn_up");
LLMP_G4_CLIPPED(kG4DownP, kHidden, kWidth, "ffn_down");
#undef LLMP_G4_CLIPPED
const std::array kG4RopeP{P("heads", kHeads), P("base", R(100.0))};
const std::array kG4AttendP{P("heads", kHeads), P("scale", R(1.0))};
const std::array kG4GluP{P("activation", S("gelu_tanh"))};
const std::array kG4Ln1W{W("weight", "v.blk.{block}.ln1.weight")};
const std::array kG4Ln2W{W("weight", "v.blk.{block}.ln2.weight")};
const std::array kG4QW{W("weight", "v.blk.{block}.attn_q.weight")};
const std::array kG4KW{W("weight", "v.blk.{block}.attn_k.weight")};
const std::array kG4VW{W("weight", "v.blk.{block}.attn_v.weight")};
const std::array kG4OW{W("weight", "v.blk.{block}.attn_out.weight")};
const std::array kG4QNormW{W("weight", "v.blk.{block}.attn_q_norm.weight")};
const std::array kG4KNormW{W("weight", "v.blk.{block}.attn_k_norm.weight")};
const std::array kG4AttnPostW{W("weight", "v.blk.{block}.attn_post_norm.weight")};
const std::array kG4GateW{W("weight", "v.blk.{block}.ffn_gate.weight")};
const std::array kG4UpW{W("weight", "v.blk.{block}.ffn_up.weight")};
const std::array kG4DownW{W("weight", "v.blk.{block}.ffn_down.weight")};
const std::array kG4FfnPostW{W("weight", "v.blk.{block}.ffn_post_norm.weight")};
constexpr std::span<const RecipeWeight> kNoWeights{};

const RecipeNode kG4Ln1 =
    LayerNode("ln1.{block}", "norm.rms", kG4NormP, kG4Ln1W, Link("stream.{block}"));
const RecipeNode kG4Q =
    LayerNode("q.{block}", "projection.spatial", kG4QP, kG4QW, Link("ln1.{block}"));
const RecipeNode kG4QNorm =
    LayerNode("qn.{block}", "norm.rms", kG4HeadNormP, kG4QNormW, Link("q.{block}"));
const RecipeNode kG4QRope =
    LayerNode("qr.{block}", "rope.spatial", kG4RopeP, kNoWeights, Link("qn.{block}"));
const RecipeNode kG4K =
    LayerNode("k.{block}", "projection.spatial", kG4KP, kG4KW, Link("ln1.{block}"));
const RecipeNode kG4KNorm =
    LayerNode("kn.{block}", "norm.rms", kG4HeadNormP, kG4KNormW, Link("k.{block}"));
const RecipeNode kG4KRope =
    LayerNode("kr.{block}", "rope.spatial", kG4RopeP, kNoWeights, Link("kn.{block}"));
const RecipeNode kG4V =
    LayerNode("v.{block}", "projection.spatial", kG4VP, kG4VW, Link("ln1.{block}"));
const RecipeNode kG4VNorm =
    LayerNode("vn.{block}", "norm.rms", kG4BareHeadNormP, kNoWeights, Link("v.{block}"));
const RecipeNode kG4Qk{.name = "qk.{block}",
                       .component_kind = "concat.spatial",
                       .params = kChannelsP,
                       .input = Link("qr.{block}"),
                       .auxiliary = Link("kr.{block}"),
                       .has_auxiliary = true};
const RecipeNode kG4Qkv{.name = "qkv.{block}",
                        .component_kind = "concat.spatial",
                        .params = kChannelsP,
                        .input = Link("qk.{block}"),
                        .auxiliary = Link("vn.{block}"),
                        .has_auxiliary = true};
const RecipeNode kG4Attend{.name = "attended.{block}",
                           .component_kind = "attention.spatial",
                           .params = kG4AttendP,
                           .input = Link("qkv.{block}")};
const RecipeNode kG4O =
    LayerNode("o.{block}", "projection.spatial", kG4OP, kG4OW, Link("attended.{block}"));
const RecipeNode kG4AttnPost =
    LayerNode("on.{block}", "norm.rms", kG4NormP, kG4AttnPostW, Link("o.{block}"));
const RecipeNode kG4Res1{.name = "res1.{block}",
                         .component_kind = "residual.spatial",
                         .input = Link("on.{block}"),
                         .auxiliary = Link("stream.{block}"),
                         .has_auxiliary = true};
const RecipeNode kG4Ln2 =
    LayerNode("ln2.{block}", "norm.rms", kG4NormP, kG4Ln2W, Link("res1.{block}"));
const RecipeNode kG4Gate =
    LayerNode("gate.{block}", "projection.spatial", kG4GateP, kG4GateW, Link("ln2.{block}"));
const RecipeNode kG4Up =
    LayerNode("up.{block}", "projection.spatial", kG4UpP, kG4UpW, Link("ln2.{block}"));
const RecipeNode kG4Glu{.name = "glu.{block}",
                        .component_kind = "glu.spatial",
                        .params = kG4GluP,
                        .input = Link("gate.{block}"),
                        .auxiliary = Link("up.{block}"),
                        .has_auxiliary = true};
const RecipeNode kG4Down =
    LayerNode("down.{block}", "projection.spatial", kG4DownP, kG4DownW, Link("glu.{block}"));
const RecipeNode kG4FfnPost =
    LayerNode("fn.{block}", "norm.rms", kG4NormP, kG4FfnPostW, Link("down.{block}"));
const RecipeNode kG4Res2{.name = "next.{block}",
                         .component_kind = "residual.spatial",
                         .input = Link("fn.{block}"),
                         .auxiliary = Link("res1.{block}"),
                         .has_auxiliary = true};
const std::array kG4BlockSteps{Node(kG4Ln1),     Node(kG4Q),        Node(kG4QNorm), Node(kG4QRope),
                               Node(kG4K),       Node(kG4KNorm),    Node(kG4KRope), Node(kG4V),
                               Node(kG4VNorm),   Node(kG4Qk),       Node(kG4Qkv),   Node(kG4Attend),
                               Node(kG4O),       Node(kG4AttnPost), Node(kG4Res1),  Node(kG4Ln2),
                               Node(kG4Gate),    Node(kG4Up),       Node(kG4Glu),   Node(kG4Down),
                               Node(kG4FfnPost), Node(kG4Res2)};
const RecipeRepeat kG4BlocksRepeat{.index = "block",
                                   .count = kBlocks,
                                   .body = kG4BlockSteps,
                                   .input = Link("positioned"),
                                   .input_name = "stream.{block}",
                                   .body_yield = "next.{block}",
                                   .yield = "blocks"};
const std::array kG4PoolP{P("kernel", kG4Merge)};
const RecipeNode kG4Pool{.name = "pooled",
                         .component_kind = "pool.average",
                         .params = kG4PoolP,
                         .input = Link("blocks")};
// The pooled rows scaled by sqrt(width) (Gemma4VisionPooler's root_hidden_size).
constexpr auto kWidthReal = U(K::kAsReal, kWidth);
constexpr auto kRootWidthReal = U(K::kSqrt, kWidthReal);
constexpr auto kRootWidth = U(K::kFloat32, kRootWidthReal);
const std::array kG4RootP{P("scale", kRootWidth), P("bias", R(0.0))};
const RecipeNode kG4Root{.name = "rooted",
                         .component_kind = "affine.scalar",
                         .params = kG4RootP,
                         .input = Link("pooled")};
const std::array kG4StandardP{P("channels", kWidth)};
const std::array kG4StandardW{W("shift", "v.std_bias"), W("scale", "v.std_scale")};
const RecipeNode kG4Standard{.name = "standardized",
                             .component_kind = "standardize.channel",
                             .params = kG4StandardP,
                             .weights = kG4StandardW,
                             .input = Link("unstandardized")};
// The standardization only where the tower has it (HF's vision_config
// `standardize`: true for 26B-A4B and 31B, false for E2B and E4B, whose
// mmprojs carry no std_bias or std_scale; llama.cpp gemma4v applies it when
// both tensors are present). One without the other is refused as unread or
// missing.
constexpr Expr kG4HasStandard{.kind = K::kTensorPresent, .name = "v.std_bias"};
const std::array kG4StandardSteps{Node(kG4Standard)};
const RecipeIf kG4MaybeStandard{.condition = kG4HasStandard,
                                .then_steps = kG4StandardSteps,
                                .input = Link("rooted"),
                                .then_yield = "standardized",
                                .else_yield = "unstandardized",
                                .yield = "standard",
                                .input_name = "unstandardized"};
const RecipeNode kG4PreNorm{.name = "prenorm",
                            .component_kind = "norm.rms",
                            .params = kG4BareNormP,
                            .input = Link("standard")};
const std::array kG4ProjectP{P("in_channels", kWidth), P("out_channels", kOutWidth)};
const std::array kG4ProjectW{W("weight", "mm.input_projection.weight")};
const RecipeNode kG4Project{.name = "embeddings",
                            .component_kind = "projection.spatial",
                            .params = kG4ProjectP,
                            .weights = kG4ProjectW,
                            .input = Link("prenorm")};
const std::array kGemma4Steps{
    Node(kG4Input),
    Node(kG4Scaled),
    Node(kG4Patches),
    Node(kG4Position),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kG4BlocksRepeat},
    Node(kG4Pool),
    Node(kG4Root),
    RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kG4MaybeStandard},
    Node(kG4PreNorm),
    Node(kG4Project)};

// ------------------------------------------------------------ qwen3vl_merger
// Qwen3-VL's tower as Qwen3.5's checkpoints keep it (llama.cpp
// tools/mtmd/models/qwen3vl.cpp; HF Qwen3VLVisionModel): a dynamic geometry
// (each image fitted to its own grid of 32-pixel cells, 8 to 2304 merged
// tokens, bicubic, aspect kept on black; mtmd's set_limit_image_tokens
// allows 8 to 4096, but the GB10's attention products refuse past about
// 2,896 cells (an image's scores, patches^2 x heads, address past int32:
// GGML's mul_mat stride bound) and 2,304 (a 1536-pixel square, 4.8 s) is
// the largest measured to encode, docs/experiments/m35-p3b1-tower), the pixels normalized by the
// file's mean and std, 16x16 patches convolved by the two kernels of the temporal patch of 2 (an
// image's frame twice: one convolution by their sum) plus the bias, the learned 48 x 48 position
// table resized bilinearly with aligned corners, then `block_count` pre-LayerNorm blocks (a fused,
// biased Q/K/V projection; Q and K rotated by GGML's VISION rule at base 10000, each head's first
// quarter of pairs by the patch's row and the next by its column; full
// bidirectional attention at 1/sqrt(head); the biased output projection
// and the residual; LayerNorm, a biased GELU-tanh MLP, the residual), the
// post-LayerNorm, the 2x2 merge (each block's four patches' channels in
// raster order) and the merger's biased GELU-tanh projection and biased
// projection into the language model's width. Its image rows are causal in
// the language model (mtmd_decode_use_non_causal: false), and each image
// is placed by its merged grid (M-RoPE: the encoder's output's width and
// height). DeepStack layers' tensors are not read (refused as unread).
constexpr auto kSpatialMergeKey = Key("clip.vision.spatial_merge_size");
constexpr auto kTwo = I(2);
constexpr auto kQMerge = ex::First(kSpatialMergeKey, kTwo);
constexpr auto kQCell = E(K::kMultiply, kPatch, kQMerge);
constexpr auto kQCellPixels = E(K::kMultiply, kQCell, kQCell);
constexpr auto kQLeastCells = I(8);
constexpr auto kQMostCells = I(2304);  // measured (above); mtmd's is 4096
constexpr auto kQMinPixels = E(K::kMultiply, kQLeastCells, kQCellPixels);
constexpr auto kQMaxPixels = E(K::kMultiply, kQMostCells, kQCellPixels);
constexpr auto kQSixteen = I(16);
constexpr auto kQSide = E(K::kMultiply, kQSixteen, kQCell);
const RecipeValue kQBeginText{.literal = Utf8("<|vision_start|>")};
const RecipeValue kQEndText{.literal = Utf8("<|vision_end|>")};
const std::array kQInputP{P("width", kQSide),
                          P("height", kQSide),
                          P("mean_r", ex::At(kMean, 0)),
                          P("mean_g", ex::At(kMean, 1)),
                          P("mean_b", ex::At(kMean, 2)),
                          P("std_r", ex::At(kStd, 0)),
                          P("std_g", ex::At(kStd, 1)),
                          P("std_b", ex::At(kStd, 2)),
                          P("filter", S("bicubic")),
                          P("pad", S("ceil")),
                          P("pad_r", I(0)),
                          P("pad_g", I(0)),
                          P("pad_b", I(0)),
                          P("media_begin", kQBeginText),
                          P("media_end", kQEndText),
                          P("align", kQCell),
                          P("min_pixels", kQMinPixels),
                          P("max_pixels", kQMaxPixels),
                          P("span_layers", S("none"))};
const RecipeNode kQInput{
    .name = "input", .component_kind = "image.input", .params = kQInputP, .input = Input()};
const std::array kQPatchP{P("in_channels", kThree), P("out_channels", kWidth),
                          P("kernel", kPatch),      P("stride", kPatch),
                          P("padding", I(0)),       P("paired", B(true))};
const std::array kQPatchW{W("kernel", "v.patch_embd.weight"), W("bias", "v.patch_embd.bias"),
                          W("kernel2", "v.patch_embd.weight.1")};
const RecipeNode kQPatches{.name = "patches",
                           .component_kind = "conv.spatial",
                           .params = kQPatchP,
                           .weights = kQPatchW,
                           .input = Link("input")};
const std::array kQPositionP{P("channels", kWidth), P("positions", kPositions), P("side", kSide)};
const RecipeNode kQPosition{.name = "positioned",
                            .component_kind = "embedding.position",
                            .params = kQPositionP,
                            .weights = kPositionW,
                            .input = Link("patches")};
constexpr auto kQkvWidth = E(K::kMultiply, kThree, kWidth);
const std::array kQQkvP{P("in_channels", kWidth), P("out_channels", kQkvWidth), P("bias", B(true))};
const std::array kQQkvW{W("weight", "v.blk.{block}.attn_qkv.weight"),
                        W("bias", "v.blk.{block}.attn_qkv.bias")};
const std::array kQRopeP{P("heads", kHeads), P("base", R(10000.0)), P("layout", S("vision")),
                         P("qkv", B(true))};
const RecipeNode kQLn1 =
    LayerNode("ln1.{block}", "norm.layer", kLayerNormP, kLn1W, Link("stream.{block}"));
const RecipeNode kQQkv =
    LayerNode("qkv.{block}", "projection.spatial", kQQkvP, kQQkvW, Link("ln1.{block}"));
const RecipeNode kQRope =
    LayerNode("rotated.{block}", "rope.spatial", kQRopeP, kNoWeights, Link("qkv.{block}"));
const RecipeNode kQAttend{.name = "attended.{block}",
                          .component_kind = "attention.spatial",
                          .params = kHeadsP,
                          .input = Link("rotated.{block}")};
const RecipeNode kQO =
    LayerNode("o.{block}", "projection.spatial", kSquareP, kOW, Link("attended.{block}"));
const RecipeNode kQUp =
    LayerNode("up.{block}", "projection.spatial", kUpP, kUpW, Link("ln2.{block}"));
const std::array kQBlockSteps{Node(kQLn1), Node(kQQkv), Node(kQRope), Node(kQAttend), Node(kQO),
                              Node(kRes1), Node(kLn2),  Node(kQUp),   Node(kDown),    Node(kRes2)};
const RecipeRepeat kQBlocksRepeat{.index = "block",
                                  .count = kBlocks,
                                  .body = kQBlockSteps,
                                  .input = Link("positioned"),
                                  .input_name = "stream.{block}",
                                  .body_yield = "next.{block}",
                                  .yield = "blocks"};
const std::array kQMergeP{P("kernel", kQMerge)};
const RecipeNode kQMerged{
    .name = "merged", .component_kind = "merge.spatial", .params = kQMergeP, .input = Link("post")};
constexpr auto kQMergeArea = E(K::kMultiply, kQMerge, kQMerge);
constexpr auto kQMergedWidth = E(K::kMultiply, kQMergeArea, kWidth);
const std::array kQFc1P{P("in_channels", kQMergedWidth), P("out_channels", kQMergedWidth),
                        P("bias", B(true)), P("gelu", B(true))};
const std::array kQFc1W{W("weight", "mm.0.weight"), W("bias", "mm.0.bias")};
const RecipeNode kQFc1{.name = "fc1",
                       .component_kind = "projection.spatial",
                       .params = kQFc1P,
                       .weights = kQFc1W,
                       .input = Link("merged")};
const std::array kQFc2P{P("in_channels", kQMergedWidth), P("out_channels", kOutWidth),
                        P("bias", B(true))};
const std::array kQFc2W{W("weight", "mm.2.weight"), W("bias", "mm.2.bias")};
const RecipeNode kQFc2{.name = "embeddings",
                       .component_kind = "projection.spatial",
                       .params = kQFc2P,
                       .weights = kQFc2W,
                       .input = Link("fc1")};
const std::array kQwen3vlSteps{
    Node(kQInput),    Node(kQPatches),
    Node(kQPosition), RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kQBlocksRepeat},
    Node(kPost),      Node(kQMerged),
    Node(kQFc1),      Node(kQFc2)};

// ------------------------------------------------------------ pixtral
// Pixtral / Mistral Small 3.1 & 4 vision tower (llama.cpp
// tools/mtmd/models/pixtral.cpp): dynamic geometry (each side a multiple of
// patch_size * spatial_merge_size, 8 to 1024 merged cells, bicubic, aspect
// kept on black; warmup 16 x 16 cells = 448 x 448), bias-free 14x14 patch
// conv, pre-RMSNorm, 24 pre-RMSNorm blocks with interleaved normal 2-D RoPE
// (row first half, column second half with freq_scale = base^(-2/d)) and
// SwiGLU FFN, mm.input_norm RMSNorm, 2x2 unfold patch merger + linear,
// 2-layer GELU projector, and [IMG_BREAK] row separator tokens (causal in
// LLM, closed by [IMG_END] with no opening token).
constexpr auto kPixMerge = ex::First(kSpatialMergeKey, kOne);
constexpr auto kPixCell = E(K::kMultiply, kPatch, kPixMerge);
constexpr auto kPixCellPixels = E(K::kMultiply, kPixCell, kPixCell);
constexpr auto kPixLeastCells = I(8);
constexpr auto kPixMostCells = I(1024);
constexpr auto kPixMinPixels = E(K::kMultiply, kPixLeastCells, kPixCellPixels);
constexpr auto kPixMaxPixels = E(K::kMultiply, kPixMostCells, kPixCellPixels);
constexpr auto kPixSixteen = I(16);
constexpr auto kPixSide = E(K::kMultiply, kPixSixteen, kPixCell);
constexpr auto kPixCells = E(K::kDivideExact, kPixSide, kPixCell);
constexpr auto kPixCellGrid = E(K::kMultiply, kPixCells, kPixCells);
constexpr auto kPixOutRowsPlus = E(K::kAdd, kPixCellGrid, kPixCells);
constexpr auto kPixOutRows = E(K::kSubtract, kPixOutRowsPlus, kOne);
const RecipeValue kPixEndText{.literal = Utf8("[IMG_END]")};
const std::array kPixInputP{P("width", kPixSide),
                            P("height", kPixSide),
                            P("mean_r", ex::At(kMean, 0)),
                            P("mean_g", ex::At(kMean, 1)),
                            P("mean_b", ex::At(kMean, 2)),
                            P("std_r", ex::At(kStd, 0)),
                            P("std_g", ex::At(kStd, 1)),
                            P("std_b", ex::At(kStd, 2)),
                            P("filter", S("bicubic")),
                            P("pad", S("ceil")),
                            P("pad_r", I(0)),
                            P("pad_g", I(0)),
                            P("pad_b", I(0)),
                            P("media_end", kPixEndText),
                            P("align", kPixCell),
                            P("min_pixels", kPixMinPixels),
                            P("max_pixels", kPixMaxPixels),
                            P("span_layers", S("none"))};
const RecipeNode kPixInput{
    .name = "input", .component_kind = "image.input", .params = kPixInputP, .input = Input()};
const RecipeNode kPixPatches{.name = "patches",
                             .component_kind = "conv.spatial",
                             .params = kPatchP,
                             .weights = kG4PatchW,
                             .input = Link("input")};
const std::array kPixPreLnW{W("weight", "v.pre_ln.weight")};
const RecipeNode kPixPreLn{.name = "pre_ln",
                           .component_kind = "norm.rms",
                           .params = kG4NormP,
                           .weights = kPixPreLnW,
                           .input = Link("patches")};
const std::array kPixSquareP{P("in_channels", kWidth), P("out_channels", kWidth)};
const std::array kPixUpP{P("in_channels", kWidth), P("out_channels", kHidden)};
const std::array kPixDownP{P("in_channels", kHidden), P("out_channels", kWidth)};
const std::array kPixRopeP{P("heads", kHeads), P("base", R(10000.0)),
                           P("layout", S("axes_normal_yx")), P("interleave_freq", B(true))};
const std::array kPixGluP{P("activation", S("silu"))};
const RecipeNode kPixLn1 =
    LayerNode("ln1.{block}", "norm.rms", kG4NormP, kG4Ln1W, Link("stream.{block}"));
const RecipeNode kPixQ =
    LayerNode("q.{block}", "projection.spatial", kPixSquareP, kG4QW, Link("ln1.{block}"));
const RecipeNode kPixQRope =
    LayerNode("qr.{block}", "rope.spatial", kPixRopeP, kNoWeights, Link("q.{block}"));
const RecipeNode kPixK =
    LayerNode("k.{block}", "projection.spatial", kPixSquareP, kG4KW, Link("ln1.{block}"));
const RecipeNode kPixKRope =
    LayerNode("kr.{block}", "rope.spatial", kPixRopeP, kNoWeights, Link("k.{block}"));
const RecipeNode kPixV =
    LayerNode("v.{block}", "projection.spatial", kPixSquareP, kG4VW, Link("ln1.{block}"));
const RecipeNode kPixQkv{.name = "qkv.{block}",
                         .component_kind = "concat.spatial",
                         .params = kChannelsP,
                         .input = Link("qk.{block}"),
                         .auxiliary = Link("v.{block}"),
                         .has_auxiliary = true};
const RecipeNode kPixAttend{.name = "attended.{block}",
                            .component_kind = "attention.spatial",
                            .params = kHeadsP,
                            .input = Link("qkv.{block}")};
const RecipeNode kPixO =
    LayerNode("o.{block}", "projection.spatial", kPixSquareP, kG4OW, Link("attended.{block}"));
const RecipeNode kPixLn2 =
    LayerNode("ln2.{block}", "norm.rms", kG4NormP, kG4Ln2W, Link("res1.{block}"));
const RecipeNode kPixGate =
    LayerNode("gate.{block}", "projection.spatial", kPixUpP, kG4GateW, Link("ln2.{block}"));
const RecipeNode kPixUp =
    LayerNode("up.{block}", "projection.spatial", kPixUpP, kG4UpW, Link("ln2.{block}"));
const RecipeNode kPixGlu{.name = "glu.{block}",
                         .component_kind = "glu.spatial",
                         .params = kPixGluP,
                         .input = Link("gate.{block}"),
                         .auxiliary = Link("up.{block}"),
                         .has_auxiliary = true};
const RecipeNode kPixDown =
    LayerNode("down.{block}", "projection.spatial", kPixDownP, kG4DownW, Link("glu.{block}"));
const std::array kPixBlockSteps{
    Node(kPixLn1),  Node(kPixQ),   Node(kPixQRope),  Node(kPixK),    Node(kPixKRope), Node(kPixV),
    Node(kG4Qk),    Node(kPixQkv), Node(kPixAttend), Node(kPixO),    Node(kRes1),     Node(kPixLn2),
    Node(kPixGate), Node(kPixUp),  Node(kPixGlu),    Node(kPixDown), Node(kRes2)};
const RecipeRepeat kPixBlocksRepeat{.index = "block",
                                    .count = kBlocks,
                                    .body = kPixBlockSteps,
                                    .input = Link("pre_ln"),
                                    .input_name = "stream.{block}",
                                    .body_yield = "next.{block}",
                                    .yield = "blocks"};
const std::array kPixMmNormW{W("weight", "mm.input_norm.weight")};
const RecipeNode kPixMmNorm{.name = "mm_norm",
                            .component_kind = "norm.rms",
                            .params = kG4NormP,
                            .weights = kPixMmNormW,
                            .input = Link("blocks")};
const std::array kPixMergeP{P("kernel", kPixMerge), P("order", S("unfold"))};
const RecipeNode kPixMerged{.name = "merged",
                            .component_kind = "merge.spatial",
                            .params = kPixMergeP,
                            .input = Link("mm_norm")};
constexpr auto kPixMergeArea = E(K::kMultiply, kPixMerge, kPixMerge);
constexpr auto kPixMergedWidth = E(K::kMultiply, kPixMergeArea, kWidth);
const std::array kPixMergerP{P("in_channels", kPixMergedWidth), P("out_channels", kWidth)};
const std::array kPixMergerW{W("weight", "mm.patch_merger.weight")};
const RecipeNode kPixMerger{.name = "patch_merger",
                            .component_kind = "projection.spatial",
                            .params = kPixMergerP,
                            .weights = kPixMergerW,
                            .input = Link("merged")};
const std::array kPixFc1P{P("in_channels", kWidth), P("out_channels", kOutWidth),
                          P("gelu", B(true))};
const std::array kPixFc1W{W("weight", "mm.1.weight")};
const RecipeNode kPixFc1{.name = "fc1",
                         .component_kind = "projection.spatial",
                         .params = kPixFc1P,
                         .weights = kPixFc1W,
                         .input = Link("patch_merger")};
const std::array kPixFc2P{P("in_channels", kOutWidth), P("out_channels", kOutWidth)};
const std::array kPixFc2W{W("weight", "mm.2.weight")};
const RecipeNode kPixFc2{.name = "fc2",
                         .component_kind = "projection.spatial",
                         .params = kPixFc2P,
                         .weights = kPixFc2W,
                         .input = Link("fc1")};
const std::array kPixBreakP{P("channels", kOutWidth), P("mode", S("row_break"))};
const std::array kPixBreakW{W("token", "v.token_embd.img_break")};
const RecipeNode kPixBreak{.name = "embeddings",
                           .component_kind = "token.spatial",
                           .params = kPixBreakP,
                           .weights = kPixBreakW,
                           .input = Link("fc2")};
const std::array kPixtralSteps{
    Node(kPixInput),  Node(kPixPatches),
    Node(kPixPreLn),  RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kPixBlocksRepeat},
    Node(kPixMmNorm), Node(kPixMerged),
    Node(kPixMerger), Node(kPixFc1),
    Node(kPixFc2),    Node(kPixBreak)};

// ------------------------------------------------------------ llama4
// Llama 4 Scout vision tower (llama.cpp tools/mtmd/models/llama4.cpp):
// fixed 336x336 tiles (up to 3x3 tiles + overview via llava_uhd, bicubic,
// aspect kept on black), flat-kernel 14x14 patch conv, trailing CLS token
// (v.class_embd), learned 577-position table, pre-LayerNorm, 34 pre-LayerNorm
// blocks with normal 2-D RoPE (1-based (x+1, y+1) for patches, (0, 0) for
// CLS, base 10000) and biased GELU MLP, post-LayerNorm, CLS dropped, 2x2
// row-transposed pixel shuffle, 2-layer GELU adapter MLP and linear projector
// (causal in LLM, wrapped by <|image_start|> ... <|image_end|>).
constexpr auto kL4Merge = ex::First(kMergeKey, kTwo);
constexpr auto kL4MergedSide = E(K::kDivideExact, kSide, kL4Merge);
constexpr auto kL4Positions = E(K::kAdd, kPositions, kOne);
constexpr auto kL4MergeArea = E(K::kMultiply, kL4Merge, kL4Merge);
constexpr auto kL4MergedWidth = E(K::kMultiply, kL4MergeArea, kWidth);
constexpr auto kL4MlpHidden = ex::TensorDim("mm.model.mlp.1.weight", 0);
const RecipeValue kL4BeginText{.literal = Utf8("<|image_start|>")};
const RecipeValue kL4EndText{.literal = Utf8("<|image_end|>")};
const std::array kL4InputP{P("width", kImageSize),
                           P("height", kImageSize),
                           P("mean_r", ex::At(kMean, 0)),
                           P("mean_g", ex::At(kMean, 1)),
                           P("mean_b", ex::At(kMean, 2)),
                           P("std_r", ex::At(kStd, 0)),
                           P("std_g", ex::At(kStd, 1)),
                           P("std_b", ex::At(kStd, 2)),
                           P("filter", S("bicubic")),
                           P("pad", S("ceil")),
                           P("pad_r", I(0)),
                           P("pad_g", I(0)),
                           P("pad_b", I(0)),
                           P("media_begin", kL4BeginText),
                           P("media_end", kL4EndText),
                           P("span_layers", S("none")),
                           P("max_tiles_per_side", kThree)};
const RecipeNode kL4Input{
    .name = "input", .component_kind = "image.input", .params = kL4InputP, .input = Input()};
const std::array kL4PatchP{P("in_channels", kThree), P("out_channels", kWidth),
                           P("kernel", kPatch),      P("stride", kPatch),
                           P("padding", I(0)),       P("flat_kernel", B(true))};
const RecipeNode kL4Patches{.name = "patches",
                            .component_kind = "conv.spatial",
                            .params = kL4PatchP,
                            .weights = kG4PatchW,
                            .input = Link("input")};
const std::array kL4ClsP{P("channels", kWidth), P("mode", S("append"))};
const std::array kL4ClsW{W("token", "v.class_embd")};
const RecipeNode kL4Cls{.name = "with_cls",
                        .component_kind = "token.spatial",
                        .params = kL4ClsP,
                        .weights = kL4ClsW,
                        .input = Link("patches")};
const std::array kL4PositionP{P("channels", kWidth), P("positions", kL4Positions)};
const RecipeNode kL4Position{.name = "positioned",
                             .component_kind = "embedding.position",
                             .params = kL4PositionP,
                             .weights = kPositionW,
                             .input = Link("with_cls")};
const std::array kL4PreLnW{W("weight", "v.pre_ln.weight"), W("bias", "v.pre_ln.bias")};
const RecipeNode kL4PreLn{.name = "pre_ln",
                          .component_kind = "norm.layer",
                          .params = kLayerNormP,
                          .weights = kL4PreLnW,
                          .input = Link("positioned")};
const std::array kL4RopeP{P("heads", kHeads), P("base", R(10000.0)), P("layout", S("axes_normal")),
                          P("cls_grid", kSide)};
const RecipeNode kL4QRope =
    LayerNode("qr.{block}", "rope.spatial", kL4RopeP, kNoWeights, Link("q.{block}"));
const RecipeNode kL4KRope =
    LayerNode("kr.{block}", "rope.spatial", kL4RopeP, kNoWeights, Link("k.{block}"));
const RecipeNode kL4Qkv{.name = "qkv.{block}",
                        .component_kind = "concat.spatial",
                        .params = kChannelsP,
                        .input = Link("qk.{block}"),
                        .auxiliary = Link("v.{block}"),
                        .has_auxiliary = true};
const std::array kL4BlockSteps{Node(kLn1),     Node(kQ),    Node(kL4QRope), Node(kK),
                               Node(kL4KRope), Node(kV),    Node(kG4Qk),    Node(kL4Qkv),
                               Node(kAttend),  Node(kO),    Node(kRes1),    Node(kLn2),
                               Node(kUp),      Node(kDown), Node(kRes2)};
const RecipeRepeat kL4BlocksRepeat{.index = "block",
                                   .count = kBlocks,
                                   .body = kL4BlockSteps,
                                   .input = Link("pre_ln"),
                                   .input_name = "stream.{block}",
                                   .body_yield = "next.{block}",
                                   .yield = "blocks"};
const std::array kL4DropClsP{P("axis", kOne), P("start", I(0)), P("rows", kPositions)};
const RecipeNode kL4DropCls{.name = "no_cls",
                            .component_kind = "slice.spatial",
                            .params = kL4DropClsP,
                            .input = Link("post")};
const std::array kL4GridP{P("width", kSide), P("height", kSide)};
const RecipeNode kL4Grid{.name = "grid",
                         .component_kind = "reshape.spatial",
                         .params = kL4GridP,
                         .input = Link("no_cls")};
const std::array kL4ShuffleP{P("kernel", kL4Merge), P("order", S("row_transposed"))};
const RecipeNode kL4Shuffle{.name = "shuffled",
                            .component_kind = "merge.spatial",
                            .params = kL4ShuffleP,
                            .input = Link("grid")};
const std::array kL4Mlp1P{P("in_channels", kL4MergedWidth), P("out_channels", kL4MlpHidden),
                          P("gelu", B(true))};
const std::array kL4Mlp1W{W("weight", "mm.model.mlp.1.weight")};
const RecipeNode kL4Mlp1{.name = "mlp1",
                         .component_kind = "projection.spatial",
                         .params = kL4Mlp1P,
                         .weights = kL4Mlp1W,
                         .input = Link("shuffled")};
const std::array kL4Mlp2P{P("in_channels", kL4MlpHidden), P("out_channels", kL4MlpHidden),
                          P("gelu", B(true))};
const std::array kL4Mlp2W{W("weight", "mm.model.mlp.2.weight")};
const RecipeNode kL4Mlp2{.name = "mlp2",
                         .component_kind = "projection.spatial",
                         .params = kL4Mlp2P,
                         .weights = kL4Mlp2W,
                         .input = Link("mlp1")};
const std::array kL4ProjP{P("in_channels", kL4MlpHidden), P("out_channels", kOutWidth)};
const std::array kL4ProjW{W("weight", "mm.model.fc.weight")};
const RecipeNode kL4Proj{.name = "embeddings",
                         .component_kind = "projection.spatial",
                         .params = kL4ProjP,
                         .weights = kL4ProjW,
                         .input = Link("mlp2")};
const std::array kLlama4Steps{
    Node(kL4Input), Node(kL4Patches),
    Node(kL4Cls),   Node(kL4Position),
    Node(kL4PreLn), RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kL4BlocksRepeat},
    Node(kPost),    Node(kL4DropCls),
    Node(kL4Grid),  Node(kL4Shuffle),
    Node(kL4Mlp1),  Node(kL4Mlp2),
    Node(kL4Proj)};

// ------------------------------------------------------------ muse-glimmer-1.5
// Meta Muse Glimmer 1.5 ViT-G/14 mmproj (paired bias-free temporal patch=2,
// 32x32 learned pos table with half_pixel resize, 1-indexed axes_normal_yx
// RoPE, [W,W,W,G]*12+[W,G] window-32 / full attention, 2x2 merge, 3-linear
// gelu_erf projector mm.0/mm.1/mm.2).
constexpr auto kM15PosSide = I(32);
constexpr auto kM15Positions = I(1024);
constexpr auto kM15Window = I(32);
constexpr auto kM15Merge = ex::First(kSpatialMergeKey, kTwo);
constexpr auto kM15Align = E(K::kMultiply, kPatch, kM15Merge);
constexpr auto kM15DefaultSide = E(K::kMultiply, kM15PosSide, kPatch);
constexpr auto kM15OutSide = E(K::kDivideExact, kM15DefaultSide, kM15Align);
constexpr auto kM15MinPixels = E(K::kMultiply, kM15Align, kM15Align);
constexpr auto kM15MaxImageTokens = I(4096);
constexpr auto kM15MaxPixels = E(K::kMultiply, kM15MinPixels, kM15MaxImageTokens);
constexpr auto kM15MergeArea = E(K::kMultiply, kM15Merge, kM15Merge);
constexpr auto kM15MergedWidth = E(K::kMultiply, kM15MergeArea, kWidth);
constexpr auto kM15MlpHidden = ex::TensorDim("mm.0.weight", 0);
const RecipeValue kM15BeginText{.literal = Utf8("<|image_start|>")};
const RecipeValue kM15EndText{.literal = Utf8("<|image_end|>")};
const std::array kM15InputP{P("width", kM15DefaultSide),
                            P("height", kM15DefaultSide),
                            P("mean_r", ex::At(kMean, 0)),
                            P("mean_g", ex::At(kMean, 1)),
                            P("mean_b", ex::At(kMean, 2)),
                            P("std_r", ex::At(kStd, 0)),
                            P("std_g", ex::At(kStd, 1)),
                            P("std_b", ex::At(kStd, 2)),
                            P("filter", S("lanczos")),
                            P("pad", S("none")),
                            P("pad_r", I(0)),
                            P("pad_g", I(0)),
                            P("pad_b", I(0)),
                            P("media_begin", kM15BeginText),
                            P("media_end", kM15EndText),
                            P("align", kM15Align),
                            P("min_pixels", kM15MinPixels),
                            P("max_pixels", kM15MaxPixels),
                            P("span_layers", S("none")),
                            P("video_frames", I(600)),
                            P("video_cells", I(256)),
                            P("video_text", S("seconds")),
                            P("video_fps", R(2.0)),
                            P("video_temporal_patch", kTwo),
                            P("video_compression_ratio", kFour)};
const RecipeNode kM15Input{
    .name = "input", .component_kind = "image.input", .params = kM15InputP, .input = Input()};
const std::array kM15PatchP{P("in_channels", kThree), P("out_channels", kWidth),
                            P("kernel", kPatch),      P("stride", kPatch),
                            P("padding", I(0)),       P("paired", B(true))};
const std::array kM15PatchW{W("kernel", "v.patch_embd.weight"),
                            W("kernel2", "v.patch_embd.weight.1")};
const RecipeNode kM15Patches{.name = "patches",
                             .component_kind = "conv.spatial",
                             .params = kM15PatchP,
                             .weights = kM15PatchW,
                             .input = Link("input")};
const std::array kM15PosP{P("channels", kWidth),    P("positions", kM15Positions),
                          P("side", kM15PosSide),   P("corners", S("half_pixel")),
                          P("padding", S("zeros")), P("swap_hw", B(true))};
const RecipeNode kM15Position{.name = "positioned",
                              .component_kind = "embedding.position",
                              .params = kM15PosP,
                              .weights = kPositionW,
                              .input = Link("patches")};
const RecipeNode kM15PreLn{.name = "pre_ln",
                           .component_kind = "norm.layer",
                           .params = kLayerNormP,
                           .weights = kL4PreLnW,
                           .input = Link("positioned")};
const std::array kM15RopeP{P("heads", kHeads), P("base", R(10000.0)), P("layout", S("axes_normal")),
                           P("qkv", B(true)), P("one_indexed", B(true))};
const RecipeNode kM15Rope =
    LayerNode("rope.{block}", "rope.spatial", kM15RopeP, kNoWeights, Link("qkv.{block}"));
const std::array kM15WinP{P("heads", kHeads), P("window", kM15Window)};
const RecipeNode kM15WinAttend =
    LayerNode("win_att.{block}", "window.spatial", kM15WinP, kNoWeights, Link("rope_in.{block}"));
const RecipeNode kM15FullAttend = LayerNode("full_att.{block}", "attention.spatial", kHeadsP,
                                            kNoWeights, Link("rope_in.{block}"));
const std::array kM15WinSteps{Node(kM15WinAttend)};
const std::array kM15FullSteps{Node(kM15FullAttend)};
constexpr auto kM15BlockMod4 = E(K::kModulo, kBlock, kFour);
constexpr auto kM15IsMod3 = E(K::kEqual, kM15BlockMod4, kThree);
constexpr auto kM15LastBlock = E(K::kSubtract, kBlocks, kOne);
constexpr auto kM15IsLast = E(K::kEqual, kBlock, kM15LastBlock);
constexpr auto kM15IsFull = E(K::kOr, kM15IsMod3, kM15IsLast);
const RecipeIf kM15AttendBranch{.condition = kM15IsFull,
                                .then_steps = kM15FullSteps,
                                .else_steps = kM15WinSteps,
                                .input = Link("rope.{block}"),
                                .then_yield = "full_att.{block}",
                                .else_yield = "win_att.{block}",
                                .yield = "attended.{block}",
                                .input_name = "rope_in.{block}"};
const std::array kM15UpP{P("in_channels", kWidth), P("out_channels", kHidden), P("bias", B(true))};
const std::array kM15GeluErfP{P("activation", S("gelu_erf"))};
const RecipeNode kM15Up =
    LayerNode("up.{block}", "projection.spatial", kM15UpP, kUpW, Link("ln2.{block}"));
const RecipeNode kM15Gelu = LayerNode("gelu.{block}", "activation.elementwise", kM15GeluErfP,
                                      kNoWeights, Link("up.{block}"));
const RecipeNode kM15Down =
    LayerNode("down.{block}", "projection.spatial", kDownP, kDownW, Link("gelu.{block}"));
const RecipeNode kM15Res2{.name = "next.{block}",
                          .component_kind = "residual.spatial",
                          .input = Link("down.{block}"),
                          .auxiliary = Link("res1.{block}"),
                          .has_auxiliary = true};
const std::array kM15BlockSteps{
    Node(kLn1),     Node(kQ),
    Node(kK),       Node(kV),
    Node(kQk),      Node(kL4Qkv),
    Node(kM15Rope), RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kM15AttendBranch},
    Node(kO),       Node(kRes1),
    Node(kLn2),     Node(kM15Up),
    Node(kM15Gelu), Node(kM15Down),
    Node(kM15Res2)};
const RecipeRepeat kM15BlocksRepeat{.index = "block",
                                    .count = kBlocks,
                                    .body = kM15BlockSteps,
                                    .input = Link("pre_ln"),
                                    .input_name = "stream.{block}",
                                    .body_yield = "next.{block}",
                                    .yield = "blocks"};
const std::array kM15MergeP{P("kernel", kM15Merge), P("order", S("unfold"))};
const RecipeNode kM15Merged{.name = "merged",
                            .component_kind = "merge.spatial",
                            .params = kM15MergeP,
                            .input = Link("post")};
const std::array kM15Mm0P{P("in_channels", kM15MergedWidth), P("out_channels", kM15MlpHidden)};
const std::array kM15Mm0W{W("weight", "mm.0.weight")};
const RecipeNode kM15Mm0{.name = "mm0",
                         .component_kind = "projection.spatial",
                         .params = kM15Mm0P,
                         .weights = kM15Mm0W,
                         .input = Link("merged")};
const RecipeNode kM15Gelu0{.name = "mm0_gelu",
                           .component_kind = "activation.elementwise",
                           .params = kM15GeluErfP,
                           .input = Link("mm0")};
const std::array kM15Mm1P{P("in_channels", kM15MlpHidden), P("out_channels", kM15MlpHidden)};
const std::array kM15Mm1W{W("weight", "mm.1.weight")};
const RecipeNode kM15Mm1{.name = "mm1",
                         .component_kind = "projection.spatial",
                         .params = kM15Mm1P,
                         .weights = kM15Mm1W,
                         .input = Link("mm0_gelu")};
const RecipeNode kM15Gelu1{.name = "mm1_gelu",
                           .component_kind = "activation.elementwise",
                           .params = kM15GeluErfP,
                           .input = Link("mm1")};
const std::array kM15Mm2P{P("in_channels", kM15MlpHidden), P("out_channels", kOutWidth)};
const std::array kM15Mm2W{W("weight", "mm.2.weight")};
const RecipeNode kM15Mm2{.name = "projected",
                         .component_kind = "projection.spatial",
                         .params = kM15Mm2P,
                         .weights = kM15Mm2W,
                         .input = Link("mm1_gelu")};
const std::array kM15EmbNormP{P("channels", kOutWidth), P("eps", R(1e-5)), P("scaled", B(false))};
const RecipeNode kM15EmbNorm{.name = "embeddings",
                             .component_kind = "norm.rms",
                             .params = kM15EmbNormP,
                             .weights = kNoWeights,
                             .input = Link("projected")};
const std::array kM15Steps{
    Node(kM15Input),
    Node(kM15Patches),
    Node(kM15Position),
    Node(kM15PreLn),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kM15BlocksRepeat},
    Node(kPost),
    Node(kM15Merged),
    Node(kM15Mm0),
    Node(kM15Gelu0),
    Node(kM15Mm1),
    Node(kM15Gelu1),
    Node(kM15Mm2),
    Node(kM15EmbNorm)};

const RecipeIf kByMuse15{.condition = kIsMuse15,
                         .then_steps = kM15Steps,
                         .else_steps = kGemma4Steps,
                         .input = Input(),
                         .then_yield = "embeddings",
                         .else_yield = "embeddings",
                         .yield = "muse15_or_g4",
                         .input_name = "m15_g4_image"};
const std::array kMuse15OrG4Steps{RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByMuse15}};
const RecipeIf kByLlama4{.condition = kIsLlama4,
                         .then_steps = kLlama4Steps,
                         .else_steps = kMuse15OrG4Steps,
                         .input = Input(),
                         .then_yield = "embeddings",
                         .else_yield = "muse15_or_g4",
                         .yield = "llama4_or_g4",
                         .input_name = "l4_g4_image"};
const std::array kLlama4OrG4Steps{RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByLlama4}};
const RecipeIf kByPixtral{.condition = kIsPixtral,
                          .then_steps = kPixtralSteps,
                          .else_steps = kLlama4OrG4Steps,
                          .input = Input(),
                          .then_yield = "embeddings",
                          .else_yield = "llama4_or_g4",
                          .yield = "pix_or_rest",
                          .input_name = "pix_image"};
const std::array kPixOrRestSteps{RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByPixtral}};
const RecipeIf kByOtherProjector{.condition = kIsQwen3vl,
                                 .then_steps = kQwen3vlSteps,
                                 .else_steps = kPixOrRestSteps,
                                 .input = Input(),
                                 .then_yield = "embeddings",
                                 .else_yield = "pix_or_rest",
                                 .yield = "other",
                                 // (The outer branch names "image".)
                                 .input_name = "other_image"};
const std::array kOtherSteps{
    RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByOtherProjector}};

// DeepSeek-V4.1 uses the fused QKV path and separate SwiGLU matrices.
// The final spatial rows include the three learned token types.
constexpr std::array<std::string_view, 6> kOtherDs{"gemma3",  "gemma4v", "qwen3vl_merger",
                                                   "pixtral", "llama4",  "muse-glimmer-1.5"};
constexpr Expr kMatchDs{.kind = K::kMatchText,
                        .literal = true,
                        .name = "deepseek41v",
                        .left = &kProjector,
                        .names = kOtherDs};
constexpr auto kIsDs = ex::First(kMatchDs, kFalse);
constexpr auto kDsCell = E(K::kMultiply, kPatch, kMerge);
constexpr auto kDsArea = E(K::kMultiply, kDsCell, kDsCell);
constexpr auto kDsBudget = I(1024);
constexpr auto kDsPixels = E(K::kMultiply, kDsArea, kDsBudget);
constexpr auto kDsGroup = E(K::kMultiply, kMerge, kMerge);
constexpr auto kDsChannels = E(K::kMultiply, kDsGroup, kWidth);
constexpr auto kDsLine = E(K::kAdd, kMerged, kOne);
constexpr auto kDsGrid = E(K::kMultiply, kDsLine, kMerged);
constexpr auto kDsRows = E(K::kAdd, kDsGrid, kTwo);
const RecipeValue kDsMarker{.literal = Utf8("<｜deepseek_image｜>")};
const std::array kDsInputP{
    P("width", kImageSize),        P("height", kImageSize),
    P("mean_r", ex::At(kMean, 0)), P("mean_g", ex::At(kMean, 1)),
    P("mean_b", ex::At(kMean, 2)), P("std_r", ex::At(kStd, 0)),
    P("std_g", ex::At(kStd, 1)),   P("std_b", ex::At(kStd, 2)),
    P("filter", S("bicubic")),     P("pad", S("none")),
    P("align", kDsCell),           P("min_pixels", Key("clip.vision.image_min_pixels")),
    P("max_pixels", kDsPixels),    P("row_end_merge", kMerge),
    P("span_layers", S("none")),   P("on_demand_encoder", B(true)),
    P("media_begin", kDsMarker),   P("media_end", kDsMarker)};
const RecipeNode kDsInput{
    .name = "input", .component_kind = "image.input", .params = kDsInputP, .input = Input()};
const std::array kDsBody{Node(kPixLn1), Node(kQQkv),   Node(kQRope),   Node(kQAttend),
                         Node(kQO),     Node(kRes1),   Node(kPixLn2),  Node(kPixGate),
                         Node(kPixUp),  Node(kPixGlu), Node(kPixDown), Node(kRes2)};
const RecipeRepeat kDsRepeat{.index = "block",
                             .count = kBlocks,
                             .body = kDsBody,
                             .input = Link("patches"),
                             .input_name = "stream.{block}",
                             .body_yield = "next.{block}",
                             .yield = "blocks"};
const std::array kDsNormW{W("weight", "v.post_ln.weight")};
const RecipeNode kDsNorm{.name = "post",
                         .component_kind = "norm.rms",
                         .params = kG4NormP,
                         .weights = kDsNormW,
                         .input = Link("blocks")};
const std::array kDsMergeP{P("kernel", kMerge), P("order", S("unfold"))};
const RecipeNode kDsMerge{.name = "merged",
                          .component_kind = "merge.spatial",
                          .params = kDsMergeP,
                          .input = Link("post")};
const std::array kDsFc1P{P("in_channels", kDsChannels), P("out_channels", kOutWidth),
                         P("bias", B(true))};
const std::array kDsFc1W{W("weight", "mm.1.weight"), W("bias", "mm.1.bias")};
const RecipeNode kDsFc1{.name = "fc1",
                        .component_kind = "projection.spatial",
                        .params = kDsFc1P,
                        .weights = kDsFc1W,
                        .input = Link("merged")};
const std::array kDsActP{P("activation", S("gelu_erf"))};
const RecipeNode kDsAct{.name = "act",
                        .component_kind = "activation.elementwise",
                        .params = kDsActP,
                        .input = Link("fc1")};
const std::array kDsFc2P{P("in_channels", kOutWidth), P("out_channels", kOutWidth),
                         P("bias", B(true))};
const std::array kDsFc2W{W("weight", "mm.2.weight"), W("bias", "mm.2.bias")};
const RecipeNode kDsFc2{.name = "fc2",
                        .component_kind = "projection.spatial",
                        .params = kDsFc2P,
                        .weights = kDsFc2W,
                        .input = Link("act")};
const std::array kDsBreakP{P("channels", kOutWidth), P("mode", S("row_end"))};
const std::array kDsBreakW{W("token", "v.image_newline")};
const RecipeNode kDsBreak{.name = "lines",
                          .component_kind = "token.spatial",
                          .params = kDsBreakP,
                          .weights = kDsBreakW,
                          .input = Link("fc2")};
const std::array kDsStartP{P("channels", kOutWidth), P("mode", S("prepend"))};
const std::array kDsStartW{W("token", "v.token_embd.img_start")};
const RecipeNode kDsStart{.name = "start",
                          .component_kind = "token.spatial",
                          .params = kDsStartP,
                          .weights = kDsStartW,
                          .input = Link("lines")};
const std::array kDsEndP{P("channels", kOutWidth), P("mode", S("append"))};
const std::array kDsEndW{W("token", "v.token_embd.img_end")};
const RecipeNode kDsEnd{.name = "embeddings",
                        .component_kind = "token.spatial",
                        .params = kDsEndP,
                        .weights = kDsEndW,
                        .input = Link("start")};
const std::array kDsSteps{Node(kDsInput),
                          Node(kPatches),
                          RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kDsRepeat},
                          Node(kDsNorm),
                          Node(kDsMerge),
                          Node(kDsFc1),
                          Node(kDsAct),
                          Node(kDsFc2),
                          Node(kDsBreak),
                          Node(kDsStart),
                          Node(kDsEnd)};
const RecipeIf kByProjector{.condition = kIsGemma3,
                            .then_steps = kGemma3Steps,
                            // gemma4v, qwen3vl_merger, pixtral or llama4
                            // (kMatchGemma3 refuses the rest).
                            .else_steps = kOtherSteps,
                            .input = Input(),
                            .then_yield = "embeddings",
                            .else_yield = "other",
                            .yield = "tower",
                            .input_name = "image"};
const std::array kOtherTowers{RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByProjector}};
const RecipeIf kByDs{.condition = kIsDs,
                     .then_steps = kDsSteps,
                     .else_steps = kOtherTowers,
                     .input = Input(),
                     .then_yield = "embeddings",
                     .else_yield = "tower",
                     .yield = "encoder",
                     .input_name = "pixels"};
const std::array kSteps{RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByDs}};
// The image's pixels as rows (image.input), the stage's stream three
// channels wide (a request edge's input takes the stream's width); a
// dynamic geometry's (gemma4v, qwen3vl_merger, pixtral) are its planes,
// the first geometry's here.
constexpr auto kPixels = E(K::kMultiply, kImageSize, kImageSize);
constexpr auto kIsFixed = E(K::kOr, kIsGemma3, kIsLlama4);
constexpr auto kG4Cells = E(K::kDivideExact, kG4Side, kG4Cell);
constexpr auto kQCells = E(K::kDivideExact, kQSide, kQCell);
constexpr auto kDynamicSideQvG4 = ex::Select(kIsQwen3vl, kQSide, kG4Side);
constexpr auto kDynamicSideNonPix = ex::Select(kIsMuse15, kM15DefaultSide, kDynamicSideQvG4);
constexpr auto kDynamicSide = ex::Select(kIsPixtral, kPixSide, kDynamicSideNonPix);
constexpr auto kDynamicCellsQvG4 = ex::Select(kIsQwen3vl, kQCells, kG4Cells);
constexpr auto kDynamicCells = ex::Select(kIsMuse15, kM15OutSide, kDynamicCellsQvG4);
constexpr auto kPrimaryWidth = ex::Select(kIsFixed, kOne, kDynamicSide);
constexpr auto kPrimaryHeight = ex::Select(kIsFixed, kPixels, kDynamicSide);
constexpr auto kFixedOutputSide = ex::Select(kIsLlama4, kL4MergedSide, kMerged);
constexpr auto kNonPixOutputSide = ex::Select(kIsFixed, kFixedOutputSide, kDynamicCells);
constexpr auto kOutputWidth = ex::Select(kIsPixtral, kOne, kNonPixOutputSide);
constexpr auto kOutputHeight = ex::Select(kIsPixtral, kPixOutRows, kNonPixOutputSide);
const RecipeSpatialOperand kPrimary{
    .shape = {.width = ex::Select(kIsDs, kImageSize, kPrimaryWidth),
              .height = ex::Select(kIsDs, kImageSize, kPrimaryHeight),
              .channels = kThree,
              .images = kOne}};
const std::array kOutputs{RecipeSpatialShape{.width = ex::Select(kIsDs, kOne, kOutputWidth),
                                             .height = ex::Select(kIsDs, kDsRows, kOutputHeight),
                                             .channels = kOutWidth,
                                             .images = kOne}};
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
    AuxiliaryNamespace{"clip.use_silu",
                       "the MLP's activation, fixed to SwiGLU by the projector's topology"},
    AuxiliaryNamespace{"clip.vision.image_size",
                       "gemma4v/pixtral: converter placeholder; the geometry is each image's own"},
    AuxiliaryNamespace{"clip.has_audio_encoder", "the audio tower is another component"},
    AuxiliaryNamespace{"clip.audio.", "the audio tower is another component"},
    AuxiliaryNamespace{"clip.vision.is_deepstack_layers",
                       "qwen3vl_merger: a DeepStack layer's tensors (v.deepstack.*) are never "
                       "read, so a tower with one is refused as unread"},
};

// An audio tower beside the vision tower (Gemma 4 E2B/E4B: gemma4a's `a.`
// blocks and its `mm.a.` projection) is another component's
// (audio_conformer.cc, `--component audio`), left out here, as that mapping
// leaves this tower out. The lists are mapping-wide: any clip projector's
// mmproj with an audio tower beside it imports its vision tower alone.
constexpr std::array<std::string_view, 2> kIgnoredPrefixes{"a.", "mm.a."};

const Mapping kMapping{.architecture = "clip",
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "vision",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

// ------------------------------------------------------------ native qwen3vl_merger
// Shared native HF Safetensors (BF16/FP8/NVFP4), MLX (`vision_tower.*` with
// channels-last 5D patch conv), and EXL3 (`model.visual.*` with split EXL3
// q_proj/k_proj/v_proj) mappings for the `qwen3vl_merger` vision tower without
// DeepStack (Qwen4-35B-A3B `qwen4_moe` / `qwen4_moe_vision`, Qwen3.5 `qwen3_5`
// / `qwen3_5_moe`).
constexpr std::array<std::string_view, 2> kNativeQwen3VlContainers{"safetensors", "mlx"};
constexpr std::array<std::string_view, 1> kTrellisQwen3VlContainers{"exl3"};
constexpr std::array<std::string_view, 4> kQwen3VlSourceArchitectures{
    "qwen4_moe", "qwen4_moe_vision", "qwen3_5", "qwen3_5_moe"};

constexpr auto kNWidth = Key("vision_config.hidden_size");
constexpr auto kNHidden = Key("vision_config.intermediate_size");
constexpr auto kNBlocks = Key("vision_config.depth");
constexpr auto kNHeads = Key("vision_config.num_heads");
constexpr auto kNInChannelsKey = Key("vision_config.in_channels");
constexpr auto kNInChansKey = Key("vision_config.in_chans");
constexpr auto kNChannelsFallback = ex::First(kNInChansKey, kThree);
constexpr auto kNChannels = ex::First(kNInChannelsKey, kNChannelsFallback);
constexpr auto kNPatch = Key("vision_config.patch_size");
constexpr auto kNTemporalPatch = Key("vision_config.temporal_patch_size");
constexpr auto kNMergeKey = Key("vision_config.spatial_merge_size");
constexpr auto kNMerge = ex::First(kNMergeKey, kTwo);
constexpr auto kNPositions = Key("vision_config.num_position_embeddings");
constexpr auto kNPosSideReal = U(K::kSqrt, kNPositions);
constexpr auto kNPosSide = E(K::kProduct, kNPosSideReal, kOne);
constexpr auto kNOutWidth = Key("vision_config.out_hidden_size");
constexpr auto kNEpsReal = R(1e-6);
constexpr auto kNEps = U(K::kFloat32, kNEpsReal);

constexpr auto kNCell = E(K::kMultiply, kNPatch, kNMerge);
constexpr auto kNCellPixels = E(K::kMultiply, kNCell, kNCell);
constexpr auto kNZero = I(0);
constexpr auto kNLeastCells = I(64);
constexpr auto kNMostCells = I(16384);
constexpr auto kNDefaultMinPixels = E(K::kMultiply, kNLeastCells, kNCellPixels);
constexpr auto kNDefaultMaxPixels = E(K::kMultiply, kNMostCells, kNCellPixels);
constexpr auto kNProcShortestEdge = Key("preprocessor_config.size.shortest_edge");
constexpr auto kNProcMinPixels = Key("preprocessor_config.min_pixels");
constexpr auto kNMinPixelsFallback = ex::First(kNProcMinPixels, kNDefaultMinPixels);
constexpr auto kNMinPixels = ex::First(kNProcShortestEdge, kNMinPixelsFallback);
constexpr auto kNProcLongestEdge = Key("preprocessor_config.size.longest_edge");
constexpr auto kNProcMaxPixels = Key("preprocessor_config.max_pixels");
constexpr auto kNMaxPixelsFallback = ex::First(kNProcMaxPixels, kNDefaultMaxPixels);
constexpr auto kNMaxPixels = ex::First(kNProcLongestEdge, kNMaxPixelsFallback);
// Derive the initial square grid side from [min_pixels, max_pixels] so checkpoints
// with tighter max_pixels (e.g. longest_edge = 65536 -> 8x8 cells = 256x256) pass
// image.input validation while official Qwen4 [65536, 16777216] stays 16x16 = 512x512.
constexpr auto kNMinCellsReal = E(K::kRealDivide, kNMinPixels, kNCellPixels);
constexpr auto kNMinSideReal = U(K::kSqrt, kNMinCellsReal);
constexpr auto kNMinSideCells = U(K::kCeil, kNMinSideReal);
constexpr auto kNMinExceedsDefault = E(K::kLess, kQSixteen, kNMinSideCells);
constexpr auto kNTargetSideCells = ex::Select(kNMinExceedsDefault, kNMinSideCells, kQSixteen);
constexpr auto kNHasMaxPixels = E(K::kLess, kNZero, kNMaxPixels);
constexpr auto kNMaxCells = E(K::kDivideFloor, kNMaxPixels, kNCellPixels);
constexpr auto kNMaxSideReal = U(K::kSqrt, kNMaxCells);
constexpr auto kNMaxSideCells = U(K::kFloor, kNMaxSideReal);
constexpr auto kNMaxBelowTarget = E(K::kLess, kNMaxSideCells, kNTargetSideCells);
constexpr auto kNClampedToMax = ex::Select(kNMaxBelowTarget, kNMaxSideCells, kNTargetSideCells);
constexpr auto kNCappedSideCells = ex::Select(kNHasMaxPixels, kNClampedToMax, kNTargetSideCells);
constexpr auto kNBelowOneCell = E(K::kLess, kNCappedSideCells, kOne);
constexpr auto kNSideCells = ex::Select(kNBelowOneCell, kOne, kNCappedSideCells);
constexpr auto kNSide = E(K::kMultiply, kNSideCells, kNCell);
constexpr auto kNOutSide = E(K::kDivideExact, kNSide, kNCell);
constexpr auto kNQkvWidth = E(K::kMultiply, kThree, kNWidth);
constexpr auto kNMergeArea = E(K::kMultiply, kNMerge, kNMerge);
constexpr auto kNMergedWidth = E(K::kMultiply, kNMergeArea, kNWidth);

const std::array kNInputP{P("width", kNSide),
                          P("height", kNSide),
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
                          P("media_begin", kQBeginText),
                          P("media_end", kQEndText),
                          P("align", kNCell),
                          P("min_pixels", kNMinPixels),
                          P("max_pixels", kNMaxPixels),
                          P("span_layers", S("none"))};
const RecipeNode kNInput{
    .name = "input", .component_kind = "image.input", .params = kNInputP, .input = Input()};

const std::array kNPatchP{P("in_channels", kNChannels), P("out_channels", kNWidth),
                          P("kernel", kNPatch),         P("stride", kNPatch),
                          P("padding", I(0)),           P("temporal_kernel", kNTemporalPatch),
                          P("temporal_sum", B(true))};
const std::array kNMlxPatchP{P("in_channels", kNChannels), P("out_channels", kNWidth),
                             P("kernel", kNPatch),         P("stride", kNPatch),
                             P("padding", I(0)),           P("temporal_kernel", kNTemporalPatch),
                             P("temporal_sum", B(true)),   P("channel_last", B(true))};
const std::array kNPosP{P("channels", kNWidth), P("positions", kNPositions), P("side", kNPosSide)};
const std::array kNLnP{P("width", kNWidth), P("eps", kNEps), P("planes", B(true))};
const std::array kNSquareP{P("in_channels", kNWidth), P("out_channels", kNWidth),
                           P("bias", B(true))};
const std::array kNQkvP{P("in_channels", kNWidth), P("out_channels", kNQkvWidth),
                        P("bias", B(true))};
const std::array kNRopeP{P("heads", kNHeads), P("base", R(10000.0)), P("layout", S("vision")),
                         P("qkv", B(true))};
const std::array kNAttnP{P("heads", kNHeads)};
const std::array kNFc1P{P("in_channels", kNWidth), P("out_channels", kNHidden), P("bias", B(true)),
                        P("gelu", B(true))};
const std::array kNFc2P{P("in_channels", kNHidden), P("out_channels", kNWidth), P("bias", B(true))};
const std::array kNMergeP{P("kernel", kNMerge)};
const std::array kNMergerFc1P{P("in_channels", kNMergedWidth), P("out_channels", kNMergedWidth),
                              P("bias", B(true))};
const std::array kNGeluErfP{P("activation", S("gelu_erf"))};
const std::array kNMergerFc2P{P("in_channels", kNMergedWidth), P("out_channels", kNOutWidth),
                              P("bias", B(true))};

// Shared `model.visual.*` Safetensors branch (BF16 / FP8 / NVFP4).
const std::array kSfPatchW{W("kernel", "model.visual.patch_embed.proj.weight"),
                           W("bias", "model.visual.patch_embed.proj.bias")};
const std::array kSfPosW{W("table", "model.visual.pos_embed.weight")};
const std::array kSfLn1W{W("weight", "model.visual.blocks.{block}.norm1.weight"),
                         W("bias", "model.visual.blocks.{block}.norm1.bias")};
const std::array kSfLn2W{W("weight", "model.visual.blocks.{block}.norm2.weight"),
                         W("bias", "model.visual.blocks.{block}.norm2.bias")};
const std::array kSfQkvW{W("weight", "model.visual.blocks.{block}.attn.qkv.weight"),
                         W("bias", "model.visual.blocks.{block}.attn.qkv.bias")};
const std::array kSfProjW{W("weight", "model.visual.blocks.{block}.attn.proj.weight"),
                          W("bias", "model.visual.blocks.{block}.attn.proj.bias")};
const std::array kSfFc1W{W("weight", "model.visual.blocks.{block}.mlp.linear_fc1.weight"),
                         W("bias", "model.visual.blocks.{block}.mlp.linear_fc1.bias")};
const std::array kSfFc2W{W("weight", "model.visual.blocks.{block}.mlp.linear_fc2.weight"),
                         W("bias", "model.visual.blocks.{block}.mlp.linear_fc2.bias")};
const std::array kSfMergerLnW{W("weight", "model.visual.merger.norm.weight"),
                              W("bias", "model.visual.merger.norm.bias")};
const std::array kSfMergerFc1W{W("weight", "model.visual.merger.linear_fc1.weight"),
                               W("bias", "model.visual.merger.linear_fc1.bias")};
const std::array kSfMergerFc2W{W("weight", "model.visual.merger.linear_fc2.weight"),
                               W("bias", "model.visual.merger.linear_fc2.bias")};

const RecipeNode kSfPatches{.name = "patches",
                            .component_kind = "conv.spatial",
                            .params = kNPatchP,
                            .weights = kSfPatchW,
                            .input = Link("image")};
const RecipeNode kSfPosition{.name = "positioned",
                             .component_kind = "embedding.position",
                             .params = kNPosP,
                             .weights = kSfPosW,
                             .input = Link("patches")};
const RecipeNode kSfLn1 =
    LayerNode("ln1.{block}", "norm.layer", kNLnP, kSfLn1W, Link("stream.{block}"));
const RecipeNode kSfQkv =
    LayerNode("qkv.{block}", "projection.spatial", kNQkvP, kSfQkvW, Link("ln1.{block}"));
const RecipeNode kNRope =
    LayerNode("rotated.{block}", "rope.spatial", kNRopeP, kNoWeights, Link("qkv.{block}"));
const RecipeNode kNAttend{.name = "attended.{block}",
                          .component_kind = "attention.spatial",
                          .params = kNAttnP,
                          .input = Link("rotated.{block}")};
const RecipeNode kSfProj =
    LayerNode("o.{block}", "projection.spatial", kNSquareP, kSfProjW, Link("attended.{block}"));
const RecipeNode kSfLn2 =
    LayerNode("ln2.{block}", "norm.layer", kNLnP, kSfLn2W, Link("res1.{block}"));
const RecipeNode kSfFc1 =
    LayerNode("up.{block}", "projection.spatial", kNFc1P, kSfFc1W, Link("ln2.{block}"));
const RecipeNode kSfFc2 =
    LayerNode("down.{block}", "projection.spatial", kNFc2P, kSfFc2W, Link("up.{block}"));
const std::array kSfBlockSteps{Node(kSfLn1),  Node(kSfQkv), Node(kNRope), Node(kNAttend),
                               Node(kSfProj), Node(kRes1),  Node(kSfLn2), Node(kSfFc1),
                               Node(kSfFc2),  Node(kRes2)};
const RecipeRepeat kSfBlocksRepeat{.index = "block",
                                   .count = kNBlocks,
                                   .body = kSfBlockSteps,
                                   .input = Link("positioned"),
                                   .input_name = "stream.{block}",
                                   .body_yield = "next.{block}",
                                   .yield = "blocks"};
const RecipeNode kSfMergerLn{.name = "post",
                             .component_kind = "norm.layer",
                             .params = kNLnP,
                             .weights = kSfMergerLnW,
                             .input = Link("blocks")};
const RecipeNode kNMerged{
    .name = "merged", .component_kind = "merge.spatial", .params = kNMergeP, .input = Link("post")};
const RecipeNode kSfMergerFc1{.name = "fc1",
                              .component_kind = "projection.spatial",
                              .params = kNMergerFc1P,
                              .weights = kSfMergerFc1W,
                              .input = Link("merged")};
const RecipeNode kNMergerAct{.name = "fc1_act",
                             .component_kind = "activation.elementwise",
                             .params = kNGeluErfP,
                             .input = Link("fc1")};
const RecipeNode kSfMergerFc2{.name = "embeddings",
                              .component_kind = "projection.spatial",
                              .params = kNMergerFc2P,
                              .weights = kSfMergerFc2W,
                              .input = Link("fc1_act")};
const std::array kSfSteps{Node(kSfPatches),
                          Node(kSfPosition),
                          RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kSfBlocksRepeat},
                          Node(kSfMergerLn),
                          Node(kNMerged),
                          Node(kSfMergerFc1),
                          Node(kNMergerAct),
                          Node(kSfMergerFc2)};

// Shared `vision_tower.*` MLX branch (channels-last 5D patch conv).
const std::array kMlxPatchW{W("kernel", "vision_tower.patch_embed.proj.weight"),
                            W("bias", "vision_tower.patch_embed.proj.bias")};
const std::array kMlxPosW{W("table", "vision_tower.pos_embed.weight")};
const std::array kMlxLn1W{W("weight", "vision_tower.blocks.{block}.norm1.weight"),
                          W("bias", "vision_tower.blocks.{block}.norm1.bias")};
const std::array kMlxLn2W{W("weight", "vision_tower.blocks.{block}.norm2.weight"),
                          W("bias", "vision_tower.blocks.{block}.norm2.bias")};
const std::array kMlxQkvW{W("weight", "vision_tower.blocks.{block}.attn.qkv.weight"),
                          W("bias", "vision_tower.blocks.{block}.attn.qkv.bias")};
const std::array kMlxProjW{W("weight", "vision_tower.blocks.{block}.attn.proj.weight"),
                           W("bias", "vision_tower.blocks.{block}.attn.proj.bias")};
const std::array kMlxFc1W{W("weight", "vision_tower.blocks.{block}.mlp.linear_fc1.weight"),
                          W("bias", "vision_tower.blocks.{block}.mlp.linear_fc1.bias")};
const std::array kMlxFc2W{W("weight", "vision_tower.blocks.{block}.mlp.linear_fc2.weight"),
                          W("bias", "vision_tower.blocks.{block}.mlp.linear_fc2.bias")};
const std::array kMlxMergerLnW{W("weight", "vision_tower.merger.norm.weight"),
                               W("bias", "vision_tower.merger.norm.bias")};
const std::array kMlxMergerFc1W{W("weight", "vision_tower.merger.linear_fc1.weight"),
                                W("bias", "vision_tower.merger.linear_fc1.bias")};
const std::array kMlxMergerFc2W{W("weight", "vision_tower.merger.linear_fc2.weight"),
                                W("bias", "vision_tower.merger.linear_fc2.bias")};

const RecipeNode kMlxPatches{.name = "patches",
                             .component_kind = "conv.spatial",
                             .params = kNMlxPatchP,
                             .weights = kMlxPatchW,
                             .input = Link("image")};
const RecipeNode kMlxPosition{.name = "positioned",
                              .component_kind = "embedding.position",
                              .params = kNPosP,
                              .weights = kMlxPosW,
                              .input = Link("patches")};
const RecipeNode kMlxLn1 =
    LayerNode("ln1.{block}", "norm.layer", kNLnP, kMlxLn1W, Link("stream.{block}"));
const RecipeNode kMlxQkv =
    LayerNode("qkv.{block}", "projection.spatial", kNQkvP, kMlxQkvW, Link("ln1.{block}"));
const RecipeNode kMlxProj =
    LayerNode("o.{block}", "projection.spatial", kNSquareP, kMlxProjW, Link("attended.{block}"));
const RecipeNode kMlxLn2 =
    LayerNode("ln2.{block}", "norm.layer", kNLnP, kMlxLn2W, Link("res1.{block}"));
const RecipeNode kMlxFc1 =
    LayerNode("up.{block}", "projection.spatial", kNFc1P, kMlxFc1W, Link("ln2.{block}"));
const RecipeNode kMlxFc2 =
    LayerNode("down.{block}", "projection.spatial", kNFc2P, kMlxFc2W, Link("up.{block}"));
const std::array kMlxBlockSteps{Node(kMlxLn1),  Node(kMlxQkv), Node(kNRope),  Node(kNAttend),
                                Node(kMlxProj), Node(kRes1),   Node(kMlxLn2), Node(kMlxFc1),
                                Node(kMlxFc2),  Node(kRes2)};
const RecipeRepeat kMlxBlocksRepeat{.index = "block",
                                    .count = kNBlocks,
                                    .body = kMlxBlockSteps,
                                    .input = Link("positioned"),
                                    .input_name = "stream.{block}",
                                    .body_yield = "next.{block}",
                                    .yield = "blocks"};
const RecipeNode kMlxMergerLn{.name = "post",
                              .component_kind = "norm.layer",
                              .params = kNLnP,
                              .weights = kMlxMergerLnW,
                              .input = Link("blocks")};
const RecipeNode kMlxMergerFc1{.name = "fc1",
                               .component_kind = "projection.spatial",
                               .params = kNMergerFc1P,
                               .weights = kMlxMergerFc1W,
                               .input = Link("merged")};
const RecipeNode kMlxMergerFc2{.name = "embeddings",
                               .component_kind = "projection.spatial",
                               .params = kNMergerFc2P,
                               .weights = kMlxMergerFc2W,
                               .input = Link("fc1_act")};
const std::array kMlxSteps{
    Node(kMlxPatches),
    Node(kMlxPosition),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kMlxBlocksRepeat},
    Node(kMlxMergerLn),
    Node(kNMerged),
    Node(kMlxMergerFc1),
    Node(kNMergerAct),
    Node(kMlxMergerFc2)};

constexpr Expr kIsMlxVisionTower{.kind = K::kTensorPresent,
                                 .name = "vision_tower.pos_embed.weight"};
const RecipeIf kByNativePrefix{.condition = kIsMlxVisionTower,
                               .then_steps = kMlxSteps,
                               .else_steps = kSfSteps,
                               .input = Link("input"),
                               .then_yield = "embeddings",
                               .else_yield = "embeddings",
                               .yield = "tower",
                               .input_name = "image"};
const std::array kNativeQwen3VlSteps{
    Node(kNInput), RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByNativePrefix}};

// Shared trellis-quantized `model.visual.*` recipe (split q_proj/k_proj/v_proj + .trellis linears).
const std::array kTrellisQW{W("weight", "model.visual.blocks.{block}.attn.q_proj.trellis"),
                            W("bias", "model.visual.blocks.{block}.attn.q_proj.bias")};
const std::array kTrellisKW{W("weight", "model.visual.blocks.{block}.attn.k_proj.trellis"),
                            W("bias", "model.visual.blocks.{block}.attn.k_proj.bias")};
const std::array kTrellisVW{W("weight", "model.visual.blocks.{block}.attn.v_proj.trellis"),
                            W("bias", "model.visual.blocks.{block}.attn.v_proj.bias")};
const std::array kTrellisProjW{W("weight", "model.visual.blocks.{block}.attn.proj.trellis"),
                               W("bias", "model.visual.blocks.{block}.attn.proj.bias")};
const std::array kTrellisFc1W{W("weight", "model.visual.blocks.{block}.mlp.linear_fc1.trellis"),
                              W("bias", "model.visual.blocks.{block}.mlp.linear_fc1.bias")};
const std::array kTrellisFc2W{W("weight", "model.visual.blocks.{block}.mlp.linear_fc2.trellis"),
                              W("bias", "model.visual.blocks.{block}.mlp.linear_fc2.bias")};
const std::array kTrellisMergerFc1W{W("weight", "model.visual.merger.linear_fc1.trellis"),
                                    W("bias", "model.visual.merger.linear_fc1.bias")};
const std::array kTrellisMergerFc2W{W("weight", "model.visual.merger.linear_fc2.trellis"),
                                    W("bias", "model.visual.merger.linear_fc2.bias")};

const RecipeNode kTrellisPatches{.name = "patches",
                                 .component_kind = "conv.spatial",
                                 .params = kNPatchP,
                                 .weights = kSfPatchW,
                                 .input = Link("input")};
const RecipeNode kTrellisQ =
    LayerNode("q.{block}", "projection.spatial", kNSquareP, kTrellisQW, Link("ln1.{block}"));
const RecipeNode kTrellisK =
    LayerNode("k.{block}", "projection.spatial", kNSquareP, kTrellisKW, Link("ln1.{block}"));
const RecipeNode kTrellisV =
    LayerNode("v.{block}", "projection.spatial", kNSquareP, kTrellisVW, Link("ln1.{block}"));
const RecipeNode kTrellisProj = LayerNode("o.{block}", "projection.spatial", kNSquareP,
                                          kTrellisProjW, Link("attended.{block}"));
constexpr auto kTrellisHidden = ex::TensorDim("model.visual.blocks.0.mlp.linear_fc1.bias", 0);
const std::array kTrellisFc1P{P("in_channels", kNWidth), P("out_channels", kTrellisHidden),
                              P("bias", B(true)), P("gelu", B(true))};
const std::array kTrellisFc2P{P("in_channels", kTrellisHidden), P("out_channels", kNWidth),
                              P("bias", B(true))};
const RecipeNode kTrellisFc1 =
    LayerNode("up.{block}", "projection.spatial", kTrellisFc1P, kTrellisFc1W, Link("ln2.{block}"));
const RecipeNode kTrellisFc2 =
    LayerNode("down.{block}", "projection.spatial", kTrellisFc2P, kTrellisFc2W, Link("up.{block}"));
const std::array kTrellisBlockSteps{
    Node(kSfLn1), Node(kTrellisQ),   Node(kTrellisK),   Node(kTrellisV),    Node(kQk),
    Node(kQkv),   Node(kNRope),      Node(kNAttend),    Node(kTrellisProj), Node(kRes1),
    Node(kSfLn2), Node(kTrellisFc1), Node(kTrellisFc2), Node(kRes2)};
const RecipeRepeat kTrellisBlocksRepeat{.index = "block",
                                        .count = kNBlocks,
                                        .body = kTrellisBlockSteps,
                                        .input = Link("positioned"),
                                        .input_name = "stream.{block}",
                                        .body_yield = "next.{block}",
                                        .yield = "blocks"};
const RecipeNode kTrellisMergerFc1{.name = "fc1",
                                   .component_kind = "projection.spatial",
                                   .params = kNMergerFc1P,
                                   .weights = kTrellisMergerFc1W,
                                   .input = Link("merged")};
const RecipeNode kTrellisMergerFc2{.name = "embeddings",
                                   .component_kind = "projection.spatial",
                                   .params = kNMergerFc2P,
                                   .weights = kTrellisMergerFc2W,
                                   .input = Link("fc1_act")};
const std::array kTrellisQwen3VlSteps{
    Node(kNInput),
    Node(kTrellisPatches),
    Node(kSfPosition),
    RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kTrellisBlocksRepeat},
    Node(kSfMergerLn),
    Node(kNMerged),
    Node(kTrellisMergerFc1),
    Node(kNMergerAct),
    Node(kTrellisMergerFc2)};

const RecipeSpatialOperand kNPrimary{
    .shape = {.width = kNSide, .height = kNSide, .channels = kNChannels, .images = kOne}};
const std::array kNOutputs{RecipeSpatialShape{
    .width = kNOutSide, .height = kNOutSide, .channels = kNOutWidth, .images = kOne}};
constexpr std::array kNChecks{
    RecipeCheck{.key = "vision_config.hidden_act",
                .kind = RecipeCheck::Kind::kString,
                .text = "gelu_pytorch_tanh"},
    RecipeCheck{.key = "vision_config.deepstack_visual_indexes",
                .kind = RecipeCheck::Kind::kInts,
                .optional = true},
};
const StageRecipe kNativeQwen3VlRecipe{.name = "vision",
                                       .role = StageRole::kEncoder,
                                       .artifact = 0,
                                       .stream_width = kNChannels,
                                       .primary_input = kNPrimary,
                                       .steps = kNativeQwen3VlSteps,
                                       .expected_outputs = kNOutputs,
                                       .checks = kNChecks};
const StageRecipe kTrellisQwen3VlRecipe{.name = "vision",
                                        .role = StageRole::kEncoder,
                                        .artifact = 0,
                                        .stream_width = kNChannels,
                                        .primary_input = kNPrimary,
                                        .steps = kTrellisQwen3VlSteps,
                                        .expected_outputs = kNOutputs,
                                        .checks = kNChecks};

constexpr std::array kNativeQwen3VlAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"image_token_id", "vision image placeholder token id"},
    AuxiliaryNamespace{"video_token_id", "vision video placeholder token id"},
    AuxiliaryNamespace{"vision_start_token_id", "vision span start token id"},
    AuxiliaryNamespace{"vision_end_token_id", "vision span end token id"},
    AuxiliaryNamespace{"language_model_only", "text-only export flag"},
    AuxiliaryNamespace{"tie_word_embeddings", "language model embedding tie flag"},
    AuxiliaryNamespace{"transformers_version", "transformers library provenance"},
    AuxiliaryNamespace{"text_config.", "the language model is another stage"},
    AuxiliaryNamespace{"quantization_config.", "checkpoint quantization metadata"},
    AuxiliaryNamespace{"quantization.", "checkpoint quantization metadata"},
    AuxiliaryNamespace{"vision_config.model_type", "vision encoder family identifier"},
    AuxiliaryNamespace{"vision_config.hidden_act", "gelu_pytorch_tanh bound by recipe"},
    AuxiliaryNamespace{"vision_config.initializer_range", "training weight init"},
    AuxiliaryNamespace{"vision_config.deepstack_visual_indexes",
                       "checked empty by recipe; DeepStack tensors are refused as unread"},
    AuxiliaryNamespace{"vision_config.in_chans", "duplicated in in_channels"},
    AuxiliaryNamespace{"vision_config.spatial_patch_size", "duplicated in patch_size"},
    AuxiliaryNamespace{"vision_config.tokens_per_second", "video rate"},
};
constexpr std::array kTrellisQwen3VlAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"dtype", "checkpoint nominal dtype"},
    AuxiliaryNamespace{"eos_token_id", "tokenizer eos token id"},
    AuxiliaryNamespace{"image_token_id", "vision image placeholder token id"},
    AuxiliaryNamespace{"video_token_id", "vision video placeholder token id"},
    AuxiliaryNamespace{"vision_start_token_id", "vision span start token id"},
    AuxiliaryNamespace{"vision_end_token_id", "vision span end token id"},
    AuxiliaryNamespace{"language_model_only", "text-only export flag"},
    AuxiliaryNamespace{"tie_word_embeddings", "language model embedding tie flag"},
    AuxiliaryNamespace{"transformers_version", "transformers library provenance"},
    AuxiliaryNamespace{"text_config.", "the language model is another stage"},
    AuxiliaryNamespace{"quantization_config.", "checkpoint quantization metadata"},
    AuxiliaryNamespace{"quantization.", "checkpoint quantization metadata"},
    AuxiliaryNamespace{"vision_config.model_type", "vision encoder family identifier"},
    AuxiliaryNamespace{"vision_config.hidden_act", "gelu_pytorch_tanh bound by recipe"},
    AuxiliaryNamespace{"vision_config.initializer_range", "training weight init"},
    AuxiliaryNamespace{"vision_config.intermediate_size",
                       "nominal MLP hidden width; linear_fc1.bias states trellis-padded width"},
    AuxiliaryNamespace{"vision_config.deepstack_visual_indexes",
                       "checked empty by recipe; DeepStack tensors are refused as unread"},
    AuxiliaryNamespace{"vision_config.in_chans", "duplicated in in_channels"},
    AuxiliaryNamespace{"vision_config.spatial_patch_size", "duplicated in patch_size"},
    AuxiliaryNamespace{"vision_config.tokens_per_second", "video rate"},
};
constexpr std::array<std::string_view, 4> kNativeQwen3VlIgnoredPrefixes{
    "lm_head.", "language_model.", "model.language_model.", "mtp."};
constexpr std::array<std::string_view, 2> kTrellisQwen3VlIgnoredTensors{
    "model.visual.blocks.{layer}.attn.qkv.weight", "model.visual.blocks.{layer}.attn.qkv.bias"};

const Mapping kNativeQwen3VlMapping{.architecture = "qwen3vl_merger",
                                    .source_architectures = kQwen3VlSourceArchitectures,
                                    .version = 1,
                                    .pipeline = PipelineKind::kImage,
                                    .role = StageRole::kEncoder,
                                    .stage = "vision",
                                    .stage_recipe = &kNativeQwen3VlRecipe,
                                    .containers = kNativeQwen3VlContainers,
                                    .auxiliary = kNativeQwen3VlAuxiliary,
                                    .ignored_tensor_prefixes = kNativeQwen3VlIgnoredPrefixes};
const Mapping kTrellisQwen3VlMapping{.architecture = "qwen3vl_merger",
                                     .source_architectures = kQwen3VlSourceArchitectures,
                                     .version = 1,
                                     .pipeline = PipelineKind::kImage,
                                     .role = StageRole::kEncoder,
                                     .stage = "vision",
                                     .stage_recipe = &kTrellisQwen3VlRecipe,
                                     .containers = kTrellisQwen3VlContainers,
                                     .auxiliary = kTrellisQwen3VlAuxiliary,
                                     .ignored_tensors = kTrellisQwen3VlIgnoredTensors,
                                     .ignored_tensor_prefixes = kNativeQwen3VlIgnoredPrefixes};

// Qwen2.5-VL uses axial RoPE on the original grid. Windowing after rotation
// avoids reordering patches and undoing the permutation at the merger.
// Defaults omitted by Transformers' differential config serialization.
namespace qwen25 {
constexpr auto kPatchKey = Key("vision_config.patch_size");
constexpr auto kPatchDefault = I(14);
constexpr auto kPatch = ex::First(kPatchKey, kPatchDefault);
constexpr auto kTemporalKey = Key("vision_config.temporal_patch_size");
constexpr auto kTemporalDefault = I(2);
constexpr auto kTemporal = ex::First(kTemporalKey, kTemporalDefault);
constexpr auto kHeadsKey = Key("vision_config.num_heads");
constexpr auto kHeadsDefault = I(16);
constexpr auto kHeads = ex::First(kHeadsKey, kHeadsDefault);
constexpr auto kDepthKey = Key("vision_config.depth");
constexpr auto kDepthDefault = I(32);
constexpr auto kDepth = ex::First(kDepthKey, kDepthDefault);
constexpr auto kHiddenKey = Key("vision_config.intermediate_size");
constexpr auto kHiddenDefault = I(3420);
constexpr auto kHidden = ex::First(kHiddenKey, kHiddenDefault);
constexpr auto kWindowKey = Key("vision_config.window_size");
constexpr auto kWindowDefault = I(112);
constexpr auto kWindow = ex::First(kWindowKey, kWindowDefault);

constexpr auto kCell = E(K::kMultiply, kPatch, kNMerge);
constexpr auto kWindowPatches = E(K::kDivideExact, kWindow, kPatch);
constexpr auto kGrid = E(K::kMultiply, kCell, kQSixteen);
const std::array kInputParams{P("width", kGrid),
                              P("height", kGrid),
                              P("mean_r", Key("preprocessor_config.image_mean.0")),
                              P("mean_g", Key("preprocessor_config.image_mean.1")),
                              P("mean_b", Key("preprocessor_config.image_mean.2")),
                              P("std_r", Key("preprocessor_config.image_std.0")),
                              P("std_g", Key("preprocessor_config.image_std.1")),
                              P("std_b", Key("preprocessor_config.image_std.2")),
                              P("filter", S("bicubic")),
                              P("pad", S("ceil")),
                              P("pad_r", I(0)),
                              P("pad_g", I(0)),
                              P("pad_b", I(0)),
                              P("media_begin", kQBeginText),
                              P("media_end", kQEndText),
                              P("align", kCell),
                              P("min_pixels", kNProcMinPixels),
                              P("max_pixels", kNProcMaxPixels),
                              P("span_layers", S("none"))};
const RecipeNode kInput{
    .name = "input", .component_kind = "image.input", .params = kInputParams, .input = Input()};
const std::array kPatchParams{P("in_channels", kNChannels), P("out_channels", kNWidth),
                              P("kernel", kPatch),          P("stride", kPatch),
                              P("padding", I(0)),           P("temporal_kernel", kTemporal),
                              P("temporal_sum", B(true))};
const std::array kPatchWeights{W("kernel", "visual.patch_embed.proj.weight")};
const RecipeNode kConv{.name = "patches",
                       .component_kind = "conv.spatial",
                       .params = kPatchParams,
                       .weights = kPatchWeights,
                       .input = Link("input")};
const std::array kNormParams{P("channels", kNWidth), P("eps", kNEps)};
const std::array kUpParams{P("in_channels", kNWidth), P("out_channels", kHidden),
                           P("bias", B(true))};
const std::array kDownParams{P("in_channels", kHidden), P("out_channels", kNWidth),
                             P("bias", B(true))};
const std::array kLn1Weights{W("weight", "visual.blocks.{block}.norm1.weight")};
const RecipeNode kLn1 =
    LayerNode("ln1.{block}", "norm.rms", kNormParams, kLn1Weights, Link("stream.{block}"));
const std::array kQkvWeights{W("weight", "visual.blocks.{block}.attn.qkv.weight"),
                             W("bias", "visual.blocks.{block}.attn.qkv.bias")};
const RecipeNode kQkv =
    LayerNode("qkv.{block}", "projection.spatial", kNQkvP, kQkvWeights, Link("ln1.{block}"));
const std::array kProjWeights{W("weight", "visual.blocks.{block}.attn.proj.weight"),
                              W("bias", "visual.blocks.{block}.attn.proj.bias")};
const RecipeNode kProj =
    LayerNode("o.{block}", "projection.spatial", kNSquareP, kProjWeights, Link("attended.{block}"));
const std::array kLn2Weights{W("weight", "visual.blocks.{block}.norm2.weight")};
const RecipeNode kLn2 =
    LayerNode("ln2.{block}", "norm.rms", kNormParams, kLn2Weights, Link("res1.{block}"));
const std::array kGateWeights{W("weight", "visual.blocks.{block}.mlp.gate_proj.weight"),
                              W("bias", "visual.blocks.{block}.mlp.gate_proj.bias")};
const RecipeNode kGate =
    LayerNode("gate.{block}", "projection.spatial", kUpParams, kGateWeights, Link("ln2.{block}"));
const std::array kUpWeights{W("weight", "visual.blocks.{block}.mlp.up_proj.weight"),
                            W("bias", "visual.blocks.{block}.mlp.up_proj.bias")};
const RecipeNode kUp =
    LayerNode("up.{block}", "projection.spatial", kUpParams, kUpWeights, Link("ln2.{block}"));
const std::array kDownWeights{W("weight", "visual.blocks.{block}.mlp.down_proj.weight"),
                              W("bias", "visual.blocks.{block}.mlp.down_proj.bias")};
const RecipeNode kDown =
    LayerNode("down.{block}", "projection.spatial", kDownParams, kDownWeights, Link("glu.{block}"));

const std::array kRotateParams{P("heads", kHeads), P("base", R(10000.0)), P("layout", S("vision")),
                               P("qkv", B(true))};
const RecipeNode kRotate =
    LayerNode("rope.{block}", "rope.spatial", kRotateParams, kNoWeights, Link("qkv.{block}"));
const std::array kLocalParams{P("heads", kHeads), P("window", kWindowPatches)};
const std::array kGlobalParams{P("heads", kHeads)};
const RecipeNode kLocal =
    LayerNode("local.{block}", "window.spatial", kLocalParams, kNoWeights, Link("rotated.{block}"));
const RecipeNode kGlobal = LayerNode("global.{block}", "attention.spatial", kGlobalParams,
                                     kNoWeights, Link("rotated.{block}"));
const std::array kLocalSteps{Node(kLocal)};
const std::array kGlobalSteps{Node(kGlobal)};
constexpr auto kPeriod = I(8);
constexpr auto kOrdinal = E(K::kAdd, kBlock, kOne);
constexpr auto kPhase = E(K::kModulo, kOrdinal, kPeriod);
const RecipeIf kSelect{.condition = E(K::kEqual, kPhase, kNZero),
                       .then_steps = kGlobalSteps,
                       .else_steps = kLocalSteps,
                       .input = Link("rope.{block}"),
                       .then_yield = "global.{block}",
                       .else_yield = "local.{block}",
                       .yield = "attended.{block}",
                       .input_name = "rotated.{block}"};
const std::array kBody{Node(kLn1),    Node(kQkv),
                       Node(kRotate), RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kSelect},
                       Node(kProj),   Node(kRes1),
                       Node(kLn2),    Node(kGate),
                       Node(kUp),     Node(kPixGlu),
                       Node(kDown),   Node(kRes2)};
const RecipeRepeat kRepeat{.index = "block",
                           .count = kDepth,
                           .body = kBody,
                           .input = Link("patches"),
                           .input_name = "stream.{block}",
                           .body_yield = "next.{block}",
                           .yield = "blocks"};
const std::array kPostWeights{W("weight", "visual.merger.ln_q.weight")};
const RecipeNode kPost{.name = "post",
                       .component_kind = "norm.rms",
                       .params = kNormParams,
                       .weights = kPostWeights,
                       .input = Link("blocks")};
const std::array kFirstWeights{W("weight", "visual.merger.mlp.0.weight"),
                               W("bias", "visual.merger.mlp.0.bias")};
const std::array kLastWeights{W("weight", "visual.merger.mlp.2.weight"),
                              W("bias", "visual.merger.mlp.2.bias")};
const RecipeNode kFirst{.name = "fc1",
                        .component_kind = "projection.spatial",
                        .params = kNMergerFc1P,
                        .weights = kFirstWeights,
                        .input = Link("merged")};
const RecipeNode kLast{.name = "embeddings",
                       .component_kind = "projection.spatial",
                       .params = kNMergerFc2P,
                       .weights = kLastWeights,
                       .input = Link("fc1_act")};
const std::array kSteps{Node(kInput),
                        Node(kConv),
                        RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kRepeat},
                        Node(kPost),
                        Node(kNMerged),
                        Node(kFirst),
                        Node(kNMergerAct),
                        Node(kLast)};
constexpr std::array<std::int64_t, 4> kFull{7, 15, 23, 31};
constexpr std::array kChecks{
    RecipeCheck{.key = "vision_config.fullatt_block_indexes",
                .kind = RecipeCheck::Kind::kInts,
                .ints = kFull},
    RecipeCheck{
        .key = "vision_config.hidden_act", .kind = RecipeCheck::Kind::kString, .text = "silu"}};
const std::array kOutputs{RecipeSpatialShape{
    .width = kQSixteen, .height = kQSixteen, .channels = kNOutWidth, .images = kOne}};
const StageRecipe kRecipe{.name = "vision",
                          .role = StageRole::kEncoder,
                          .stream_width = kNChannels,
                          .primary_input = {.shape = {.width = kGrid,
                                                      .height = kGrid,
                                                      .channels = kNChannels,
                                                      .images = kOne}},
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kChecks};
constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 3> kIgnored{"model.", "custom_text_proj.", "lm_head."};
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"attention_dropout", "language stage"},
    AuxiliaryNamespace{"bos_token_id", "language stage"},
    AuxiliaryNamespace{"eos_token_id", "language stage"},
    AuxiliaryNamespace{"hidden_act", "language stage"},
    AuxiliaryNamespace{"hidden_size", "language stage"},
    AuxiliaryNamespace{"image_token_id", "language stage"},
    AuxiliaryNamespace{"initializer_range", "language stage"},
    AuxiliaryNamespace{"intermediate_size", "language stage"},
    AuxiliaryNamespace{"max_position_embeddings", "language stage"},
    AuxiliaryNamespace{"max_window_layers", "language stage"},
    AuxiliaryNamespace{"num_attention_heads", "language stage"},
    AuxiliaryNamespace{"num_hidden_layers", "language stage"},
    AuxiliaryNamespace{"num_key_value_heads", "language stage"},
    AuxiliaryNamespace{"rms_norm_eps", "language stage"},
    AuxiliaryNamespace{"rope_scaling.", "language stage"},
    AuxiliaryNamespace{"rope_theta", "language stage"},
    AuxiliaryNamespace{"sliding_window", "language stage"},
    AuxiliaryNamespace{"tie_word_embeddings", "language stage"},
    AuxiliaryNamespace{"use_cache", "language stage"},
    AuxiliaryNamespace{"use_sliding_window", "language stage"},
    AuxiliaryNamespace{"video_token_id", "language stage"},
    AuxiliaryNamespace{"vision_end_token_id", "language stage"},
    AuxiliaryNamespace{"vision_start_token_id", "language stage"},
    AuxiliaryNamespace{"vision_token_id", "language stage"},
    AuxiliaryNamespace{"vocab_size", "language stage"},
    AuxiliaryNamespace{"vision_config.model_type", "vision family"},
    AuxiliaryNamespace{"vision_config.tokens_per_second", "video frame rate"},
    AuxiliaryNamespace{"vision_config.spatial_patch_size", "alias for patch size"},
    AuxiliaryNamespace{"vision_config.torch_dtype", "nominal dtype"},
    AuxiliaryNamespace{"vision_config.initializer_range", "training initialization"},
    AuxiliaryNamespace{"architectures", "model provenance"},
    AuxiliaryNamespace{"preprocessor_config.", "processor metadata"}};
constexpr std::array<std::string_view, 1> kSources{"qwen2_5_vl"};
const Mapping kMapping{.architecture = "qwen2_5_vl_vision",
                       .source_architectures = kSources,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "vision",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensor_prefixes = kIgnored};
}  // namespace qwen25

// Standalone SigLIP has a learned attention pooling head. Projecting the
// probe and patches together keeps the checkpoint's packed QKV intact.
namespace siglip {
constexpr auto kWidthKey = Key("vision_config.hidden_size");
constexpr auto kWidthFromTensor = ex::TensorDim("vision_model.post_layernorm.weight", 0);
constexpr auto kWidth = ex::First(kWidthKey, kWidthFromTensor);
constexpr auto kHiddenKey = Key("vision_config.intermediate_size");
constexpr auto kHiddenFromTensor = ex::TensorDim("vision_model.head.mlp.fc1.bias", 0);
constexpr auto kHidden = ex::First(kHiddenKey, kHiddenFromTensor);
constexpr auto kPatch = Key("vision_config.patch_size");
constexpr auto kProcessorWidth = Key("preprocessor_config.size.width");
constexpr auto kProcessorHeight = Key("preprocessor_config.size.height");
constexpr auto kImageSizeKey = Key("vision_config.image_size");
constexpr auto kSide = ex::First(kImageSizeKey, kProcessorWidth);
constexpr auto kSameWidth = E(K::kEqual, kSide, kProcessorWidth);
constexpr auto kSameHeight = E(K::kEqual, kSide, kProcessorHeight);
constexpr auto kMatchingSize = E(K::kAnd, kSameWidth, kSameHeight);
// A mismatched processor cannot supply the square patch lattice.
constexpr auto kInputSide = ex::Select(kMatchingSize, kSide, kNZero);
constexpr auto kGrid = E(K::kDivideFloor, kSide, kPatch);
constexpr auto kPositions = E(K::kMultiply, kGrid, kGrid);
constexpr auto kPixels = E(K::kMultiply, kSide, kSide);
constexpr auto kHeadsKey = Key("vision_config.num_attention_heads");
constexpr auto kDepthKey = Key("vision_config.num_hidden_layers");
constexpr auto kDefaultHeads = I(12);
constexpr auto kDefaultDepth = I(12);
constexpr auto kHeads = ex::First(kHeadsKey, kDefaultHeads);
constexpr auto kDepth = ex::First(kDepthKey, kDefaultDepth);
constexpr auto kTriple = E(K::kMultiply, kThree, kWidth);
const std::array kImageParams{P("width", kInputSide),
                              P("height", kInputSide),
                              P("mean_r", Key("preprocessor_config.image_mean.0")),
                              P("mean_g", Key("preprocessor_config.image_mean.1")),
                              P("mean_b", Key("preprocessor_config.image_mean.2")),
                              P("std_r", Key("preprocessor_config.image_std.0")),
                              P("std_g", Key("preprocessor_config.image_std.1")),
                              P("std_b", Key("preprocessor_config.image_std.2")),
                              P("filter", S("bicubic")),
                              P("pad", S("none")),
                              P("pad_r", I(0)),
                              P("pad_g", I(0)),
                              P("pad_b", I(0))};
const std::array kPatchParams{P("in_channels", kThree), P("out_channels", kWidth),
                              P("kernel", kPatch), P("stride", kPatch), P("padding", I(0))};
const std::array kPosParams{P("channels", kWidth), P("positions", kPositions)};
constexpr auto kNormEpsKey = Key("vision_config.layer_norm_eps");
constexpr auto kNormEpsReal = ex::First(kNormEpsKey, kNEpsReal);
constexpr auto kNormEps = U(K::kFloat32, kNormEpsReal);
const std::array kNormParams{P("width", kWidth), P("eps", kNormEps), P("planes", B(true))};
const std::array kLinearParams{P("in_channels", kWidth), P("out_channels", kWidth),
                               P("bias", B(true))};
const std::array kFusedParams{P("in_channels", kWidth), P("out_channels", kTriple),
                              P("bias", B(true))};
const std::array kUpParams{P("in_channels", kWidth), P("out_channels", kHidden), P("bias", B(true)),
                           P("gelu", B(true))};
const std::array kDownParams{P("in_channels", kHidden), P("out_channels", kWidth),
                             P("bias", B(true))};
const std::array kAttnParams{P("heads", kHeads)};
const std::array kProbeParams{P("channels", kWidth), P("mode", S("prepend_batch"))};
const std::array kProbeRow{P("start", I(0)), P("rows", I(1))};
const std::array kPatchRows{P("start", I(1))};
const std::array kQueryChannels{P("axis", I(2)), P("start", I(0)), P("rows", kWidth)};
const std::array kKvChannels{P("axis", I(2)), P("start", kWidth)};
const RecipeNode kImage{
    .name = "image", .component_kind = "image.input", .params = kImageParams, .input = Input()};
const std::array kPatchConvW{W("kernel", "vision_model.embeddings.patch_embedding.weight"),
                             W("bias", "vision_model.embeddings.patch_embedding.bias")};
const RecipeNode kPatchConv{.name = "patches",
                            .component_kind = "conv.spatial",
                            .params = kPatchParams,
                            .weights = kPatchConvW,
                            .input = Link("image")};
const std::array kPositionW{W("table", "vision_model.embeddings.position_embedding.weight")};
const RecipeNode kPosition{.name = "positioned",
                           .component_kind = "embedding.position",
                           .params = kPosParams,
                           .weights = kPositionW,
                           .input = Link("patches")};
const std::array kLn1W{W("weight", "vision_model.encoder.layers.{block}.layer_norm1.weight"),
                       W("bias", "vision_model.encoder.layers.{block}.layer_norm1.bias")};
const RecipeNode kLn1 =
    LayerNode("ln1.{block}", "norm.layer", kNormParams, kLn1W, Link("stream.{block}"));
const std::array kQW{W("weight", "vision_model.encoder.layers.{block}.self_attn.q_proj.weight"),
                     W("bias", "vision_model.encoder.layers.{block}.self_attn.q_proj.bias")};
const RecipeNode kQ =
    LayerNode("q.{block}", "projection.spatial", kLinearParams, kQW, Link("ln1.{block}"));
const std::array kKW{W("weight", "vision_model.encoder.layers.{block}.self_attn.k_proj.weight"),
                     W("bias", "vision_model.encoder.layers.{block}.self_attn.k_proj.bias")};
const RecipeNode kK =
    LayerNode("k.{block}", "projection.spatial", kLinearParams, kKW, Link("ln1.{block}"));
const std::array kVW{W("weight", "vision_model.encoder.layers.{block}.self_attn.v_proj.weight"),
                     W("bias", "vision_model.encoder.layers.{block}.self_attn.v_proj.bias")};
const RecipeNode kV =
    LayerNode("v.{block}", "projection.spatial", kLinearParams, kVW, Link("ln1.{block}"));
const std::array kOW{W("weight", "vision_model.encoder.layers.{block}.self_attn.out_proj.weight"),
                     W("bias", "vision_model.encoder.layers.{block}.self_attn.out_proj.bias")};
const RecipeNode kO =
    LayerNode("o.{block}", "projection.spatial", kLinearParams, kOW, Link("attended.{block}"));
const std::array kLn2W{W("weight", "vision_model.encoder.layers.{block}.layer_norm2.weight"),
                       W("bias", "vision_model.encoder.layers.{block}.layer_norm2.bias")};
const RecipeNode kLn2 =
    LayerNode("ln2.{block}", "norm.layer", kNormParams, kLn2W, Link("res1.{block}"));
const std::array kUpW{W("weight", "vision_model.encoder.layers.{block}.mlp.fc1.weight"),
                      W("bias", "vision_model.encoder.layers.{block}.mlp.fc1.bias")};
const RecipeNode kUp =
    LayerNode("up.{block}", "projection.spatial", kUpParams, kUpW, Link("ln2.{block}"));
const std::array kDownW{W("weight", "vision_model.encoder.layers.{block}.mlp.fc2.weight"),
                        W("bias", "vision_model.encoder.layers.{block}.mlp.fc2.bias")};
const RecipeNode kDown =
    LayerNode("down.{block}", "projection.spatial", kDownParams, kDownW, Link("up.{block}"));
const RecipeNode kAttend{.name = "attended.{block}",
                         .component_kind = "attention.spatial",
                         .params = kAttnParams,
                         .input = Link("qkv.{block}")};

const std::array kBody{Node(kLn1), Node(kQ),      Node(kK),   Node(kV),    Node(kQk),
                       Node(kQkv), Node(kAttend), Node(kO),   Node(kRes1), Node(kLn2),
                       Node(kUp),  Node(kDown),   Node(kRes2)};
const RecipeRepeat kRepeat{.index = "block",
                           .count = kDepth,
                           .body = kBody,
                           .input = Link("positioned"),
                           .input_name = "stream.{block}",
                           .body_yield = "next.{block}",
                           .yield = "blocks"};
const std::array kPostW{W("weight", "vision_model.post_layernorm.weight"),
                        W("bias", "vision_model.post_layernorm.bias")};
const RecipeNode kPost{.name = "post",
                       .component_kind = "norm.layer",
                       .params = kNormParams,
                       .weights = kPostW,
                       .input = Link("blocks")};
const std::array kProbeW{W("token", "vision_model.head.probe")};
const RecipeNode kProbe{.name = "probe",
                        .component_kind = "token.spatial",
                        .params = kProbeParams,
                        .weights = kProbeW,
                        .input = Link("post")};
const std::array kPackedW{W("weight", "vision_model.head.attention.in_proj_weight"),
                          W("bias", "vision_model.head.attention.in_proj_bias")};
const RecipeNode kPacked{.name = "packed",
                         .component_kind = "projection.spatial",
                         .params = kFusedParams,
                         .weights = kPackedW,
                         .input = Link("probe")};
const RecipeNode kProbeSlice{.name = "probe_row",
                             .component_kind = "slice.spatial",
                             .params = kProbeRow,
                             .input = Link("packed")};
const RecipeNode kPatchSlice{.name = "patch_rows",
                             .component_kind = "slice.spatial",
                             .params = kPatchRows,
                             .input = Link("packed")};
const RecipeNode kQuery{.name = "query",
                        .component_kind = "slice.spatial",
                        .params = kQueryChannels,
                        .input = Link("probe_row")};
const RecipeNode kKv{.name = "kv",
                     .component_kind = "slice.spatial",
                     .params = kKvChannels,
                     .input = Link("patch_rows")};
const RecipeNode kCross{.name = "cross",
                        .component_kind = "attention.cross",
                        .params = kAttnParams,
                        .input = Link("query"),
                        .auxiliary = Link("kv"),
                        .has_auxiliary = true};
const std::array kPoolW{W("weight", "vision_model.head.attention.out_proj.weight"),
                        W("bias", "vision_model.head.attention.out_proj.bias")};
const RecipeNode kPool{.name = "pool",
                       .component_kind = "projection.spatial",
                       .params = kLinearParams,
                       .weights = kPoolW,
                       .input = Link("cross")};
const std::array kNormW{W("weight", "vision_model.head.layernorm.weight"),
                        W("bias", "vision_model.head.layernorm.bias")};
const RecipeNode kNorm{.name = "normalized",
                       .component_kind = "norm.layer",
                       .params = kNormParams,
                       .weights = kNormW,
                       .input = Link("pool")};
const std::array kFc1W{W("weight", "vision_model.head.mlp.fc1.weight"),
                       W("bias", "vision_model.head.mlp.fc1.bias")};
const RecipeNode kFc1{.name = "fc1",
                      .component_kind = "projection.spatial",
                      .params = kUpParams,
                      .weights = kFc1W,
                      .input = Link("normalized")};
const std::array kFc2W{W("weight", "vision_model.head.mlp.fc2.weight"),
                       W("bias", "vision_model.head.mlp.fc2.bias")};
const RecipeNode kFc2{.name = "fc2",
                      .component_kind = "projection.spatial",
                      .params = kDownParams,
                      .weights = kFc2W,
                      .input = Link("fc1")};
const RecipeNode kOutput{.name = "output",
                         .component_kind = "residual.spatial",
                         .input = Link("fc2"),
                         .auxiliary = Link("pool"),
                         .has_auxiliary = true};

const std::array kSteps{
    Node(kImage),      Node(kPatchConv),
    Node(kPosition),   RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kRepeat},
    Node(kPost),       Node(kProbe),
    Node(kPacked),     Node(kProbeSlice),
    Node(kPatchSlice), Node(kQuery),
    Node(kKv),         Node(kCross),
    Node(kPool),       Node(kNorm),
    Node(kFc1),        Node(kFc2),
    Node(kOutput)};
const std::array kOutputs{
    RecipeSpatialShape{.width = kOne, .height = kOne, .channels = kWidth, .images = kOne}};
constexpr std::array kChecks{RecipeCheck{.key = "vision_config.hidden_act",
                                         .kind = RecipeCheck::Kind::kString,
                                         .text = "gelu_pytorch_tanh"}};
const StageRecipe kRecipe{.name = "vision",
                          .role = StageRole::kEncoder,
                          .stream_width = kThree,
                          .primary_input = {.shape = {.width = kOne,
                                                      .height = kPixels,
                                                      .channels = kThree,
                                                      .images = kOne}},
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kChecks};
constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kIgnored{"text_model."};
constexpr std::array<std::string_view, 2> kLogits{"logit_bias", "logit_scale"};
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"text_config.", "text tower"},
    AuxiliaryNamespace{"vision_config.hidden_act", "activation checked by recipe"},
    AuxiliaryNamespace{"vision_config.model_type", "vision family"},
    AuxiliaryNamespace{"preprocessor_config.", "processor settings"}};
constexpr std::array<std::string_view, 1> kSources{"siglip"};
const Mapping kMapping{.architecture = "siglip_vision",
                       .source_architectures = kSources,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "vision",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kLogits,
                       .ignored_tensor_prefixes = kIgnored};
}  // namespace siglip

// SigLIP attends to the entire padded text sequence, including EOS padding.
// Its linear head sees the final position after the terminal layer norm.
namespace siglip_text {
constexpr auto kWidth = Key("text_config.hidden_size");
constexpr auto kHidden = Key("text_config.intermediate_size");
constexpr auto kHeads = Key("text_config.num_attention_heads");
constexpr auto kDepthKey = Key("text_config.num_hidden_layers");
constexpr auto kDepth = ex::First(kDepthKey, siglip::kDefaultDepth);
constexpr auto kPositionsKey = Key("text_config.max_position_embeddings");
constexpr auto kPositionsFromTensor =
    ex::TensorDim("text_model.embeddings.position_embedding.weight", 0);
constexpr auto kPositions = ex::First(kPositionsKey, kPositionsFromTensor);
constexpr auto kVocabKey = Key("text_config.vocab_size");
constexpr auto kVocabFromTensor = ex::TensorDim("text_model.embeddings.token_embedding.weight", 0);
constexpr auto kVocab = ex::First(kVocabKey, kVocabFromTensor);
constexpr auto kLast = E(K::kSubtract, kPositions, kOne);
const std::array kLookupP{P("width", kWidth), P("rows", kVocab), P("planes", B(true))};
const std::array kLookupW{W("table", "text_model.embeddings.token_embedding.weight")};
const RecipeNode kLookup{.name = "tokens",
                         .component_kind = "lookup.rows",
                         .params = kLookupP,
                         .weights = kLookupW,
                         .input = Input()};
const std::array kPosParams{P("channels", kWidth), P("positions", kPositions)};
constexpr auto kNormEpsKey = Key("text_config.layer_norm_eps");
constexpr auto kNormEpsReal = ex::First(kNormEpsKey, kNEpsReal);
constexpr auto kNormEps = U(K::kFloat32, kNormEpsReal);
const std::array kNormParams{P("width", kWidth), P("eps", kNormEps), P("planes", B(true))};
const std::array kLinearParams{P("in_channels", kWidth), P("out_channels", kWidth),
                               P("bias", B(true))};

const std::array kUpParams{P("in_channels", kWidth), P("out_channels", kHidden), P("bias", B(true)),
                           P("gelu", B(true))};
const std::array kDownParams{P("in_channels", kHidden), P("out_channels", kWidth),
                             P("bias", B(true))};
const std::array kAttnParams{P("heads", kHeads)};
const std::array kPositionW{W("table", "text_model.embeddings.position_embedding.weight")};
const RecipeNode kPosition{.name = "positioned",
                           .component_kind = "embedding.position",
                           .params = kPosParams,
                           .weights = kPositionW,
                           .input = Link("tokens")};
const std::array kLn1W{W("weight", "text_model.encoder.layers.{block}.layer_norm1.weight"),
                       W("bias", "text_model.encoder.layers.{block}.layer_norm1.bias")};
const RecipeNode kLn1 =
    LayerNode("ln1.{block}", "norm.layer", kNormParams, kLn1W, Link("stream.{block}"));
const std::array kQW{W("weight", "text_model.encoder.layers.{block}.self_attn.q_proj.weight"),
                     W("bias", "text_model.encoder.layers.{block}.self_attn.q_proj.bias")};
const RecipeNode kQ =
    LayerNode("q.{block}", "projection.spatial", kLinearParams, kQW, Link("ln1.{block}"));
const std::array kKW{W("weight", "text_model.encoder.layers.{block}.self_attn.k_proj.weight"),
                     W("bias", "text_model.encoder.layers.{block}.self_attn.k_proj.bias")};
const RecipeNode kK =
    LayerNode("k.{block}", "projection.spatial", kLinearParams, kKW, Link("ln1.{block}"));
const std::array kVW{W("weight", "text_model.encoder.layers.{block}.self_attn.v_proj.weight"),
                     W("bias", "text_model.encoder.layers.{block}.self_attn.v_proj.bias")};
const RecipeNode kV =
    LayerNode("v.{block}", "projection.spatial", kLinearParams, kVW, Link("ln1.{block}"));
const std::array kOW{W("weight", "text_model.encoder.layers.{block}.self_attn.out_proj.weight"),
                     W("bias", "text_model.encoder.layers.{block}.self_attn.out_proj.bias")};
const RecipeNode kO =
    LayerNode("o.{block}", "projection.spatial", kLinearParams, kOW, Link("attended.{block}"));
const std::array kLn2W{W("weight", "text_model.encoder.layers.{block}.layer_norm2.weight"),
                       W("bias", "text_model.encoder.layers.{block}.layer_norm2.bias")};
const RecipeNode kLn2 =
    LayerNode("ln2.{block}", "norm.layer", kNormParams, kLn2W, Link("res1.{block}"));
const std::array kUpW{W("weight", "text_model.encoder.layers.{block}.mlp.fc1.weight"),
                      W("bias", "text_model.encoder.layers.{block}.mlp.fc1.bias")};
const RecipeNode kUp =
    LayerNode("up.{block}", "projection.spatial", kUpParams, kUpW, Link("ln2.{block}"));
const std::array kDownW{W("weight", "text_model.encoder.layers.{block}.mlp.fc2.weight"),
                        W("bias", "text_model.encoder.layers.{block}.mlp.fc2.bias")};
const RecipeNode kDown =
    LayerNode("down.{block}", "projection.spatial", kDownParams, kDownW, Link("up.{block}"));
const RecipeNode kAttend{.name = "attended.{block}",
                         .component_kind = "attention.spatial",
                         .params = kAttnParams,
                         .input = Link("qkv.{block}")};

const std::array kBody{Node(kLn1), Node(kQ),      Node(kK),   Node(kV),    Node(kQk),
                       Node(kQkv), Node(kAttend), Node(kO),   Node(kRes1), Node(kLn2),
                       Node(kUp),  Node(kDown),   Node(kRes2)};
const RecipeRepeat kRepeat{.index = "block",
                           .count = kDepth,
                           .body = kBody,
                           .input = Link("positioned"),
                           .input_name = "stream.{block}",
                           .body_yield = "next.{block}",
                           .yield = "blocks"};
const std::array kPostW{W("weight", "text_model.final_layer_norm.weight"),
                        W("bias", "text_model.final_layer_norm.bias")};
const RecipeNode kPost{.name = "post",
                       .component_kind = "norm.layer",
                       .params = kNormParams,
                       .weights = kPostW,
                       .input = Link("blocks")};

const std::array kLastParams{P("start", kLast), P("rows", kOne)};
const RecipeNode kReadout{.name = "readout",
                          .component_kind = "slice.spatial",
                          .params = kLastParams,
                          .input = Link("post")};
const std::array kHeadWeights{W("weight", "text_model.head.weight"),
                              W("bias", "text_model.head.bias")};
const RecipeNode kHead{.name = "output",
                       .component_kind = "projection.spatial",
                       .params = kLinearParams,
                       .weights = kHeadWeights,
                       .input = Link("readout")};
const std::array kSteps{Node(kLookup),
                        Node(kPosition),
                        RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kRepeat},
                        Node(kPost),
                        Node(kReadout),
                        Node(kHead)};
const std::array kOutputs{
    RecipeSpatialShape{.width = kOne, .height = kOne, .channels = kWidth, .images = kOne}};
constexpr std::array kChecks{RecipeCheck{.key = "text_config.hidden_act",
                                         .kind = RecipeCheck::Kind::kString,
                                         .text = "gelu_pytorch_tanh"}};
const StageRecipe kRecipe{.name = "text",
                          .role = StageRole::kEncoder,
                          .stream_width = kOne,
                          .primary_input = {.shape = {.width = kOne,
                                                      .height = kPositions,
                                                      .channels = kOne,
                                                      .images = kOne},
                                            .encoding = format::Encoding::kI32},
                          .steps = kSteps,
                          .expected_outputs = kOutputs,
                          .checks = kChecks};
constexpr std::array<std::string_view, 1> kIgnored{"vision_model."};
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"vision_config.", "vision tower"},
    AuxiliaryNamespace{"text_config.hidden_act", "activation checked by recipe"},
    AuxiliaryNamespace{"text_config.model_type", "text family"},
    AuxiliaryNamespace{"preprocessor_config.", "image processor"}};
constexpr std::array<std::string_view, 1> kSources{"siglip"};
const Mapping kMapping{.architecture = "siglip_text",
                       .source_architectures = kSources,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "text",
                       .stage_recipe = &kRecipe,
                       .containers = siglip::kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = siglip::kLogits,
                       .ignored_tensor_prefixes = kIgnored};
}  // namespace siglip_text
}  // namespace

const Mapping& VisionQwen25Mapping() { return qwen25::kMapping; }
const Mapping& VisionSiglipMapping() { return siglip::kMapping; }
const Mapping& SiglipMapping() {
  static constexpr std::array auxiliary{
      AuxiliaryNamespace{"vision_config.hidden_act", "activation checked by recipe"},
      AuxiliaryNamespace{"vision_config.model_type", "vision family"},
      AuxiliaryNamespace{"text_config.hidden_act", "activation checked by recipe"},
      AuxiliaryNamespace{"text_config.model_type", "text family"},
      AuxiliaryNamespace{"preprocessor_config.", "image processor"}};
  static const Mapping mapping{.architecture = "siglip",
                               .version = 1,
                               .pipeline = PipelineKind::kImage,
                               .role = StageRole::kEncoder,
                               .stage = "text",
                               .stage_recipe = &siglip_text::kRecipe,
                               .paired_encoder = &siglip::kRecipe,
                               .containers = siglip::kContainers,
                               .auxiliary = auxiliary,
                               .ignored_tensors = siglip::kLogits};
  return mapping;
}
const Mapping& SiglipTextMapping() { return siglip_text::kMapping; }
const Mapping& VisionClipMapping() { return kMapping; }
const Mapping& VisionQwen3VlNativeMapping() { return kNativeQwen3VlMapping; }
const Mapping& VisionQwen3VlTrellisMapping() { return kTrellisQwen3VlMapping; }

}  // namespace llmp::spec::mappings
