// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The audio towers of GGUF mmproj checkpoints (llama.cpp's `clip`
// architecture with an audio encoder), as an encoder stage over shared
// components (slice P4; docs/engine-components.md, "Audio encoders"),
// imported with `--component audio`. Its projector type selects the tower;
// only gemma4a is mapped:
//
// - gemma4a (Gemma 4 E2B's and E4B's conformer: HF transformers'
//   Gemma4AudioModel and the audio Gemma4MultimodalEmbedder, llama.cpp
//   tools/mtmd/models/gemma4a.cpp): one window's log-mel features
//   (audio.input, the reference extractor's front end: 16 kHz, 128 mels,
//   frames of 320 every 160, a 512-point FFT, 0 to 8 kHz, floor 0.001; 30 s
//   windows), two subsampling layers (a 3x3 convolution at stride 2 padded
//   by 1 without a bias, a LayerNorm over its channels without a bias,
//   ReLU), the folded frequency and channels (fold.channels) projected to
//   the width, `block_count` conformer blocks (a half-step FFN; the
//   relative local attention; the light convolution: RMS norm, a clipped
//   linear to twice the width, GLU, a causal depthwise convolution of 5
//   taps, RMS norm, SiLU, a clipped linear, the residual; a second half-step
//   FFN; the block's RMS norm), the output projection with its bias, an
//   unscaled RMS norm and the projection into the language model's width.
//   A half-step FFN is an RMS norm, a clipped linear to four times the width,
//   SiLU, a clipped linear back, an RMS norm, times 0.5, the residual.
//   Every clipped linear's bounds are the mmproj's own scalars
//   (`<linear>.input_min` and the rest, read at import as its parameters).
//
// Constants its mmproj does not state are HF's (config.json audio_config,
// processor_config.json feature_extractor) and llama.cpp's (clip.cpp
// PROJECTOR_TYPE_GEMMA4A): the front end above, the RMS and LayerNorm eps
// 1e-6 (the mmproj's `layer_norm_epsilon` is a converter's mistake that
// mtmd overrides), the attention's window of 12 (attention_context_left -
// 1, chunks of 12, no right context), its soft cap 50, the query scale
// head_dim^-0.5 / ln 2, the key scale ln(1 + e) / ln 2 and the sinusoid's
// timescale 10000. The text around a clip's rows is the processor's
// boa/eoa tokens, <|audio> and <audio|>. HF's gradient_clipping clamps
// (+-1e10) are not mapped: at F32 activations they never bind. Any other audio projector is
// refused; the vision tower beside it is not this component's (a separate
// stage; the mmproj's v. and mm.input_projection tensors are left out).

#include "spec/mappings/audio_conformer.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <string_view>
#include <vector>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::array<std::string_view, 1> kContainers{"gguf"};
constexpr std::array<std::string_view, 1> kSourceArchitectures{"clip"};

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
// A parameter that is a source tensor's value (absent, or infinite on its
// open side: left out). A lower bound is open below, an upper one above.
constexpr RecipeParam T(std::string_view name, std::string_view tensor, std::int8_t open) {
  return {.name = name, .value = ex::R(0.0), .tensor_value = tensor, .open = open};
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

// ============================================================ GGUF (mmproj)
namespace gguf {
// The checkpoint's geometry (llama.cpp clip.cpp's KEY_* names).
constexpr auto kWidth = Key("clip.audio.embedding_length");
constexpr auto kHidden = Key("clip.audio.feed_forward_length");
constexpr auto kBlocks = Key("clip.audio.block_count");
constexpr auto kHeads = Key("clip.audio.attention.head_count");
constexpr auto kBins = Key("clip.audio.num_mel_bins");
constexpr auto kOutWidth = Key("clip.audio.projection_dim");
// gemma4a only (kMatchText refuses any other projector type).
constexpr auto kProjectorKey = Key("clip.audio.projector_type");
constexpr std::array<std::string_view, 0> kNoOthers{};
constexpr Expr kIsGemma4a{.kind = K::kMatchText,
                          .literal = true,
                          .name = "gemma4a",
                          .left = &kProjectorKey,
                          .names = kNoOthers};
constexpr auto kRecipeCondition = kIsGemma4a;
// What the mmproj does not state is HF's (config.json audio_config).
constexpr auto kEps = R(1e-6);
constexpr auto kHalf = R(0.5);
constexpr auto kWindow = I(12);
constexpr auto kSoftcap = R(50.0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kHidden2 = E(K::kMultiply, kWidth, kTwo);
constexpr auto kHeadDim = E(K::kDivideExact, kWidth, kHeads);

// The tensors' names (llama.cpp clip.cpp's, tensor_mapping.py's).
#define A_CONV0_W "a.conv1d.0.weight"
#define A_CONV1_W "a.conv1d.1.weight"
#define A_LN0_W "a.conv1d.0.norm.weight"
#define A_LN1_W "a.conv1d.1.norm.weight"
#define A_INPROJ_W "a.input_projection.weight"
#define A_LIN_PREFIX "a.blk.{block}."
#define A_LIN_WEIGHT ".weight"
#define A_FFN_UP0 "ffn_up"
#define A_FFN_DOWN0 "ffn_down"
#define A_FFN_UP1 "ffn_up_1"
#define A_FFN_DOWN1 "ffn_down_1"
#define A_ATTN_Q "attn_q"
#define A_ATTN_K "attn_k"
#define A_ATTN_V "attn_v"
#define A_ATTN_OUT "attn_out"
#define A_PW1 "conv_pw1"
#define A_PW2 "conv_pw2"
#define A_FFN_NORM0_W "a.blk.{block}.ffn_norm.weight"
#define A_FFN_POST0_W "a.blk.{block}.ffn_post_norm.weight"
#define A_FFN_NORM1_W "a.blk.{block}.ffn_norm_1.weight"
#define A_FFN_POST1_W "a.blk.{block}.ffn_post_norm_1.weight"
#define A_ATTN_PRE_W "a.blk.{block}.attn_pre_norm.weight"
#define A_ATTN_POST_W "a.blk.{block}.attn_post_norm.weight"
// The GGUF's conv_norm and norm_conv are swapped from their roles (llama.cpp
// clip.cpp: "swapped in GGUF due to upstream tensor_mapping.py"): conv_norm
// is the light convolution's pre-norm, norm_conv the one after the
// depthwise convolution.
#define A_CONV_PRE_W "a.blk.{block}.conv_norm.weight"
#define A_CONV_MID_W "a.blk.{block}.norm_conv.weight"
#define A_OUT_NORM_W "a.blk.{block}.ln2.weight"
#define A_REL_W "a.blk.{block}.attn_k_rel.weight"
// softplus(per_dim_scale), applied by the mmproj's converter.
#define A_PER_DIM_W "a.blk.{block}.per_dim_scale.weight"
#define A_ATTEND_EXTRA
#define A_DW0_W "a.blk.0.conv_dw.weight"
#define A_DW_W "a.blk.{block}.conv_dw.weight"
#define A_OUT_W "a.pre_encode.out.weight"
#define A_OUT_B "a.pre_encode.out.bias"
#define A_EMBED_W "mm.a.input_projection.weight"
#include "spec/mappings/audio_conformer_recipe.inc"
#undef A_CONV0_W
#undef A_CONV1_W
#undef A_LN0_W
#undef A_LN1_W
#undef A_INPROJ_W
#undef A_LIN_PREFIX
#undef A_LIN_WEIGHT
#undef A_FFN_UP0
#undef A_FFN_DOWN0
#undef A_FFN_UP1
#undef A_FFN_DOWN1
#undef A_ATTN_Q
#undef A_ATTN_K
#undef A_ATTN_V
#undef A_ATTN_OUT
#undef A_PW1
#undef A_PW2
#undef A_FFN_NORM0_W
#undef A_FFN_POST0_W
#undef A_FFN_NORM1_W
#undef A_FFN_POST1_W
#undef A_ATTN_PRE_W
#undef A_ATTN_POST_W
#undef A_CONV_PRE_W
#undef A_CONV_MID_W
#undef A_OUT_NORM_W
#undef A_REL_W
#undef A_PER_DIM_W
#undef A_ATTEND_EXTRA
#undef A_DW0_W
#undef A_DW_W
#undef A_OUT_W
#undef A_OUT_B
#undef A_EMBED_W
}  // namespace gguf

// Keys the topology does not read, and why.
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"clip.has_audio_encoder", "the mmproj's modality flag"},
    AuxiliaryNamespace{"clip.has_vision_encoder", "the vision tower is another component"},
    AuxiliaryNamespace{"clip.vision.", "the vision tower is another component"},
    AuxiliaryNamespace{"clip.audio.attention.layer_norm_epsilon",
                       "a converter's mistake: gemma4a's norms run at 1e-6 (HF's rms_norm_eps; "
                       "llama.cpp clip.cpp overrides it too)"},
};
// The vision tower's tensors (another component's) are left out. These
// names are gemma4v's, the only vision tower beside a gemma4a audio tower;
// the lists are mapping-wide, and every other audio projector is refused
// (kIsGemma4a), so they apply to the gemma4a branch alone. A second mapped
// audio projector must key them by projector type.
constexpr std::array<std::string_view, 1> kIgnoredTensors{"mm.input_projection.weight"};
constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"v."};

const Mapping kMapping{.architecture = "clip_audio",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "audio",
                       .stage_recipe = &gguf::kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kIgnoredTensors,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

// ============================================== Gemma 4's safetensors release
//
// `model.audio_tower.*` and `model.embed_audio.*` (HF transformers'
// Gemma4AudioModel and the audio Gemma4MultimodalEmbedder), the same bytes as
// the mmproj's (checked tensor for tensor against it, docs/experiments/
// m35-p4-audio) but for three conventions:
//
// - `per_dim_scale` is the raw parameter: the importer stores
//   softplus(per_dim_scale) in F32 in its place (the attn.softplus_scale
//   fold, recorded; an exact route, binary64 then one rounding to F32), as
//   llama.cpp's converter does for the mmproj. The recipe sets the
//   attention's softplus_scale flag, which the fold clears.
// - the depthwise convolution's taps are [channels, 1, taps]: the role's
//   declared squeeze drops the unit axis (the same bytes).
// - the convolution taps and norms are BF16: widened to F32 once, exactly,
//   as every f32_read parameter is.
//
// The geometry is config.json's audio_config where it states it, else the
// tensors' (the feed-forward width, the projected width and the mel bins,
// which two stride-2 convolutions tie to the folded width). The recipe is
// this tower only for exactly the attention it computes: chunks of 12 with
// no right context, SiLU.
namespace hf {
constexpr auto kWidth = Key("audio_config.hidden_size");
constexpr auto kBlocks = Key("audio_config.num_hidden_layers");
constexpr auto kHeads = Key("audio_config.num_attention_heads");
constexpr auto kHidden =
    ex::TensorDim("model.audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight", 0);
constexpr auto kOutWidth = ex::TensorDim("model.embed_audio.embedding_projection.weight", 0);
// Two stride-2 convolutions of kernel 3 and padding 1 quarter the mel bins:
// the folded width is the bins over four times the last convolution's channels.
constexpr auto kFoldedIn =
    ex::TensorDim("model.audio_tower.subsample_conv_projection.input_proj_linear.weight", 1);
constexpr auto kLastChannels =
    ex::TensorDim("model.audio_tower.subsample_conv_projection.layer1.conv.weight", 0);
constexpr auto kFour = I(4);
constexpr auto kFoldedFour = E(K::kMultiply, kFoldedIn, kFour);
constexpr auto kBins = E(K::kDivideExact, kFoldedFour, kLastChannels);
constexpr auto kModelType = Key("audio_config.model_type");
constexpr std::array<std::string_view, 0> kNoOthers{};
constexpr Expr kIsAudio{.kind = K::kMatchText,
                        .literal = true,
                        .name = "gemma4_audio",
                        .left = &kModelType,
                        .names = kNoOthers};
constexpr auto kChunk = Key("audio_config.attention_chunk_size");
constexpr auto kRight = Key("audio_config.attention_context_right");
constexpr auto kActivation = Key("audio_config.hidden_act");
constexpr auto kTwelve = I(12);
constexpr auto kZero = I(0);
constexpr auto kSiluName = S("silu");
constexpr auto kChunkOk = E(K::kEqual, kChunk, kTwelve);
constexpr auto kRightOk = E(K::kEqual, kRight, kZero);
constexpr auto kSilu = E(K::kEqual, kActivation, kSiluName);
constexpr auto kNoRight = E(K::kAnd, kRightOk, kSilu);
constexpr auto kShape = E(K::kAnd, kChunkOk, kNoRight);
constexpr auto kRecipeCondition = E(K::kAnd, kIsAudio, kShape);
constexpr auto kEps = Key("audio_config.rms_norm_eps");
constexpr auto kHalf = Key("audio_config.residual_weight");
constexpr auto kLeft = Key("audio_config.attention_context_left");
// The attention sees the left context less its own position.
constexpr auto kUnit = I(1);
constexpr auto kWindow = E(K::kSubtract, kLeft, kUnit);
constexpr auto kSoftcap = Key("audio_config.attention_logit_cap");
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kHidden2 = E(K::kMultiply, kWidth, kTwo);
constexpr auto kHeadDim = E(K::kDivideExact, kWidth, kHeads);

#define A_CONV0_W "model.audio_tower.subsample_conv_projection.layer0.conv.weight"
#define A_CONV1_W "model.audio_tower.subsample_conv_projection.layer1.conv.weight"
#define A_LN0_W "model.audio_tower.subsample_conv_projection.layer0.norm.weight"
#define A_LN1_W "model.audio_tower.subsample_conv_projection.layer1.norm.weight"
#define A_INPROJ_W "model.audio_tower.subsample_conv_projection.input_proj_linear.weight"
#define A_LIN_PREFIX "model.audio_tower.layers.{block}."
#define A_LIN_WEIGHT ".linear.weight"
#define A_FFN_UP0 "feed_forward1.ffw_layer_1"
#define A_FFN_DOWN0 "feed_forward1.ffw_layer_2"
#define A_FFN_UP1 "feed_forward2.ffw_layer_1"
#define A_FFN_DOWN1 "feed_forward2.ffw_layer_2"
#define A_ATTN_Q "self_attn.q_proj"
#define A_ATTN_K "self_attn.k_proj"
#define A_ATTN_V "self_attn.v_proj"
#define A_ATTN_OUT "self_attn.post"
#define A_PW1 "lconv1d.linear_start"
#define A_PW2 "lconv1d.linear_end"
#define A_FFN_NORM0_W "model.audio_tower.layers.{block}.feed_forward1.pre_layer_norm.weight"
#define A_FFN_POST0_W "model.audio_tower.layers.{block}.feed_forward1.post_layer_norm.weight"
#define A_FFN_NORM1_W "model.audio_tower.layers.{block}.feed_forward2.pre_layer_norm.weight"
#define A_FFN_POST1_W "model.audio_tower.layers.{block}.feed_forward2.post_layer_norm.weight"
#define A_ATTN_PRE_W "model.audio_tower.layers.{block}.norm_pre_attn.weight"
#define A_ATTN_POST_W "model.audio_tower.layers.{block}.norm_post_attn.weight"
// The light convolution's pre-norm and the norm after its depthwise
// convolution (the mmproj's conv_norm and norm_conv).
#define A_CONV_PRE_W "model.audio_tower.layers.{block}.lconv1d.pre_layer_norm.weight"
#define A_CONV_MID_W "model.audio_tower.layers.{block}.lconv1d.conv_norm.weight"
#define A_OUT_NORM_W "model.audio_tower.layers.{block}.norm_out.weight"
#define A_REL_W "model.audio_tower.layers.{block}.self_attn.relative_k_proj.weight"
#define A_PER_DIM_W "model.audio_tower.layers.{block}.self_attn.per_dim_scale"
#define A_ATTEND_EXTRA , P("softplus_scale", B(true))
#define A_DW0_W "model.audio_tower.layers.0.lconv1d.depthwise_conv1d.weight"
#define A_DW_W "model.audio_tower.layers.{block}.lconv1d.depthwise_conv1d.weight"
#define A_OUT_W "model.audio_tower.output_proj.weight"
#define A_OUT_B "model.audio_tower.output_proj.bias"
#define A_EMBED_W "model.embed_audio.embedding_projection.weight"
#include "spec/mappings/audio_conformer_recipe.inc"
#undef A_CONV0_W
#undef A_CONV1_W
#undef A_LN0_W
#undef A_LN1_W
#undef A_INPROJ_W
#undef A_LIN_PREFIX
#undef A_LIN_WEIGHT
#undef A_FFN_UP0
#undef A_FFN_DOWN0
#undef A_FFN_UP1
#undef A_FFN_DOWN1
#undef A_ATTN_Q
#undef A_ATTN_K
#undef A_ATTN_V
#undef A_ATTN_OUT
#undef A_PW1
#undef A_PW2
#undef A_FFN_NORM0_W
#undef A_FFN_POST0_W
#undef A_FFN_NORM1_W
#undef A_FFN_POST1_W
#undef A_ATTN_PRE_W
#undef A_ATTN_POST_W
#undef A_CONV_PRE_W
#undef A_CONV_MID_W
#undef A_OUT_NORM_W
#undef A_REL_W
#undef A_PER_DIM_W
#undef A_ATTEND_EXTRA
#undef A_DW0_W
#undef A_DW_W
#undef A_OUT_W
#undef A_OUT_B
#undef A_EMBED_W
}  // namespace hf

constexpr std::array<std::string_view, 1> kHfContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kHfSourceArchitectures{"gemma4"};
constexpr std::array kHfFolds{
    FoldRule{.fold = "attn.softplus_scale", .container = "safetensors", .imported = true}};
// The release's other keys: its decoder's and the vision tower's configs
// (other stages'), token ids and the audio_config keys the recipe states
// elsewhere or never needs.
constexpr std::array kHfAuxiliary{
    AuxiliaryNamespace{"text_config.", "the decoder is another stage"},
    AuxiliaryNamespace{"vision_config.", "the vision tower is another component"},
    AuxiliaryNamespace{"audio_token_id", "the decoder's placeholder for a clip's rows"},
    AuxiliaryNamespace{"boa_token_id", "the stage wraps a clip by the text <|audio>"},
    AuxiliaryNamespace{"boi_token_id", "the vision tower's"},
    AuxiliaryNamespace{"eoa_token_id", "the stage wraps a clip by the text <audio|>"},
    AuxiliaryNamespace{"eoa_token_index", "the same token as eoa_token_id"},
    AuxiliaryNamespace{"eoi_token_id", "the vision tower's"},
    AuxiliaryNamespace{"image_token_id", "the vision tower's"},
    AuxiliaryNamespace{"video_token_id", "the vision tower's"},
    AuxiliaryNamespace{"vision_soft_tokens_per_image", "the vision tower's"},
    AuxiliaryNamespace{"tie_word_embeddings", "the decoder's"},
    AuxiliaryNamespace{"audio_config.output_proj_dims", "the output projection's rows state it"},
    AuxiliaryNamespace{"audio_config.subsampling_conv_channels",
                       "the convolutions' tensors state them"},
    AuxiliaryNamespace{"audio_config.conv_kernel_size", "the depthwise taps' tensor states it"},
    AuxiliaryNamespace{"audio_config.attention_invalid_logits_value",
                       "a masked logit's value: its softmax weight is zero at any large value"},
    AuxiliaryNamespace{"audio_config.gradient_clipping",
                       "HF's +-1e10 clamps never bind at F32 activations (not mapped)"},
    AuxiliaryNamespace{"audio_config.use_clipped_linears",
                       "the linears' clamp tensors, when present, are read as parameters"},
    AuxiliaryNamespace{"audio_config.chunk_size_feed_forward", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config.initializer_range", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config.is_encoder_decoder", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config.output_attentions", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config.output_hidden_states", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config.problem_type", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config.return_dict", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config.id2label.", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config.label2id.", "HF training/API plumbing"},
    AuxiliaryNamespace{"audio_config._name_or_path", "HF provenance"},
    AuxiliaryNamespace{"audio_config.architectures", "HF provenance"},
    AuxiliaryNamespace{"audio_config.dtype", "the tensors state their encodings"},
};
// The decoder's and the vision tower's tensors (other stages') are left out.
constexpr std::array<std::string_view, 3> kHfIgnoredPrefixes{
    "model.language_model.", "model.vision_tower.", "model.embed_vision."};

const Mapping kHfMapping{.architecture = "gemma4_audio",
                         .source_architectures = kHfSourceArchitectures,
                         .version = 1,
                         .pipeline = PipelineKind::kImage,
                         .folds = kHfFolds,
                         .role = StageRole::kEncoder,
                         .stage = "audio",
                         .stage_recipe = &hf::kRecipe,
                         .containers = kHfContainers,
                         .auxiliary = kHfAuxiliary,
                         .ignored_tensor_prefixes = kHfIgnoredPrefixes};

}  // namespace

const Mapping& AudioClipMapping() { return kMapping; }
const Mapping& AudioGemma4Mapping() { return kHfMapping; }

}  // namespace llmp::spec::mappings
