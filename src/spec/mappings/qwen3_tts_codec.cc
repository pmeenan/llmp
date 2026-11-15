// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3-TTS 12 Hz speech tokenizer's decoder (code2wav) as one typed
// stage over shared components (slice P6a-1; docs/engine-components.md,
// "Audio codec decoders"), imported with `--component codec` from the
// tokenizer's safetensors checkpoint (Qwen/Qwen3-TTS-Tokenizer-12Hz, its
// config.json model_type qwen3_tts_tokenizer_12hz). Written from qwen-tts
// 0.1.1's Qwen3TTSTokenizerV2Decoder.forward
// (qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py); every
// constant is decoder_config's, the rest upstream's code:
//
// - the codes: I32 [num_quantizers, T] (a frame's codes contiguous), the
//   split RVQ's decode (SplitResidualVectorQuantizer with one semantic
//   quantizer, as upstream's decoder constructs it whatever the config's
//   num_semantic_quantizers says): codebook 0's normalized vectors
//   (embedding_sum / max(cluster_usage, 1e-5), lookup.codebook) through
//   rvq_first's 1x1 output projection, plus codebooks 1.. summed through
//   rvq_rest's; their dimension codebook_dim / 2;
// - pre_conv: a causal convolution of 3 taps to latent_dim;
// - the pre-transformer over the frames: input_proj to hidden_size, then
//   num_hidden_layers layers (RMS norm, Q/K/V projections, RoPE over the
//   frame index rotate-half (rope_theta), attention with
//   num_key_value_heads, each query seeing the sliding_window frames ending
//   at its own (mask.causal: transformers' sliding-window causal mask),
//   the output projection, its layer scale, the residual; RMS norm, a SiLU
//   gated MLP, its layer scale, the residual), the final RMS norm and
//   output_proj back to latent_dim (with their biases);
// - the upsampling: per upsampling_ratios entry a causal transposed
//   convolution (kernel = stride = the ratio) and a ConvNeXt block (a causal
//   depthwise convolution of 7 taps, LayerNorm eps 1e-6, a linear to 4x,
//   GELU (erf), a linear back, its gamma, the residual);
// - the waveform decoder: a causal convolution of 7 taps to decoder_dim,
//   per upsample_rates entry a block (SnakeBeta, a causal transposed
//   convolution of 2 · rate taps at stride rate halving the channels, then
//   three residual units of dilations 1, 3 and 9: SnakeBeta, a causal
//   convolution of 7 taps, SnakeBeta, a 1x1 convolution, the residual),
//   then SnakeBeta, a causal convolution of 7 taps to one channel and a
//   clamp to [-1, 1]: decode_upsample_rate samples a frame.
//
// Refused: a hidden_act other than silu, attention_bias (no bias tensors
// are mapped: the projections' bias roles stay unbound), and a source whose
// tensors are not the ones named (another decoder depth, the encoder's
// layout). The tokenizer's encoder half (`encoder.`, and the quantizer's
// input projections only encoding uses) is not this stage's.

#include "spec/mappings/qwen3_tts_codec.h"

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
// config.json model_type (its architectures: Qwen3TTSTokenizerV2Model).
constexpr std::array<std::string_view, 1> kSourceArchitectures{"qwen3_tts_tokenizer_12hz"};

using ex::B;
using ex::E;
using ex::I;
using ex::Idx;
using ex::R;
using ex::S;
using ex::TensorDim;
using ex::V;
using K = ExprKind;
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
constexpr RecipeStep Repeat(const RecipeRepeat& repeat) {
  return {.kind = RecipeStep::Kind::kRepeat, .repeat = &repeat};
}
constexpr RecipeNode Residual(std::string_view name, std::string_view branch,
                              std::string_view stream) {
  return {.name = name,
          .component_kind = "residual.spatial",
          .input = Link(branch),
          .auxiliary = Link(stream),
          .has_auxiliary = true};
}

// decoder_config's geometry.
constexpr auto kCodebooks = V("decoder_config.num_quantizers");
constexpr auto kEntries = V("decoder_config.codebook_size");
constexpr auto kCodebookDim = V("decoder_config.codebook_dim");
constexpr auto kLatent = V("decoder_config.latent_dim");
constexpr auto kDecoderDim = V("decoder_config.decoder_dim");
constexpr auto kHidden = V("decoder_config.hidden_size");
constexpr auto kIntermediate = V("decoder_config.intermediate_size");
constexpr auto kHeads = V("decoder_config.num_attention_heads");
constexpr auto kKvHeads = V("decoder_config.num_key_value_heads");
constexpr auto kHeadDim = V("decoder_config.head_dim");
constexpr auto kLayers = V("decoder_config.num_hidden_layers");
constexpr auto kRmsEps = V("decoder_config.rms_norm_eps");
constexpr auto kRopeTheta = V("decoder_config.rope_theta");
constexpr auto kWindow = V("decoder_config.sliding_window");
constexpr auto kRates = V("decoder_config.upsample_rates");
constexpr auto kRatios = V("decoder_config.upsampling_ratios");
constexpr auto kAttentionBias = V("decoder_config.attention_bias");
constexpr auto kHiddenAct = V("decoder_config.hidden_act");
constexpr auto kSamplesPerFrame = V("decode_upsample_rate");
// silu or refused.
constexpr std::array<std::string_view, 0> kNoOthers{};
constexpr Expr kIsSilu{.kind = K::kMatchText,
                       .literal = true,
                       .name = "silu",
                       .left = &kHiddenAct,
                       .names = kNoOthers};
constexpr auto kSiluName = S("silu");
constexpr auto kSilu = ex::Select(kIsSilu, kSiluName, kSiluName);

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kFour = I(4);
constexpr auto kSeven = I(7);
constexpr auto kTrue = B(true);
constexpr auto kAxisChannels = I(2);
constexpr auto kRvqDim = E(K::kDivideExact, kCodebookDim, kTwo);
constexpr auto kQueryWidth = E(K::kMultiply, kHeads, kHeadDim);
constexpr auto kKeyWidth = E(K::kMultiply, kKvHeads, kHeadDim);
constexpr auto kLatent4 = E(K::kMultiply, kLatent, kFour);

// ------------------------------------------------------------ the codes
// EuclideanCodebook's epsilon.
constexpr auto kUsageEps = R(1e-5);
const std::array kFirstCodebookP{P("codebooks", kCodebooks), P("index", kZero),
                                 P("entries", kEntries),     P("dim", kRvqDim),
                                 P("normalized", kTrue),     P("eps", kUsageEps)};
const std::array kFirstCodebookW{
    W("table", "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"),
    W("usage", "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage")};
const RecipeNode kFirstCodebook{.name = "rvq.first",
                                .component_kind = "lookup.codebook",
                                .params = kFirstCodebookP,
                                .weights = kFirstCodebookW,
                                .input = Input()};
// The 1x1 output projections (Conv1d 256 -> 512 without a bias).
const std::array kRvqProjP{P("in_channels", kRvqDim), P("out_channels", kCodebookDim),
                           P("kernel", kOne)};
const std::array kFirstProjW{W("kernel", "decoder.quantizer.rvq_first.output_proj.weight")};
const RecipeNode kFirstProj{.name = "rvq.first.proj",
                            .component_kind = "conv.causal",
                            .params = kRvqProjP,
                            .weights = kFirstProjW,
                            .input = Link("rvq.first")};
// rvq_rest's codebooks: codebook 1, then 2 .. num_quantizers - 1 added.
const std::array kRestFirstP{P("codebooks", kCodebooks), P("index", kOne),
                             P("entries", kEntries),     P("dim", kRvqDim),
                             P("normalized", kTrue),     P("eps", kUsageEps)};
const std::array kRestFirstW{
    W("table", "decoder.quantizer.rvq_rest.vq.layers.0._codebook.embedding_sum"),
    W("usage", "decoder.quantizer.rvq_rest.vq.layers.0._codebook.cluster_usage")};
const RecipeNode kRestFirst{.name = "rvq.rest.0",
                            .component_kind = "lookup.codebook",
                            .params = kRestFirstP,
                            .weights = kRestFirstW,
                            .input = Input()};
constexpr auto kRestQ = Idx("q");
constexpr auto kRestIndex = E(K::kAdd, kRestQ, kTwo);
const std::array kRestP{P("codebooks", kCodebooks), P("index", kRestIndex), P("entries", kEntries),
                        P("dim", kRvqDim),          P("normalized", kTrue), P("eps", kUsageEps)};
const std::array kRestW{
    W("table", "decoder.quantizer.rvq_rest.vq.layers.{q+1}._codebook.embedding_sum"),
    W("usage", "decoder.quantizer.rvq_rest.vq.layers.{q+1}._codebook.cluster_usage")};
const RecipeNode kRest{.name = "rvq.rest.code.{q}",
                       .component_kind = "lookup.codebook",
                       .params = kRestP,
                       .weights = kRestW,
                       .input = Input()};
const RecipeNode kRestSum = Residual("rvq.rest.sum.{q}", "rvq.rest.code.{q}", "rvq.rest.in.{q}");
const std::array kRestSteps{Node(kRest), Node(kRestSum)};
const RecipeRepeat kRestRepeat{.index = "q",
                               .count = E(K::kSubtract, kCodebooks, kTwo),
                               .body = kRestSteps,
                               .input = Link("rvq.rest.0"),
                               .input_name = "rvq.rest.in.{q}",
                               .body_yield = "rvq.rest.sum.{q}",
                               .yield = "rvq.rest"};
const std::array kRestProjW{W("kernel", "decoder.quantizer.rvq_rest.output_proj.weight")};
const RecipeNode kRestProj{.name = "rvq.rest.proj",
                           .component_kind = "conv.causal",
                           .params = kRvqProjP,
                           .weights = kRestProjW,
                           .input = Link("rvq.rest")};
const RecipeNode kQuantized = Residual("quantized", "rvq.rest.proj", "rvq.first.proj");

// ------------------------------------------------------------ pre_conv
const std::array kPreConvP{P("in_channels", kCodebookDim), P("out_channels", kLatent),
                           P("kernel", kThree), P("bias", kTrue)};
const std::array kPreConvW{W("kernel", "decoder.pre_conv.conv.weight"),
                           W("bias", "decoder.pre_conv.conv.bias")};
const RecipeNode kPreConv{.name = "pre_conv",
                          .component_kind = "conv.causal",
                          .params = kPreConvP,
                          .weights = kPreConvW,
                          .input = Link("quantized")};

// ------------------------------------------------------------ the pre-transformer
const std::array kInProjP{P("in_channels", kLatent), P("out_channels", kHidden), P("bias", kTrue)};
const std::array kInProjW{W("weight", "decoder.pre_transformer.input_proj.weight"),
                          W("bias", "decoder.pre_transformer.input_proj.bias")};
const RecipeNode kInProj{.name = "tf.in",
                         .component_kind = "projection.spatial",
                         .params = kInProjP,
                         .weights = kInProjW,
                         .input = Link("pre_conv")};
const std::array kMaskP{P("window", kWindow)};
const RecipeNode kMask{
    .name = "tf.mask", .component_kind = "mask.causal", .params = kMaskP, .input = Link("tf.in")};

constexpr auto kLayer = Idx("layer");
constexpr RecipeNode LayerNode(std::string_view name, std::string_view kind,
                               std::span<const RecipeParam> params,
                               std::span<const RecipeWeight> weights, RecipeRef input) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .weights = weights,
          .input = input,
          .group = RecipeGroupKind::kLayer,
          .group_index = kLayer};
}
constexpr RecipeNode LayerPair(std::string_view name, std::string_view kind,
                               std::span<const RecipeParam> params, std::string_view input,
                               std::string_view auxiliary) {
  return {.name = name,
          .component_kind = kind,
          .params = params,
          .input = Link(input),
          .auxiliary = Link(auxiliary),
          .has_auxiliary = true,
          .group = RecipeGroupKind::kLayer,
          .group_index = kLayer};
}
#define LLMP_TF(TENSOR) "decoder.pre_transformer.layers.{layer}." TENSOR
const std::array kNormP{P("channels", kHidden), P("eps", kRmsEps)};
const std::array kAttnNormW{W("weight", LLMP_TF("input_layernorm.weight"))};
const std::array kMlpNormW{W("weight", LLMP_TF("post_attention_layernorm.weight"))};
const std::array kQP{P("in_channels", kHidden), P("out_channels", kQueryWidth),
                     P("bias", kAttentionBias)};
const std::array kKvP{P("in_channels", kHidden), P("out_channels", kKeyWidth),
                      P("bias", kAttentionBias)};
const std::array kOP{P("in_channels", kQueryWidth), P("out_channels", kHidden),
                     P("bias", kAttentionBias)};
const std::array kQW{W("weight", LLMP_TF("self_attn.q_proj.weight"))};
const std::array kKW{W("weight", LLMP_TF("self_attn.k_proj.weight"))};
const std::array kVW{W("weight", LLMP_TF("self_attn.v_proj.weight"))};
const std::array kOW{W("weight", LLMP_TF("self_attn.o_proj.weight"))};
const std::array kQRopeP{P("heads", kHeads), P("base", kRopeTheta), P("layout", S("sequence"))};
const std::array kKRopeP{P("heads", kKvHeads), P("base", kRopeTheta), P("layout", S("sequence"))};
const std::array kConcatP{P("axis", kAxisChannels)};
// transformers' eager/SDPA scaling: head_dim^-0.5 (attention.spatial's
// default for a head of head_dim).
const std::array kAttendP{P("heads", kHeads), P("kv_heads", kKvHeads)};
const std::array kScaleP{P("channels", kHidden)};
const std::array kAttnScaleW{W("scale", LLMP_TF("self_attn_layer_scale.scale"))};
const std::array kMlpScaleW{W("scale", LLMP_TF("mlp_layer_scale.scale"))};
const std::array kUpP{P("in_channels", kHidden), P("out_channels", kIntermediate)};
const std::array kDownP{P("in_channels", kIntermediate), P("out_channels", kHidden)};
const std::array kGateW{W("weight", LLMP_TF("mlp.gate_proj.weight"))};
const std::array kUpW{W("weight", LLMP_TF("mlp.up_proj.weight"))};
const std::array kDownW{W("weight", LLMP_TF("mlp.down_proj.weight"))};
const std::array kGluP{P("activation", kSilu)};
#undef LLMP_TF

const RecipeNode kAttnNorm =
    LayerNode("tf.{layer}.an", "norm.rms", kNormP, kAttnNormW, Link("tf.{layer}.in"));
const RecipeNode kQ =
    LayerNode("tf.{layer}.q", "projection.spatial", kQP, kQW, Link("tf.{layer}.an"));
const RecipeNode kK =
    LayerNode("tf.{layer}.k", "projection.spatial", kKvP, kKW, Link("tf.{layer}.an"));
const RecipeNode kV =
    LayerNode("tf.{layer}.v", "projection.spatial", kKvP, kVW, Link("tf.{layer}.an"));
const RecipeNode kQRope =
    LayerNode("tf.{layer}.qr", "rope.spatial", kQRopeP, {}, Link("tf.{layer}.q"));
const RecipeNode kKRope =
    LayerNode("tf.{layer}.kr", "rope.spatial", kKRopeP, {}, Link("tf.{layer}.k"));
const RecipeNode kQk =
    LayerPair("tf.{layer}.qk", "concat.spatial", kConcatP, "tf.{layer}.qr", "tf.{layer}.kr");
const RecipeNode kQkv =
    LayerPair("tf.{layer}.qkv", "concat.spatial", kConcatP, "tf.{layer}.qk", "tf.{layer}.v");
const RecipeNode kAttend =
    LayerPair("tf.{layer}.att", "attention.spatial", kAttendP, "tf.{layer}.qkv", "tf.mask");
const RecipeNode kO =
    LayerNode("tf.{layer}.o", "projection.spatial", kOP, kOW, Link("tf.{layer}.att"));
const RecipeNode kAttnScale =
    LayerNode("tf.{layer}.os", "scale.channel", kScaleP, kAttnScaleW, Link("tf.{layer}.o"));
const RecipeNode kAttnRes = Residual("tf.{layer}.ar", "tf.{layer}.os", "tf.{layer}.in");
const RecipeNode kMlpNorm =
    LayerNode("tf.{layer}.mn", "norm.rms", kNormP, kMlpNormW, Link("tf.{layer}.ar"));
const RecipeNode kGate =
    LayerNode("tf.{layer}.gate", "projection.spatial", kUpP, kGateW, Link("tf.{layer}.mn"));
const RecipeNode kUp =
    LayerNode("tf.{layer}.up", "projection.spatial", kUpP, kUpW, Link("tf.{layer}.mn"));
const RecipeNode kGlu =
    LayerPair("tf.{layer}.glu", "glu.spatial", kGluP, "tf.{layer}.gate", "tf.{layer}.up");
const RecipeNode kDown =
    LayerNode("tf.{layer}.down", "projection.spatial", kDownP, kDownW, Link("tf.{layer}.glu"));
const RecipeNode kMlpScale =
    LayerNode("tf.{layer}.ds", "scale.channel", kScaleP, kMlpScaleW, Link("tf.{layer}.down"));
const RecipeNode kMlpRes = Residual("tf.{layer}.out", "tf.{layer}.ds", "tf.{layer}.ar");
const std::array kLayerSteps{Node(kAttnNorm), Node(kQ),        Node(kK),         Node(kV),
                             Node(kQRope),    Node(kKRope),    Node(kQk),        Node(kQkv),
                             Node(kAttend),   Node(kO),        Node(kAttnScale), Node(kAttnRes),
                             Node(kMlpNorm),  Node(kGate),     Node(kUp),        Node(kGlu),
                             Node(kDown),     Node(kMlpScale), Node(kMlpRes)};
const RecipeRepeat kLayersRepeat{.index = "layer",
                                 .count = kLayers,
                                 .body = kLayerSteps,
                                 .input = Link("tf.in"),
                                 .input_name = "tf.{layer}.in",
                                 .body_yield = "tf.{layer}.out",
                                 .yield = "tf.layers"};
const std::array kFinalNormW{W("weight", "decoder.pre_transformer.norm.weight")};
const RecipeNode kFinalNorm{.name = "tf.norm",
                            .component_kind = "norm.rms",
                            .params = kNormP,
                            .weights = kFinalNormW,
                            .input = Link("tf.layers")};
const std::array kOutProjP{P("in_channels", kHidden), P("out_channels", kLatent), P("bias", kTrue)};
const std::array kOutProjW{W("weight", "decoder.pre_transformer.output_proj.weight"),
                           W("bias", "decoder.pre_transformer.output_proj.bias")};
const RecipeNode kOutProj{.name = "tf.out",
                          .component_kind = "projection.spatial",
                          .params = kOutProjP,
                          .weights = kOutProjW,
                          .input = Link("tf.norm")};

// ------------------------------------------------------------ the upsampling
constexpr auto kRatio = ex::At(kRatios, "up");
const std::array kUpConvP{P("in_channels", kLatent), P("out_channels", kLatent),
                          P("kernel", kRatio), P("stride", kRatio), P("bias", kTrue)};
const std::array kUpConvW{W("kernel", "decoder.upsample.{up}.0.conv.weight"),
                          W("bias", "decoder.upsample.{up}.0.conv.bias")};
const RecipeNode kUpConv{.name = "up.{up}.conv",
                         .component_kind = "conv.transpose",
                         .params = kUpConvP,
                         .weights = kUpConvW,
                         .input = Link("up.{up}.in")};
const std::array kDwP{P("in_channels", kLatent), P("out_channels", kLatent), P("kernel", kSeven),
                      P("groups", kLatent), P("bias", kTrue)};
const std::array kDwW{W("kernel", "decoder.upsample.{up}.1.dwconv.conv.weight"),
                      W("bias", "decoder.upsample.{up}.1.dwconv.conv.bias")};
const RecipeNode kDw{.name = "up.{up}.dw",
                     .component_kind = "conv.causal",
                     .params = kDwP,
                     .weights = kDwW,
                     .input = Link("up.{up}.conv")};
const std::array kLnP{P("width", kLatent), P("eps", R(1e-6)), P("planes", kTrue)};
const std::array kLnW{W("bias", "decoder.upsample.{up}.1.norm.bias"),
                      W("weight", "decoder.upsample.{up}.1.norm.weight")};
const RecipeNode kLn{.name = "up.{up}.ln",
                     .component_kind = "norm.layer",
                     .params = kLnP,
                     .weights = kLnW,
                     .input = Link("up.{up}.dw")};
const std::array kPw1P{P("in_channels", kLatent), P("out_channels", kLatent4), P("bias", kTrue)};
const std::array kPw1W{W("weight", "decoder.upsample.{up}.1.pwconv1.weight"),
                       W("bias", "decoder.upsample.{up}.1.pwconv1.bias")};
const RecipeNode kPw1{.name = "up.{up}.pw1",
                      .component_kind = "projection.spatial",
                      .params = kPw1P,
                      .weights = kPw1W,
                      .input = Link("up.{up}.ln")};
const std::array kGeluP{P("activation", S("gelu_erf"))};
const RecipeNode kGelu{.name = "up.{up}.gelu",
                       .component_kind = "activation.elementwise",
                       .params = kGeluP,
                       .input = Link("up.{up}.pw1")};
const std::array kPw2P{P("in_channels", kLatent4), P("out_channels", kLatent), P("bias", kTrue)};
const std::array kPw2W{W("weight", "decoder.upsample.{up}.1.pwconv2.weight"),
                       W("bias", "decoder.upsample.{up}.1.pwconv2.bias")};
const RecipeNode kPw2{.name = "up.{up}.pw2",
                      .component_kind = "projection.spatial",
                      .params = kPw2P,
                      .weights = kPw2W,
                      .input = Link("up.{up}.gelu")};
const std::array kGammaP{P("channels", kLatent)};
const std::array kGammaW{W("scale", "decoder.upsample.{up}.1.gamma")};
const RecipeNode kGamma{.name = "up.{up}.gamma",
                        .component_kind = "scale.channel",
                        .params = kGammaP,
                        .weights = kGammaW,
                        .input = Link("up.{up}.pw2")};
const RecipeNode kUpRes = Residual("up.{up}.out", "up.{up}.gamma", "up.{up}.conv");
const std::array kUpSteps{Node(kUpConv), Node(kDw),  Node(kLn),    Node(kPw1),
                          Node(kGelu),   Node(kPw2), Node(kGamma), Node(kUpRes)};
const RecipeRepeat kUpRepeat{.index = "up",
                             .count = ex::Size(kRatios),
                             .body = kUpSteps,
                             .input = Link("tf.out"),
                             .input_name = "up.{up}.in",
                             .body_yield = "up.{up}.out",
                             .yield = "upsampled"};

// ------------------------------------------------------------ the waveform decoder
const std::array kDecInP{P("in_channels", kLatent), P("out_channels", kDecoderDim),
                         P("kernel", kSeven), P("bias", kTrue)};
const std::array kDecInW{W("kernel", "decoder.decoder.0.conv.weight"),
                         W("bias", "decoder.decoder.0.conv.bias")};
const RecipeNode kDecIn{.name = "dec.in",
                        .component_kind = "conv.causal",
                        .params = kDecInP,
                        .weights = kDecInW,
                        .input = Link("upsampled")};
// Block b is decoder.decoder.{b + 1}: its transposed convolution's
// [in, out, taps] give its channels.
#define LLMP_BLOCK(TENSOR) "decoder.decoder.{block+1}.block." TENSOR
constexpr auto kBlockIn = TensorDim(LLMP_BLOCK("1.conv.weight"), 0);
constexpr auto kBlockOut = TensorDim(LLMP_BLOCK("1.conv.weight"), 1);
constexpr auto kRate = ex::At(kRates, "block");
constexpr auto kRateTaps = E(K::kMultiply, kRate, kTwo);
const std::array kBlockSnakeP{P("channels", kBlockIn)};
const std::array kBlockSnakeW{W("alpha", LLMP_BLOCK("0.alpha")), W("beta", LLMP_BLOCK("0.beta"))};
const RecipeNode kBlockSnake{.name = "dec.{block}.snake",
                             .component_kind = "snake.beta",
                             .params = kBlockSnakeP,
                             .weights = kBlockSnakeW,
                             .input = Link("dec.{block}.in")};
const std::array kBlockUpP{P("in_channels", kBlockIn), P("out_channels", kBlockOut),
                           P("kernel", kRateTaps), P("stride", kRate), P("bias", kTrue)};
const std::array kBlockUpW{W("kernel", LLMP_BLOCK("1.conv.weight")),
                           W("bias", LLMP_BLOCK("1.conv.bias"))};
const RecipeNode kBlockUp{.name = "dec.{block}.up",
                          .component_kind = "conv.transpose",
                          .params = kBlockUpP,
                          .weights = kBlockUpW,
                          .input = Link("dec.{block}.snake")};
// The residual units (upstream's dilations 1, 3, 9: block.{unit + 2}).
const RecipeValue kDilations{.literal = std::vector<std::int64_t>{1, 3, 9}};
const RecipeValue kDilation = ex::At(kDilations, "unit");
const std::array kUnitSnakeP{P("channels", kBlockOut)};
const std::array kAct1W{W("alpha", LLMP_BLOCK("{unit+2}.act1.alpha")),
                        W("beta", LLMP_BLOCK("{unit+2}.act1.beta"))};
const std::array kAct2W{W("alpha", LLMP_BLOCK("{unit+2}.act2.alpha")),
                        W("beta", LLMP_BLOCK("{unit+2}.act2.beta"))};
const std::array kConv1P{P("in_channels", kBlockOut), P("out_channels", kBlockOut),
                         P("kernel", kSeven), P("dilation", kDilation), P("bias", kTrue)};
const std::array kConv2P{P("in_channels", kBlockOut), P("out_channels", kBlockOut),
                         P("kernel", kOne), P("bias", kTrue)};
const std::array kConv1W{W("kernel", LLMP_BLOCK("{unit+2}.conv1.conv.weight")),
                         W("bias", LLMP_BLOCK("{unit+2}.conv1.conv.bias"))};
const std::array kConv2W{W("kernel", LLMP_BLOCK("{unit+2}.conv2.conv.weight")),
                         W("bias", LLMP_BLOCK("{unit+2}.conv2.conv.bias"))};
#undef LLMP_BLOCK
const RecipeNode kAct1{.name = "dec.{block}.{unit}.a1",
                       .component_kind = "snake.beta",
                       .params = kUnitSnakeP,
                       .weights = kAct1W,
                       .input = Link("dec.{block}.{unit}.in")};
const RecipeNode kConv1{.name = "dec.{block}.{unit}.c1",
                        .component_kind = "conv.causal",
                        .params = kConv1P,
                        .weights = kConv1W,
                        .input = Link("dec.{block}.{unit}.a1")};
const RecipeNode kAct2{.name = "dec.{block}.{unit}.a2",
                       .component_kind = "snake.beta",
                       .params = kUnitSnakeP,
                       .weights = kAct2W,
                       .input = Link("dec.{block}.{unit}.c1")};
const RecipeNode kConv2{.name = "dec.{block}.{unit}.c2",
                        .component_kind = "conv.causal",
                        .params = kConv2P,
                        .weights = kConv2W,
                        .input = Link("dec.{block}.{unit}.a2")};
const RecipeNode kUnitRes =
    Residual("dec.{block}.{unit}.out", "dec.{block}.{unit}.c2", "dec.{block}.{unit}.in");
const std::array kUnitSteps{Node(kAct1), Node(kConv1), Node(kAct2), Node(kConv2), Node(kUnitRes)};
const RecipeRepeat kUnitRepeat{.index = "unit",
                               .count = ex::Size(kDilations),
                               .body = kUnitSteps,
                               .input = Link("dec.{block}.up"),
                               .input_name = "dec.{block}.{unit}.in",
                               .body_yield = "dec.{block}.{unit}.out",
                               .yield = "dec.{block}.out"};
const std::array kBlockSteps{Node(kBlockSnake), Node(kBlockUp), Repeat(kUnitRepeat)};
const RecipeRepeat kBlockRepeat{.index = "block",
                                .count = ex::Size(kRates),
                                .body = kBlockSteps,
                                .input = Link("dec.in"),
                                .input_name = "dec.{block}.in",
                                .body_yield = "dec.{block}.out",
                                .yield = "dec.blocks"};
// Its last entries, after the four blocks upstream builds from
// upsample_rates: decoder.decoder.5 (SnakeBeta) and .6 (the output
// convolution). Another count of rates names other tensors: refused.
constexpr auto kOutChannels = TensorDim("decoder.decoder.6.conv.weight", 1);
const std::array kOutSnakeP{P("channels", kOutChannels)};
const std::array kOutSnakeW{W("alpha", "decoder.decoder.5.alpha"),
                            W("beta", "decoder.decoder.5.beta")};
const RecipeNode kOutSnake{.name = "dec.snake",
                           .component_kind = "snake.beta",
                           .params = kOutSnakeP,
                           .weights = kOutSnakeW,
                           .input = Link("dec.blocks")};
const std::array kOutConvP{P("in_channels", kOutChannels), P("out_channels", kOne),
                           P("kernel", kSeven), P("bias", kTrue)};
const std::array kOutConvW{W("kernel", "decoder.decoder.6.conv.weight"),
                           W("bias", "decoder.decoder.6.conv.bias")};
const RecipeNode kOutConv{.name = "dec.out",
                          .component_kind = "conv.causal",
                          .params = kOutConvP,
                          .weights = kOutConvW,
                          .input = Link("dec.snake")};
const std::array kClampP{P("activation", S("hardtanh"))};
const RecipeNode kClamp{.name = "waveform",
                        .component_kind = "activation.elementwise",
                        .params = kClampP,
                        .input = Link("dec.out")};

const std::array kSteps{Node(kFirstCodebook),  Node(kFirstProj), Node(kRestFirst),
                        Repeat(kRestRepeat),   Node(kRestProj),  Node(kQuantized),
                        Node(kPreConv),        Node(kInProj),    Node(kMask),
                        Repeat(kLayersRepeat), Node(kFinalNorm), Node(kOutProj),
                        Repeat(kUpRepeat),     Node(kDecIn),     Repeat(kBlockRepeat),
                        Node(kOutSnake),       Node(kOutConv),   Node(kClamp)};
// The first geometry: upstream's decode chunk (chunked_decode's 300 frames),
// its waveform decode_upsample_rate samples a frame.
constexpr auto kFrames = I(300);
const RecipeSpatialOperand kPrimary{
    .shape = {.width = kCodebooks, .height = kFrames, .channels = kOne, .images = kOne},
    .encoding = format::Encoding::kI32};
const std::array kOutputs{RecipeSpatialShape{.width = E(K::kMultiply, kFrames, kSamplesPerFrame),
                                             .height = kOne,
                                             .channels = kOne,
                                             .images = kOne}};
const StageRecipe kRecipe{.name = "codec",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kOne,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs};

// Keys the topology does not read, and why.
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"encoder_config.", "the tokenizer's encoder is another component"},
    AuxiliaryNamespace{"encoder_valid_num_quantizers", "the encoder's codebooks"},
    AuxiliaryNamespace{"encode_downsample_rate", "the encoder's samples a frame"},
    AuxiliaryNamespace{"input_sample_rate", "the encoder's input rate"},
    AuxiliaryNamespace{"output_sample_rate",
                       "the waveform's rate (24 kHz), the speech route's; not the graph's"},
    AuxiliaryNamespace{"decoder_config.attention_dropout", "training only"},
    AuxiliaryNamespace{"decoder_config.layer_scale_initial_scale",
                       "the layer scales' initialization; their trained values are tensors"},
    AuxiliaryNamespace{"decoder_config.max_position_embeddings",
                       "RoPE is computed per position, no table"},
    AuxiliaryNamespace{"decoder_config.num_semantic_quantizers",
                       "upstream's decoder splits after codebook 0 whatever this says"},
    AuxiliaryNamespace{"decoder_config.semantic_codebook_size", "the encoder's semantic codebook"},
    AuxiliaryNamespace{"decoder_config.vector_quantization_hidden_dimension",
                       "the encoder's quantizer width"},
};
// What decoding does not read: the quantizer's input projections (encoding
// only) and the encoder.
constexpr std::array<std::string_view, 2> kIgnoredTensors{
    "decoder.quantizer.rvq_first.input_proj.weight",
    "decoder.quantizer.rvq_rest.input_proj.weight"};
constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"encoder."};

const Mapping kMapping{.architecture = "qwen3_tts_codec",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "codec",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kIgnoredTensors,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace

const Mapping& Qwen3TtsCodecMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
