// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Whisper encoder and decoder stage recipes (slice WH; written from HF
// transformers' WhisperModel / WhisperForConditionalGeneration and
// openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9).
//
// Encoder (`--component encoder`):
//   audio.input (16 kHz, 128 mel bins, 400 FFT / 160 hop, 30 s window, 3000 frames,
//                style "whisper") -> [3000, 1, 128, 1]
//   conv1 (128 -> d_model, k=3, s=1, p=1, bias) + gelu_erf
//   conv2 (d_model -> d_model, k=3, s=2, p=1, bias) + gelu_erf -> [1500, 1, d_model, 1]
//   embedding.position (d_model, max_source_positions)
//   encoder_layers x [pre-LN bidirectional self-attn (q/v/o bias, k no bias) + residual,
//                     pre-LN FFN (fc1 + gelu_erf + fc2, both biased) + residual]
//   final LayerNorm -> [1500, 1, d_model, 1]
//
// Decoder (`--component decoder`):
//   primary input: I32 [1, T, 1, 1] token IDs
//   host port 0:   F32 [max_source_positions, 1, d_model, 1] encoder hidden states
//   host port 1:   I32 [1, 1, 1, 1] index of the token row to project to logits
//   lookup.codebook (model.decoder.embed_tokens.weight) -> [T, 1, d_model, 1]
//   embedding.position (slice=true, model.decoder.embed_positions.weight)
//   mask.causal -> [T, T, 1, 1]
//   decoder_layers x [pre-LN causal self-attn + residual,
//                     pre-LN cross-attn over host port 0 (q/v/o bias, k no bias) + residual,
//                     pre-LN FFN (fc1 + gelu_erf + fc2) + residual]
//   final LayerNorm -> gather.sequence (host port 1) -> [1, 1, d_model, 1]
//   tied lm_head projection.spatial (model.decoder.embed_tokens.weight, no bias)
//     -> [1, 1, vocab_size, 1]

#include "spec/mappings/whisper.h"

#include <array>
#include <span>
#include <string_view>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kSourceArchitectures{"whisper"};

using ex::B;
using ex::E;
using ex::I;
using ex::Idx;
using ex::R;
using ex::S;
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
constexpr RecipeRef Port(std::uint16_t port) {
  return {.kind = RecipeRefKind::kHostPort, .port = port};
}
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}
constexpr RecipeStep Repeat(const RecipeRepeat& repeat) {
  return {.kind = RecipeStep::Kind::kRepeat, .repeat = &repeat};
}
constexpr RecipeStep If(const RecipeIf& branch) {
  return {.kind = RecipeStep::Kind::kIf, .branch = &branch};
}

// Config keys shared by encoder and decoder.
constexpr auto kDModel = V("d_model");
constexpr auto kMaxSrc = V("max_source_positions");
constexpr auto kActFn = V("activation_function");

constexpr auto kZero = I(0);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kTrue = B(true);
constexpr auto kFalse = B(false);
constexpr auto kEps = R(1e-5);
constexpr auto kGeluName = S("gelu_erf");
constexpr std::array<std::string_view, 0> kNoOthers{};
// Require activation_function == "gelu" (exact erf GELU).
constexpr Expr kIsGelu{
    .kind = K::kMatchText, .literal = true, .name = "gelu", .left = &kActFn, .names = kNoOthers};
constexpr auto kGeluAct = ex::Select(kIsGelu, kGeluName, kGeluName);
constexpr std::array kGeluP{P("activation", kGeluAct)};
constexpr std::array kConcatChP{P("axis", kTwo)};
constexpr auto kBlock = Idx("block");

constexpr RecipeNode Residual(std::string_view name, std::string_view a, std::string_view b) {
  return {.name = name,
          .component_kind = "residual.spatial",
          .input = Link(a),
          .auxiliary = Link(b),
          .has_auxiliary = true,
          .group = RecipeGroupKind::kLayer,
          .group_index = kBlock};
}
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

// =================================================================== ENCODER
namespace encoder {

constexpr auto kMelBins = V("num_mel_bins");
constexpr auto kEncLayers = V("encoder_layers");
constexpr auto kEncHeads = V("encoder_attention_heads");
constexpr auto kEncFfn = V("encoder_ffn_dim");
// 30 s window at 16 kHz = 480,000 samples -> 3,000 frames (2 * max_source_positions).
constexpr auto kMaxFrames = E(K::kMultiply, kMaxSrc, kTwo);

const std::array kInputP{P("bins", kMelBins),     P("rate", I(16000)),
                         P("frame", I(400)),      P("hop", I(160)),
                         P("fft", I(400)),        P("min_hz", R(0.0)),
                         P("max_hz", R(8000.0)),  P("mel_floor", R(1e-10)),
                         P("window", I(480000)),  P("max_frames", kMaxFrames),
                         P("style", S("whisper"))};
const RecipeNode kInput{
    .name = "enc.in", .component_kind = "audio.input", .params = kInputP, .input = Input()};

const std::array kConv1P{P("in_channels", kMelBins), P("out_channels", kDModel),
                         P("kernel", kThree),        P("stride", kOne),
                         P("padding", kOne),         P("bias", kTrue)};
const std::array kConv1W{W("kernel", "model.encoder.conv1.weight"),
                         W("bias", "model.encoder.conv1.bias")};
const RecipeNode kConv1{.name = "enc.conv1",
                        .component_kind = "conv.sequence",
                        .params = kConv1P,
                        .weights = kConv1W,
                        .input = Link("enc.in")};
const RecipeNode kGelu1{.name = "enc.gelu1",
                        .component_kind = "activation.elementwise",
                        .params = kGeluP,
                        .input = Link("enc.conv1")};

const std::array kConv2P{P("in_channels", kDModel), P("out_channels", kDModel), P("kernel", kThree),
                         P("stride", kTwo),         P("padding", kOne),         P("bias", kTrue)};
const std::array kConv2W{W("kernel", "model.encoder.conv2.weight"),
                         W("bias", "model.encoder.conv2.bias")};
const RecipeNode kConv2{.name = "enc.conv2",
                        .component_kind = "conv.sequence",
                        .params = kConv2P,
                        .weights = kConv2W,
                        .input = Link("enc.gelu1")};
const RecipeNode kGelu2{.name = "enc.gelu2",
                        .component_kind = "activation.elementwise",
                        .params = kGeluP,
                        .input = Link("enc.conv2")};

const std::array kPosP{P("channels", kDModel), P("positions", kMaxSrc)};
const std::array kPosW{W("table", "model.encoder.embed_positions.weight")};
const RecipeNode kPos{.name = "enc.pos",
                      .component_kind = "embedding.position",
                      .params = kPosP,
                      .weights = kPosW,
                      .input = Link("enc.gelu2")};

// Encoder block.
const std::array kLnP{P("width", kDModel), P("eps", kEps), P("planes", kTrue)};
const std::array kProjBiasP{P("in_channels", kDModel), P("out_channels", kDModel),
                            P("bias", kTrue)};
const std::array kProjNoBiasP{P("in_channels", kDModel), P("out_channels", kDModel),
                              P("bias", kFalse)};
const std::array kFc1P{P("in_channels", kDModel), P("out_channels", kEncFfn), P("bias", kTrue)};
const std::array kFc2P{P("in_channels", kEncFfn), P("out_channels", kDModel), P("bias", kTrue)};
const std::array kAttnP{P("heads", kEncHeads)};

const std::array kLn1W{W("weight", "model.encoder.layers.{block}.self_attn_layer_norm.weight"),
                       W("bias", "model.encoder.layers.{block}.self_attn_layer_norm.bias")};
const std::array kQW{W("weight", "model.encoder.layers.{block}.self_attn.q_proj.weight"),
                     W("bias", "model.encoder.layers.{block}.self_attn.q_proj.bias")};
const std::array kKW{W("weight", "model.encoder.layers.{block}.self_attn.k_proj.weight")};
const std::array kVW{W("weight", "model.encoder.layers.{block}.self_attn.v_proj.weight"),
                     W("bias", "model.encoder.layers.{block}.self_attn.v_proj.bias")};
const std::array kOW{W("weight", "model.encoder.layers.{block}.self_attn.out_proj.weight"),
                     W("bias", "model.encoder.layers.{block}.self_attn.out_proj.bias")};
const std::array kLn2W{W("weight", "model.encoder.layers.{block}.final_layer_norm.weight"),
                       W("bias", "model.encoder.layers.{block}.final_layer_norm.bias")};
const std::array kFc1W{W("weight", "model.encoder.layers.{block}.fc1.weight"),
                       W("bias", "model.encoder.layers.{block}.fc1.bias")};
const std::array kFc2W{W("weight", "model.encoder.layers.{block}.fc2.weight"),
                       W("bias", "model.encoder.layers.{block}.fc2.bias")};

const RecipeNode kLn1 =
    LayerNode("enc.ln1.{block}", "norm.layer", kLnP, kLn1W, Link("enc.stream.{block}"));
const RecipeNode kQ =
    LayerNode("enc.q.{block}", "projection.spatial", kProjBiasP, kQW, Link("enc.ln1.{block}"));
const RecipeNode kK =
    LayerNode("enc.k.{block}", "projection.spatial", kProjNoBiasP, kKW, Link("enc.ln1.{block}"));
const RecipeNode kV =
    LayerNode("enc.v.{block}", "projection.spatial", kProjBiasP, kVW, Link("enc.ln1.{block}"));
const RecipeNode kQk{.name = "enc.qk.{block}",
                     .component_kind = "concat.spatial",
                     .params = kConcatChP,
                     .input = Link("enc.q.{block}"),
                     .auxiliary = Link("enc.k.{block}"),
                     .has_auxiliary = true,
                     .group = RecipeGroupKind::kLayer,
                     .group_index = kBlock};
const RecipeNode kQkv{.name = "enc.qkv.{block}",
                      .component_kind = "concat.spatial",
                      .params = kConcatChP,
                      .input = Link("enc.qk.{block}"),
                      .auxiliary = Link("enc.v.{block}"),
                      .has_auxiliary = true,
                      .group = RecipeGroupKind::kLayer,
                      .group_index = kBlock};
const RecipeNode kAttn =
    LayerNode("enc.att.{block}", "attention.spatial", kAttnP, {}, Link("enc.qkv.{block}"));
const RecipeNode kO =
    LayerNode("enc.o.{block}", "projection.spatial", kProjBiasP, kOW, Link("enc.att.{block}"));
const RecipeNode kRes1 = Residual("enc.r1.{block}", "enc.o.{block}", "enc.stream.{block}");

const RecipeNode kLn2 =
    LayerNode("enc.ln2.{block}", "norm.layer", kLnP, kLn2W, Link("enc.r1.{block}"));
const RecipeNode kFc1 =
    LayerNode("enc.fc1.{block}", "projection.spatial", kFc1P, kFc1W, Link("enc.ln2.{block}"));
const RecipeNode kAct =
    LayerNode("enc.act.{block}", "activation.elementwise", kGeluP, {}, Link("enc.fc1.{block}"));
const RecipeNode kFc2 =
    LayerNode("enc.fc2.{block}", "projection.spatial", kFc2P, kFc2W, Link("enc.act.{block}"));
const RecipeNode kRes2 = Residual("enc.next.{block}", "enc.fc2.{block}", "enc.r1.{block}");

const std::array kBlockSteps{Node(kLn1), Node(kQ),    Node(kK),   Node(kV),    Node(kQk),
                             Node(kQkv), Node(kAttn), Node(kO),   Node(kRes1), Node(kLn2),
                             Node(kFc1), Node(kAct),  Node(kFc2), Node(kRes2)};
const RecipeRepeat kBlocks{.index = "block",
                           .count = kEncLayers,
                           .body = kBlockSteps,
                           .input = Link("enc.pos"),
                           .input_name = "enc.stream.{block}",
                           .body_yield = "enc.next.{block}",
                           .yield = "enc.blocks"};

const std::array kFinalLnW{W("weight", "model.encoder.layer_norm.weight"),
                           W("bias", "model.encoder.layer_norm.bias")};
const RecipeNode kFinalLn{.name = "enc.out",
                          .component_kind = "norm.layer",
                          .params = kLnP,
                          .weights = kFinalLnW,
                          .input = Link("enc.blocks")};

const std::array kSteps{Node(kInput), Node(kConv1), Node(kGelu1),    Node(kConv2),
                        Node(kGelu2), Node(kPos),   Repeat(kBlocks), Node(kFinalLn)};

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kMaxFrames, .height = kOne, .channels = kMelBins, .images = kOne},
    .encoding = format::Encoding::kF32};
const std::array kOutputs{
    RecipeSpatialShape{.width = kMaxSrc, .height = kOne, .channels = kDModel, .images = kOne}};
const StageRecipe kRecipe{.name = "encoder",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kMelBins,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"_name_or_path", "transformers source path provenance"},
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"transformers_version", "transformers writer version provenance"},
    AuxiliaryNamespace{"torch_dtype", "checkpoint weight dtype"},
    AuxiliaryNamespace{"model_type", "checkpoint architecture identifier"},
    AuxiliaryNamespace{"is_encoder_decoder", "two-stage whisper pipeline"},
    AuxiliaryNamespace{"use_cache", "inference KV cache flag"},
    AuxiliaryNamespace{"num_hidden_layers", "mirrors encoder_layers"},
    AuxiliaryNamespace{"activation_dropout", "training only"},
    AuxiliaryNamespace{"attention_dropout", "training only"},
    AuxiliaryNamespace{"dropout", "training only"},
    AuxiliaryNamespace{"encoder_layerdrop", "training only"},
    AuxiliaryNamespace{"decoder_layerdrop", "training only"},
    AuxiliaryNamespace{"init_std", "training only"},
    AuxiliaryNamespace{"apply_spec_augment", "training only"},
    AuxiliaryNamespace{"mask_feature_length", "training only"},
    AuxiliaryNamespace{"mask_feature_min_masks", "training only"},
    AuxiliaryNamespace{"mask_feature_prob", "training only"},
    AuxiliaryNamespace{"mask_time_length", "training only"},
    AuxiliaryNamespace{"mask_time_min_masks", "training only"},
    AuxiliaryNamespace{"mask_time_prob", "training only"},
    AuxiliaryNamespace{"classifier_proj_size", "classification head only"},
    AuxiliaryNamespace{"use_weighted_layer_sum", "classification head only"},
    AuxiliaryNamespace{"median_filter_width", "timestamp alignment only"},
    AuxiliaryNamespace{"begin_suppress_tokens", "decoding controls (runtime)"},
    AuxiliaryNamespace{"bos_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"decoder_start_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"eos_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"pad_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"decoder_attention_heads", "decoder stage"},
    AuxiliaryNamespace{"decoder_ffn_dim", "decoder stage"},
    AuxiliaryNamespace{"decoder_layers", "decoder stage"},
    AuxiliaryNamespace{"max_target_positions", "decoder stage"},
    AuxiliaryNamespace{"scale_embedding", "decoder stage"},
    AuxiliaryNamespace{"vocab_size", "decoder stage"},
};
constexpr std::array<std::string_view, 1> kIgnoredTensors{"proj_out.weight"};
constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"model.decoder."};

const Mapping kMapping{.architecture = "whisper_encoder",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "encoder",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kIgnoredTensors,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace encoder

// =================================================================== CROSS_KV
namespace cross_kv {

constexpr auto kDecLayers = V("decoder_layers");
constexpr auto kTwoDModel = E(K::kMultiply, kTwo, kDModel);
constexpr auto kAllCrossCh = E(K::kMultiply, kDecLayers, kTwoDModel);
constexpr auto kIsFirst = E(K::kEqual, kBlock, kZero);

const std::array kProjBiasP{P("in_channels", kDModel), P("out_channels", kDModel),
                            P("bias", kTrue)};
const std::array kProjNoBiasP{P("in_channels", kDModel), P("out_channels", kDModel),
                              P("bias", kFalse)};
const std::array kCrossKW{W("weight", "model.decoder.layers.{block}.encoder_attn.k_proj.weight")};
const std::array kCrossVW{W("weight", "model.decoder.layers.{block}.encoder_attn.v_proj.weight"),
                          W("bias", "model.decoder.layers.{block}.encoder_attn.v_proj.bias")};

const RecipeNode kCrossK =
    LayerNode("ckv.k.{block}", "projection.spatial", kProjNoBiasP, kCrossKW, Input());
const RecipeNode kCrossV =
    LayerNode("ckv.v.{block}", "projection.spatial", kProjBiasP, kCrossVW, Input());
const RecipeNode kKvFirst{.name = "ckv.first.{block}",
                          .component_kind = "concat.spatial",
                          .params = kConcatChP,
                          .input = Link("ckv.k.{block}"),
                          .auxiliary = Link("ckv.v.{block}"),
                          .has_auxiliary = true,
                          .group = RecipeGroupKind::kLayer,
                          .group_index = kBlock};
const RecipeNode kKvOther{.name = "ckv.other.{block}",
                          .component_kind = "concat.spatial",
                          .params = kConcatChP,
                          .input = Link("ckv.k.{block}"),
                          .auxiliary = Link("ckv.v.{block}"),
                          .has_auxiliary = true,
                          .group = RecipeGroupKind::kLayer,
                          .group_index = kBlock};
const RecipeNode kKvCat{.name = "ckv.cat.{block}",
                        .component_kind = "concat.spatial",
                        .params = kConcatChP,
                        .input = Link("ckv.if_in.{block}"),
                        .auxiliary = Link("ckv.other.{block}"),
                        .has_auxiliary = true,
                        .group = RecipeGroupKind::kLayer,
                        .group_index = kBlock};
const std::array kThenSteps{Node(kKvFirst)};
const std::array kElseSteps{Node(kKvOther), Node(kKvCat)};
const RecipeIf kAccum{.condition = kIsFirst,
                      .then_steps = kThenSteps,
                      .else_steps = kElseSteps,
                      .input = Link("ckv.acc.{block}"),
                      .then_yield = "ckv.first.{block}",
                      .else_yield = "ckv.cat.{block}",
                      .yield = "ckv.next.{block}",
                      .input_name = "ckv.if_in.{block}"};
const std::array kBlockSteps{Node(kCrossK), Node(kCrossV), If(kAccum)};
const RecipeRepeat kBlocks{.index = "block",
                           .count = kDecLayers,
                           .body = kBlockSteps,
                           .input = Input(),
                           .input_name = "ckv.acc.{block}",
                           .body_yield = "ckv.next.{block}",
                           .yield = "ckv.out"};
const std::array kSteps{Repeat(kBlocks)};

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kMaxSrc, .height = kOne, .channels = kDModel, .images = kOne},
    .encoding = format::Encoding::kF32};
const std::array kOutputs{
    RecipeSpatialShape{.width = kMaxSrc, .height = kOne, .channels = kAllCrossCh, .images = kOne}};
const StageRecipe kRecipe{.name = "cross_kv",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kDModel,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"_name_or_path", "transformers source path provenance"},
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"transformers_version", "transformers writer version provenance"},
    AuxiliaryNamespace{"torch_dtype", "checkpoint weight dtype"},
    AuxiliaryNamespace{"model_type", "checkpoint architecture identifier"},
    AuxiliaryNamespace{"is_encoder_decoder", "two-stage whisper pipeline"},
    AuxiliaryNamespace{"use_cache", "inference KV cache flag"},
    AuxiliaryNamespace{"num_hidden_layers", "mirrors encoder_layers"},
    AuxiliaryNamespace{"activation_dropout", "training only"},
    AuxiliaryNamespace{"attention_dropout", "training only"},
    AuxiliaryNamespace{"dropout", "training only"},
    AuxiliaryNamespace{"encoder_layerdrop", "training only"},
    AuxiliaryNamespace{"decoder_layerdrop", "training only"},
    AuxiliaryNamespace{"init_std", "training only"},
    AuxiliaryNamespace{"apply_spec_augment", "training only"},
    AuxiliaryNamespace{"mask_feature_length", "training only"},
    AuxiliaryNamespace{"mask_feature_min_masks", "training only"},
    AuxiliaryNamespace{"mask_feature_prob", "training only"},
    AuxiliaryNamespace{"mask_time_length", "training only"},
    AuxiliaryNamespace{"mask_time_min_masks", "training only"},
    AuxiliaryNamespace{"mask_time_prob", "training only"},
    AuxiliaryNamespace{"classifier_proj_size", "classification head only"},
    AuxiliaryNamespace{"use_weighted_layer_sum", "classification head only"},
    AuxiliaryNamespace{"median_filter_width", "timestamp alignment only"},
    AuxiliaryNamespace{"begin_suppress_tokens", "decoding controls (runtime)"},
    AuxiliaryNamespace{"bos_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"decoder_start_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"eos_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"pad_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"activation_function", "encoder/decoder activation"},
    AuxiliaryNamespace{"decoder_attention_heads", "decoder stage"},
    AuxiliaryNamespace{"decoder_ffn_dim", "decoder stage"},
    AuxiliaryNamespace{"encoder_attention_heads", "encoder stage"},
    AuxiliaryNamespace{"encoder_ffn_dim", "encoder stage"},
    AuxiliaryNamespace{"encoder_layers", "encoder stage"},
    AuxiliaryNamespace{"max_target_positions", "decoder stage"},
    AuxiliaryNamespace{"num_mel_bins", "encoder stage"},
    AuxiliaryNamespace{"scale_embedding", "decoder stage"},
    AuxiliaryNamespace{"vocab_size", "decoder stage"},
};
constexpr std::array<std::string_view, 26> kIgnoredTensors{
    "proj_out.weight",
    "model.decoder.embed_tokens.weight",
    "model.decoder.embed_positions.weight",
    "model.decoder.layer_norm.weight",
    "model.decoder.layer_norm.bias",
    "model.decoder.layers.{layer}.self_attn_layer_norm.weight",
    "model.decoder.layers.{layer}.self_attn_layer_norm.bias",
    "model.decoder.layers.{layer}.self_attn.q_proj.weight",
    "model.decoder.layers.{layer}.self_attn.q_proj.bias",
    "model.decoder.layers.{layer}.self_attn.k_proj.weight",
    "model.decoder.layers.{layer}.self_attn.v_proj.weight",
    "model.decoder.layers.{layer}.self_attn.v_proj.bias",
    "model.decoder.layers.{layer}.self_attn.out_proj.weight",
    "model.decoder.layers.{layer}.self_attn.out_proj.bias",
    "model.decoder.layers.{layer}.encoder_attn_layer_norm.weight",
    "model.decoder.layers.{layer}.encoder_attn_layer_norm.bias",
    "model.decoder.layers.{layer}.encoder_attn.q_proj.weight",
    "model.decoder.layers.{layer}.encoder_attn.q_proj.bias",
    "model.decoder.layers.{layer}.encoder_attn.out_proj.weight",
    "model.decoder.layers.{layer}.encoder_attn.out_proj.bias",
    "model.decoder.layers.{layer}.final_layer_norm.weight",
    "model.decoder.layers.{layer}.final_layer_norm.bias",
    "model.decoder.layers.{layer}.fc1.weight",
    "model.decoder.layers.{layer}.fc1.bias",
    "model.decoder.layers.{layer}.fc2.weight",
    "model.decoder.layers.{layer}.fc2.bias",
};
constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"model.encoder."};

const Mapping kMapping{.architecture = "whisper_cross_kv",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "cross_kv",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kIgnoredTensors,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace cross_kv

// =================================================================== DECODER
namespace decoder {

constexpr auto kDecLayers = V("decoder_layers");
constexpr auto kDecHeads = V("decoder_attention_heads");
constexpr auto kDecFfn = V("decoder_ffn_dim");
constexpr auto kMaxTgt = V("max_target_positions");
constexpr auto kVocab = V("vocab_size");
constexpr auto kScaleEmb = V("scale_embedding");
constexpr auto kHeadDim = E(K::kDivideExact, kDModel, kDecHeads);
constexpr auto kTwoHeads = E(K::kMultiply, kTwo, kDecHeads);
constexpr auto kTwoDModel = E(K::kMultiply, kTwo, kDModel);
constexpr auto kAllCrossCh = E(K::kMultiply, kDecLayers, kTwoDModel);
constexpr auto kTotalSelfPos = E(K::kMultiply, kDecLayers, kMaxTgt);
// Require scale_embedding == false (whisper-large-v3-turbo does not scale embeddings).
constexpr auto kAbsent = ex::Absent();
constexpr auto kUnscaledVocab = ex::Select(kScaleEmb, kAbsent, kVocab);

const std::array kEmbedP{P("codebooks", kOne), P("index", kZero), P("entries", kUnscaledVocab),
                         P("dim", kDModel),    P("rows", kFalse), P("normalized", kFalse)};
const std::array kEmbedW{W("table", "model.decoder.embed_tokens.weight")};
const RecipeNode kEmbed{.name = "dec.emb",
                        .component_kind = "lookup.codebook",
                        .params = kEmbedP,
                        .weights = kEmbedW,
                        .input = Input()};

const std::array kPosP{P("channels", kDModel), P("positions", kMaxTgt), P("slice", kTrue)};
const std::array kPosW{W("table", "model.decoder.embed_positions.weight")};
const RecipeNode kPos{.name = "dec.pos",
                      .component_kind = "embedding.position",
                      .params = kPosP,
                      .weights = kPosW,
                      .input = Link("dec.emb"),
                      .auxiliary = Port(0),
                      .has_auxiliary = true};

// Decoder block: cached causal self-attention + cached cross-attention + FFN.
const std::array kLnP{P("width", kDModel), P("eps", kEps), P("planes", kTrue)};
const std::array kProjBiasP{P("in_channels", kDModel), P("out_channels", kDModel),
                            P("bias", kTrue)};
const std::array kProjNoBiasP{P("in_channels", kDModel), P("out_channels", kDModel),
                              P("bias", kFalse)};
const std::array kFc1P{P("in_channels", kDModel), P("out_channels", kDecFfn), P("bias", kTrue)};
const std::array kFc2P{P("in_channels", kDecFfn), P("out_channels", kDModel), P("bias", kTrue)};
const std::array kCrossAttnP{P("heads", kDecHeads), P("layers", kDecLayers), P("layer", kBlock)};
const std::array kKvUpdateP{P("heads", kDecHeads), P("layers", kDecLayers), P("layer", kBlock)};
const std::array kSelfAttnP{P("heads", kDecHeads), P("kv_head_major", kTrue),
                            P("layers", kDecLayers), P("layer", kBlock)};

const std::array kSelfLnW{W("weight", "model.decoder.layers.{block}.self_attn_layer_norm.weight"),
                          W("bias", "model.decoder.layers.{block}.self_attn_layer_norm.bias")};
const std::array kSelfQW{W("weight", "model.decoder.layers.{block}.self_attn.q_proj.weight"),
                         W("bias", "model.decoder.layers.{block}.self_attn.q_proj.bias")};
const std::array kSelfKW{W("weight", "model.decoder.layers.{block}.self_attn.k_proj.weight")};
const std::array kSelfVW{W("weight", "model.decoder.layers.{block}.self_attn.v_proj.weight"),
                         W("bias", "model.decoder.layers.{block}.self_attn.v_proj.bias")};
const std::array kSelfOW{W("weight", "model.decoder.layers.{block}.self_attn.out_proj.weight"),
                         W("bias", "model.decoder.layers.{block}.self_attn.out_proj.bias")};

const std::array kCrossLnW{
    W("weight", "model.decoder.layers.{block}.encoder_attn_layer_norm.weight"),
    W("bias", "model.decoder.layers.{block}.encoder_attn_layer_norm.bias")};
const std::array kCrossQW{W("weight", "model.decoder.layers.{block}.encoder_attn.q_proj.weight"),
                          W("bias", "model.decoder.layers.{block}.encoder_attn.q_proj.bias")};
const std::array kCrossOW{W("weight", "model.decoder.layers.{block}.encoder_attn.out_proj.weight"),
                          W("bias", "model.decoder.layers.{block}.encoder_attn.out_proj.bias")};

const std::array kFfnLnW{W("weight", "model.decoder.layers.{block}.final_layer_norm.weight"),
                         W("bias", "model.decoder.layers.{block}.final_layer_norm.bias")};
const std::array kFc1W{W("weight", "model.decoder.layers.{block}.fc1.weight"),
                       W("bias", "model.decoder.layers.{block}.fc1.bias")};
const std::array kFc2W{W("weight", "model.decoder.layers.{block}.fc2.weight"),
                       W("bias", "model.decoder.layers.{block}.fc2.bias")};

// Cached self-attention (updates persistent self-KV port 3 at layer pos port 0,
// attends with causal mask port 1).
const RecipeNode kSelfLn =
    LayerNode("dec.sln.{block}", "norm.layer", kLnP, kSelfLnW, Link("dec.stream.{block}"));
const RecipeNode kSelfQ =
    LayerNode("dec.sq.{block}", "projection.spatial", kProjBiasP, kSelfQW, Link("dec.sln.{block}"));
const RecipeNode kSelfK = LayerNode("dec.sk.{block}", "projection.spatial", kProjNoBiasP, kSelfKW,
                                    Link("dec.sln.{block}"));
const RecipeNode kSelfV =
    LayerNode("dec.sv.{block}", "projection.spatial", kProjBiasP, kSelfVW, Link("dec.sln.{block}"));
const RecipeNode kSelfKvNew{.name = "dec.skv_new.{block}",
                            .component_kind = "concat.spatial",
                            .params = kConcatChP,
                            .input = Link("dec.sk.{block}"),
                            .auxiliary = Link("dec.sv.{block}"),
                            .has_auxiliary = true,
                            .group = RecipeGroupKind::kLayer,
                            .group_index = kBlock};
const RecipeNode kSelfKvUpdate{.name = "dec.skv_next.{block}",
                               .component_kind = "cache.kv_update",
                               .params = kKvUpdateP,
                               .input = Link("dec.skv.{block}"),
                               .auxiliary = Link("dec.skv_new.{block}"),
                               .carry = Port(0),
                               .has_auxiliary = true,
                               .has_carry = true,
                               .group = RecipeGroupKind::kLayer,
                               .group_index = kBlock};
const RecipeNode kSelfAttn{.name = "dec.satt.{block}",
                           .component_kind = "attention.cross",
                           .params = kSelfAttnP,
                           .input = Link("dec.sq.{block}"),
                           .auxiliary = Link("dec.skv_next.{block}"),
                           .carry = Port(1),
                           .has_auxiliary = true,
                           .has_carry = true,
                           .group = RecipeGroupKind::kLayer,
                           .group_index = kBlock};
const RecipeNode kSelfO = LayerNode("dec.so.{block}", "projection.spatial", kProjBiasP, kSelfOW,
                                    Link("dec.satt.{block}"));
const RecipeNode kSelfRes = Residual("dec.sr.{block}", "dec.so.{block}", "dec.stream.{block}");

// Cross-attention over precomputed per-layer cross-KV (host port 2).
const RecipeNode kCrossLn =
    LayerNode("dec.cln.{block}", "norm.layer", kLnP, kCrossLnW, Link("dec.sr.{block}"));
const RecipeNode kCrossQ = LayerNode("dec.cq.{block}", "projection.spatial", kProjBiasP, kCrossQW,
                                     Link("dec.cln.{block}"));
const RecipeNode kCrossAttn{.name = "dec.catt.{block}",
                            .component_kind = "attention.cross",
                            .params = kCrossAttnP,
                            .input = Link("dec.cq.{block}"),
                            .auxiliary = Port(2),
                            .has_auxiliary = true,
                            .group = RecipeGroupKind::kLayer,
                            .group_index = kBlock};
const RecipeNode kCrossO = LayerNode("dec.co.{block}", "projection.spatial", kProjBiasP, kCrossOW,
                                     Link("dec.catt.{block}"));
const RecipeNode kCrossRes = Residual("dec.cr.{block}", "dec.co.{block}", "dec.sr.{block}");

// FFN.
const RecipeNode kFfnLn =
    LayerNode("dec.fln.{block}", "norm.layer", kLnP, kFfnLnW, Link("dec.cr.{block}"));
const RecipeNode kFc1 =
    LayerNode("dec.fc1.{block}", "projection.spatial", kFc1P, kFc1W, Link("dec.fln.{block}"));
const RecipeNode kAct =
    LayerNode("dec.act.{block}", "activation.elementwise", kGeluP, {}, Link("dec.fc1.{block}"));
const RecipeNode kFc2 =
    LayerNode("dec.fc2.{block}", "projection.spatial", kFc2P, kFc2W, Link("dec.act.{block}"));
const RecipeNode kFfnRes = Residual("dec.next.{block}", "dec.fc2.{block}", "dec.cr.{block}");

const std::array kBlockSteps{
    Node(kSelfLn),       Node(kSelfQ),     Node(kSelfK),  Node(kSelfV),    Node(kSelfKvNew),
    Node(kSelfKvUpdate), Node(kSelfAttn),  Node(kSelfO),  Node(kSelfRes),  Node(kCrossLn),
    Node(kCrossQ),       Node(kCrossAttn), Node(kCrossO), Node(kCrossRes), Node(kFfnLn),
    Node(kFc1),          Node(kAct),       Node(kFc2),    Node(kFfnRes)};
const RecipeRepeat kBlocks{.index = "block",
                           .count = kDecLayers,
                           .body = kBlockSteps,
                           .input = Link("dec.pos"),
                           .input_name = "dec.stream.{block}",
                           .body_yield = "dec.next.{block}",
                           .yield = "dec.blocks",
                           .also_input = Port(3),
                           .also_name = "dec.skv.{block}",
                           .also_body_yield = "dec.skv_next.{block}",
                           .also_yield = "dec.skv_out"};

const std::array kFinalLnW{W("weight", "model.decoder.layer_norm.weight"),
                           W("bias", "model.decoder.layer_norm.bias")};
const RecipeNode kFinalLn{.name = "dec.ln",
                          .component_kind = "norm.layer",
                          .params = kLnP,
                          .weights = kFinalLnW,
                          .input = Link("dec.blocks")};

const std::array kHeadP{P("in_channels", kDModel), P("out_channels", kVocab), P("bias", kFalse)};
constexpr Expr kHasProjOut{.kind = ExprKind::kTensorPresent, .name = "proj_out.weight"};
const std::array kHeadUntiedW{W("weight", "proj_out.weight")};
const std::array kHeadTiedW{W("weight", "model.decoder.embed_tokens.weight")};
const RecipeNode kHeadUntied{.name = "dec.logits.untied",
                             .component_kind = "projection.spatial",
                             .params = kHeadP,
                             .weights = kHeadUntiedW,
                             .input = Link("dec.ln.in")};
const RecipeNode kHeadTied{.name = "dec.logits.tied",
                           .component_kind = "projection.spatial",
                           .params = kHeadP,
                           .weights = kHeadTiedW,
                           .input = Link("dec.ln.in")};
const std::array kHeadUntiedSteps{Node(kHeadUntied)};
const std::array kHeadTiedSteps{Node(kHeadTied)};
const RecipeIf kHead{
    .condition = kHasProjOut,
    .then_steps = kHeadUntiedSteps,
    .else_steps = kHeadTiedSteps,
    .input = Link("dec.ln"),
    .then_yield = "dec.logits.untied",
    .else_yield = "dec.logits.tied",
    .yield = "dec.logits",
    .input_name = "dec.ln.in",
};

const std::array kSteps{Node(kEmbed), Node(kPos), Repeat(kBlocks), Node(kFinalLn), If(kHead)};
const std::array kExports{Link("dec.logits"), Link("dec.skv_out")};

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kOne, .height = kOne, .channels = kOne, .images = kOne},
    .encoding = format::Encoding::kI32};
const std::array kHostPorts{
    RecipeSpatialOperand{
        .shape = {.width = kOne, .height = kDecLayers, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kI32},
    RecipeSpatialOperand{
        .shape = {.width = kMaxTgt, .height = kOne, .channels = kOne, .images = kOne},
        .encoding = format::Encoding::kF32},
    RecipeSpatialOperand{
        .shape = {.width = kMaxSrc, .height = kOne, .channels = kAllCrossCh, .images = kOne},
        .encoding = format::Encoding::kF32},
    RecipeSpatialOperand{.shape = {.width = kHeadDim,
                                   .height = kTotalSelfPos,
                                   .channels = kTwoHeads,
                                   .images = kOne},
                         .encoding = format::Encoding::kF32},
};
const std::array kOutputs{
    RecipeSpatialShape{.width = kOne, .height = kOne, .channels = kVocab, .images = kOne},
    RecipeSpatialShape{
        .width = kHeadDim, .height = kTotalSelfPos, .channels = kTwoHeads, .images = kOne},
};
const StageRecipe kRecipe{.name = "decoder",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kOne,
                          .primary_input = kPrimary,
                          .host_ports = kHostPorts,
                          .steps = kSteps,
                          .exports = kExports,
                          .expected_outputs = kOutputs};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"_name_or_path", "transformers source path provenance"},
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"transformers_version", "transformers writer version provenance"},
    AuxiliaryNamespace{"torch_dtype", "checkpoint weight dtype"},
    AuxiliaryNamespace{"model_type", "checkpoint architecture identifier"},
    AuxiliaryNamespace{"is_encoder_decoder", "two-stage whisper pipeline"},
    AuxiliaryNamespace{"use_cache", "inference KV cache flag"},
    AuxiliaryNamespace{"num_hidden_layers", "mirrors encoder_layers"},
    AuxiliaryNamespace{"activation_dropout", "training only"},
    AuxiliaryNamespace{"attention_dropout", "training only"},
    AuxiliaryNamespace{"dropout", "training only"},
    AuxiliaryNamespace{"encoder_layerdrop", "training only"},
    AuxiliaryNamespace{"decoder_layerdrop", "training only"},
    AuxiliaryNamespace{"init_std", "training only"},
    AuxiliaryNamespace{"apply_spec_augment", "training only"},
    AuxiliaryNamespace{"mask_feature_length", "training only"},
    AuxiliaryNamespace{"mask_feature_min_masks", "training only"},
    AuxiliaryNamespace{"mask_feature_prob", "training only"},
    AuxiliaryNamespace{"mask_time_length", "training only"},
    AuxiliaryNamespace{"mask_time_min_masks", "training only"},
    AuxiliaryNamespace{"mask_time_prob", "training only"},
    AuxiliaryNamespace{"classifier_proj_size", "classification head only"},
    AuxiliaryNamespace{"use_weighted_layer_sum", "classification head only"},
    AuxiliaryNamespace{"median_filter_width", "timestamp alignment only"},
    AuxiliaryNamespace{"begin_suppress_tokens", "decoding controls (runtime)"},
    AuxiliaryNamespace{"bos_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"decoder_start_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"eos_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"pad_token_id", "decoding controls (runtime)"},
    AuxiliaryNamespace{"encoder_attention_heads", "encoder stage"},
    AuxiliaryNamespace{"encoder_ffn_dim", "encoder stage"},
    AuxiliaryNamespace{"encoder_layers", "encoder stage"},
    AuxiliaryNamespace{"num_mel_bins", "encoder stage"},
};
constexpr std::array<std::string_view, 3> kIgnoredTensors{
    "model.decoder.layers.{layer}.encoder_attn.k_proj.weight",
    "model.decoder.layers.{layer}.encoder_attn.v_proj.weight",
    "model.decoder.layers.{layer}.encoder_attn.v_proj.bias",
};
constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"model.encoder."};

const Mapping kMapping{.architecture = "whisper_decoder",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "decoder",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensors = kIgnoredTensors,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace decoder

}  // namespace

const Mapping& WhisperEncoderMapping() { return encoder::kMapping; }
const Mapping& WhisperCrossKvMapping() { return cross_kv::kMapping; }
const Mapping& WhisperDecoderMapping() { return decoder::kMapping; }

}  // namespace llmp::spec::mappings
