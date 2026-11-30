// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Qwen3-Omni AuT audio encoder (`thinker.audio_tower.*`, HF transformers'
// Qwen3OmniMoeAudioEncoder, imported with `--component audio`):
//
// - audio.input (16 kHz, 128 mel bins, 400 FFT / 160 hop, 30 s max window,
//                3000 max frames, style "whisper_unpadded") -> [128, T, 1, 1]
// - audio.chunk (chunk_len = 2 * n_window = 100) -> [min(T, 100), 128, 1, chunks]
// - 3x conv.spatial (1 -> 480 -> 480 -> 480, 3x3, stride 2, pad 1, bias) + gelu_erf
// - audio.unchunk (chunk_len = 100, stride = 8, auxiliary = audio.input)
//     -> [total_valid, 1, 7680, 1]
// - conv_out projection.spatial (7680 -> d_model=1280, no bias)
// - embedding.sinusoid (d_model=1280, timescale=10000, period=13)
// - mask.causal (block_diagonal=true, window=104)
// - encoder_layers (32) x [pre-LN windowed self-attn (q/k/v/o biased) + residual,
//                          pre-LN FFN (fc1 + gelu_erf + fc2, biased) + residual]
// - ln_post -> proj1 (1280 -> 1280, biased) -> gelu_erf -> proj2 (1280 -> 2048, biased)

#include "spec/mappings/audio_qwen_omni.h"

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
constexpr RecipeStep Node(const RecipeNode& node) {
  return {.kind = RecipeStep::Kind::kNode, .node = &node};
}
constexpr RecipeStep Repeat(const RecipeRepeat& repeat) {
  return {.kind = RecipeStep::Kind::kRepeat, .repeat = &repeat};
}

std::vector<std::int64_t> Utf8(std::string_view text) { return {text.begin(), text.end()}; }

// Config keys under thinker_config.audio_config.
constexpr auto kBins = V("thinker_config.audio_config.num_mel_bins");
constexpr auto kConvCh = V("thinker_config.audio_config.downsample_hidden_size");
constexpr auto kDModel = V("thinker_config.audio_config.d_model");
constexpr auto kLayers = V("thinker_config.audio_config.encoder_layers");
constexpr auto kHeads = V("thinker_config.audio_config.encoder_attention_heads");
constexpr auto kFfn = V("thinker_config.audio_config.encoder_ffn_dim");
constexpr auto kOutDim = V("thinker_config.audio_config.output_dim");
constexpr auto kNWindow = V("thinker_config.audio_config.n_window");
constexpr auto kNWindowInfer = V("thinker_config.audio_config.n_window_infer");
constexpr auto kActFn = V("thinker_config.audio_config.activation_function");
constexpr auto kModelType = V("thinker_config.audio_config.model_type");
constexpr auto kScaleEmbed = V("thinker_config.audio_config.scale_embedding");

constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kEight = I(8);
constexpr auto kTrue = B(true);
constexpr auto kFalse = B(false);
constexpr auto kEps = R(1e-5);
constexpr auto kGeluName = S("gelu_erf");
constexpr std::array<std::string_view, 0> kNoOthers{};

// Recipe condition: qwen3_omni_moe_audio_encoder with gelu and scale_embedding == false.
constexpr Expr kIsAudioEnc{.kind = K::kMatchText,
                           .literal = true,
                           .name = "qwen3_omni_moe_audio_encoder",
                           .left = &kModelType,
                           .names = kNoOthers};
constexpr Expr kIsGelu{
    .kind = K::kMatchText, .literal = true, .name = "gelu", .left = &kActFn, .names = kNoOthers};
constexpr auto kNoScaleEmbed = E(K::kEqual, kScaleEmbed, kFalse);
constexpr auto kCond1 = E(K::kAnd, kIsAudioEnc, kIsGelu);
constexpr auto kRecipeCondition = E(K::kAnd, kCond1, kNoScaleEmbed);

// Derived geometry: chunk_len = 2 * n_window (100), chunk_out = (chunk_len - 1) // 8 + 1 (13),
// attn_window = chunk_out * (n_window_infer // chunk_len) (104).
constexpr auto kChunkLen = E(K::kMultiply, kNWindow, kTwo);
constexpr auto kChunkLenM1 = E(K::kSubtract, kChunkLen, kOne);
constexpr auto kChunkOutDiv = E(K::kDivideFloor, kChunkLenM1, kEight);
constexpr auto kChunkOut = E(K::kAdd, kChunkOutDiv, kOne);
constexpr auto kWindowRatio = E(K::kDivideExact, kNWindowInfer, kChunkLen);
constexpr auto kAttnWindow = E(K::kMultiply, kChunkOut, kWindowRatio);
constexpr auto kConvOutIn = ex::TensorDim("thinker.audio_tower.conv_out.weight", 1);

// 30 s window at 16 kHz = 480,000 samples -> 3,000 frames -> 30 * 13 = 390 output tokens.
constexpr auto kWindowSamples = I(480000);
constexpr auto kMaxFrames = I(3000);
constexpr auto kMaxChunks = E(K::kDivideExact, kMaxFrames, kChunkLen);
constexpr auto kMaxRows = E(K::kMultiply, kMaxChunks, kChunkOut);

const RecipeValue kBeginText{.literal = Utf8("<|audio_start|>")};
const RecipeValue kEndText{.literal = Utf8("<|audio_end|>")};

const std::array kInputP{P("bins", kBins),
                         P("rate", I(16000)),
                         P("frame", I(400)),
                         P("hop", I(160)),
                         P("fft", I(400)),
                         P("min_hz", R(0.0)),
                         P("max_hz", R(8000.0)),
                         P("mel_floor", R(1e-10)),
                         P("window", kWindowSamples),
                         P("max_frames", kMaxFrames),
                         P("media_begin", kBeginText),
                         P("media_end", kEndText),
                         P("wrap", S("clip")),
                         P("style", S("whisper_unpadded"))};
const RecipeNode kInput{
    .name = "aut.in", .component_kind = "audio.input", .params = kInputP, .input = Input()};

const std::array kChunkP{P("chunk_len", kChunkLen)};
const RecipeNode kChunk{.name = "aut.chunk",
                        .component_kind = "audio.chunk",
                        .params = kChunkP,
                        .input = Link("aut.in")};

const std::array kGeluP{P("activation", kGeluName)};
const std::array kConv1P{P("in_channels", kOne), P("out_channels", kConvCh), P("kernel", kThree),
                         P("stride", kTwo), P("padding", kOne)};
const std::array kConv1W{W("kernel", "thinker.audio_tower.conv2d1.weight"),
                         W("bias", "thinker.audio_tower.conv2d1.bias")};
const RecipeNode kConv1{.name = "aut.conv1",
                        .component_kind = "conv.spatial",
                        .params = kConv1P,
                        .weights = kConv1W,
                        .input = Link("aut.chunk")};
const RecipeNode kGelu1{.name = "aut.gelu1",
                        .component_kind = "activation.elementwise",
                        .params = kGeluP,
                        .input = Link("aut.conv1")};

const std::array kConv2P{P("in_channels", kConvCh), P("out_channels", kConvCh),
                         P("kernel", kThree), P("stride", kTwo), P("padding", kOne)};
const std::array kConv2W{W("kernel", "thinker.audio_tower.conv2d2.weight"),
                         W("bias", "thinker.audio_tower.conv2d2.bias")};
const RecipeNode kConv2{.name = "aut.conv2",
                        .component_kind = "conv.spatial",
                        .params = kConv2P,
                        .weights = kConv2W,
                        .input = Link("aut.gelu1")};
const RecipeNode kGelu2{.name = "aut.gelu2",
                        .component_kind = "activation.elementwise",
                        .params = kGeluP,
                        .input = Link("aut.conv2")};

const std::array kConv3W{W("kernel", "thinker.audio_tower.conv2d3.weight"),
                         W("bias", "thinker.audio_tower.conv2d3.bias")};
const RecipeNode kConv3{.name = "aut.conv3",
                        .component_kind = "conv.spatial",
                        .params = kConv2P,
                        .weights = kConv3W,
                        .input = Link("aut.gelu2")};
const RecipeNode kGelu3{.name = "aut.gelu3",
                        .component_kind = "activation.elementwise",
                        .params = kGeluP,
                        .input = Link("aut.conv3")};

const std::array kUnchunkP{P("chunk_len", kChunkLen), P("stride", kEight)};
const RecipeNode kUnchunk{.name = "aut.unchunk",
                          .component_kind = "audio.unchunk",
                          .params = kUnchunkP,
                          .input = Link("aut.gelu3"),
                          .auxiliary = Link("aut.in"),
                          .has_auxiliary = true};

const std::array kConvOutP{P("in_channels", kConvOutIn), P("out_channels", kDModel),
                           P("bias", kFalse)};
const std::array kConvOutW{W("weight", "thinker.audio_tower.conv_out.weight")};
const RecipeNode kConvOut{.name = "aut.conv_out",
                          .component_kind = "projection.spatial",
                          .params = kConvOutP,
                          .weights = kConvOutW,
                          .input = Link("aut.unchunk")};

const std::array kSinPosP{P("channels", kDModel), P("timescale", R(10000.0)),
                          P("period", kChunkOut)};
const RecipeNode kSinPos{.name = "aut.pos",
                         .component_kind = "embedding.sinusoid",
                         .params = kSinPosP,
                         .input = Link("aut.conv_out")};

const std::array kMaskP{P("window", kAttnWindow), P("block_diagonal", kTrue)};
const RecipeNode kMask{.name = "aut.mask",
                       .component_kind = "mask.causal",
                       .params = kMaskP,
                       .input = Link("aut.pos")};

// Encoder transformer block.
constexpr auto kBlock = Idx("block");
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
constexpr RecipeNode Residual(std::string_view name, std::string_view a, std::string_view b) {
  return {.name = name,
          .component_kind = "residual.spatial",
          .input = Link(a),
          .auxiliary = Link(b),
          .has_auxiliary = true,
          .group = RecipeGroupKind::kLayer,
          .group_index = kBlock};
}

const std::array kLnP{P("width", kDModel), P("eps", kEps), P("planes", kTrue)};
const std::array kProjBiasP{P("in_channels", kDModel), P("out_channels", kDModel),
                            P("bias", kTrue)};
const std::array kFc1P{P("in_channels", kDModel), P("out_channels", kFfn), P("bias", kTrue)};
const std::array kFc2P{P("in_channels", kFfn), P("out_channels", kDModel), P("bias", kTrue)};
const std::array kConcatChP{P("axis", kTwo)};
const std::array kAttnP{P("heads", kHeads)};

const std::array kLn1W{
    W("weight", "thinker.audio_tower.layers.{block}.self_attn_layer_norm.weight"),
    W("bias", "thinker.audio_tower.layers.{block}.self_attn_layer_norm.bias")};
const std::array kQW{W("weight", "thinker.audio_tower.layers.{block}.self_attn.q_proj.weight"),
                     W("bias", "thinker.audio_tower.layers.{block}.self_attn.q_proj.bias")};
const std::array kKW{W("weight", "thinker.audio_tower.layers.{block}.self_attn.k_proj.weight"),
                     W("bias", "thinker.audio_tower.layers.{block}.self_attn.k_proj.bias")};
const std::array kVW{W("weight", "thinker.audio_tower.layers.{block}.self_attn.v_proj.weight"),
                     W("bias", "thinker.audio_tower.layers.{block}.self_attn.v_proj.bias")};
const std::array kOW{W("weight", "thinker.audio_tower.layers.{block}.self_attn.out_proj.weight"),
                     W("bias", "thinker.audio_tower.layers.{block}.self_attn.out_proj.bias")};
const std::array kLn2W{W("weight", "thinker.audio_tower.layers.{block}.final_layer_norm.weight"),
                       W("bias", "thinker.audio_tower.layers.{block}.final_layer_norm.bias")};
const std::array kFc1W{W("weight", "thinker.audio_tower.layers.{block}.fc1.weight"),
                       W("bias", "thinker.audio_tower.layers.{block}.fc1.bias")};
const std::array kFc2W{W("weight", "thinker.audio_tower.layers.{block}.fc2.weight"),
                       W("bias", "thinker.audio_tower.layers.{block}.fc2.bias")};

const RecipeNode kLn1 =
    LayerNode("aut.ln1.{block}", "norm.layer", kLnP, kLn1W, Link("aut.stream.{block}"));
const RecipeNode kQ =
    LayerNode("aut.q.{block}", "projection.spatial", kProjBiasP, kQW, Link("aut.ln1.{block}"));
const RecipeNode kK =
    LayerNode("aut.k.{block}", "projection.spatial", kProjBiasP, kKW, Link("aut.ln1.{block}"));
const RecipeNode kV =
    LayerNode("aut.v.{block}", "projection.spatial", kProjBiasP, kVW, Link("aut.ln1.{block}"));
const RecipeNode kQk{.name = "aut.qk.{block}",
                     .component_kind = "concat.spatial",
                     .params = kConcatChP,
                     .input = Link("aut.q.{block}"),
                     .auxiliary = Link("aut.k.{block}"),
                     .has_auxiliary = true,
                     .group = RecipeGroupKind::kLayer,
                     .group_index = kBlock};
const RecipeNode kQkv{.name = "aut.qkv.{block}",
                      .component_kind = "concat.spatial",
                      .params = kConcatChP,
                      .input = Link("aut.qk.{block}"),
                      .auxiliary = Link("aut.v.{block}"),
                      .has_auxiliary = true,
                      .group = RecipeGroupKind::kLayer,
                      .group_index = kBlock};
const RecipeNode kAttn{.name = "aut.att.{block}",
                       .component_kind = "attention.spatial",
                       .params = kAttnP,
                       .input = Link("aut.qkv.{block}"),
                       .auxiliary = Link("aut.mask"),
                       .has_auxiliary = true,
                       .group = RecipeGroupKind::kLayer,
                       .group_index = kBlock};
const RecipeNode kO =
    LayerNode("aut.o.{block}", "projection.spatial", kProjBiasP, kOW, Link("aut.att.{block}"));
const RecipeNode kRes1 = Residual("aut.r1.{block}", "aut.o.{block}", "aut.stream.{block}");

const RecipeNode kLn2 =
    LayerNode("aut.ln2.{block}", "norm.layer", kLnP, kLn2W, Link("aut.r1.{block}"));
const RecipeNode kFc1 =
    LayerNode("aut.fc1.{block}", "projection.spatial", kFc1P, kFc1W, Link("aut.ln2.{block}"));
const RecipeNode kAct =
    LayerNode("aut.act.{block}", "activation.elementwise", kGeluP, {}, Link("aut.fc1.{block}"));
const RecipeNode kFc2 =
    LayerNode("aut.fc2.{block}", "projection.spatial", kFc2P, kFc2W, Link("aut.act.{block}"));
const RecipeNode kRes2 = Residual("aut.next.{block}", "aut.fc2.{block}", "aut.r1.{block}");

const std::array kBlockSteps{Node(kLn1), Node(kQ),    Node(kK),   Node(kV),    Node(kQk),
                             Node(kQkv), Node(kAttn), Node(kO),   Node(kRes1), Node(kLn2),
                             Node(kFc1), Node(kAct),  Node(kFc2), Node(kRes2)};
const RecipeRepeat kBlocks{.index = "block",
                           .count = kLayers,
                           .body = kBlockSteps,
                           .input = Link("aut.pos"),
                           .input_name = "aut.stream.{block}",
                           .body_yield = "aut.next.{block}",
                           .yield = "aut.blocks"};

// Post-processing: ln_post -> proj1 -> gelu_erf -> proj2.
const std::array kLnPostW{W("weight", "thinker.audio_tower.ln_post.weight"),
                          W("bias", "thinker.audio_tower.ln_post.bias")};
const RecipeNode kLnPost{.name = "aut.ln_post",
                         .component_kind = "norm.layer",
                         .params = kLnP,
                         .weights = kLnPostW,
                         .input = Link("aut.blocks")};

const std::array kProj1W{W("weight", "thinker.audio_tower.proj1.weight"),
                         W("bias", "thinker.audio_tower.proj1.bias")};
const RecipeNode kProj1{.name = "aut.proj1",
                        .component_kind = "projection.spatial",
                        .params = kProjBiasP,
                        .weights = kProj1W,
                        .input = Link("aut.ln_post")};

const RecipeNode kProjAct{.name = "aut.proj_act",
                          .component_kind = "activation.elementwise",
                          .params = kGeluP,
                          .input = Link("aut.proj1")};

const std::array kProj2P{P("in_channels", kDModel), P("out_channels", kOutDim), P("bias", kTrue)};
const std::array kProj2W{W("weight", "thinker.audio_tower.proj2.weight"),
                         W("bias", "thinker.audio_tower.proj2.bias")};
const RecipeNode kProj2{.name = "aut.out",
                        .component_kind = "projection.spatial",
                        .params = kProj2P,
                        .weights = kProj2W,
                        .input = Link("aut.proj_act")};

const std::array kSteps{Node(kInput),  Node(kChunk),  Node(kConv1),   Node(kGelu1),
                        Node(kConv2),  Node(kGelu2),  Node(kConv3),   Node(kGelu3),
                        Node(kUnchunk), Node(kConvOut), Node(kSinPos), Node(kMask),
                        Repeat(kBlocks), Node(kLnPost), Node(kProj1), Node(kProjAct),
                        Node(kProj2)};

const RecipeIf kTopIf{.condition = kRecipeCondition,
                      .then_steps = kSteps,
                      .else_steps = {},
                      .input = Input(),
                      .then_yield = "aut.out",
                      .else_yield = "aut.in",
                      .yield = "aut.result",
                      .input_name = "aut.raw"};
const std::array kTopSteps{RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kTopIf}};

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kBins, .height = kMaxFrames, .channels = kOne, .images = kOne},
    .encoding = format::Encoding::kF32};
const std::array kOutputs{
    RecipeSpatialShape{.width = kMaxRows, .height = kOne, .channels = kOutDim, .images = kOne}};
const StageRecipe kRecipe{.name = "audio",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kOne,
                          .primary_input = kPrimary,
                          .steps = kTopSteps,
                          .expected_outputs = kOutputs};

constexpr std::string_view kPlumbing = "transformers PretrainedConfig/generation default";
constexpr std::string_view kControl = "omni prompt/media control token id";
constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"talker_config.", "talker sub-model outside this audio import"},
    AuxiliaryNamespace{"code2wav_config.", "code2wav vocoder outside this audio import"},
    AuxiliaryNamespace{"thinker_config.text_config.", "thinker text backbone is another stage"},
    AuxiliaryNamespace{"thinker_config.vision_config.", "vision tower is another component"},
    AuxiliaryNamespace{"enable_audio_output", "talker audio output switch"},
    AuxiliaryNamespace{"dtype", "checkpoint weight dtype"},
    AuxiliaryNamespace{"assistant_token_id", kControl},
    AuxiliaryNamespace{"im_start_token_id", kControl},
    AuxiliaryNamespace{"im_end_token_id", kControl},
    AuxiliaryNamespace{"system_token_id", kControl},
    AuxiliaryNamespace{"user_token_id", kControl},
    AuxiliaryNamespace{"tts_bos_token_id", kControl},
    AuxiliaryNamespace{"tts_eos_token_id", kControl},
    AuxiliaryNamespace{"tts_pad_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.audio_start_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.audio_end_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.audio_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.image_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.video_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.vision_start_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.vision_end_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.user_token_id", kControl},
    AuxiliaryNamespace{"thinker_config.dtype", "checkpoint weight dtype"},
    AuxiliaryNamespace{"thinker_config.initializer_range", "training only"},
    AuxiliaryNamespace{"thinker_config.model_type", "thinker model type"},
    AuxiliaryNamespace{"thinker_config.position_id_per_seconds", "timed video grid rate"},
    AuxiliaryNamespace{"thinker_config.seconds_per_chunk", "timed video chunk size"},
    // thinker_config.audio_config.* keys not consumed directly by the recipe:
    AuxiliaryNamespace{"thinker_config.audio_config._name_or_path", "HF provenance"},
    AuxiliaryNamespace{"thinker_config.audio_config.architectures", "HF provenance"},
    AuxiliaryNamespace{"thinker_config.audio_config.conv_chunksize",
                       "PyTorch OOM batching knob (does not change math)"},
    AuxiliaryNamespace{"thinker_config.audio_config.max_source_positions",
                       "sinusoidal table bound (each chunk uses at most 13 positions)"},
    AuxiliaryNamespace{"thinker_config.audio_config.num_hidden_layers", "mirrors encoder_layers"},
    AuxiliaryNamespace{"thinker_config.audio_config.activation_dropout", "training only"},
    AuxiliaryNamespace{"thinker_config.audio_config.attention_dropout", "training only"},
    AuxiliaryNamespace{"thinker_config.audio_config.dropout", "training only"},
    AuxiliaryNamespace{"thinker_config.audio_config.initializer_range", "training only"},
    AuxiliaryNamespace{"thinker_config.audio_config.dtype", "the tensors state their encodings"},
    AuxiliaryNamespace{"thinker_config.audio_config.add_cross_attention", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.bad_words_ids", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.begin_suppress_tokens", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.bos_token_id", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.chunk_size_feed_forward", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.cross_attention_hidden_size", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.decoder_start_token_id", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.diversity_penalty", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.do_sample", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.early_stopping", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.encoder_no_repeat_ngram_size", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.eos_token_id", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.exponential_decay_length_penalty", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.finetuning_task", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.forced_bos_token_id", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.forced_eos_token_id", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.id2label.", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.is_decoder", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.is_encoder_decoder", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.label2id.", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.length_penalty", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.max_length", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.min_length", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.no_repeat_ngram_size", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.num_beam_groups", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.num_beams", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.num_return_sequences", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.output_attentions", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.output_hidden_states", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.output_scores", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.pad_token_id", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.prefix", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.problem_type", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.pruned_heads", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.remove_invalid_values", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.repetition_penalty", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.return_dict", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.return_dict_in_generate", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.sep_token_id", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.suppress_tokens", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.task_specific_params", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.temperature", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.tf_legacy_loss", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.tie_encoder_decoder", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.tie_word_embeddings", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.tokenizer_class", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.top_k", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.top_p", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.torchscript", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.typical_p", kPlumbing},
    AuxiliaryNamespace{"thinker_config.audio_config.use_bfloat16", kPlumbing},
};

constexpr std::array<std::string_view, 5> kIgnoredPrefixes{
    "code2wav.", "talker.", "thinker.lm_head.", "thinker.model.", "thinker.visual."};

const Mapping kMapping{.architecture = "qwen3_omni_audio",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "audio",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace

const Mapping& AudioQwenOmniMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
