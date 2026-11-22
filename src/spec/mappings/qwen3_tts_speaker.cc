// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The Qwen3-TTS Base speaker encoder (slice P6a-Base; written from qwen-tts
// 0.1.1's Qwen3TTSSpeakerEncoder, ECAPA-TDNN): a typed stage, imported from a
// 12 Hz Base checkpoint with `llmp import DIR --component speaker_encoder`,
// that reads 24 kHz Slaney magnitude log-mel features [T, 1, 128, 1] and
// outputs the [1, 1, enc_dim, 1] speaker embedding (1024 for 0.6B-Base, 2048
// for 1.7B-Base).
//
// Architecture (76 tensors under speaker_encoder.*):
//   - audio.input (24 kHz, 128 bins, 1024 FFT / 256 hop, slaney_magnitude)
//   - blocks.0: TDNN (128 -> 512, k=5, reflect pad 2) + ReLU
//   - blocks.1..3: SE-Res2Net (512 -> 512, scale=8, k=3, dilations 2/3/4,
//     reflect pad 2/3/4, SE bottleneck 128) + residual
//   - MFA: concat(block1, block2, block3) -> Conv1d(1536 -> 1536, k=1) + ReLU
//   - ASP: AttentiveStatisticsPooling(1536, att=128, eps=1e-12) -> [1, 1, 3072, 1]
//   - fc: Conv1d(3072 -> enc_dim, k=1) -> [1, 1, enc_dim, 1]

#include "spec/mappings/qwen3_tts_speaker.h"

#include <array>
#include <span>
#include <string_view>

#include "spec/expr.h"
#include "spec/stage_recipe.h"

namespace llmp::spec::mappings {
namespace {

constexpr std::array<std::string_view, 1> kContainers{"safetensors"};
constexpr std::array<std::string_view, 1> kSourceArchitectures{"qwen3_tts"};

using ex::B;
using ex::E;
using ex::I;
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

constexpr auto kEncDim = V("speaker_encoder_config.enc_dim");
constexpr auto kSampleRate = V("speaker_encoder_config.sample_rate");
constexpr auto kMelBins = TensorDim("speaker_encoder.blocks.0.conv.weight", 1);
constexpr auto kC0 = TensorDim("speaker_encoder.blocks.0.conv.weight", 0);
constexpr auto kSubC = TensorDim("speaker_encoder.blocks.1.res2net_block.blocks.0.conv.weight", 0);
constexpr auto kSeC = TensorDim("speaker_encoder.blocks.1.se_block.conv1.weight", 0);
constexpr auto kMfaC = TensorDim("speaker_encoder.mfa.conv.weight", 0);
constexpr auto kAttC = TensorDim("speaker_encoder.asp.tdnn.conv.weight", 0);
constexpr auto kAspInC = TensorDim("speaker_encoder.asp.tdnn.conv.weight", 1);
constexpr auto kFcInC = TensorDim("speaker_encoder.fc.weight", 1);

constexpr auto kTrue = B(true);
constexpr auto kOne = I(1);
constexpr auto kTwo = I(2);
constexpr auto kThree = I(3);
constexpr auto kFour = I(4);
constexpr auto kFive = I(5);
constexpr auto kAxisCh = I(2);

constexpr auto kReluName = S("relu");
constexpr auto kTanhName = S("tanh");
constexpr auto kSigmoidName = S("sigmoid");
constexpr std::array kReluP{P("activation", kReluName)};
constexpr std::array kTanhP{P("activation", kTanhName)};
constexpr std::array kSigmoidP{P("activation", kSigmoidName)};
constexpr std::array kConcatChP{P("axis", kAxisCh)};

// Audio input contract: 24 kHz, 128 Slaney magnitude log-mel bins, 1024 FFT, 256 hop.
constexpr auto kFft = I(1024);
constexpr auto kHop = I(256);
constexpr auto kWindow = I(1440000);
constexpr auto kMaxFrames = I(6000);
constexpr auto kMinHz = R(0.0);
constexpr auto kMaxHz = R(12000.0);
constexpr auto kMelFloor = R(1e-5);
constexpr auto kStyleName = S("slaney_magnitude");
const std::array kAudioInP{
    P("bins", kMelBins),       P("rate", kSampleRate), P("frame", kFft),
    P("hop", kHop),            P("fft", kFft),         P("min_hz", kMinHz),
    P("max_hz", kMaxHz),       P("mel_floor", kMelFloor),
    P("window", kWindow),      P("max_frames", kMaxFrames),
    P("style", kStyleName),
};
const RecipeNode kAudioIn{.name = "spk.audio",
                          .component_kind = "audio.input",
                          .params = kAudioInP,
                          .input = Input()};

// Initial TDNN: blocks.0 (128 -> 512, k=5, reflect pad 2) + ReLU.
const std::array kB0ConvP{P("in_channels", kMelBins), P("out_channels", kC0),
                          P("kernel", kFive),         P("padding", kTwo),
                          P("dilation", kOne),        P("bias", kTrue),
                          P("reflect", kTrue)};
const std::array kB0ConvW{W("kernel", "speaker_encoder.blocks.0.conv.weight"),
                          W("bias", "speaker_encoder.blocks.0.conv.bias")};
const RecipeNode kB0Conv{.name = "spk.b0.conv",
                         .component_kind = "conv.sequence",
                         .params = kB0ConvP,
                         .weights = kB0ConvW,
                         .input = Link("spk.audio")};
const RecipeNode kB0Act{.name = "spk.b0",
                        .component_kind = "activation.elementwise",
                        .params = kReluP,
                        .input = Link("spk.b0.conv")};

// Shared parameter tables for SE-Res2Net blocks.
const std::array kTdnn1P{P("in_channels", kC0), P("out_channels", kC0), P("kernel", kOne),
                         P("bias", kTrue)};
const std::array kSe1P{P("in_channels", kC0), P("out_channels", kSeC), P("kernel", kOne),
                       P("bias", kTrue)};
const std::array kSe2P{P("in_channels", kSeC), P("out_channels", kC0), P("kernel", kOne),
                       P("bias", kTrue)};
constexpr auto kMeanMode = S("mean");
const std::array kPoolMeanP{P("mode", kMeanMode)};

// Channel slice parameter tables for scale=8 chunks of size kSubC.
constexpr auto kSix = I(6);
constexpr auto kSeven = I(7);
constexpr auto kStart0 = I(0);
constexpr auto kStart1 = E(K::kMultiply, kSubC, kOne);
constexpr auto kStart2 = E(K::kMultiply, kSubC, kTwo);
constexpr auto kStart3 = E(K::kMultiply, kSubC, kThree);
constexpr auto kStart4 = E(K::kMultiply, kSubC, kFour);
constexpr auto kStart5 = E(K::kMultiply, kSubC, kFive);
constexpr auto kStart6 = E(K::kMultiply, kSubC, kSix);
constexpr auto kStart7 = E(K::kMultiply, kSubC, kSeven);
const std::array kSlice0P{P("start", kStart0), P("rows", kSubC), P("axis", kAxisCh)};
const std::array kSlice1P{P("start", kStart1), P("rows", kSubC), P("axis", kAxisCh)};
const std::array kSlice2P{P("start", kStart2), P("rows", kSubC), P("axis", kAxisCh)};
const std::array kSlice3P{P("start", kStart3), P("rows", kSubC), P("axis", kAxisCh)};
const std::array kSlice4P{P("start", kStart4), P("rows", kSubC), P("axis", kAxisCh)};
const std::array kSlice5P{P("start", kStart5), P("rows", kSubC), P("axis", kAxisCh)};
const std::array kSlice6P{P("start", kStart6), P("rows", kSubC), P("axis", kAxisCh)};
const std::array kSlice7P{P("start", kStart7), P("rows", kSubC), P("axis", kAxisCh)};

#define LLMP_SE_RES2NET_BLOCK(TAG, IDX, IN_NAME, DIL_EXPR)                                        \
  const std::array k##TAG##R2ConvP{P("in_channels", kSubC), P("out_channels", kSubC),             \
                                   P("kernel", kThree),     P("padding", DIL_EXPR),               \
                                   P("dilation", DIL_EXPR), P("bias", kTrue),                     \
                                   P("reflect", kTrue)};                                          \
  const std::array k##TAG##Tdnn1W{                                                                \
      W("kernel", "speaker_encoder.blocks." #IDX ".tdnn1.conv.weight"),                           \
      W("bias", "speaker_encoder.blocks." #IDX ".tdnn1.conv.bias")};                              \
  const RecipeNode k##TAG##Tdnn1C{.name = "spk." #TAG ".tdnn1.c",                                 \
                                  .component_kind = "conv.sequence",                              \
                                  .params = kTdnn1P,                                              \
                                  .weights = k##TAG##Tdnn1W,                                      \
                                  .input = Link(IN_NAME)};                                        \
  const RecipeNode k##TAG##Tdnn1{.name = "spk." #TAG ".tdnn1",                                    \
                                 .component_kind = "activation.elementwise",                      \
                                 .params = kReluP,                                                \
                                 .input = Link("spk." #TAG ".tdnn1.c")};                          \
  const RecipeNode k##TAG##S0{.name = "spk." #TAG ".s0",                                          \
                              .component_kind = "slice.spatial",                                  \
                              .params = kSlice0P,                                                 \
                              .input = Link("spk." #TAG ".tdnn1")};                               \
  const RecipeNode k##TAG##S1{.name = "spk." #TAG ".s1",                                          \
                              .component_kind = "slice.spatial",                                  \
                              .params = kSlice1P,                                                 \
                              .input = Link("spk." #TAG ".tdnn1")};                               \
  const RecipeNode k##TAG##S2{.name = "spk." #TAG ".s2",                                          \
                              .component_kind = "slice.spatial",                                  \
                              .params = kSlice2P,                                                 \
                              .input = Link("spk." #TAG ".tdnn1")};                               \
  const RecipeNode k##TAG##S3{.name = "spk." #TAG ".s3",                                          \
                              .component_kind = "slice.spatial",                                  \
                              .params = kSlice3P,                                                 \
                              .input = Link("spk." #TAG ".tdnn1")};                               \
  const RecipeNode k##TAG##S4{.name = "spk." #TAG ".s4",                                          \
                              .component_kind = "slice.spatial",                                  \
                              .params = kSlice4P,                                                 \
                              .input = Link("spk." #TAG ".tdnn1")};                               \
  const RecipeNode k##TAG##S5{.name = "spk." #TAG ".s5",                                          \
                              .component_kind = "slice.spatial",                                  \
                              .params = kSlice5P,                                                 \
                              .input = Link("spk." #TAG ".tdnn1")};                               \
  const RecipeNode k##TAG##S6{.name = "spk." #TAG ".s6",                                          \
                              .component_kind = "slice.spatial",                                  \
                              .params = kSlice6P,                                                 \
                              .input = Link("spk." #TAG ".tdnn1")};                               \
  const RecipeNode k##TAG##S7{.name = "spk." #TAG ".s7",                                          \
                              .component_kind = "slice.spatial",                                  \
                              .params = kSlice7P,                                                 \
                              .input = Link("spk." #TAG ".tdnn1")};                               \
  const std::array k##TAG##R1W{                                                                   \
      W("kernel", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.0.conv.weight"),          \
      W("bias", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.0.conv.bias")};             \
  const RecipeNode k##TAG##R1C{.name = "spk." #TAG ".r1.c",                                       \
                               .component_kind = "conv.sequence",                                 \
                               .params = k##TAG##R2ConvP,                                         \
                               .weights = k##TAG##R1W,                                            \
                               .input = Link("spk." #TAG ".s1")};                                 \
  const RecipeNode k##TAG##R1{.name = "spk." #TAG ".r1",                                          \
                              .component_kind = "activation.elementwise",                         \
                              .params = kReluP,                                                   \
                              .input = Link("spk." #TAG ".r1.c")};                                \
  const RecipeNode k##TAG##A2{.name = "spk." #TAG ".a2",                                          \
                              .component_kind = "residual.spatial",                               \
                              .input = Link("spk." #TAG ".s2"),                                   \
                              .auxiliary = Link("spk." #TAG ".r1"),                               \
                              .has_auxiliary = true};                                             \
  const std::array k##TAG##R2W{                                                                   \
      W("kernel", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.1.conv.weight"),          \
      W("bias", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.1.conv.bias")};             \
  const RecipeNode k##TAG##R2C{.name = "spk." #TAG ".r2.c",                                       \
                               .component_kind = "conv.sequence",                                 \
                               .params = k##TAG##R2ConvP,                                         \
                               .weights = k##TAG##R2W,                                            \
                               .input = Link("spk." #TAG ".a2")};                                 \
  const RecipeNode k##TAG##R2{.name = "spk." #TAG ".r2",                                          \
                              .component_kind = "activation.elementwise",                         \
                              .params = kReluP,                                                   \
                              .input = Link("spk." #TAG ".r2.c")};                                \
  const RecipeNode k##TAG##A3{.name = "spk." #TAG ".a3",                                          \
                              .component_kind = "residual.spatial",                               \
                              .input = Link("spk." #TAG ".s3"),                                   \
                              .auxiliary = Link("spk." #TAG ".r2"),                               \
                              .has_auxiliary = true};                                             \
  const std::array k##TAG##R3W{                                                                   \
      W("kernel", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.2.conv.weight"),          \
      W("bias", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.2.conv.bias")};             \
  const RecipeNode k##TAG##R3C{.name = "spk." #TAG ".r3.c",                                       \
                               .component_kind = "conv.sequence",                                 \
                               .params = k##TAG##R2ConvP,                                         \
                               .weights = k##TAG##R3W,                                            \
                               .input = Link("spk." #TAG ".a3")};                                 \
  const RecipeNode k##TAG##R3{.name = "spk." #TAG ".r3",                                          \
                              .component_kind = "activation.elementwise",                         \
                              .params = kReluP,                                                   \
                              .input = Link("spk." #TAG ".r3.c")};                                \
  const RecipeNode k##TAG##A4{.name = "spk." #TAG ".a4",                                          \
                              .component_kind = "residual.spatial",                               \
                              .input = Link("spk." #TAG ".s4"),                                   \
                              .auxiliary = Link("spk." #TAG ".r3"),                               \
                              .has_auxiliary = true};                                             \
  const std::array k##TAG##R4W{                                                                   \
      W("kernel", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.3.conv.weight"),          \
      W("bias", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.3.conv.bias")};             \
  const RecipeNode k##TAG##R4C{.name = "spk." #TAG ".r4.c",                                       \
                               .component_kind = "conv.sequence",                                 \
                               .params = k##TAG##R2ConvP,                                         \
                               .weights = k##TAG##R4W,                                            \
                               .input = Link("spk." #TAG ".a4")};                                 \
  const RecipeNode k##TAG##R4{.name = "spk." #TAG ".r4",                                          \
                              .component_kind = "activation.elementwise",                         \
                              .params = kReluP,                                                   \
                              .input = Link("spk." #TAG ".r4.c")};                                \
  const RecipeNode k##TAG##A5{.name = "spk." #TAG ".a5",                                          \
                              .component_kind = "residual.spatial",                               \
                              .input = Link("spk." #TAG ".s5"),                                   \
                              .auxiliary = Link("spk." #TAG ".r4"),                               \
                              .has_auxiliary = true};                                             \
  const std::array k##TAG##R5W{                                                                   \
      W("kernel", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.4.conv.weight"),          \
      W("bias", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.4.conv.bias")};             \
  const RecipeNode k##TAG##R5C{.name = "spk." #TAG ".r5.c",                                       \
                               .component_kind = "conv.sequence",                                 \
                               .params = k##TAG##R2ConvP,                                         \
                               .weights = k##TAG##R5W,                                            \
                               .input = Link("spk." #TAG ".a5")};                                 \
  const RecipeNode k##TAG##R5{.name = "spk." #TAG ".r5",                                          \
                              .component_kind = "activation.elementwise",                         \
                              .params = kReluP,                                                   \
                              .input = Link("spk." #TAG ".r5.c")};                                \
  const RecipeNode k##TAG##A6{.name = "spk." #TAG ".a6",                                          \
                              .component_kind = "residual.spatial",                               \
                              .input = Link("spk." #TAG ".s6"),                                   \
                              .auxiliary = Link("spk." #TAG ".r5"),                               \
                              .has_auxiliary = true};                                             \
  const std::array k##TAG##R6W{                                                                   \
      W("kernel", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.5.conv.weight"),          \
      W("bias", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.5.conv.bias")};             \
  const RecipeNode k##TAG##R6C{.name = "spk." #TAG ".r6.c",                                       \
                               .component_kind = "conv.sequence",                                 \
                               .params = k##TAG##R2ConvP,                                         \
                               .weights = k##TAG##R6W,                                            \
                               .input = Link("spk." #TAG ".a6")};                                 \
  const RecipeNode k##TAG##R6{.name = "spk." #TAG ".r6",                                          \
                              .component_kind = "activation.elementwise",                         \
                              .params = kReluP,                                                   \
                              .input = Link("spk." #TAG ".r6.c")};                                \
  const RecipeNode k##TAG##A7{.name = "spk." #TAG ".a7",                                          \
                              .component_kind = "residual.spatial",                               \
                              .input = Link("spk." #TAG ".s7"),                                   \
                              .auxiliary = Link("spk." #TAG ".r6"),                               \
                              .has_auxiliary = true};                                             \
  const std::array k##TAG##R7W{                                                                   \
      W("kernel", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.6.conv.weight"),          \
      W("bias", "speaker_encoder.blocks." #IDX ".res2net_block.blocks.6.conv.bias")};             \
  const RecipeNode k##TAG##R7C{.name = "spk." #TAG ".r7.c",                                       \
                               .component_kind = "conv.sequence",                                 \
                               .params = k##TAG##R2ConvP,                                         \
                               .weights = k##TAG##R7W,                                            \
                               .input = Link("spk." #TAG ".a7")};                                 \
  const RecipeNode k##TAG##R7{.name = "spk." #TAG ".r7",                                          \
                              .component_kind = "activation.elementwise",                         \
                              .params = kReluP,                                                   \
                              .input = Link("spk." #TAG ".r7.c")};                                \
  const RecipeNode k##TAG##C01{.name = "spk." #TAG ".c01",                                        \
                               .component_kind = "concat.spatial",                                \
                               .params = kConcatChP,                                              \
                               .input = Link("spk." #TAG ".s0"),                                  \
                               .auxiliary = Link("spk." #TAG ".r1"),                              \
                               .has_auxiliary = true};                                            \
  const RecipeNode k##TAG##C23{.name = "spk." #TAG ".c23",                                        \
                               .component_kind = "concat.spatial",                                \
                               .params = kConcatChP,                                              \
                               .input = Link("spk." #TAG ".r2"),                                  \
                               .auxiliary = Link("spk." #TAG ".r3"),                              \
                               .has_auxiliary = true};                                            \
  const RecipeNode k##TAG##C45{.name = "spk." #TAG ".c45",                                        \
                               .component_kind = "concat.spatial",                                \
                               .params = kConcatChP,                                              \
                               .input = Link("spk." #TAG ".r4"),                                  \
                               .auxiliary = Link("spk." #TAG ".r5"),                              \
                               .has_auxiliary = true};                                            \
  const RecipeNode k##TAG##C67{.name = "spk." #TAG ".c67",                                        \
                               .component_kind = "concat.spatial",                                \
                               .params = kConcatChP,                                              \
                               .input = Link("spk." #TAG ".r6"),                                  \
                               .auxiliary = Link("spk." #TAG ".r7"),                              \
                               .has_auxiliary = true};                                            \
  const RecipeNode k##TAG##C03{.name = "spk." #TAG ".c03",                                        \
                               .component_kind = "concat.spatial",                                \
                               .params = kConcatChP,                                              \
                               .input = Link("spk." #TAG ".c01"),                                 \
                               .auxiliary = Link("spk." #TAG ".c23"),                             \
                               .has_auxiliary = true};                                            \
  const RecipeNode k##TAG##C47{.name = "spk." #TAG ".c47",                                        \
                               .component_kind = "concat.spatial",                                \
                               .params = kConcatChP,                                              \
                               .input = Link("spk." #TAG ".c45"),                                 \
                               .auxiliary = Link("spk." #TAG ".c67"),                             \
                               .has_auxiliary = true};                                            \
  const RecipeNode k##TAG##Cat{.name = "spk." #TAG ".cat",                                        \
                               .component_kind = "concat.spatial",                                \
                               .params = kConcatChP,                                              \
                               .input = Link("spk." #TAG ".c03"),                                 \
                               .auxiliary = Link("spk." #TAG ".c47"),                             \
                               .has_auxiliary = true};                                            \
  const std::array k##TAG##Tdnn2W{                                                                \
      W("kernel", "speaker_encoder.blocks." #IDX ".tdnn2.conv.weight"),                           \
      W("bias", "speaker_encoder.blocks." #IDX ".tdnn2.conv.bias")};                              \
  const RecipeNode k##TAG##Tdnn2C{.name = "spk." #TAG ".tdnn2.c",                                 \
                                  .component_kind = "conv.sequence",                              \
                                  .params = kTdnn1P,                                              \
                                  .weights = k##TAG##Tdnn2W,                                      \
                                  .input = Link("spk." #TAG ".cat")};                             \
  const RecipeNode k##TAG##Tdnn2{.name = "spk." #TAG ".tdnn2",                                    \
                                 .component_kind = "activation.elementwise",                      \
                                 .params = kReluP,                                                \
                                 .input = Link("spk." #TAG ".tdnn2.c")};                          \
  const RecipeNode k##TAG##SePool{.name = "spk." #TAG ".se.pool",                                 \
                                  .component_kind = "pool.sequence",                              \
                                  .params = kPoolMeanP,                                           \
                                  .input = Link("spk." #TAG ".tdnn2")};                           \
  const std::array k##TAG##Se1W{                                                                  \
      W("kernel", "speaker_encoder.blocks." #IDX ".se_block.conv1.weight"),                       \
      W("bias", "speaker_encoder.blocks." #IDX ".se_block.conv1.bias")};                          \
  const RecipeNode k##TAG##Se1C{.name = "spk." #TAG ".se1.c",                                     \
                                .component_kind = "conv.sequence",                                \
                                .params = kSe1P,                                                  \
                                .weights = k##TAG##Se1W,                                          \
                                .input = Link("spk." #TAG ".se.pool")};                           \
  const RecipeNode k##TAG##Se1{.name = "spk." #TAG ".se1",                                        \
                               .component_kind = "activation.elementwise",                        \
                               .params = kReluP,                                                  \
                               .input = Link("spk." #TAG ".se1.c")};                              \
  const std::array k##TAG##Se2W{                                                                  \
      W("kernel", "speaker_encoder.blocks." #IDX ".se_block.conv2.weight"),                       \
      W("bias", "speaker_encoder.blocks." #IDX ".se_block.conv2.bias")};                          \
  const RecipeNode k##TAG##Se2C{.name = "spk." #TAG ".se2.c",                                     \
                                .component_kind = "conv.sequence",                                \
                                .params = kSe2P,                                                  \
                                .weights = k##TAG##Se2W,                                          \
                                .input = Link("spk." #TAG ".se1")};                               \
  const RecipeNode k##TAG##Se2{.name = "spk." #TAG ".se2",                                        \
                               .component_kind = "activation.elementwise",                        \
                               .params = kSigmoidP,                                               \
                               .input = Link("spk." #TAG ".se2.c")};                              \
  const RecipeNode k##TAG##SeMul{.name = "spk." #TAG ".se.mul",                                   \
                                 .component_kind = "mul.spatial",                                 \
                                 .input = Link("spk." #TAG ".tdnn2"),                             \
                                 .auxiliary = Link("spk." #TAG ".se2"),                           \
                                 .has_auxiliary = true};                                          \
  const RecipeNode k##TAG##Out{.name = "spk." #TAG,                                               \
                               .component_kind = "residual.spatial",                              \
                               .input = Link("spk." #TAG ".se.mul"),                              \
                               .auxiliary = Link(IN_NAME),                                        \
                               .has_auxiliary = true};

LLMP_SE_RES2NET_BLOCK(B1, 1, "spk.b0", kTwo)
LLMP_SE_RES2NET_BLOCK(B2, 2, "spk.B1", kThree)
LLMP_SE_RES2NET_BLOCK(B3, 3, "spk.B2", kFour)

#define LLMP_SE_RES2NET_STEPS(TAG)                                                                \
  Node(k##TAG##Tdnn1C), Node(k##TAG##Tdnn1), Node(k##TAG##S0), Node(k##TAG##S1),                  \
      Node(k##TAG##S2), Node(k##TAG##S3), Node(k##TAG##S4), Node(k##TAG##S5), Node(k##TAG##S6),   \
      Node(k##TAG##S7), Node(k##TAG##R1C), Node(k##TAG##R1), Node(k##TAG##A2), Node(k##TAG##R2C), \
      Node(k##TAG##R2), Node(k##TAG##A3), Node(k##TAG##R3C), Node(k##TAG##R3), Node(k##TAG##A4),  \
      Node(k##TAG##R4C), Node(k##TAG##R4), Node(k##TAG##A5), Node(k##TAG##R5C), Node(k##TAG##R5), \
      Node(k##TAG##A6), Node(k##TAG##R6C), Node(k##TAG##R6), Node(k##TAG##A7), Node(k##TAG##R7C), \
      Node(k##TAG##R7), Node(k##TAG##C01), Node(k##TAG##C23), Node(k##TAG##C45),                  \
      Node(k##TAG##C67), Node(k##TAG##C03), Node(k##TAG##C47), Node(k##TAG##Cat),                 \
      Node(k##TAG##Tdnn2C), Node(k##TAG##Tdnn2), Node(k##TAG##SePool), Node(k##TAG##Se1C),        \
      Node(k##TAG##Se1), Node(k##TAG##Se2C), Node(k##TAG##Se2), Node(k##TAG##SeMul),              \
      Node(k##TAG##Out)

// Multi-layer feature aggregation (MFA): concat(B1, B2, B3) -> Conv1d(1536 -> 1536, k=1) + ReLU.
const RecipeNode kMfaCat12{.name = "spk.mfa.cat12",
                           .component_kind = "concat.spatial",
                           .params = kConcatChP,
                           .input = Link("spk.B1"),
                           .auxiliary = Link("spk.B2"),
                           .has_auxiliary = true};
const RecipeNode kMfaCat{.name = "spk.mfa.cat",
                         .component_kind = "concat.spatial",
                         .params = kConcatChP,
                         .input = Link("spk.mfa.cat12"),
                         .auxiliary = Link("spk.B3"),
                         .has_auxiliary = true};
const std::array kMfaP{P("in_channels", kMfaC), P("out_channels", kMfaC), P("kernel", kOne),
                       P("bias", kTrue)};
const std::array kMfaW{W("kernel", "speaker_encoder.mfa.conv.weight"),
                       W("bias", "speaker_encoder.mfa.conv.bias")};
const RecipeNode kMfaConv{.name = "spk.mfa.conv",
                          .component_kind = "conv.sequence",
                          .params = kMfaP,
                          .weights = kMfaW,
                          .input = Link("spk.mfa.cat")};
const RecipeNode kMfa{.name = "spk.mfa",
                      .component_kind = "activation.elementwise",
                      .params = kReluP,
                      .input = Link("spk.mfa.conv")};

// Attentive Statistics Pooling (ASP).
constexpr auto kStatsConcatMode = S("stats_concat");
constexpr auto kAttStatsMode = S("attentive_stats");
constexpr auto kAspEps = R(1e-12);
const std::array kAspStatsP{P("mode", kStatsConcatMode), P("eps", kAspEps)};
const RecipeNode kAspStats{.name = "spk.asp.stats",
                           .component_kind = "pool.sequence",
                           .params = kAspStatsP,
                           .input = Link("spk.mfa")};
const std::array kAspTdnnP{P("in_channels", kAspInC), P("out_channels", kAttC), P("kernel", kOne),
                           P("bias", kTrue)};
const std::array kAspTdnnW{W("kernel", "speaker_encoder.asp.tdnn.conv.weight"),
                           W("bias", "speaker_encoder.asp.tdnn.conv.bias")};
const RecipeNode kAspTdnnC{.name = "spk.asp.tdnn.c",
                           .component_kind = "conv.sequence",
                           .params = kAspTdnnP,
                           .weights = kAspTdnnW,
                           .input = Link("spk.asp.stats")};
const RecipeNode kAspTdnn{.name = "spk.asp.tdnn",
                          .component_kind = "activation.elementwise",
                          .params = kReluP,
                          .input = Link("spk.asp.tdnn.c")};
const RecipeNode kAspTanh{.name = "spk.asp.tanh",
                          .component_kind = "activation.elementwise",
                          .params = kTanhP,
                          .input = Link("spk.asp.tdnn")};
const std::array kAspConvP{P("in_channels", kAttC), P("out_channels", kMfaC), P("kernel", kOne),
                           P("bias", kTrue)};
const std::array kAspConvW{W("kernel", "speaker_encoder.asp.conv.weight"),
                           W("bias", "speaker_encoder.asp.conv.bias")};
const RecipeNode kAspConv{.name = "spk.asp.att",
                          .component_kind = "conv.sequence",
                          .params = kAspConvP,
                          .weights = kAspConvW,
                          .input = Link("spk.asp.tanh")};
const std::array kAspPoolP{P("mode", kAttStatsMode), P("eps", kAspEps)};
const RecipeNode kAspPool{.name = "spk.asp",
                          .component_kind = "pool.sequence",
                          .params = kAspPoolP,
                          .input = Link("spk.mfa"),
                          .auxiliary = Link("spk.asp.att"),
                          .has_auxiliary = true};

// Final FC: Conv1d(3072 -> enc_dim, k=1, bias=True) -> [1, 1, enc_dim, 1].
const std::array kFcP{P("in_channels", kFcInC), P("out_channels", kEncDim), P("kernel", kOne),
                      P("bias", kTrue)};
const std::array kFcW{W("kernel", "speaker_encoder.fc.weight"),
                      W("bias", "speaker_encoder.fc.bias")};
const RecipeNode kFc{.name = "spk.fc",
                     .component_kind = "conv.sequence",
                     .params = kFcP,
                     .weights = kFcW,
                     .input = Link("spk.asp")};

const std::array kSteps{
    Node(kAudioIn),
    Node(kB0Conv),
    Node(kB0Act),
    LLMP_SE_RES2NET_STEPS(B1),
    LLMP_SE_RES2NET_STEPS(B2),
    LLMP_SE_RES2NET_STEPS(B3),
    Node(kMfaCat12),
    Node(kMfaCat),
    Node(kMfaConv),
    Node(kMfa),
    Node(kAspStats),
    Node(kAspTdnnC),
    Node(kAspTdnn),
    Node(kAspTanh),
    Node(kAspConv),
    Node(kAspPool),
    Node(kFc),
};

#undef LLMP_SE_RES2NET_BLOCK
#undef LLMP_SE_RES2NET_STEPS

const RecipeSpatialOperand kPrimary{
    .shape = {.width = kMaxFrames, .height = kOne, .channels = kMelBins, .images = kOne},
    .encoding = format::Encoding::kF32};
const std::array kOutputs{
    RecipeSpatialShape{.width = kOne, .height = kOne, .channels = kEncDim, .images = kOne}};
const StageRecipe kRecipe{.name = "speaker_encoder",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kMelBins,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs};

constexpr std::array kAuxiliary{
    AuxiliaryNamespace{"architectures", "transformers class provenance"},
    AuxiliaryNamespace{"transformers_version", "transformers writer version provenance"},
    AuxiliaryNamespace{"tokenizer_type", "the codec (another component)"},
    AuxiliaryNamespace{"tts_model_size", "the checkpoint's size class"},
    AuxiliaryNamespace{"tts_model_type", "the checkpoint's voice mode"},
    AuxiliaryNamespace{"assistant_token_id", "the talker's prompt token"},
    AuxiliaryNamespace{"im_start_token_id", "the talker's prompt token"},
    AuxiliaryNamespace{"im_end_token_id", "the talker's prompt token"},
    AuxiliaryNamespace{"tts_bos_token_id", "the talker's prompt token"},
    AuxiliaryNamespace{"tts_eos_token_id", "the talker's prompt token"},
    AuxiliaryNamespace{"tts_pad_token_id", "the talker's prompt token"},
    AuxiliaryNamespace{"talker_config.", "the talker and code predictor (other components)"},
};
constexpr std::array<std::string_view, 1> kIgnoredPrefixes{"talker."};

const Mapping kMapping{.architecture = "qwen3_tts_speaker",
                       .source_architectures = kSourceArchitectures,
                       .version = 1,
                       .pipeline = PipelineKind::kImage,
                       .role = StageRole::kEncoder,
                       .stage = "speaker_encoder",
                       .stage_recipe = &kRecipe,
                       .containers = kContainers,
                       .auxiliary = kAuxiliary,
                       .ignored_tensor_prefixes = kIgnoredPrefixes};

}  // namespace

const Mapping& Qwen3TtsSpeakerMapping() { return kMapping; }

}  // namespace llmp::spec::mappings
