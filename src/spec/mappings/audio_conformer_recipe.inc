// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The audio conformer's stage recipe (audio_conformer.cc), included once for
// each source dialect, in the dialect's own namespace, after it defines its
// geometry (kWidth, kHidden, kBlocks, kHeads, kBins, kOutWidth), its
// constants (kEps, kHalf, kWindow, kSoftcap), the condition on which the
// source is this tower (kRecipeCondition) and the macros naming its tensors
// (A_*). Not a header: no include guard.

// ------------------------------------------------------------ the input
std::vector<std::int64_t> Utf8(std::string_view text) {
  return std::vector<std::int64_t>(text.begin(), text.end());
}
const RecipeValue kBeginText{.literal = Utf8("<|audio>")};
const RecipeValue kEndText{.literal = Utf8("<audio|>")};
// The model card's ASR prompt (google/gemma-4-E4B-it README, "Audio";
// its example places it before the clip), the original-language form.
const RecipeValue kTranscribeText{
    .literal = Utf8("Transcribe the following speech segment in its original language. Follow "
                    "these specific instructions for formatting the answer:\n* Only output the "
                    "transcription, with no newlines.\n* When transcribing numbers, write the "
                    "digits, i.e. write 1.7 and not one point seven, and write 3 instead of "
                    "three.")};
// 30 s at 16 kHz, and the frames one window's features hold:
// (480000 + 160 - 321) / 160 + 1.
constexpr auto kWindowSamples = I(480000);
constexpr auto kMaxFrames = I(2999);
// `wrap`: a clip's windows back to back in one wrap, as llama.cpp mtmd (the
// one reference past 30 s) does; bounds-p4b2.json's A/B confirms it by WER.
const std::array kInputP{P("bins", kBins),
                         P("rate", I(16000)),
                         P("frame", I(320)),
                         P("hop", I(160)),
                         P("fft", I(512)),
                         P("min_hz", R(0.0)),
                         P("max_hz", R(8000.0)),
                         P("mel_floor", R(1e-3)),
                         P("window", kWindowSamples),
                         P("max_frames", kMaxFrames),
                         P("media_begin", kBeginText),
                         P("media_end", kEndText),
                         P("transcribe", kTranscribeText),
                         P("transcribe_before", B(true)),
                         P("wrap", S("clip"))};
const RecipeNode kInput{
    .name = "input", .component_kind = "audio.input", .params = kInputP, .input = Input()};

// ------------------------------------------------------ the subsampling
constexpr auto kConv0Out = ex::TensorDim(A_CONV0_W, 0);
constexpr auto kConv1Out = ex::TensorDim(A_CONV1_W, 0);
const std::array kConv0P{P("in_channels", kOne), P("out_channels", kConv0Out), P("kernel", kThree),
                         P("stride", kTwo), P("padding", kOne)};
const std::array kConv1P{P("in_channels", kConv0Out), P("out_channels", kConv1Out),
                         P("kernel", kThree), P("stride", kTwo), P("padding", kOne)};
const std::array kConv0W{W("kernel", A_CONV0_W)};
const std::array kConv1W{W("kernel", A_CONV1_W)};
const std::array kLn0P{P("width", kConv0Out), P("eps", kEps), P("planes", B(true))};
const std::array kLn1P{P("width", kConv1Out), P("eps", kEps), P("planes", B(true))};
const std::array kLn0W{W("weight", A_LN0_W)};
const std::array kLn1W{W("weight", A_LN1_W)};
const std::array kReluP{P("activation", S("relu"))};
const RecipeNode kConv0{.name = "conv0",
                        .component_kind = "conv.spatial",
                        .params = kConv0P,
                        .weights = kConv0W,
                        .input = Link("input")};
const RecipeNode kLn0{.name = "ln0",
                      .component_kind = "norm.layer",
                      .params = kLn0P,
                      .weights = kLn0W,
                      .input = Link("conv0")};
const RecipeNode kRelu0{.name = "relu0",
                        .component_kind = "activation.elementwise",
                        .params = kReluP,
                        .input = Link("ln0")};
const RecipeNode kConv1{.name = "conv1",
                        .component_kind = "conv.spatial",
                        .params = kConv1P,
                        .weights = kConv1W,
                        .input = Link("relu0")};
const RecipeNode kLn1{.name = "ln1",
                      .component_kind = "norm.layer",
                      .params = kLn1P,
                      .weights = kLn1W,
                      .input = Link("conv1")};
const RecipeNode kRelu1{.name = "relu1",
                        .component_kind = "activation.elementwise",
                        .params = kReluP,
                        .input = Link("ln1")};
const RecipeNode kFold{.name = "folded", .component_kind = "fold.channels", .input = Link("relu1")};
constexpr auto kFolded = ex::TensorDim(A_INPROJ_W, 1);
const std::array kInProjP{P("in_channels", kFolded), P("out_channels", kWidth)};
const std::array kInProjW{W("weight", A_INPROJ_W)};
const RecipeNode kInProj{.name = "projected",
                         .component_kind = "projection.spatial",
                         .params = kInProjP,
                         .weights = kInProjW,
                         .input = Link("folded")};

// ------------------------------------------------------------ a block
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
constexpr RecipeNode Residual(std::string_view name, std::string_view input,
                              std::string_view stream) {
  return {.name = name,
          .component_kind = "residual.spatial",
          .input = Link(input),
          .auxiliary = Link(stream),
          .has_auxiliary = true};
}
// A clipped linear's parameters: its geometry, its activation, its bounds.
#define LLMP_CLIPPED(NAME, IN, OUT, TENSOR, ...)                                          \
  const std::array NAME{P("in_channels", IN),                                             \
                        P("out_channels", OUT),                                           \
                        __VA_ARGS__ T("input_min", A_LIN_PREFIX TENSOR ".input_min", -1), \
                        T("input_max", A_LIN_PREFIX TENSOR ".input_max", 1),              \
                        T("output_min", A_LIN_PREFIX TENSOR ".output_min", -1),           \
                        T("output_max", A_LIN_PREFIX TENSOR ".output_max", 1)};           \
  const std::array NAME##W { W("weight", A_LIN_PREFIX TENSOR A_LIN_WEIGHT) }
LLMP_CLIPPED(kUp0P, kWidth, kHidden, A_FFN_UP0, P("silu", B(true)), );
LLMP_CLIPPED(kDown0P, kHidden, kWidth, A_FFN_DOWN0, );
LLMP_CLIPPED(kUp1P, kWidth, kHidden, A_FFN_UP1, P("silu", B(true)), );
LLMP_CLIPPED(kDown1P, kHidden, kWidth, A_FFN_DOWN1, );
LLMP_CLIPPED(kQP, kWidth, kWidth, A_ATTN_Q, );
LLMP_CLIPPED(kKP, kWidth, kWidth, A_ATTN_K, );
LLMP_CLIPPED(kVP, kWidth, kWidth, A_ATTN_V, );
LLMP_CLIPPED(kOP, kWidth, kWidth, A_ATTN_OUT, );
LLMP_CLIPPED(kPw1P, kWidth, kHidden2, A_PW1, );
LLMP_CLIPPED(kPw2P, kWidth, kWidth, A_PW2, );
#undef LLMP_CLIPPED
const std::array kNormP{P("channels", kWidth), P("eps", kEps)};
const std::array kFfnNorm0W{W("weight", A_FFN_NORM0_W)};
const std::array kFfnPost0W{W("weight", A_FFN_POST0_W)};
const std::array kFfnNorm1W{W("weight", A_FFN_NORM1_W)};
const std::array kFfnPost1W{W("weight", A_FFN_POST1_W)};
const std::array kAttnPreW{W("weight", A_ATTN_PRE_W)};
const std::array kAttnPostW{W("weight", A_ATTN_POST_W)};
// The GGUF's conv_norm and norm_conv are swapped from their roles (llama.cpp
// clip.cpp: "swapped in GGUF due to upstream tensor_mapping.py"): conv_norm
// is the light convolution's pre-norm, norm_conv the one after the
// depthwise convolution.
const std::array kConvPreW{W("weight", A_CONV_PRE_W)};
const std::array kConvMidW{W("weight", A_CONV_MID_W)};
const std::array kOutNormW{W("weight", A_OUT_NORM_W)};
const std::array kHalfP{P("scale", kHalf), P("bias", R(0.0))};
const std::array kChannelsP{P("axis", kTwo)};
// ln 2, and the scales HF's Gemma4AudioAttention computes.
const RecipeValue kLn2 = R(std::numbers::ln2);
constexpr auto kHeadDimReal = U(K::kAsReal, kHeadDim);
constexpr auto kRootHead = U(K::kRsqrt, kHeadDimReal);
const RecipeValue kQueryScale = E(K::kRealDivide, kRootHead, kLn2);
const RecipeValue kKeyScale = R(std::log1p(std::numbers::e) / std::numbers::ln2);
const std::array kAttendP{P("channels", kWidth),
                          P("heads", kHeads),
                          P("window", kWindow),
                          P("softcap", kSoftcap),
                          P("query_scale", kQueryScale),
                          P("key_scale", kKeyScale),
                          P("timescale", R(10000.0)) A_ATTEND_EXTRA};
const std::array kAttendW{W("relative", A_REL_W), W("query_scale", A_PER_DIM_W)};
const std::array kGluP{P("activation", S("sigmoid"))};
const std::array kDwP{P("channels", kWidth), P("kernel", ex::TensorDim(A_DW0_W, -1))};
const std::array kDwW{W("kernel", A_DW_W)};
const std::array kSiluP{P("activation", S("silu"))};

// The first half-step FFN.
const RecipeNode kF0Norm =
    LayerNode("f0n.{block}", "norm.rms", kNormP, kFfnNorm0W, Link("stream.{block}"));
const RecipeNode kF0Up =
    LayerNode("f0u.{block}", "projection.spatial", kUp0P, kUp0PW, Link("f0n.{block}"));
const RecipeNode kF0Down =
    LayerNode("f0d.{block}", "projection.spatial", kDown0P, kDown0PW, Link("f0u.{block}"));
const RecipeNode kF0Post =
    LayerNode("f0p.{block}", "norm.rms", kNormP, kFfnPost0W, Link("f0d.{block}"));
const RecipeNode kF0Half{.name = "f0h.{block}",
                         .component_kind = "affine.scalar",
                         .params = kHalfP,
                         .input = Link("f0p.{block}")};
const RecipeNode kF0Res = Residual("f0r.{block}", "f0h.{block}", "stream.{block}");
// The attention.
const RecipeNode kANorm =
    LayerNode("an.{block}", "norm.rms", kNormP, kAttnPreW, Link("f0r.{block}"));
const RecipeNode kQ = LayerNode("q.{block}", "projection.spatial", kQP, kQPW, Link("an.{block}"));
const RecipeNode kK = LayerNode("k.{block}", "projection.spatial", kKP, kKPW, Link("an.{block}"));
const RecipeNode kV = LayerNode("v.{block}", "projection.spatial", kVP, kVPW, Link("an.{block}"));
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
const RecipeNode kAttend =
    LayerNode("att.{block}", "attention.relative", kAttendP, kAttendW, Link("qkv.{block}"));
const RecipeNode kO = LayerNode("o.{block}", "projection.spatial", kOP, kOPW, Link("att.{block}"));
const RecipeNode kAPost =
    LayerNode("ap.{block}", "norm.rms", kNormP, kAttnPostW, Link("o.{block}"));
const RecipeNode kARes = Residual("ar.{block}", "ap.{block}", "f0r.{block}");
// The light convolution.
const RecipeNode kCNorm =
    LayerNode("cn.{block}", "norm.rms", kNormP, kConvPreW, Link("ar.{block}"));
const RecipeNode kPw1 =
    LayerNode("c1.{block}", "projection.spatial", kPw1P, kPw1PW, Link("cn.{block}"));
const RecipeNode kGlu{.name = "cg.{block}",
                      .component_kind = "glu.halves",
                      .params = kGluP,
                      .input = Link("c1.{block}")};
const RecipeNode kDw = LayerNode("cd.{block}", "conv.depthwise", kDwP, kDwW, Link("cg.{block}"));
const RecipeNode kCMid = LayerNode("cm.{block}", "norm.rms", kNormP, kConvMidW, Link("cd.{block}"));
const RecipeNode kCAct{.name = "ca.{block}",
                       .component_kind = "activation.elementwise",
                       .params = kSiluP,
                       .input = Link("cm.{block}")};
const RecipeNode kPw2 =
    LayerNode("c2.{block}", "projection.spatial", kPw2P, kPw2PW, Link("ca.{block}"));
const RecipeNode kCRes = Residual("cr.{block}", "c2.{block}", "ar.{block}");
// The second half-step FFN.
const RecipeNode kF1Norm =
    LayerNode("f1n.{block}", "norm.rms", kNormP, kFfnNorm1W, Link("cr.{block}"));
const RecipeNode kF1Up =
    LayerNode("f1u.{block}", "projection.spatial", kUp1P, kUp1PW, Link("f1n.{block}"));
const RecipeNode kF1Down =
    LayerNode("f1d.{block}", "projection.spatial", kDown1P, kDown1PW, Link("f1u.{block}"));
const RecipeNode kF1Post =
    LayerNode("f1p.{block}", "norm.rms", kNormP, kFfnPost1W, Link("f1d.{block}"));
const RecipeNode kF1Half{.name = "f1h.{block}",
                         .component_kind = "affine.scalar",
                         .params = kHalfP,
                         .input = Link("f1p.{block}")};
const RecipeNode kF1Res = Residual("f1r.{block}", "f1h.{block}", "cr.{block}");
// The block's norm.
const RecipeNode kOut =
    LayerNode("next.{block}", "norm.rms", kNormP, kOutNormW, Link("f1r.{block}"));

const std::array kBlockSteps{
    Node(kF0Norm), Node(kF0Up), Node(kF0Down), Node(kF0Post), Node(kF0Half), Node(kF0Res),
    Node(kANorm),  Node(kQ),    Node(kK),      Node(kV),      Node(kQk),     Node(kQkv),
    Node(kAttend), Node(kO),    Node(kAPost),  Node(kARes),   Node(kCNorm),  Node(kPw1),
    Node(kGlu),    Node(kDw),   Node(kCMid),   Node(kCAct),   Node(kPw2),    Node(kCRes),
    Node(kF1Norm), Node(kF1Up), Node(kF1Down), Node(kF1Post), Node(kF1Half), Node(kF1Res),
    Node(kOut)};
const RecipeRepeat kBlocksRepeat{.index = "block",
                                 .count = kBlocks,
                                 .body = kBlockSteps,
                                 .input = Link("projected"),
                                 .input_name = "stream.{block}",
                                 .body_yield = "next.{block}",
                                 .yield = "blocks"};

// ------------------------------------------------------------ the head
constexpr auto kTowerOut = ex::TensorDim(A_OUT_W, 0);
const std::array kOutProjP{P("in_channels", kWidth), P("out_channels", kTowerOut),
                           P("bias", B(true))};
const std::array kOutProjW{W("weight", A_OUT_W), W("bias", A_OUT_B)};
const RecipeNode kOutProj{.name = "tower",
                          .component_kind = "projection.spatial",
                          .params = kOutProjP,
                          .weights = kOutProjW,
                          .input = Link("blocks")};
const std::array kBareNormP{P("channels", kTowerOut), P("eps", kEps), P("scaled", B(false))};
const RecipeNode kPreNorm{
    .name = "prenorm", .component_kind = "norm.rms", .params = kBareNormP, .input = Link("tower")};
const std::array kEmbedP{P("in_channels", kTowerOut), P("out_channels", kOutWidth)};
const std::array kEmbedW{W("weight", A_EMBED_W)};
const RecipeNode kEmbed{.name = "embeddings",
                        .component_kind = "projection.spatial",
                        .params = kEmbedP,
                        .weights = kEmbedW,
                        .input = Link("prenorm")};

const std::array kGemma4aSteps{
    Node(kInput),   Node(kConv0),
    Node(kLn0),     Node(kRelu0),
    Node(kConv1),   Node(kLn1),
    Node(kRelu1),   Node(kFold),
    Node(kInProj),  RecipeStep{.kind = RecipeStep::Kind::kRepeat, .repeat = &kBlocksRepeat},
    Node(kOutProj), Node(kPreNorm),
    Node(kEmbed)};
// The source's tower or refused: kRecipeCondition false takes the empty arm,
// whose tensors are then neither read nor omitted, so the import refuses (a
// projector type this recipe is not, or a safetensors attention it does not
// compute: another chunk size, a right context or another activation).
const RecipeIf kByProjector{.condition = kRecipeCondition,
                            .then_steps = kGemma4aSteps,
                            .else_steps = {},
                            .input = Input(),
                            .then_yield = "embeddings",
                            .else_yield = "audio",
                            .yield = "encoder",
                            .input_name = "audio"};
const std::array kSteps{RecipeStep{.kind = RecipeStep::Kind::kIf, .branch = &kByProjector}};
// The first geometry: one whole window's features [bins, 2999, 1]; its
// rows, two stride-2 subsamplings of 2999 frames: 750.
const RecipeSpatialOperand kPrimary{
    .shape = {.width = kBins, .height = kMaxFrames, .channels = kOne, .images = kOne}};
const std::array kOutputs{
    RecipeSpatialShape{.width = I(750), .height = kOne, .channels = kOutWidth, .images = kOne}};
const StageRecipe kRecipe{.name = "audio",
                          .role = StageRole::kEncoder,
                          .artifact = 0,
                          .stream_width = kOne,
                          .primary_input = kPrimary,
                          .steps = kSteps,
                          .expected_outputs = kOutputs};
