// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The audio encoders' own blocks (slice P4; docs/engine-components.md,
// "Audio encoders"): what a conformer stage needs besides the shared
// projections, norms, convolutions, activations and residuals. Written from
// HF transformers' Gemma4AudioModel (models/gemma4/modeling_gemma4.py) and
// checked against it and llama.cpp mtmd's gemma4a graph
// (tools/mtmd/models/gemma4a.cpp) on real weights.
//
// - audio.input: the encoder's input contract. Its input is one window's
//   log-mel features as planes [bins, frames, 1] (chat/audio.h
//   LogMelFeatures, a frame's bins contiguous: the bytes of HF's
//   [frames, bins] input_features); its parameters are the reference
//   feature extractor's (rate, frame, hop, fft, mel bins and range, floor),
//   the encoder's window in samples, and the text that wraps a clip's rows
//   in a prompt (media_begin, media_end), which serving reads from the
//   stored spec. Its device work is none.
// - fold.channels: planes [w, h, C] to [h, 1, w · C], column w's channel c
//   becoming channel w · C + c (HF Gemma4AudioSubSampleConvProjection:
//   permute(0, 2, 3, 1) then reshape; time the sequence, frequency outermost
//   in the features).
// - glu.halves: the value's first half of channels times the activation
//   of its second (nn.functional.glu over the last dimension: sigmoid).
// - conv.depthwise: a causal depthwise 1-D convolution along the width (the
//   sequence), each channel its own `kernel` taps over the last ones,
//   zeros before the first (HF Gemma4AudioCausalConv1d with groups = width).
// - attention.relative: the conformer's local self-attention with relative
//   positions (HF Gemma4AudioAttention, Transformer-XL's terms): over the
//   value's QKV channels, the queries scaled by `query_scale` and the
//   learned per-dimension scale (the GGUF stores softplus(per_dim_scale); a
//   safetensors release's raw one is folded at import, attn.softplus_scale,
//   or run through softplus in the graph by the softplus_scale flag),
//   the keys by `key_scale`; the scores q · k plus q · r(p - c), r the
//   sinusoidal table of distances `window` .. 0 (timescales to
//   `timescale`, sin then cos) through the learned relative projection;
//   soft-capped at `softcap`, then each query sees the keys c <= p with
//   p - c < window; a softmax, and the values. HF computes this over blocks
//   of `window` queries with `2 · window` keys each (chunk 12, past horizon
//   12, no future); every query's visible keys and their relative
//   positions are the same, so the result is the same, computed here over
//   the whole sequence with a window mask and Transformer-XL's shift as a
//   strided view.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "components/defs.h"
#include "components/spatial.h"
#include "components/spatial_stream.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

std::expected<std::vector<RoleShape>, std::string> NoRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("audio blocks require a layer");
  return std::vector<RoleShape>{};
}
constexpr ParamSpec Int(std::string_view name, double least, double most) {
  return {.name = name, .type = ParamType::kInt, .least = least, .most = most};
}
constexpr ParamSpec Real(std::string_view name, double least, double most) {
  return {.name = name, .type = ParamType::kReal, .least = least, .most = most};
}
std::uint64_t U(const Instance& in, std::string_view name) {
  return static_cast<std::uint64_t>(in.params.Int(name));
}

// ---------------------------------------------------------------- audio.input

constexpr std::array<std::string_view, 2> kWraps{"window", "clip"};
constexpr std::array<std::string_view, 4> kStyles{"gemma4", "whisper", "slaney_magnitude",
                                                  "whisper_unpadded"};
constexpr std::array kInputParams{
    Int("bins", 1, 4096),
    Int("rate", 1, 1 << 20),
    Int("frame", 1, 1 << 16),
    Int("hop", 1, 1 << 16),
    Int("fft", 2, 1 << 16),
    Real("min_hz", 0.0, 1.0e6),
    Real("max_hz", 0.0, 1.0e6),
    Real("mel_floor", 1.0e-30, 1.0e6),
    // The encoder's window in samples (Gemma 4: 30 s), and the most frames
    // one window's features hold (the stage's largest geometry).
    Int("window", 1, 1LL << 32),
    Int("max_frames", 1, 1LL << 24),
    // The text a prompt places before and after a clip's rows, UTF-8 bytes.
    ParamSpec{.name = "media_begin",
              .type = ParamType::kInts,
              .required = false,
              .least = 1,
              .most = 255},
    ParamSpec{
        .name = "media_end", .type = ParamType::kInts, .required = false, .least = 1, .most = 255},
    // The model's own transcription instruction (UTF-8 bytes: its card's
    // ASR prompt), and whether it precedes the clip in its turn: what
    // /v1/audio/transcriptions asks (slice P4b). Absent: the model does not
    // transcribe on that route.
    ParamSpec{
        .name = "transcribe", .type = ParamType::kInts, .required = false, .least = 1, .most = 255},
    ParamSpec{.name = "transcribe_before", .type = ParamType::kBool, .required = false},
    // How a clip's windows are wrapped in a prompt: each in its own
    // media_begin/media_end, or the clip's windows back to back in one.
    ParamSpec{.name = "wrap", .type = ParamType::kName, .required = false, .choices = kWraps},
    // Log-mel front-end style: "gemma4" (default: [bins, frames, 1]) or
    // "whisper" (Slaney power log10 norm: [frames, 1, bins]).
    ParamSpec{.name = "style", .type = ParamType::kName, .required = false, .choices = kStyles},
};
std::expected<SpatialShape, std::string> InputShape(const Instance& in, SpatialShape shape,
                                                    std::optional<SpatialShape> auxiliary) {
  const auto style = in.params.Name("style");
  if (style == "whisper" || style == "slaney_magnitude") {
    if (auxiliary || !SpatialElements(shape) || shape.channels != U(in, "bins") ||
        shape.height != 1 || shape.images == 0 || shape.width == 0 ||
        shape.width > U(in, "max_frames"))
      return std::unexpected(
          "a sequence audio input is one window's log-mel features, F32 [frames, 1, bins], at most "
          "its window's frames");
    return shape;
  }
  if (auxiliary || !SpatialElements(shape) || shape.width != U(in, "bins") || shape.channels != 1 ||
      shape.images == 0 || shape.height == 0 || shape.height > U(in, "max_frames"))
    return std::unexpected(
        "an audio input is one window's log-mel features, F32 [bins, frames, 1], at most its "
        "window's frames");
  return shape;
}
std::expected<SpatialValue, std::string> InputEmit(SpatialFragment& f) {
  auto shape = InputShape(f.instance, f.shape, std::nullopt);
  if (!shape || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("an audio input's operands differ");
  return SpatialValue{f.input, *shape};
}
std::expected<void, std::string> InputReference(SpatialRefIO& io) {
  auto shape = InputShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = SpatialElements(io.shape);
  if (!shape || !elems || io.input.size() != *elems || !io.kernel.empty() || !io.bias.empty() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("an audio input reference's operands differ");
  io.output.assign(io.input.begin(), io.input.end());
  return {};
}
const SpatialOps kInput{InputShape, InputEmit, InputReference, 1};

// -------------------------------------------------------------- fold.channels

std::expected<SpatialShape, std::string> FoldShape(const Instance& /*in*/, SpatialShape s,
                                                   std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.images != 1)
    return std::unexpected("a channel fold takes one value");
  return SpatialShape{s.height, 1, s.width * s.channels, 1};
}
std::expected<SpatialValue, std::string> FoldEmit(SpatialFragment& f) {
  auto out = FoldShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("a channel fold's operands differ");
  auto& b = f.builder;
  const auto [w, h, c, n] = f.shape;
  (void)n;
  // [w, h, c] -> [c, w, h]: a row (h) of c · w values, channel fastest.
  const auto rows = b.Reshape(b.Cont(b.Permute(f.input, {1, 2, 0, 3})), ir::ShapeOf({c * w, h}));
  return SpatialValue{b.Reshape(b.Cont(b.Transpose(rows)), ir::ShapeOf({h, 1, c * w, 1})), *out};
}
std::expected<void, std::string> FoldReference(SpatialRefIO& io) {
  auto out = FoldShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = SpatialElements(io.shape);
  if (!out || !elems || io.input.size() != *elems || !io.kernel.empty() || !io.auxiliary.empty() ||
      !io.carry.empty())
    return std::unexpected("a channel fold reference's operands differ");
  const auto [w, h, c, n] = io.shape;
  (void)n;
  io.output.resize(io.input.size());
  for (std::uint64_t y = 0; y < h; ++y)
    for (std::uint64_t x = 0; x < w; ++x)
      for (std::uint64_t k = 0; k < c; ++k)
        io.output[y + (h * ((x * c) + k))] = io.input[x + (w * (y + (h * k)))];
  return {};
}
// Permute, cont, reshape, transpose, cont, reshape.
const SpatialOps kFold{FoldShape, FoldEmit, FoldReference, 6};

// ----------------------------------------------------------------- glu.halves

constexpr std::array<std::string_view, 3> kHalvesActivations{"sigmoid", "swiglu", "silu"};
constexpr std::array kHalvesParams{
    ParamSpec{.name = "activation", .type = ParamType::kName, .choices = kHalvesActivations}};
std::expected<SpatialShape, std::string> HalvesShape(const Instance& /*in*/, SpatialShape s,
                                                     std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.images == 0 || s.channels % 2 != 0)
    return std::unexpected("a halves GLU takes one value of an even channel count");
  s.channels /= 2;
  return s;
}
std::expected<SpatialValue, std::string> HalvesEmit(SpatialFragment& f) {
  auto out = HalvesShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("a halves GLU's operands differ");
  auto& b = f.builder;
  const std::uint64_t plane = out->width * out->height;
  const std::uint64_t half = plane * out->channels;
  const std::uint64_t full = half * 2;
  const auto x = b.Cont(f.input);
  const auto shape = ir::ShapeOf({out->width, out->height, out->channels, out->images});
  const std::uint64_t image_stride = out->images > 1 ? full * 4 : half * 4;
  const std::array<std::uint64_t, 4> strides{4, out->width * 4, plane * 4, image_stride};
  auto first = b.View(x, shape, strides, 0);
  auto second = b.View(x, shape, strides, half * 4);
  if (out->images > 1) {
    first = b.Cont(first);
    second = b.Cont(second);
  }
  const std::string_view act = f.instance.params.Name("activation");
  if (act == "swiglu")
    return SpatialValue{b.Glu(first, second, {.kind = ir::GluKind::kSwiGlu}), *out};
  if (act == "silu")
    return SpatialValue{b.Glu(second, first, {.kind = ir::GluKind::kSwiGlu}), *out};
  return SpatialValue{b.Mul(first, b.Unary(second, ir::UnaryFn::kSigmoid)), *out};
}
std::expected<void, std::string> HalvesReference(SpatialRefIO& io) {
  auto out = HalvesShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = SpatialElements(io.shape);
  if (!out || !elems || io.input.size() != *elems || !io.kernel.empty() || !io.auxiliary.empty() ||
      !io.carry.empty())
    return std::unexpected("a halves GLU reference's operands differ");
  const auto half = static_cast<std::size_t>(out->width * out->height * out->channels);
  const auto full = half * 2;
  const std::string_view act = io.instance.params.Name("activation");
  const bool swiglu = act == "swiglu";
  const bool silu_second = act == "silu";
  io.output.resize(half * static_cast<std::size_t>(out->images));
  for (std::uint64_t n = 0; n < out->images; ++n) {
    const auto in_base = static_cast<std::size_t>(n) * full;
    const auto out_base = static_cast<std::size_t>(n) * half;
    for (std::size_t i = 0; i < half; ++i) {
      const double a = io.input[in_base + i];
      const double bb = io.input[in_base + half + i];
      double out_val = a / (1.0 + std::exp(-bb));
      if (swiglu) {
        out_val = (a / (1.0 + std::exp(-a))) * bb;
      } else if (silu_second) {
        out_val = a * (bb / (1.0 + std::exp(-bb)));
      }
      io.output[out_base + i] = out_val;
    }
  }
  return {};
}
// Cont, two (view, cont), silu/sigmoid, mul.
const SpatialOps kHalves{HalvesShape, HalvesEmit, HalvesReference, 8};

// ------------------------------------------------------------- conv.depthwise

constexpr std::array kDepthwiseParams{Int("channels", 1, 65536), Int("kernel", 1, 64)};
// The taps [channels, taps]; a safetensors release's [channels, 1, taps]
// drops its unit axis (the same bytes), and its BF16 widens exactly to F32.
constexpr std::array kDepthwiseRoles{
    WeightRole{.name = "kernel",
               .encodings = kF32Only,
               .small_parameter = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b010}}};
std::expected<std::vector<RoleShape>, std::string> DepthwiseRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a depthwise convolution requires a layer");
  return std::vector{Role(0, {U(in, "kernel"), U(in, "channels")})};
}
std::expected<SpatialShape, std::string> DepthwiseShape(const Instance& in, SpatialShape s,
                                                        std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.height != 1 || s.images != 1 ||
      s.channels != U(in, "channels"))
    return std::unexpected("a depthwise convolution reads a sequence [width, 1, channels]");
  return s;
}
std::expected<SpatialValue, std::string> DepthwiseEmit(SpatialFragment& f) {
  auto out = DepthwiseShape(f.instance, f.shape, std::nullopt);
  if (!out || f.weights.size() != 1 || f.auxiliary || f.carry)
    return std::unexpected("a depthwise convolution's operands differ");
  auto& b = f.builder;
  const std::uint64_t t = out->width;
  const std::uint64_t c = out->channels;
  const std::uint64_t k = U(f.instance, "kernel");
  // kSsmConv: sx [k - 1 + t, c], the kernel [k, c]: [c, t].
  auto x = b.Reshape(b.Cont(f.input), ir::ShapeOf({t, c, 1}));
  if (k > 1) {
    ir::PadParams pad{};
    pad.lo = {static_cast<std::uint32_t>(k - 1), 0, 0, 0};
    x = b.Pad(x, pad);
  }
  const auto y = b.SsmConv(x, f.weights[0]);
  return SpatialValue{
      b.Reshape(b.Cont(b.Transpose(b.Reshape(y, ir::ShapeOf({c, t})))), ir::ShapeOf({t, 1, c, 1})),
      *out};
}
std::expected<void, std::string> DepthwiseReference(SpatialRefIO& io) {
  auto out = DepthwiseShape(io.instance, io.shape, io.auxiliary_shape);
  auto ref = PrepareSpatialReference(io);
  if (!out || !ref || ref->weights.size() != 1) return std::unexpected("a depthwise reference");
  const std::uint64_t t = out->width;
  const std::uint64_t c = out->channels;
  const std::uint64_t k = U(io.instance, "kernel");
  const auto& w = ref->weights[0];
  if (w.size() != k * c) return std::unexpected("a depthwise reference's kernel differs");
  io.output.assign(io.input.size(), 0.0);
  for (std::uint64_t ch = 0; ch < c; ++ch)
    for (std::uint64_t p = 0; p < t; ++p) {
      double sum = 0;
      for (std::uint64_t j = 0; j < k; ++j) {
        const auto at = static_cast<std::int64_t>(p + j) - static_cast<std::int64_t>(k - 1);
        if (at >= 0) sum += io.input[static_cast<std::uint64_t>(at) + (t * ch)] * w[j + (k * ch)];
      }
      io.output[p + (t * ch)] = sum;
    }
  return {};
}
// Cont, reshape, pad, conv, reshape, transpose, cont, reshape.
const SpatialOps kDepthwise{DepthwiseShape, DepthwiseEmit, DepthwiseReference, 8};

// --------------------------------------------------------- attention.relative

constexpr std::array kRelativeParams{
    Int("channels", 2, 65536),
    Int("heads", 1, 4096),
    // Each query sees the `window` positions ending at its own.
    Int("window", 1, 4096),
    Real("softcap", 1.0e-3, 1.0e6),
    Real("query_scale", 1.0e-9, 1.0e9),
    Real("key_scale", 1.0e-9, 1.0e9),
    Real("timescale", 1.0, 1.0e12),
    // The per-dimension scale role holds the checkpoint's raw per_dim_scale:
    // the graph applies softplus to it (HF's own form). Unset: the role
    // holds softplus(per_dim_scale) already, from a converter (llama.cpp's
    // mmproj) or the importer's attn.softplus_scale fold, which a stage that
    // carries it leaves unset.
    ParamSpec{.name = "softplus_scale",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
};
// The relative projection [width, width] (a linear: ne {in, out}) and the
// per-dimension query scale [head width].
constexpr std::array kRelativeRoles{
    WeightRole{.name = "relative"},
    WeightRole{.name = "query_scale",
               .encodings = kNormEncodings,
               .derived = {.flag = "softplus_scale", .fold = "attn.softplus_scale"}},
};
std::expected<std::vector<RoleShape>, std::string> RelativeRoles(const Instance& in) {
  const auto width = U(in, "channels");
  const auto heads = U(in, "heads");
  if (in.site != Site::kLayer || width % heads != 0)
    return std::unexpected("a relative attention requires a layer and whole heads");
  return std::vector{Role(0, {width, width}), Role(1, {width / heads})};
}
std::expected<SpatialShape, std::string> RelativeShape(const Instance& in, SpatialShape s,
                                                       std::optional<SpatialShape> auxiliary) {
  const auto heads = U(in, "heads");
  if (in.params.Flag("softplus_scale") &&
      std::ranges::find(in.stage.folds, "attn.softplus_scale") != in.stage.folds.end())
    return std::unexpected(
        "a raw per-dimension scale (softplus_scale) and the attn.softplus_scale fold are "
        "exclusive");
  if (auxiliary || !SpatialElements(s) || s.height != 1 || s.images != 1 ||
      s.channels != 3 * U(in, "channels") || (s.channels / 3) % heads != 0 ||
      (s.channels / 3) % 2 != 0 || !SpatialElements({s.width, s.width, heads, 1}) ||
      s.width > (1U << 24U))
    return std::unexpected("a relative attention reads QKV [width, 1, 3 · heads · head width]");
  s.channels /= 3;
  return s;
}
// 0, 1, ..., (a power of two at least n) - 1 in F32 (see vision_blocks.cc).
ir::TensorId Iota(ir::Builder& b, std::uint64_t n) {
  auto t = b.Fill(ir::ShapeOf({1}), 0.0F);
  for (std::uint64_t length = 1; length < n; length *= 2)
    t = b.Concat(t, b.Scale(t, 1.0F, static_cast<float>(length)), 0);
  return t;
}
ir::TensorId First(ir::Builder& b, ir::TensorId t, std::uint64_t n) {
  return b.Cont(b.View(t, ir::ShapeOf({n}), {4, n * 4, n * 4, n * 4}, 0));
}
std::expected<SpatialValue, std::string> RelativeEmit(SpatialFragment& f) {
  auto out = RelativeShape(f.instance, f.shape, std::nullopt);
  if (!out || f.weights.size() != 2 || f.auxiliary || f.carry)
    return std::unexpected("a relative attention's operands differ");
  auto& b = f.builder;
  const std::uint64_t t = out->width;
  const std::uint64_t width = out->channels;
  const std::uint64_t heads = U(f.instance, "heads");
  const std::uint64_t d = width / heads;
  const std::uint64_t window = U(f.instance, "window");
  const std::uint64_t r = window + 1;
  const auto x = b.Reshape(ir::IsContiguous(b.tensor(f.input)) ? f.input : b.Cont(f.input),
                           ir::ShapeOf({t, 3 * width}));
  // A block of channels as [d, t, heads] (a head's dimension contiguous).
  const std::array<std::uint64_t, 4> strides{4, t * 4, t * d * 4, t * width * 4};
  const auto heads_of = [&](std::uint64_t block) {
    return b.View(x, ir::ShapeOf({t, d, heads}), strides, block * t * width * 4);
  };
  auto scale = NormScale(b, f.weights[1]);
  if (f.instance.params.Flag("softplus_scale")) scale = b.Unary(scale, ir::UnaryFn::kSoftplus);
  const auto per_dim = b.Reshape(scale, ir::ShapeOf({d, 1, 1}));
  const auto q = b.Mul(b.Scale(b.Cont(b.Permute(heads_of(0), {1, 0, 2, 3})),
                               static_cast<float>(f.instance.params.Real("query_scale"))),
                       per_dim);
  const auto k = b.Scale(b.Cont(b.Permute(heads_of(1), {1, 0, 2, 3})),
                         static_cast<float>(f.instance.params.Real("key_scale")));
  const auto v = b.Cont(b.Permute(heads_of(2), {1, 0, 2, 3}));  // [d, t, heads]
  // The sinusoidal table of distances window, ..., 0: [width, r], each
  // column's sines then cosines (HF Gemma4AudioRelPositionalEncoding).
  const std::uint64_t timescales = width / 2;
  const double increment = std::log(f.instance.params.Real("timescale")) /
                           static_cast<double>(std::max<std::uint64_t>(timescales - 1, 1));
  const auto lanes = Iota(b, std::max(timescales, r));
  const auto inv = b.Unary(b.Scale(First(b, lanes, timescales), static_cast<float>(-increment)),
                           ir::UnaryFn::kExp);
  const auto distance =
      b.Scale(First(b, lanes, r), -1.0F, static_cast<float>(window));  // window - j
  const auto grid = ir::ShapeOf({timescales, r});
  const auto scaled = b.Mul(b.Repeat(b.Reshape(inv, ir::ShapeOf({timescales, 1})), grid),
                            b.Repeat(b.Reshape(distance, ir::ShapeOf({1, r})), grid));
  const auto table =
      b.Concat(b.Unary(scaled, ir::UnaryFn::kSin), b.Unary(scaled, ir::UnaryFn::kCos), 0);
  // Through the relative projection: [width, r] as [d, r, heads].
  const auto projected = b.MatMul(f.weights[0], table);  // [width, r]
  const auto rel =
      b.Cont(b.Permute(b.Reshape(projected, ir::ShapeOf({d, heads, r})), {0, 2, 1, 3}));
  const auto cap = static_cast<float>(f.instance.params.Real("softcap"));
  const std::array attn_inputs{q, k, v, rel};
  const ir::RelativeWindowAttnParams attn_params{.window = static_cast<std::uint32_t>(window),
                                                 .softcap = cap};
  const auto attended =
      b.Fused(ir::FusedKind::kRelativeWindowAttention, attn_inputs, attn_params).ids[0];
  return SpatialValue{
      b.Reshape(b.Cont(b.Permute(attended, {1, 0, 2, 3})), ir::ShapeOf({t, 1, width, 1})), *out};
}
std::expected<void, std::string> RelativeReference(SpatialRefIO& io) {
  auto out = RelativeShape(io.instance, io.shape, io.auxiliary_shape);
  // The weights by binding, or the two roles in role order as kernel and bias.
  std::vector<std::vector<float>> w;
  if (io.weights.empty()) {
    w = {{io.kernel.begin(), io.kernel.end()}, {io.bias.begin(), io.bias.end()}};
  } else {
    auto ref = PrepareSpatialReference(io);
    if (!ref) return std::unexpected(ref.error());
    w = std::move(ref->weights);
  }
  const auto elems = SpatialElements(io.shape);
  if (!out || !elems || w.size() != 2 || io.input.size() != *elems || !io.auxiliary.empty() ||
      !io.carry.empty())
    return std::unexpected("a relative attention reference's operands differ");
  const std::uint64_t t = out->width;
  const std::uint64_t width = out->channels;
  const std::uint64_t heads = U(io.instance, "heads");
  const std::uint64_t d = width / heads;
  const std::uint64_t window = U(io.instance, "window");
  const auto& relw = w[0];
  auto per_dim = w[1];
  if (io.instance.params.Flag("softplus_scale"))
    for (auto& value : per_dim)
      value = static_cast<float>(std::max<double>(value, 0.0) +
                                 std::log1p(std::exp(-std::abs(static_cast<double>(value)))));
  if (relw.size() != width * width || per_dim.size() != d)
    return std::unexpected("a relative attention reference's weights differ");
  const double qs = io.instance.params.Real("query_scale");
  const double ks = io.instance.params.Real("key_scale");
  const double cap = io.instance.params.Real("softcap");
  const auto at = [&](std::uint64_t block, std::uint64_t p, std::uint64_t channel) {
    return io.input[p + (t * ((block * width) + channel))];
  };
  // The table: distance m's [width] row, through the projection.
  const std::uint64_t timescales = width / 2;
  const double increment = std::log(io.instance.params.Real("timescale")) /
                           static_cast<double>(std::max<std::uint64_t>(timescales - 1, 1));
  std::vector<double> rel((window + 1) * width);
  for (std::uint64_t m = 0; m <= window; ++m) {
    std::vector<double> e(width);
    for (std::uint64_t i = 0; i < timescales; ++i) {
      const double a = static_cast<double>(m) * std::exp(-static_cast<double>(i) * increment);
      e[i] = std::sin(a);
      e[timescales + i] = std::cos(a);
    }
    for (std::uint64_t o = 0; o < width; ++o) {
      double sum = 0;
      for (std::uint64_t i = 0; i < width; ++i) sum += relw[i + (width * o)] * e[i];
      rel[(m * width) + o] = sum;
    }
  }
  io.output.assign(t * width, 0.0);
  std::vector<double> score(t);
  for (std::uint64_t h = 0; h < heads; ++h)
    for (std::uint64_t p = 0; p < t; ++p) {
      const std::uint64_t first = p + 1 >= window ? p + 1 - window : 0;
      double best = -static_cast<double>(INFINITY);
      for (std::uint64_t c = first; c <= p; ++c) {
        double s = 0;
        for (std::uint64_t i = 0; i < d; ++i) {
          const double qv = at(0, p, (h * d) + i) * qs * per_dim[i];
          s += qv * ((at(1, c, (h * d) + i) * ks) + rel[((p - c) * width) + (h * d) + i]);
        }
        score[c] = cap * std::tanh(s / cap);
        best = std::max(best, score[c]);
      }
      double total = 0;
      for (std::uint64_t c = first; c <= p; ++c) total += (score[c] = std::exp(score[c] - best));
      for (std::uint64_t i = 0; i < d; ++i) {
        double sum = 0;
        for (std::uint64_t c = first; c <= p; ++c) sum += score[c] / total * at(2, c, (h * d) + i);
        io.output[p + (t * ((h * d) + i))] = sum;
      }
    }
  return {};
}
// The scores' copies (content, shifted, capped, probabilities) and the
// padded terms, a head each.
std::uint64_t RelativeTemporaries(const Instance& in, SpatialShape s) {
  return ((5 * s.width) + U(in, "window") + 1) * s.width * U(in, "heads");
}
const SpatialOps kRelative{.infer_shape = RelativeShape,
                           .emit = RelativeEmit,
                           .reference = RelativeReference,
                           .max_nodes = 64,
                           .temporary_values = RelativeTemporaries};

// ---------------------------------------------------------------- audio.chunk

constexpr std::array kChunkParams{Int("chunk_len", 1, 65536)};
std::expected<SpatialShape, std::string> ChunkShape(const Instance& in, SpatialShape s,
                                                    std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.channels != 1 || s.images != 1 || s.width == 0 ||
      s.height == 0)
    return std::unexpected("audio.chunk takes one log-mel spectrogram [bins, frames, 1, 1]");
  const std::uint64_t chunk_len = U(in, "chunk_len");
  const std::uint64_t chunks = (s.height + chunk_len - 1) / chunk_len;
  const std::uint64_t chunk_w = std::min(s.height, chunk_len);
  SpatialShape out{chunk_w, s.width, 1, chunks};
  if (!SpatialElements(out)) return std::unexpected("audio.chunk output exceeds spatial bounds");
  return out;
}
std::expected<SpatialValue, std::string> ChunkEmit(SpatialFragment& f) {
  auto out = ChunkShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("audio.chunk operands differ");
  auto& b = f.builder;
  const std::uint64_t bins = f.shape.width;
  const std::uint64_t frames = f.shape.height;
  const std::uint64_t chunk_len = U(f.instance, "chunk_len");
  // [bins, frames, 1, 1] -> [frames, bins] (time fastest, freq second).
  auto x = b.Cont(b.Transpose(b.Reshape(b.Cont(f.input), ir::ShapeOf({bins, frames}))));
  if (out->images == 1) {
    return SpatialValue{b.Reshape(x, ir::ShapeOf({frames, bins, 1, 1})), *out};
  }
  const std::uint64_t padded = out->images * chunk_len;
  if (padded > frames) {
    ir::PadParams p{};
    p.hi = {static_cast<std::uint32_t>(padded - frames), 0, 0, 0};
    x = b.Pad(x, p);
  }
  // [padded, bins] -> [chunk_len, chunks, bins, 1] -> [chunk_len, bins, 1, chunks].
  const auto split = b.Reshape(x, ir::ShapeOf({chunk_len, out->images, bins, 1}));
  return SpatialValue{b.Cont(b.Permute(split, {0, 3, 1, 2})), *out};
}
std::expected<void, std::string> ChunkReference(SpatialRefIO& io) {
  auto out = ChunkShape(io.instance, io.shape, io.auxiliary_shape);
  const auto in_elems = SpatialElements(io.shape);
  const auto out_elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !in_elems || !out_elems || io.input.size() != *in_elems || !io.kernel.empty() ||
      !io.bias.empty() || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("audio.chunk reference operands differ");
  const std::uint64_t bins = io.shape.width;
  const std::uint64_t frames = io.shape.height;
  const std::uint64_t chunk_w = out->width;
  io.output.assign(static_cast<std::size_t>(*out_elems), 0.0);
  for (std::uint64_t c = 0; c < out->images; ++c) {
    for (std::uint64_t f = 0; f < bins; ++f) {
      for (std::uint64_t t = 0; t < chunk_w; ++t) {
        const std::uint64_t src_t = (c * chunk_w) + t;
        if (src_t < frames) {
          io.output[t + (chunk_w * (f + (bins * c)))] = io.input[f + (bins * src_t)];
        }
      }
    }
  }
  return {};
}
const SpatialOps kChunk{ChunkShape, ChunkEmit, ChunkReference, 12};

// -------------------------------------------------------------- audio.unchunk

constexpr std::array kUnchunkParams{Int("chunk_len", 1, 65536), Int("stride", 1, 64)};
std::expected<SpatialShape, std::string> UnchunkShape(const Instance& in, SpatialShape s,
                                                      std::optional<SpatialShape> auxiliary) {
  if (!auxiliary || !SpatialElements(s) || !SpatialElements(*auxiliary) ||
      auxiliary->channels != 1 || auxiliary->images != 1 || auxiliary->height == 0 ||
      s.images == 0 || s.width == 0 || s.height == 0 || s.channels == 0)
    return std::unexpected(
        "audio.unchunk takes chunked conv features [T_out, F_out, C, chunks] and audio.input");
  const std::uint64_t chunk_len = U(in, "chunk_len");
  const std::uint64_t stride = U(in, "stride");
  const std::uint64_t orig_frames = auxiliary->height;
  const std::uint64_t expected_chunks = (orig_frames + chunk_len - 1) / chunk_len;
  const std::uint64_t chunk_out = ((chunk_len - 1) / stride) + 1;
  const std::uint64_t rem = orig_frames % chunk_len;
  const std::uint64_t rem_out = rem == 0 ? 0 : ((rem - 1) / stride) + 1;
  const std::uint64_t expected_w = orig_frames >= chunk_len ? chunk_out : rem_out;
  if (s.images != expected_chunks || s.width != expected_w)
    return std::unexpected("audio.unchunk chunk count or width disagrees with audio.input");
  const std::uint64_t total_valid = ((orig_frames / chunk_len) * chunk_out) + rem_out;
  if (total_valid == 0 || total_valid > s.images * s.width)
    return std::unexpected("audio.unchunk valid length out of range");
  SpatialShape out{total_valid, 1, s.height * s.channels, 1};
  if (!SpatialElements(out)) return std::unexpected("audio.unchunk output exceeds spatial bounds");
  return out;
}
std::expected<SpatialValue, std::string> UnchunkEmit(SpatialFragment& f) {
  auto out = UnchunkShape(f.instance, f.shape,
                          f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || !f.auxiliary || f.carry)
    return std::unexpected("audio.unchunk operands differ");
  auto& b = f.builder;
  const auto [t_out, f_out, ch, chunks] = f.shape;
  const std::uint64_t total_valid = out->width;
  const std::uint64_t total_ch = out->channels;
  // [t_out, f_out, ch, chunks] -> [t_out, chunks, f_out, ch] -> [chunks*t_out, 1, f_out*ch, 1].
  // Memory order has f_out inner and ch outer (ch_idx * f_out + f_idx), matching PyTorch's
  // permute(0, 3, 1, 2).reshape(b, t, c * f).
  auto x = b.Reshape(b.Cont(b.Permute(f.input, {0, 2, 3, 1})),
                     ir::ShapeOf({chunks * t_out, 1, total_ch, 1}));
  if (total_valid < chunks * t_out) {
    const std::uint64_t stride_c = chunks * t_out * 4;
    x = b.Cont(b.View(x, ir::ShapeOf({total_valid, 1, total_ch, 1}),
                      {4, stride_c, stride_c, stride_c * total_ch}, 0));
  }
  return SpatialValue{x, *out};
}
std::expected<void, std::string> UnchunkReference(SpatialRefIO& io) {
  auto out = UnchunkShape(io.instance, io.shape, io.auxiliary_shape);
  const auto in_elems = SpatialElements(io.shape);
  const auto out_elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !in_elems || !out_elems || io.input.size() != *in_elems || !io.kernel.empty() ||
      !io.bias.empty() || !io.carry.empty())
    return std::unexpected("audio.unchunk reference operands differ");
  const auto [t_out, f_out, ch, chunks] = io.shape;
  const std::uint64_t total_valid = out->width;
  io.output.resize(static_cast<std::size_t>(*out_elems));
  for (std::uint64_t pos = 0; pos < total_valid; ++pos) {
    const std::uint64_t b_idx = pos / t_out;
    const std::uint64_t t_idx = pos % t_out;
    for (std::uint64_t c_idx = 0; c_idx < ch; ++c_idx) {
      for (std::uint64_t f_idx = 0; f_idx < f_out; ++f_idx) {
        const std::uint64_t dst_ch = (c_idx * f_out) + f_idx;
        io.output[pos + (total_valid * dst_ch)] =
            io.input[t_idx + (t_out * (f_idx + (f_out * (c_idx + (ch * b_idx)))))];
      }
    }
  }
  return {};
}
const SpatialOps kUnchunk{UnchunkShape, UnchunkEmit, UnchunkReference, 10};

// --------------------------------------------------------- embedding.sinusoid

constexpr std::array kSinusoidParams{
    Int("channels", 2, 65536),
    ParamSpec{.name = "timescale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1.0,
              .most = 1.0e9,
              .fallback = 10000.0},
    ParamSpec{.name = "period",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
};
std::expected<SpatialShape, std::string> SinusoidShape(const Instance& in, SpatialShape s,
                                                       std::optional<SpatialShape> auxiliary) {
  const std::uint64_t ch = U(in, "channels");
  if (auxiliary || !SpatialElements(s) || s.height != 1 || s.images != 1 || s.width == 0 ||
      ch % 2 != 0 || s.channels != ch)
    return std::unexpected(
        "embedding.sinusoid takes [T, 1, channels, 1] with even channels");
  return s;
}
std::expected<SpatialValue, std::string> SinusoidEmit(SpatialFragment& f) {
  auto out = SinusoidShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("embedding.sinusoid operands differ");
  auto& b = f.builder;
  const std::uint64_t t = out->width;
  const std::uint64_t ch = out->channels;
  const std::uint64_t half = ch / 2;
  const std::uint64_t period = U(f.instance, "period");
  const std::uint64_t p = (period > 0 && period < t) ? period : t;
  const double increment = std::log(f.instance.params.Real("timescale")) /
                           static_cast<double>(std::max<std::uint64_t>(half - 1, 1));
  const auto lanes = Iota(b, std::max(half, p));
  const auto inv = b.Unary(b.Scale(First(b, lanes, half), static_cast<float>(-increment)),
                           ir::UnaryFn::kExp);
  const auto pos = First(b, lanes, p);
  const auto grid = ir::ShapeOf({p, half});
  const auto scaled = b.Mul(b.Repeat(b.Reshape(pos, ir::ShapeOf({p, 1})), grid),
                            b.Repeat(b.Reshape(inv, ir::ShapeOf({1, half})), grid));
  // [p, ch]: sin in channels 0..half-1, cos in channels half..ch-1.
  auto table = b.Concat(b.Unary(scaled, ir::UnaryFn::kSin), b.Unary(scaled, ir::UnaryFn::kCos), 1);
  if (p < t) {
    const std::uint64_t reps = (t + p - 1) / p;
    table = b.Reshape(b.Repeat(b.Reshape(table, ir::ShapeOf({p, 1, ch})),
                               ir::ShapeOf({p, reps, ch})),
                      ir::ShapeOf({p * reps, ch}));
    if (p * reps > t) {
      const std::uint64_t stride = p * reps * 4;
      table = b.Cont(b.View(table, ir::ShapeOf({t, ch}), {4, stride, stride * ch, stride * ch}, 0));
    }
  }
  const auto emb = b.Reshape(table, ir::ShapeOf({t, 1, ch, 1}));
  return SpatialValue{b.Add(f.input, emb), *out};
}
std::expected<void, std::string> SinusoidReference(SpatialRefIO& io) {
  auto out = SinusoidShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = SpatialElements(io.shape);
  if (!out || !elems || io.input.size() != *elems || !io.kernel.empty() || !io.bias.empty() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("embedding.sinusoid reference operands differ");
  const std::uint64_t t = out->width;
  const std::uint64_t ch = out->channels;
  const std::uint64_t half = ch / 2;
  const std::uint64_t period = U(io.instance, "period");
  const double increment = std::log(io.instance.params.Real("timescale")) /
                           static_cast<double>(std::max<std::uint64_t>(half - 1, 1));
  io.output.resize(io.input.size());
  for (std::uint64_t i = 0; i < t; ++i) {
    const std::uint64_t p = period > 0 ? (i % period) : i;
    for (std::uint64_t c = 0; c < half; ++c) {
      const double angle = static_cast<double>(p) * std::exp(-static_cast<double>(c) * increment);
      io.output[i + (t * c)] = io.input[i + (t * c)] + std::sin(angle);
      io.output[i + (t * (half + c))] = io.input[i + (t * (half + c))] + std::cos(angle);
    }
  }
  return {};
}
const SpatialOps kSinusoid{SinusoidShape, SinusoidEmit, SinusoidReference, 64};

}  // namespace

const ComponentDef& AudioInput() {
  static const ComponentDef def{
      .kind = "audio.input", .params = kInputParams, .shapes = NoRoles, .spatial = &kInput};
  return def;
}
const ComponentDef& AudioChunk() {
  static const ComponentDef def{
      .kind = "audio.chunk", .params = kChunkParams, .shapes = NoRoles, .spatial = &kChunk};
  return def;
}
const ComponentDef& AudioUnchunk() {
  static const ComponentDef def{
      .kind = "audio.unchunk", .params = kUnchunkParams, .shapes = NoRoles, .spatial = &kUnchunk};
  return def;
}
const ComponentDef& EmbeddingSinusoid() {
  static const ComponentDef def{.kind = "embedding.sinusoid",
                                .params = kSinusoidParams,
                                .shapes = NoRoles,
                                .spatial = &kSinusoid};
  return def;
}
const ComponentDef& FoldChannels() {
  static const ComponentDef def{.kind = "fold.channels", .shapes = NoRoles, .spatial = &kFold};
  return def;
}
const ComponentDef& GluHalves() {
  static const ComponentDef def{
      .kind = "glu.halves", .params = kHalvesParams, .shapes = NoRoles, .spatial = &kHalves};
  return def;
}
const ComponentDef& ConvDepthwise() {
  static const ComponentDef def{.kind = "conv.depthwise",
                                .params = kDepthwiseParams,
                                .roles = kDepthwiseRoles,
                                .shapes = DepthwiseRoles,
                                .spatial = &kDepthwise};
  return def;
}
const ComponentDef& AttentionRelative() {
  static const ComponentDef def{.kind = "attention.relative",
                                .params = kRelativeParams,
                                .roles = kRelativeRoles,
                                .shapes = RelativeRoles,
                                .spatial = &kRelative};
  return def;
}

}  // namespace llmp::components::defs
