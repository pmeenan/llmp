// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The audio codecs' decoder blocks (slice P6a-1; docs/engine-components.md,
// "Audio codec decoders"): what a code-to-waveform decoder needs besides the
// shared projections, norms, attention, activations and residuals. Written
// from qwen-tts 0.1.1's Qwen3TTSTokenizerV2Decoder
// (qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py) and
// checked against it on real weights; the pieces are the generic ones of
// the convolutional codecs (Mimi's, Qwen3-Omni's code2wav, BigVGAN-style
// vocoders). Every value is a sequence [width = T, 1, channels, 1] (a
// channel's frames contiguous: PyTorch's [C, T]).
//
// - lookup.codebook: one codebook's vectors of a frame's codes. Its input is
//   I32 codes [codebooks, T] (a frame's codes contiguous, codebook 0 first:
//   what a multi-codebook token edge hands a stage); it reads codebook
//   `index`'s codes and gives each frame's table row [T, 1, dim, 1]. With
//   `normalized`, the table is an EMA codebook's embedding sum and the
//   vector its row divided by max(cluster usage, eps) (EuclideanCodebook
//   .decode); computed for the gathered rows only, the same F32 quotient.
// - sample.rows: each row's choice of its logits on the device (P6a-2h:
//   the code predictor's codes inside one graph, no host round trip a
//   code). Its input is logits in the rows layout [1, rows, vocabulary];
//   its auxiliary a typed port of every block's row parameters, I32
//   [kSampleRowWords, blocks · rows] (execution/sampling.h's
//   PackSampleRow), of which it reads block `block`. Its output is the
//   logits with each row's token and status appended, [1, rows,
//   vocabulary + 2] (F32, both exact): ir kSample's kRows record, so a
//   row draws what its key draws whatever its batch, and greedy rows
//   (temperature 0) take the first largest. A refused row (status not 0)
//   has token 0; its reader refuses it.
// - lookup.chosen: the table row of each row's token in a sample.rows
//   output (channel `channel` = its vocabulary, the token), [1, rows,
//   dim]. The token indexes the logits, so a vocabulary no larger than the
//   table's `entries` keeps every row read inside the table.
// - conv.causal: a causal 1-D convolution (Conv1d with `groups` and
//   `dilation`, stride 1, its bias optional), zeros before the first frame:
//   the left padding (kernel - 1) · dilation, none after (upstream's
//   CausalConvNet at stride 1, whose extra right padding is then zero).
// - conv.transpose: a causal transposed 1-D convolution (ConvTranspose1d at
//   `stride`, its bias optional), the full output's last kernel - stride
//   frames trimmed: T · stride frames (CausalTransConvNet).
// - snake.beta: x + 1 / (exp(beta) + 1e-9) · sin(exp(alpha) · x)^2 per
//   channel (SnakeBeta with logarithmic alpha and beta).
// - scale.channel: x times a learned per-channel scale (LayerScale, a
//   ConvNeXt block's gamma).
// - mask.causal: the attention mask [T, T] of a sequence's frames: query p
//   sees keys c <= p with p - c < window (every earlier key when window is
//   0), 0 there and -1e30 elsewhere (transformers' sliding-window causal
//   mask: kv_idx > q_idx - sliding_window). Its input is only read for T.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "components/defs.h"
#include "components/spatial.h"
#include "components/spatial_stream.h"
#include "execution/sampling.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

constexpr ParamSpec Int(std::string_view name, double least, double most) {
  return {.name = name, .type = ParamType::kInt, .least = least, .most = most};
}
constexpr ParamSpec OptionalInt(std::string_view name, double least, double most, double fallback) {
  return {.name = name,
          .type = ParamType::kInt,
          .required = false,
          .least = least,
          .most = most,
          .fallback = fallback};
}
constexpr ParamSpec OptionalFlag(std::string_view name) {
  return {.name = name,
          .type = ParamType::kBool,
          .required = false,
          .least = 0,
          .most = 1,
          .fallback = 0};
}
std::uint64_t U(const Instance& in, std::string_view name) {
  return static_cast<std::uint64_t>(in.params.Int(name));
}
std::expected<std::vector<RoleShape>, std::string> NoRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("codec blocks require a layer");
  return std::vector<RoleShape>{};
}
// A sequence [T, 1, channels, 1] of `channels` channels (any when 0).
bool Sequence(SpatialShape s, std::uint64_t channels) {
  return SpatialElements(s) && s.height == 1 && s.images == 1 && s.width > 0 &&
         s.width <= std::uint64_t{INT32_MAX} && (channels == 0 || s.channels == channels);
}
// A small parameter role widened in transient graph storage.
ir::TensorId F32(ir::Builder& b, ir::TensorId t) {
  return b.tensor(t).format.encoding == format::Encoding::kF32
             ? t
             : b.Convert(t, format::Encoding::kF32);
}
// A per-channel vector [C] as [1, 1, C, 1] (broadcast over a sequence).
ir::TensorId PerChannel(ir::Builder& b, ir::TensorId t, std::uint64_t c) {
  return b.Reshape(F32(b, t), ir::ShapeOf({1, 1, c, 1}));
}
// The weights a reference takes by binding, in role order.
// Without bindings, the first two roles are the kernel and bias spans.
std::expected<std::vector<std::vector<float>>, std::string> RoleWeights(SpatialRefIO& io) {
  if (io.weights.empty()) {
    std::vector<std::vector<float>> w(io.instance.def->roles.size());
    if (!w.empty()) w[0].assign(io.kernel.begin(), io.kernel.end());
    if (w.size() > 1) w[1].assign(io.bias.begin(), io.bias.end());
    return w;
  }
  auto ref = PrepareSpatialReference(io);
  if (!ref) return std::unexpected(ref.error());
  return std::move(ref->weights);
}

// ------------------------------------------------------------ lookup.codebook

constexpr std::array kCodebookParams{
    Int("codebooks", 1, 1024),
    Int("index", 0, 1023),
    Int("entries", 1, 1 << 24),
    Int("dim", 1, 65536),
    OptionalFlag("normalized"),
    // The rows layout: the output is [1, frames, dim] (a token stage's rows,
    // frames along the height) rather than the sequence [frames, 1, dim];
    // the same storage either way.
    OptionalFlag("rows"),
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 0.0},
};
constexpr std::array kCodebookRoles{
    WeightRole{.name = "table", .encodings = kNormEncodings},
    WeightRole{.name = "usage", .encodings = kNormEncodings},
};
std::expected<std::vector<RoleShape>, std::string> CodebookRoles(const Instance& in) {
  if (in.site != Site::kLayer || U(in, "index") >= U(in, "codebooks"))
    return std::unexpected("a codebook lookup requires a layer and a codebook of its codes");
  std::vector roles{Role(0, {U(in, "dim"), U(in, "entries")})};
  if (in.params.Flag("normalized")) roles.push_back(Role(1, {U(in, "entries")}));
  return roles;
}
std::expected<SpatialShape, std::string> CodebookShape(const Instance& in, SpatialShape s,
                                                       std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.width != U(in, "codebooks") || s.height == 0 ||
      s.height > std::uint64_t{INT32_MAX} || s.channels != 1 || s.images != 1 ||
      U(in, "index") >= U(in, "codebooks") || !SpatialElements({s.height, 1, U(in, "dim"), 1}))
    return std::unexpected("a codebook lookup reads I32 codes [codebooks, frames]");
  if (in.params.Flag("rows")) return SpatialShape{1, s.height, U(in, "dim"), 1};
  return SpatialShape{s.height, 1, U(in, "dim"), 1};
}
std::expected<SpatialValue, std::string> CodebookEmit(SpatialFragment& f) {
  auto out = CodebookShape(f.instance, f.shape, std::nullopt);
  const bool normalized = f.instance.params.Flag("normalized");
  if (!out || f.weights.size() != 2 || !f.weights[0].valid() ||
      f.weights[1].valid() != normalized || f.auxiliary || f.carry)
    return std::unexpected("a codebook lookup's operands differ");
  auto& b = f.builder;
  const std::uint64_t k = f.shape.width;
  const std::uint64_t t = f.shape.height;
  const std::uint64_t d = out->channels;
  const std::uint64_t q = U(f.instance, "index");
  // Codebook q's codes, one a frame: [T] at stride `codebooks`.
  const auto codes = b.Cont(f.input);
  const auto ids =
      b.Reshape(b.Cont(b.View(codes, ir::ShapeOf({1, t}), {4, k * 4, t * k * 4, t * k * 4}, q * 4)),
                ir::ShapeOf({t}));
  auto rows = F32(b, b.GetRows(f.weights[0], ids));  // [dim, T]
  if (normalized) {
    const auto usage = b.Reshape(f.weights[1], ir::ShapeOf({1, U(f.instance, "entries")}));
    const auto counts = b.Clamp(F32(b, b.GetRows(usage, ids)),  // [1, T]
                                static_cast<float>(f.instance.params.Real("eps")),
                                std::numeric_limits<float>::max());
    rows = b.Div(rows, counts);
  }
  return SpatialValue{
      b.Reshape(b.Cont(b.Transpose(rows)), ir::ShapeOf({out->width, out->height, d, 1})), *out};
}
std::expected<void, std::string> CodebookReference(SpatialRefIO& io) {
  auto out = CodebookShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  if (!out || !w || w->size() != 2 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a codebook lookup reference's operands differ");
  const bool normalized = io.instance.params.Flag("normalized");
  const std::uint64_t k = io.shape.width;
  const std::uint64_t t = io.shape.height;
  const std::uint64_t d = out->channels;
  const std::uint64_t n = U(io.instance, "entries");
  const std::uint64_t q = U(io.instance, "index");
  const auto& table = (*w)[0];
  const auto& usage = (*w)[1];
  if (table.size() != d * n || usage.size() != (normalized ? n : 0))
    return std::unexpected("a codebook lookup reference's tables differ");
  const double eps = static_cast<float>(io.instance.params.Real("eps"));
  io.output.assign(t * d, 0.0);
  for (std::uint64_t p = 0; p < t; ++p) {
    const double code = io.input[q + (k * p)];
    if (!(code >= 0) || code >= static_cast<double>(n) || code != std::floor(code))
      return std::unexpected("a codebook lookup reference's code is outside its codebook");
    const auto row = static_cast<std::uint64_t>(code);
    const double count = normalized ? std::max<double>(usage[row], eps) : 1.0;
    for (std::uint64_t c = 0; c < d; ++c) io.output[p + (t * c)] = table[c + (d * row)] / count;
  }
  return {};
}
// Cont, view, cont, reshape, rows (and their widening), the usage's reshape, rows,
// widening, clamp and quotient, transpose, cont, reshape.
const SpatialOps kCodebook{.infer_shape = CodebookShape,
                           .emit = CodebookEmit,
                           .reference = CodebookReference,
                           .max_nodes = 16,
                           .input_encoding = format::Encoding::kI32};

// ------------------------------------------------------------ sample.rows

constexpr std::array kSampleParams{
    Int("block", 0, 1 << 20),
    Int("blocks", 1, 1 << 20),
};
std::expected<SpatialShape, std::string> SampleShape(const Instance& in, SpatialShape s,
                                                     std::optional<SpatialShape> rows) {
  const std::uint64_t r = s.height;
  const std::uint64_t blocks = U(in, "blocks");
  if (!SpatialElements(s) || s.width != 1 || s.images != 1 || r == 0 || s.channels == 0 ||
      s.channels > (std::uint64_t{1} << 24) || r > std::uint64_t{INT32_MAX} / blocks ||
      U(in, "block") >= blocks || !rows ||
      *rows != SpatialShape{ir::kSampleRowWords, r * blocks, 1, 1})
    return std::unexpected(
        "a row sample reads logits [1, rows, vocabulary] and I32 row parameters [12, blocks rows]");
  return SpatialShape{1, r, s.channels + 2, 1};
}
std::expected<SpatialValue, std::string> SampleEmit(SpatialFragment& f) {
  if (!f.auxiliary) return std::unexpected("a row sample reads its rows' parameters");
  auto out = SampleShape(f.instance, f.shape, f.auxiliary->shape);
  if (!out || f.carry || !f.weights.empty())
    return std::unexpected("a row sample's operands differ");
  auto& b = f.builder;
  const std::uint64_t r = f.shape.height;
  const std::uint64_t v = f.shape.channels;
  constexpr std::uint64_t kWords = ir::kSampleRowWords;
  constexpr std::uint64_t kRecord = ir::kSampleRecordWords;
  const auto in = b.Cont(f.input);
  // [1, rows, V] WHCN is a channel's rows contiguous: [V, rows] for kSample.
  const auto logits = b.Cont(b.Transpose(b.Reshape(in, ir::ShapeOf({r, v}))));
  const auto params = b.Cont(b.View(f.auxiliary->tensor, ir::ShapeOf({kWords, r}),
                                    {4, kWords * 4, kWords * 4 * r, kWords * 4 * r},
                                    U(f.instance, "block") * r * kWords * 4));
  const auto records = b.Sample(logits, params, {.kind = ir::SampleKind::kRows});
  // Words 0 and 1 of each record (token, status) as [rows, 2], then
  // channels: [1, rows, 2].
  const auto chosen = b.Cont(b.Transpose(
      b.View(records, ir::ShapeOf({2, r}), {4, kRecord * 4, kRecord * 4 * r, kRecord * 4 * r}, 0)));
  const auto values =
      b.Reshape(b.Convert(chosen, format::Encoding::kF32), ir::ShapeOf({1, r, 2, 1}));
  return SpatialValue{b.Concat(in, values, 2), *out};
}
std::expected<void, std::string> SampleReference(SpatialRefIO& io) {
  if (!io.auxiliary_shape) return std::unexpected("a row sample reads its rows' parameters");
  auto out = SampleShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() ||
      SpatialElements(*io.auxiliary_shape) != io.auxiliary.size() || !io.carry.empty())
    return std::unexpected("a row sample reference's operands differ");
  const std::uint64_t r = io.shape.height;
  const std::uint64_t v = io.shape.channels;
  const std::uint64_t first = U(io.instance, "block") * r;
  constexpr std::uint64_t kWords = ir::kSampleRowWords;
  io.output.assign(r * (v + 2), 0.0);
  std::vector<float> row(v);
  std::vector<execution::SamplingCandidate> scratch;
  for (std::uint64_t p = 0; p < r; ++p) {
    std::array<std::uint32_t, kWords> w{};
    for (std::uint64_t k = 0; k < kWords; ++k) {
      const double word = io.auxiliary[k + (kWords * (first + p))];
      if (word != std::floor(word) || word < INT32_MIN || word > INT32_MAX)
        return std::unexpected("a row sample reference's parameters are not I32");
      w[k] = static_cast<std::uint32_t>(static_cast<std::int32_t>(word));
    }
    const auto real = [&](std::size_t k) { return std::bit_cast<float>(w[k]); };
    const auto wide = [&](std::size_t k) { return w[k] | (std::uint64_t{w[k + 1]} << 32U); };
    const execution::SamplingParams params{
        .temperature = real(0), .top_k = w[1], .top_p = real(2), .min_p = real(3)};
    const execution::SamplingKey key{.seed = wide(4), .stream = wide(6), .position = wide(8)};
    for (std::uint64_t c = 0; c < v; ++c) {
      row[c] = static_cast<float>(io.input[p + (r * c)]);
      io.output[p + (r * c)] = io.input[p + (r * c)];
    }
    const auto record =
        execution::SampleRow(row, params, key, scratch, static_cast<std::int32_t>(w[10]));
    io.output[p + (r * v)] = record.token;
    io.output[p + (r * (v + 1))] = record.status;
  }
  return {};
}
// Cont, reshape, transpose, cont; view, cont; the sample; view, transpose,
// cont, convert, reshape; the concat.
const SpatialOps kSample{.infer_shape = SampleShape,
                         .emit = SampleEmit,
                         .reference = SampleReference,
                         .max_nodes = 16,
                         .auxiliary_encoding = format::Encoding::kI32};

// ------------------------------------------------------------ lookup.chosen

constexpr std::array kChosenParams{
    Int("channel", 1, 1 << 24),
    Int("entries", 1, 1 << 24),
    Int("dim", 1, 65536),
};
constexpr std::array kChosenRoles{WeightRole{.name = "table", .encodings = kNormEncodings}};
std::expected<std::vector<RoleShape>, std::string> ChosenRoles(const Instance& in) {
  if (in.site != Site::kLayer || U(in, "channel") > U(in, "entries"))
    return std::unexpected("a chosen row's lookup needs a layer and a table of every token");
  return std::vector{Role(0, {U(in, "dim"), U(in, "entries")})};
}
std::expected<SpatialShape, std::string> ChosenShape(const Instance& in, SpatialShape s,
                                                     std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.width != 1 || s.images != 1 || s.height == 0 ||
      s.height > std::uint64_t{INT32_MAX} || s.channels != U(in, "channel") + 2 ||
      U(in, "channel") > U(in, "entries") || !SpatialElements({1, s.height, U(in, "dim"), 1}))
    return std::unexpected("a chosen row's lookup reads a row sample [1, rows, vocabulary + 2]");
  return SpatialShape{1, s.height, U(in, "dim"), 1};
}
std::expected<SpatialValue, std::string> ChosenEmit(SpatialFragment& f) {
  auto out = ChosenShape(f.instance, f.shape, std::nullopt);
  if (!out || f.weights.size() != 1 || !f.weights[0].valid() || f.auxiliary || f.carry)
    return std::unexpected("a chosen row's lookup's operands differ");
  auto& b = f.builder;
  const std::uint64_t t = f.shape.height;
  // The token channel: rows contiguous in [1, rows, C] WHCN.
  const auto tokens = b.View(b.Cont(f.input), ir::ShapeOf({t}), {4, t * 4, t * 4, t * 4},
                             U(f.instance, "channel") * t * 4);
  const auto ids = b.Convert(b.Cont(tokens), format::Encoding::kI32);
  const auto rows = F32(b, b.GetRows(f.weights[0], ids));  // [dim, T]
  return SpatialValue{b.Reshape(b.Cont(b.Transpose(rows)), ir::ShapeOf({1, t, out->channels, 1})),
                      *out};
}
std::expected<void, std::string> ChosenReference(SpatialRefIO& io) {
  auto out = ChosenShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  if (!out || !w || w->empty() || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a chosen row's lookup reference's operands differ");
  const std::uint64_t t = io.shape.height;
  const std::uint64_t d = out->channels;
  const std::uint64_t n = U(io.instance, "entries");
  const auto& table = (*w)[0];
  if (table.size() != d * n) return std::unexpected("a chosen row's lookup table differs");
  io.output.assign(t * d, 0.0);
  for (std::uint64_t p = 0; p < t; ++p) {
    const double code = io.input[p + (t * U(io.instance, "channel"))];
    if (!(code >= 0) || code >= static_cast<double>(n) || code != std::floor(code))
      return std::unexpected("a chosen row's token is outside its table");
    const auto row = static_cast<std::uint64_t>(code);
    for (std::uint64_t c = 0; c < d; ++c) io.output[p + (t * c)] = table[c + (d * row)];
  }
  return {};
}
// Cont, view, cont, convert, rows (and widening), transpose, cont, reshape.
const SpatialOps kChosen{
    .infer_shape = ChosenShape, .emit = ChosenEmit, .reference = ChosenReference, .max_nodes = 10};

// ---------------------------------------------------------------- conv.causal

constexpr std::array kCausalParams{
    Int("in_channels", 1, 65536),         Int("out_channels", 1, 65536),      Int("kernel", 1, 64),
    OptionalInt("dilation", 1, 65536, 1), OptionalInt("groups", 1, 65536, 1), OptionalFlag("bias"),
};
constexpr std::array kConvRoles{WeightRole{.name = "kernel", .encodings = kNormEncodings},
                                WeightRole{.name = "bias", .encodings = kNormEncodings}};
bool CausalGeometry(const Instance& in) {
  const auto g = U(in, "groups");
  return U(in, "in_channels") % g == 0 && U(in, "out_channels") % g == 0;
}
std::expected<std::vector<RoleShape>, std::string> CausalRoles(const Instance& in) {
  if (in.site != Site::kLayer || !CausalGeometry(in))
    return std::unexpected("a causal convolution requires a layer and whole groups");
  std::vector roles{
      Role(0, {U(in, "kernel"), U(in, "in_channels") / U(in, "groups"), U(in, "out_channels")})};
  if (in.params.Flag("bias")) roles.push_back(Role(1, {U(in, "out_channels")}));
  return roles;
}
std::expected<SpatialShape, std::string> CausalShape(const Instance& in, SpatialShape s,
                                                     std::optional<SpatialShape> auxiliary) {
  const auto span = (U(in, "kernel") - 1) * U(in, "dilation");
  if (auxiliary || !Sequence(s, U(in, "in_channels")) || !CausalGeometry(in) ||
      s.width + span > std::uint64_t{INT32_MAX} ||
      !SpatialElements({s.width + span, 1, s.channels, 1}) ||
      !SpatialElements({s.width, 1, U(in, "out_channels"), 1}))
    return std::unexpected("a causal convolution reads a sequence [T, 1, in_channels]");
  s.channels = U(in, "out_channels");
  return s;
}
std::expected<SpatialValue, std::string> CausalEmit(SpatialFragment& f) {
  auto out = CausalShape(f.instance, f.shape, std::nullopt);
  const bool bias = f.instance.params.Flag("bias");
  if (!out || f.weights.size() != 2 || !f.weights[0].valid() || f.weights[1].valid() != bias ||
      f.auxiliary || f.carry)
    return std::unexpected("a causal convolution's operands differ");
  auto& b = f.builder;
  const std::uint64_t t = f.shape.width;
  const auto dilation = static_cast<std::uint32_t>(U(f.instance, "dilation"));
  const auto span = static_cast<std::uint32_t>((U(f.instance, "kernel") - 1) * dilation);
  auto x = b.Reshape(b.Cont(f.input), ir::ShapeOf({t, f.shape.channels, 1}));
  if (span > 0) {
    ir::PadParams pad{};
    pad.lo = {span, 0, 0, 0};
    x = b.Pad(x, pad);
  }
  const auto y = b.Conv1d(f.weights[0], x, bias ? F32(b, f.weights[1]) : ir::TensorId{},
                          {.stride = 1,
                           .padding = 0,
                           .dilation = dilation,
                           .groups = static_cast<std::uint32_t>(U(f.instance, "groups"))});
  return SpatialValue{b.Reshape(y, ir::ShapeOf({t, 1, out->channels, 1})), *out};
}
std::expected<void, std::string> CausalReference(SpatialRefIO& io) {
  auto out = CausalShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  const bool has_bias = io.instance.params.Flag("bias");
  if (!out || !w || w->size() != 2 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a causal convolution reference's operands differ");
  const std::uint64_t t = io.shape.width;
  const std::uint64_t k = U(io.instance, "kernel");
  const std::uint64_t d = U(io.instance, "dilation");
  const std::uint64_t g = U(io.instance, "groups");
  const std::uint64_t ic = io.shape.channels;
  const std::uint64_t oc = out->channels;
  const std::uint64_t icg = ic / g;
  const std::uint64_t ocg = oc / g;
  const auto& kernel = (*w)[0];
  const auto& bias = (*w)[1];
  if (kernel.size() != k * icg * oc || bias.size() != (has_bias ? oc : 0))
    return std::unexpected("a causal convolution reference's weights differ");
  io.output.assign(t * oc, 0.0);
  for (std::uint64_t o = 0; o < oc; ++o) {
    const std::uint64_t first = (o / ocg) * icg;
    for (std::uint64_t p = 0; p < t; ++p) {
      double sum = has_bias ? bias[o] : 0.0;
      for (std::uint64_t c = 0; c < icg; ++c)
        for (std::uint64_t j = 0; j < k; ++j) {
          const auto at =
              static_cast<std::int64_t>(p + (j * d)) - static_cast<std::int64_t>((k - 1) * d);
          if (at >= 0)
            sum += io.input[static_cast<std::uint64_t>(at) + (t * (first + c))] *
                   kernel[j + (k * (c + (icg * o)))];
        }
      io.output[p + (t * o)] = sum;
    }
  }
  return {};
}

// Cont, reshape, pad, the bias's widening, the convolution, reshape (the
// convolution's decomposition, if the plan takes one, is the lowering's).
constexpr std::uint16_t kCausalNodes = 8;

// ------------------------------------------------------------ conv.transpose

constexpr std::array kTransposeParams{Int("in_channels", 1, 65536), Int("out_channels", 1, 65536),
                                      Int("kernel", 1, 64), Int("stride", 1, 64),
                                      OptionalFlag("bias")};
std::expected<std::vector<RoleShape>, std::string> TransposeRoles(const Instance& in) {
  if (in.site != Site::kLayer || U(in, "kernel") < U(in, "stride"))
    return std::unexpected("a causal transposed convolution requires a layer and kernel >= stride");
  std::vector roles{Role(0, {U(in, "kernel"), U(in, "out_channels"), U(in, "in_channels")})};
  if (in.params.Flag("bias")) roles.push_back(Role(1, {U(in, "out_channels")}));
  return roles;
}
std::expected<SpatialShape, std::string> TransposeShape(const Instance& in, SpatialShape s,
                                                        std::optional<SpatialShape> auxiliary) {
  const auto k = U(in, "kernel");
  const auto stride = U(in, "stride");
  if (auxiliary || !Sequence(s, U(in, "in_channels")) || k < stride ||
      s.width > (std::uint64_t{INT32_MAX} - k) / stride ||
      !SpatialElements({(s.width * stride) + k, 1, U(in, "out_channels"), 1}))
    return std::unexpected("a causal transposed convolution reads a sequence [T, 1, in_channels]");
  return SpatialShape{s.width * stride, 1, U(in, "out_channels"), 1};
}
std::expected<SpatialValue, std::string> TransposeEmit(SpatialFragment& f) {
  auto out = TransposeShape(f.instance, f.shape, std::nullopt);
  const bool bias = f.instance.params.Flag("bias");
  if (!out || f.weights.size() != 2 || !f.weights[0].valid() || f.weights[1].valid() != bias ||
      f.auxiliary || f.carry)
    return std::unexpected("a causal transposed convolution's operands differ");
  auto& b = f.builder;
  const std::uint64_t t = f.shape.width;
  const std::uint64_t k = U(f.instance, "kernel");
  const std::uint64_t stride = U(f.instance, "stride");
  const std::uint64_t oc = out->channels;
  const std::uint64_t full = ((t - 1) * stride) + k;
  const auto x = b.Reshape(b.Cont(f.input), ir::ShapeOf({t, f.shape.channels, 1}));
  auto y = b.ConvTranspose1d(f.weights[0], x, bias ? F32(b, f.weights[1]) : ir::TensorId{},
                             {.stride = static_cast<std::uint32_t>(stride)});  // [full, OC, 1]
  if (full != out->width)
    y = b.Cont(
        b.View(y, ir::ShapeOf({out->width, oc}), {4, full * 4, full * oc * 4, full * oc * 4}, 0));
  return SpatialValue{b.Reshape(y, ir::ShapeOf({out->width, 1, oc, 1})), *out};
}
std::expected<void, std::string> TransposeReference(SpatialRefIO& io) {
  auto out = TransposeShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  const bool has_bias = io.instance.params.Flag("bias");
  if (!out || !w || w->size() != 2 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a causal transposed convolution reference's operands differ");
  const std::uint64_t t = io.shape.width;
  const std::uint64_t k = U(io.instance, "kernel");
  const std::uint64_t stride = U(io.instance, "stride");
  const std::uint64_t ic = io.shape.channels;
  const std::uint64_t oc = out->channels;
  const std::uint64_t length = out->width;
  const auto& kernel = (*w)[0];
  const auto& bias = (*w)[1];
  if (kernel.size() != k * oc * ic || bias.size() != (has_bias ? oc : 0))
    return std::unexpected("a causal transposed convolution reference's weights differ");
  io.output.assign(length * oc, 0.0);
  for (std::uint64_t o = 0; o < oc; ++o) {
    for (std::uint64_t p = 0; p < length; ++p) io.output[p + (length * o)] = has_bias ? bias[o] : 0;
    for (std::uint64_t i = 0; i < ic; ++i)
      for (std::uint64_t j = 0; j < t; ++j)
        for (std::uint64_t tap = 0; tap < k; ++tap) {
          const auto p = (j * stride) + tap;
          if (p < length)
            io.output[p + (length * o)] +=
                io.input[j + (t * i)] * kernel[tap + (k * (o + (oc * i)))];
        }
  }
  return {};
}

// Cont, reshape, the bias's widening, the convolution, view, cont, reshape.
constexpr std::uint16_t kTransposeNodes = 8;

// ----------------------------------------------------------------- snake.beta

constexpr std::array kSnakeParams{Int("channels", 1, 65536)};
constexpr std::array kSnakeRoles{WeightRole{.name = "alpha", .encodings = kNormEncodings},
                                 WeightRole{.name = "beta", .encodings = kNormEncodings}};
// SnakeBeta's no_div_by_zero.
constexpr float kSnakeFloor = 1.0e-9F;
std::expected<std::vector<RoleShape>, std::string> SnakeRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a snake activation requires a layer");
  return std::vector{Role(0, {U(in, "channels")}), Role(1, {U(in, "channels")})};
}
std::expected<SpatialShape, std::string> SnakeShape(const Instance& in, SpatialShape s,
                                                    std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.channels != U(in, "channels"))
    return std::unexpected("a snake activation reads a value of its channels");
  return s;
}
std::expected<SpatialValue, std::string> SnakeEmit(SpatialFragment& f) {
  auto out = SnakeShape(f.instance, f.shape, std::nullopt);
  if (!out || f.weights.size() != 2 || !f.weights[0].valid() || !f.weights[1].valid() ||
      f.auxiliary || f.carry)
    return std::unexpected("a snake activation's operands differ");
  auto& b = f.builder;
  const auto c = out->channels;
  const auto alpha = b.Unary(PerChannel(b, f.weights[0], c), ir::UnaryFn::kExp);
  const auto beta = b.Unary(PerChannel(b, f.weights[1], c), ir::UnaryFn::kExp);
  const auto inverse =
      b.Div(b.Fill(ir::ShapeOf({1, 1, c, 1}), 1.0F), b.Scale(beta, 1.0F, kSnakeFloor));
  const auto x = b.Cont(f.input);
  const auto sine = b.Unary(b.Mul(x, alpha), ir::UnaryFn::kSin);
  const auto wave = b.Mul(sine, sine);
  return SpatialValue{b.Add(x, b.Mul(wave, inverse)), *out};
}
std::expected<void, std::string> SnakeReference(SpatialRefIO& io) {
  auto out = SnakeShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  if (!out || !w || w->size() != 2 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a snake activation reference's operands differ");
  const std::uint64_t c = out->channels;
  const std::uint64_t plane = io.shape.width * io.shape.height;
  const auto& alpha = (*w)[0];
  const auto& beta = (*w)[1];
  if (alpha.size() != c || beta.size() != c)
    return std::unexpected("a snake activation reference's parameters differ");
  io.output.resize(io.input.size());
  for (std::uint64_t n = 0; n < io.shape.images; ++n)
    for (std::uint64_t ch = 0; ch < c; ++ch) {
      const double a = std::exp(static_cast<double>(alpha[ch]));
      const double inv = 1.0 / (std::exp(static_cast<double>(beta[ch])) + kSnakeFloor);
      for (std::uint64_t i = 0; i < plane; ++i) {
        const auto at = i + (plane * (ch + (c * n)));
        const double s = std::sin(io.input[at] * a);
        io.output[at] = io.input[at] + (inv * s * s);
      }
    }
  return {};
}
// Two (reshape, widening, exp), fill, scale, quotient, cont, product, sin,
// square, product, sum.
const SpatialOps kSnake{SnakeShape, SnakeEmit, SnakeReference, 20};

// -------------------------------------------------------------- scale.channel

constexpr std::array kScaleParams{Int("channels", 1, 65536)};
constexpr std::array kScaleRoles{WeightRole{.name = "scale", .encodings = kNormEncodings}};
std::expected<std::vector<RoleShape>, std::string> ScaleRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a channel scale requires a layer");
  return std::vector{Role(0, {U(in, "channels")})};
}
std::expected<SpatialShape, std::string> ScaleShape(const Instance& in, SpatialShape s,
                                                    std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.channels != U(in, "channels"))
    return std::unexpected("a channel scale reads a value of its channels");
  return s;
}
std::expected<SpatialValue, std::string> ScaleEmit(SpatialFragment& f) {
  auto out = ScaleShape(f.instance, f.shape, std::nullopt);
  if (!out || f.weights.size() != 1 || !f.weights[0].valid() || f.auxiliary || f.carry)
    return std::unexpected("a channel scale's operands differ");
  auto& b = f.builder;
  return SpatialValue{b.Mul(b.Cont(f.input), PerChannel(b, f.weights[0], out->channels)), *out};
}
std::expected<void, std::string> ScaleReference(SpatialRefIO& io) {
  auto out = ScaleShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  if (!out || !w || w->size() != 1 || SpatialElements(io.shape) != io.input.size() ||
      (*w)[0].size() != out->channels || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a channel scale reference's operands differ");
  const std::uint64_t c = out->channels;
  const std::uint64_t plane = io.shape.width * io.shape.height;
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i)
    io.output[i] = io.input[i] * (*w)[0][(i / plane) % c];
  return {};
}
// Cont, reshape, widening, product.
const SpatialOps kScale{ScaleShape, ScaleEmit, ScaleReference, 4};

// ---------------------------------------------------------------- mask.causal

// `blocks` > 0: the value holds `blocks` blocks of F rows each, row f of
// block j the j-th step of independent sequence f (row f + F j of
// [1, F · blocks, C] or [F · blocks, 1, C]), and the mask is one
// sequence's, [blocks, blocks]: a key is seen by a query at the same or a
// later step, within `window` steps. attention.spatial's `blocks` applies
// it to every sequence alone, so neither grows with F (slice P6a-2e).
constexpr std::array kMaskParams{OptionalInt("window", 0, 1 << 30, 0),
                                 OptionalInt("blocks", 0, 1 << 16, 0)};
constexpr float kHidden = -1.0e30F;
std::expected<SpatialShape, std::string> MaskShape(const Instance& in, SpatialShape s,
                                                   std::optional<SpatialShape> auxiliary) {
  const std::uint64_t blocks = U(in, "blocks");
  const bool fits = blocks == 0 ? Sequence(s, 0)
                                : (s.width == 1 || s.height == 1) && s.images == 1 &&
                                      SpatialElements(s) && s.width * s.height % blocks == 0;
  const std::uint64_t t = blocks == 0 ? s.width : blocks;
  if (auxiliary || !fits || t == 0 || t > (1U << 24U) || !SpatialElements({2 * t, t, 1, 1}))
    return std::unexpected(blocks == 0 ? "a causal mask reads a sequence [T, 1, C]"
                                       : "a blocked causal mask reads whole blocks of rows");
  return SpatialShape{t, t, 1, 1};
}
std::uint64_t Seen(const Instance& in, std::uint64_t t) {
  const auto window = U(in, "window");
  return window == 0 ? t : std::min(window, t);
}
// Key c of query p of t rows: 0 where p - seen < c <= p, hidden elsewhere,
// F32 [t (key), t (query)].
ir::TensorId CausalRows(ir::Builder& b, std::uint64_t t, std::uint64_t seen) {
  // Key c of query p reads u[c - p + t - 1] of a row u of 2t values, 0 at
  // [t - seen, t) and hidden elsewhere, as a view of row stride 2t - 1 over
  // u repeated t times (attention.relative's mask, no positions needed).
  auto u = b.Fill(ir::ShapeOf({seen}), 0.0F);
  if (t > seen) u = b.Concat(b.Fill(ir::ShapeOf({t - seen}), kHidden), u, 0);
  u = b.Concat(u, b.Fill(ir::ShapeOf({t}), kHidden), 0);
  const auto rows = b.Repeat(b.Reshape(u, ir::ShapeOf({2 * t, 1})), ir::ShapeOf({2 * t, t}));
  return b.Cont(b.View(rows, ir::ShapeOf({t, t}),
                       {4, ((2 * t) - 1) * 4, 2 * t * t * 4, 2 * t * t * 4}, (t - 1) * 4));
}
std::expected<SpatialValue, std::string> MaskEmit(SpatialFragment& f) {
  auto out = MaskShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("a causal mask's operands differ");
  auto& b = f.builder;
  const std::uint64_t t = out->width;
  return SpatialValue{b.Reshape(CausalRows(b, t, Seen(f.instance, t)), ir::ShapeOf({t, t, 1, 1})),
                      *out};
}
std::expected<void, std::string> MaskReference(SpatialRefIO& io) {
  auto out = MaskShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.kernel.empty() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a causal mask reference's operands differ");
  const std::uint64_t t = out->width;
  const std::uint64_t seen = Seen(io.instance, t);
  io.output.assign(t * t, kHidden);
  for (std::uint64_t p = 0; p < t; ++p)
    for (std::uint64_t c = 0; c <= p && c < t; ++c)
      if (c + seen > p) io.output[c + (t * p)] = 0.0;
  return {};
}
// Each causal block: three fills, two concats, reshape, repeat, view, cont;
// then reshapes, repeats, the sum and its cont.
const SpatialOps kMask{MaskShape, MaskEmit, MaskReference, 32};

// -------------------------------------------------------------------- conv.1d

constexpr std::array kConv1dParams{Int("in_channels", 1, 65536),
                                   Int("out_channels", 1, 65536),
                                   Int("kernel", 1, 64),
                                   OptionalInt("stride", 1, 64, 1),
                                   OptionalInt("padding", 0, 64, 0),
                                   OptionalInt("dilation", 1, 64, 1),
                                   OptionalInt("groups", 1, 65536, 1),
                                   OptionalFlag("bias"),
                                   OptionalFlag("reflect")};
bool Conv1dGeometry(const Instance& in) {
  const auto ic = U(in, "in_channels");
  const auto oc = U(in, "out_channels");
  const auto g = U(in, "groups");
  return g > 0 && ic % g == 0 && oc % g == 0;
}
std::expected<std::vector<RoleShape>, std::string> Conv1dRoles(const Instance& in) {
  if (in.site != Site::kLayer || !Conv1dGeometry(in))
    return std::unexpected("conv.1d requires a layer and channels divisible by groups");
  std::vector roles{
      Role(0, {U(in, "kernel"), U(in, "in_channels") / U(in, "groups"), U(in, "out_channels")})};
  if (in.params.Flag("bias")) roles.push_back(Role(1, {U(in, "out_channels")}));
  return roles;
}
std::expected<SpatialShape, std::string> Conv1dShape(const Instance& in, SpatialShape s,
                                                     std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !Sequence(s, U(in, "in_channels")) || !Conv1dGeometry(in))
    return std::unexpected("conv.1d reads a sequence [T, 1, in_channels]");
  const auto k = U(in, "kernel");
  const auto stride = U(in, "stride");
  const auto pad = U(in, "padding");
  const auto dilation = U(in, "dilation");
  const bool reflect = in.params.Flag("reflect");
  if (reflect && pad >= s.width)
    return std::unexpected("conv.1d reflect padding must be shorter than the sequence");
  const auto eff_k = ((k - 1) * dilation) + 1;
  if (s.width + (2 * pad) < eff_k)
    return std::unexpected("conv.1d input is shorter than its effective kernel");
  const auto out_t = ((s.width + (2 * pad) - eff_k) / stride) + 1;
  const auto oc = U(in, "out_channels");
  if (!SpatialElements({out_t, 1, oc, 1}))
    return std::unexpected("conv.1d output exceeds spatial bounds");
  return SpatialShape{out_t, 1, oc, 1};
}
std::expected<SpatialValue, std::string> Conv1dEmit(SpatialFragment& f) {
  auto out = Conv1dShape(f.instance, f.shape, std::nullopt);
  const bool bias = f.instance.params.Flag("bias");
  if (!out || f.weights.size() != 2 || !f.weights[0].valid() || f.weights[1].valid() != bias ||
      f.auxiliary || f.carry)
    return std::unexpected("conv.1d operands differ");
  auto& b = f.builder;
  const auto k = U(f.instance, "kernel");
  const auto stride = static_cast<std::uint32_t>(U(f.instance, "stride"));
  const auto pad = static_cast<std::uint32_t>(U(f.instance, "padding"));
  const auto groups = static_cast<std::uint32_t>(U(f.instance, "groups"));
  const bool reflect = f.instance.params.Flag("reflect");
  // Pointwise k=1, stride=1, pad=0, groups=1: direct MatMul(w [IC, OC], x [IC, T])
  // keeps weights in their source encoding and avoids transposed-vector GEMV at T=1.
  if (k == 1 && stride == 1 && pad == 0 && groups == 1) {
    const auto t = f.shape.width;
    const auto ic = f.shape.channels;
    const auto oc = out->channels;
    const auto w = b.Reshape(f.weights[0], ir::ShapeOf({ic, oc}));
    auto x = b.Cont(f.input);
    if (t == 1) {
      x = b.Reshape(x, ir::ShapeOf({ic, 1}));
    } else {
      x = b.Cont(b.Transpose(b.Reshape(x, ir::ShapeOf({t, ic}))));
    }
    auto y = b.MatMul(w, x);
    if (bias) y = b.Add(y, b.Reshape(F32(b, f.weights[1]), ir::ShapeOf({oc, 1})));
    if (t == 1) {
      return SpatialValue{b.Reshape(y, ir::ShapeOf({1, 1, oc, 1})), *out};
    }
    return SpatialValue{
        b.Reshape(b.Cont(b.Transpose(y)), ir::ShapeOf({t, 1, oc, 1})), *out};
  }
  auto x = b.Reshape(b.Cont(f.input), ir::ShapeOf({f.shape.width, f.shape.channels, 1}));
  std::uint32_t conv_pad = pad;
  if (reflect && pad > 0) {
    ir::PadParams p{};
    p.mode = ir::PadMode::kReflect;
    p.lo = {pad, 0, 0, 0};
    p.hi = {pad, 0, 0, 0};
    x = b.Pad(x, p);
    conv_pad = 0;
  }
  const auto y = b.Conv1d(F32(b, f.weights[0]), x, bias ? F32(b, f.weights[1]) : ir::TensorId{},
                          {.stride = stride,
                           .padding = conv_pad,
                           .dilation = static_cast<std::uint32_t>(U(f.instance, "dilation")),
                           .groups = groups});
  return SpatialValue{b.Reshape(y, ir::ShapeOf({out->width, 1, out->channels, 1})), *out};
}
std::expected<void, std::string> Conv1dReference(SpatialRefIO& io) {
  auto out = Conv1dShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  const bool has_bias = io.instance.params.Flag("bias");
  const bool reflect = io.instance.params.Flag("reflect");
  if (!out || !w || w->size() != 2 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("conv.1d reference operands differ");
  const auto t = io.shape.width;
  const auto t_out = out->width;
  const auto k = U(io.instance, "kernel");
  const auto stride = U(io.instance, "stride");
  const auto pad = U(io.instance, "padding");
  const auto d = U(io.instance, "dilation");
  const auto g = U(io.instance, "groups");
  const auto ic = io.shape.channels;
  const auto oc = out->channels;
  const auto icg = ic / g;
  const auto ocg = oc / g;
  const auto& kernel = (*w)[0];
  const auto& bias = (*w)[1];
  if (kernel.size() != k * icg * oc || bias.size() != (has_bias ? oc : 0))
    return std::unexpected("conv.1d reference weights differ");
  io.output.assign(t_out * oc, 0.0);
  for (std::uint64_t o = 0; o < oc; ++o) {
    const std::uint64_t first = (o / ocg) * icg;
    for (std::uint64_t p = 0; p < t_out; ++p) {
      double sum = has_bias ? bias[o] : 0.0;
      for (std::uint64_t c = 0; c < icg; ++c)
        for (std::uint64_t j = 0; j < k; ++j) {
          auto at =
              static_cast<std::int64_t>((p * stride) + (j * d)) - static_cast<std::int64_t>(pad);
          if (reflect) {
            if (at < 0) at = -at;
            if (std::cmp_greater_equal(at, t)) at = (2 * static_cast<std::int64_t>(t - 1)) - at;
          }
          if (at >= 0 && std::cmp_less(at, t))
            sum += io.input[static_cast<std::uint64_t>(at) + (t * (first + c))] *
                   kernel[j + (k * (c + (icg * o)))];
        }
      io.output[p + (t_out * o)] = sum;
    }
  }
  return {};
}
constexpr std::uint16_t kConv1dNodes = 12;

// ------------------------------------------------------------ gather.sequence

std::expected<SpatialShape, std::string> GatherSeqShape(const Instance& /*in*/, SpatialShape s,
                                                        std::optional<SpatialShape> auxiliary) {
  if (!Sequence(s, 0) || !auxiliary || !SpatialElements(*auxiliary) || auxiliary->height != 1 ||
      auxiliary->channels != 1 || auxiliary->images != 1 || auxiliary->width == 0)
    return std::unexpected("gather.sequence reads a sequence [T, 1, C] and I32 indices [N, 1, 1]");
  return SpatialShape{auxiliary->width, 1, s.channels, 1};
}
std::expected<SpatialValue, std::string> GatherSeqEmit(SpatialFragment& f) {
  auto out = GatherSeqShape(f.instance, f.shape,
                            f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || !f.auxiliary || f.carry)
    return std::unexpected("gather.sequence operands differ");
  auto& b = f.builder;
  const auto t = f.shape.width;
  const auto c = f.shape.channels;
  const auto n = out->width;
  // [t, 1, c, 1] -> [t, c] -> transpose [c, t] -> GetRows([c, t], ids [n]) -> [c, n]
  // -> transpose [n, c] -> [n, 1, c, 1].
  const auto ct = b.Cont(b.Transpose(b.Reshape(b.Cont(f.input), ir::ShapeOf({t, c}))));
  const auto ids = b.Reshape(b.Cont(f.auxiliary->tensor), ir::ShapeOf({n}));
  const auto gathered = b.GetRows(ct, ids);
  return SpatialValue{b.Reshape(b.Cont(b.Transpose(gathered)), ir::ShapeOf({n, 1, c, 1})), *out};
}
std::expected<void, std::string> GatherSeqReference(SpatialRefIO& io) {
  auto out = GatherSeqShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.weights.empty() ||
      io.auxiliary.size() != out->width || !io.carry.empty())
    return std::unexpected("gather.sequence reference operands differ");
  const auto t = io.shape.width;
  const auto c = io.shape.channels;
  const auto n = out->width;
  io.output.assign(n * c, 0.0);
  for (std::uint64_t i = 0; i < n; ++i) {
    const auto idx = static_cast<std::int64_t>(io.auxiliary[i]);
    if (idx < 0 || std::cmp_greater_equal(idx, t))
      return std::unexpected("gather.sequence index out of bounds");
    for (std::uint64_t ch = 0; ch < c; ++ch)
      io.output[i + (n * ch)] = io.input[static_cast<std::uint64_t>(idx) + (t * ch)];
  }
  return {};
}
const SpatialOps kGatherSeq{.infer_shape = GatherSeqShape,
                            .emit = GatherSeqEmit,
                            .reference = GatherSeqReference,
                            .max_nodes = 10,
                            .auxiliary_encoding = format::Encoding::kI32};

// -------------------------------------------------------------- pool.sequence
// Temporal statistics pooling over a sequence [T, 1, C, 1]:
//   - "mean":            [1, 1, C, 1] mean over T (Squeeze-Excitation).
//   - "stats_concat":    [T, 1, 3*C, 1] [x, repeat(mean, T), repeat(std, T)]
//                        (ECAPA-TDNN AttentiveStatisticsPooling context).
//   - "attentive_stats": primary x [T, 1, C, 1] + auxiliary logits [T, 1, C, 1]
//                        -> [1, 1, 2*C, 1] [weighted_mean, weighted_std] under
//                        softmax(logits, dim=T).
constexpr std::array<std::string_view, 3> kPoolModes{"mean", "stats_concat", "attentive_stats"};
constexpr std::array kPoolSeqParams{
    ParamSpec{.name = "mode", .type = ParamType::kName, .choices = kPoolModes},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-12},
};
std::expected<SpatialShape, std::string> PoolSeqShape(const Instance& in, SpatialShape s,
                                                      std::optional<SpatialShape> auxiliary) {
  if (!Sequence(s, 0)) return std::unexpected("pool.sequence reads a sequence [T, 1, C]");
  const auto mode = in.params.Name("mode");
  if (mode == "mean") {
    if (auxiliary) return std::unexpected("pool.sequence mean takes no auxiliary");
    return SpatialShape{1, 1, s.channels, 1};
  }
  if (mode == "stats_concat") {
    if (auxiliary || !SpatialElements({s.width, 1, s.channels * 3, 1}))
      return std::unexpected("pool.sequence stats_concat takes no auxiliary");
    return SpatialShape{s.width, 1, s.channels * 3, 1};
  }
  if (mode == "attentive_stats") {
    if (!auxiliary || *auxiliary != s || !SpatialElements({1, 1, s.channels * 2, 1}))
      return std::unexpected("pool.sequence attentive_stats needs matching auxiliary logits");
    return SpatialShape{1, 1, s.channels * 2, 1};
  }
  return std::unexpected("pool.sequence unknown mode");
}
std::expected<SpatialValue, std::string> PoolSeqEmit(SpatialFragment& f) {
  auto out = PoolSeqShape(f.instance, f.shape,
                          f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || f.carry)
    return std::unexpected("pool.sequence operands differ");
  auto& b = f.builder;
  const auto t = f.shape.width;
  const auto c = f.shape.channels;
  const auto mode = f.instance.params.Name("mode");
  const auto eps = static_cast<float>(f.instance.params.Real("eps"));
  const auto x = b.Cont(f.input);
  if (mode == "mean") {
    return SpatialValue{b.Scale(b.SumRows(x), 1.0F / static_cast<float>(t)), *out};
  }
  if (mode == "stats_concat") {
    const float inv_t = 1.0F / static_cast<float>(t);
    const auto mean = b.Scale(b.SumRows(x), inv_t);
    const auto diff = b.Sub(x, mean);
    const auto var = b.Scale(b.SumRows(b.Mul(diff, diff)), inv_t);
    const auto sd =
        b.Unary(b.Clamp(var, eps, std::numeric_limits<float>::max()), ir::UnaryFn::kSqrt);
    const auto rep_shape = ir::ShapeOf({t, 1, c, 1});
    const auto mean_rep = b.Repeat(mean, rep_shape);
    const auto sd_rep = b.Repeat(sd, rep_shape);
    return SpatialValue{b.Concat(b.Concat(x, mean_rep, 2), sd_rep, 2), *out};
  }
  const auto w =
      b.SoftMax(b.Cont(f.auxiliary->tensor), {}, {}, ir::SoftMaxParams{.scale = 1.0F});
  const auto mean = b.SumRows(b.Mul(w, x));
  const auto diff = b.Sub(x, mean);
  const auto var = b.SumRows(b.Mul(w, b.Mul(diff, diff)));
  const auto sd =
      b.Unary(b.Clamp(var, eps, std::numeric_limits<float>::max()), ir::UnaryFn::kSqrt);
  return SpatialValue{b.Concat(mean, sd, 2), *out};
}
std::expected<void, std::string> PoolSeqReference(SpatialRefIO& io) {
  auto out = PoolSeqShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.weights.empty() ||
      !io.carry.empty())
    return std::unexpected("pool.sequence reference operands differ");
  const auto t = io.shape.width;
  const auto c = io.shape.channels;
  const auto mode = io.instance.params.Name("mode");
  const double eps = static_cast<float>(io.instance.params.Real("eps"));
  if (mode == "mean") {
    io.output.assign(c, 0.0);
    for (std::uint64_t ch = 0; ch < c; ++ch) {
      double s = 0.0;
      for (std::uint64_t i = 0; i < t; ++i) s += io.input[i + (t * ch)];
      io.output[ch] = s / static_cast<double>(t);
    }
    return {};
  }
  if (mode == "stats_concat") {
    io.output.assign(t * c * 3, 0.0);
    for (std::uint64_t ch = 0; ch < c; ++ch) {
      double m = 0.0;
      for (std::uint64_t i = 0; i < t; ++i) m += io.input[i + (t * ch)];
      m /= static_cast<double>(t);
      double v = 0.0;
      for (std::uint64_t i = 0; i < t; ++i) {
        const double d = io.input[i + (t * ch)] - m;
        v += d * d;
      }
      const double sd = std::sqrt(std::max(v / static_cast<double>(t), eps));
      for (std::uint64_t i = 0; i < t; ++i) {
        io.output[i + (t * ch)] = io.input[i + (t * ch)];
        io.output[i + (t * (c + ch))] = m;
        io.output[i + (t * ((2 * c) + ch))] = sd;
      }
    }
    return {};
  }
  if (io.auxiliary.size() != io.input.size())
    return std::unexpected("pool.sequence attentive_stats reference auxiliary size differs");
  io.output.assign(c * 2, 0.0);
  std::vector<double> w(t);
  for (std::uint64_t ch = 0; ch < c; ++ch) {
    double hi = -std::numeric_limits<double>::infinity();
    for (std::uint64_t i = 0; i < t; ++i) hi = std::max(hi, io.auxiliary[i + (t * ch)]);
    double denom = 0.0;
    for (std::uint64_t i = 0; i < t; ++i) {
      w[i] = std::exp(io.auxiliary[i + (t * ch)] - hi);
      denom += w[i];
    }
    double m = 0.0;
    for (std::uint64_t i = 0; i < t; ++i) {
      w[i] /= denom;
      m += w[i] * io.input[i + (t * ch)];
    }
    double v = 0.0;
    for (std::uint64_t i = 0; i < t; ++i) {
      const double d = io.input[i + (t * ch)] - m;
      v += w[i] * d * d;
    }
    io.output[ch] = m;
    io.output[c + ch] = std::sqrt(std::max(v, eps));
  }
  return {};
}
const SpatialOps kPoolSeq{.infer_shape = PoolSeqShape,
                          .emit = PoolSeqEmit,
                          .reference = PoolSeqReference,
                          .max_nodes = 16};

// ---------------------------------------------------------------- mul.spatial
// Broadcast elementwise product a * b (b's dims divide a's: e.g. Squeeze-
// Excitation [T, 1, C, 1] * [1, 1, C, 1]).
std::expected<SpatialShape, std::string> MulSpatialShape(const Instance& /*in*/, SpatialShape a,
                                                         std::optional<SpatialShape> b) {
  if (!SpatialElements(a) || !b || !SpatialElements(*b) || a.width % b->width != 0 ||
      a.height % b->height != 0 || a.channels % b->channels != 0 || a.images % b->images != 0)
    return std::unexpected("mul.spatial requires broadcast-compatible auxiliary shape");
  return a;
}
std::expected<SpatialValue, std::string> MulSpatialEmit(SpatialFragment& f) {
  auto out = MulSpatialShape(f.instance, f.shape,
                             f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || !f.auxiliary || f.carry)
    return std::unexpected("mul.spatial operands differ");
  return SpatialValue{f.builder.Mul(f.builder.Cont(f.input), f.builder.Cont(f.auxiliary->tensor)),
                      *out};
}
std::expected<void, std::string> MulSpatialReference(SpatialRefIO& io) {
  auto out = MulSpatialShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.auxiliary_shape ||
      SpatialElements(*io.auxiliary_shape) != io.auxiliary.size() || !io.weights.empty() ||
      !io.carry.empty())
    return std::unexpected("mul.spatial reference operands differ");
  const auto& a = io.shape;
  const auto& b = *io.auxiliary_shape;
  io.output.resize(io.input.size());
  for (std::uint64_t n = 0; n < a.images; ++n)
    for (std::uint64_t c = 0; c < a.channels; ++c)
      for (std::uint64_t h = 0; h < a.height; ++h)
        for (std::uint64_t w = 0; w < a.width; ++w) {
          const std::size_t ia =
              static_cast<std::size_t>(w + (a.width * (h + (a.height * (c + (a.channels * n))))));
          const std::size_t ib = static_cast<std::size_t>(
              (w % b.width) +
              (b.width * ((h % b.height) +
                          (b.height * ((c % b.channels) + (b.channels * (n % b.images)))))));
          io.output[ia] = io.input[ia] * io.auxiliary[ib];
        }
  return {};
}
const SpatialOps kMulSpatial{.infer_shape = MulSpatialShape,
                             .emit = MulSpatialEmit,
                             .reference = MulSpatialReference,
                             .max_nodes = 4};

}  // namespace

const ComponentDef& PoolSequence() {
  static const ComponentDef def{
      .kind = "pool.sequence", .params = kPoolSeqParams, .shapes = NoRoles, .spatial = &kPoolSeq};
  return def;
}
const ComponentDef& MulSpatial() {
  static const ComponentDef def{
      .kind = "mul.spatial", .shapes = NoRoles, .spatial = &kMulSpatial};
  return def;
}

const ComponentDef& Conv1d() {
  static const SpatialOps ops{.infer_shape = Conv1dShape,
                              .emit = Conv1dEmit,
                              .reference = Conv1dReference,
                              .max_nodes = kConv1dNodes};
  static const ComponentDef def{.kind = "conv.sequence",
                                .params = kConv1dParams,
                                .roles = kConvRoles,
                                .shapes = Conv1dRoles,
                                .spatial = &ops};
  return def;
}
const ComponentDef& GatherSequence() {
  static const ComponentDef def{
      .kind = "gather.sequence", .shapes = NoRoles, .spatial = &kGatherSeq};
  return def;
}

const ComponentDef& LookupCodebook() {
  static const ComponentDef def{.kind = "lookup.codebook",
                                .params = kCodebookParams,
                                .roles = kCodebookRoles,
                                .shapes = CodebookRoles,
                                .spatial = &kCodebook};
  return def;
}
const ComponentDef& SampleRows() {
  static const ComponentDef def{
      .kind = "sample.rows", .params = kSampleParams, .shapes = NoRoles, .spatial = &kSample};
  return def;
}
const ComponentDef& LookupChosen() {
  static const ComponentDef def{.kind = "lookup.chosen",
                                .params = kChosenParams,
                                .roles = kChosenRoles,
                                .shapes = ChosenRoles,
                                .spatial = &kChosen};
  return def;
}
const ComponentDef& ConvCausal() {
  static const SpatialOps ops{.infer_shape = CausalShape,
                              .emit = CausalEmit,
                              .reference = CausalReference,
                              .max_nodes = kCausalNodes};
  static const ComponentDef def{.kind = "conv.causal",
                                .params = kCausalParams,
                                .roles = kConvRoles,
                                .shapes = CausalRoles,
                                .spatial = &ops};
  return def;
}
const ComponentDef& ConvTranspose() {
  static const SpatialOps ops{.infer_shape = TransposeShape,
                              .emit = TransposeEmit,
                              .reference = TransposeReference,
                              .max_nodes = kTransposeNodes};
  static const ComponentDef def{.kind = "conv.transpose",
                                .params = kTransposeParams,
                                .roles = kConvRoles,
                                .shapes = TransposeRoles,
                                .spatial = &ops};
  return def;
}
const ComponentDef& SnakeBeta() {
  static const ComponentDef def{.kind = "snake.beta",
                                .params = kSnakeParams,
                                .roles = kSnakeRoles,
                                .shapes = SnakeRoles,
                                .spatial = &kSnake};
  return def;
}
const ComponentDef& ScaleChannel() {
  static const ComponentDef def{.kind = "scale.channel",
                                .params = kScaleParams,
                                .roles = kScaleRoles,
                                .shapes = ScaleRoles,
                                .spatial = &kScale};
  return def;
}
const ComponentDef& MaskCausal() {
  static const ComponentDef def{
      .kind = "mask.causal", .params = kMaskParams, .shapes = NoRoles, .spatial = &kMask};
  return def;
}

}  // namespace llmp::components::defs
