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
#include "ir/signal.h"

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
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1.0e-6,
              .most = 1.0e6,
              .fallback = 1.0},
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
  if (const double scale = f.instance.params.Real("scale"); scale != 1.0)
    rows = b.Scale(rows, static_cast<float>(scale), 0.0F);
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
  const double scale = static_cast<float>(io.instance.params.Real("scale"));
  io.output.assign(t * d, 0.0);
  for (std::uint64_t p = 0; p < t; ++p) {
    const double code = io.input[q + (k * p)];
    if (!(code >= 0) || code >= static_cast<double>(n) || code != std::floor(code))
      return std::unexpected("a codebook lookup reference's code is outside its codebook");
    const auto row = static_cast<std::uint64_t>(code);
    const double count = normalized ? std::max<double>(usage[row], eps) : 1.0;
    for (std::uint64_t c = 0; c < d; ++c)
      io.output[p + (t * c)] = (table[c + (d * row)] / count) * scale;
  }
  return {};
}
// Cont, view, cont, reshape, rows (and their widening), the usage's reshape, rows,
// widening, clamp and quotient, optional scale, transpose, cont, reshape.
const SpatialOps kCodebook{.infer_shape = CodebookShape,
                           .emit = CodebookEmit,
                           .reference = CodebookReference,
                           .max_nodes = 17,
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
    OptionalInt("offset", 0, 1 << 24, 0),
};
constexpr std::array kChosenRoles{WeightRole{.name = "table", .encodings = kNormEncodings}};
std::expected<std::vector<RoleShape>, std::string> ChosenRoles(const Instance& in) {
  if (in.site != Site::kLayer || U(in, "offset") + U(in, "channel") > U(in, "entries"))
    return std::unexpected("a chosen row's lookup needs a layer and a table of every token");
  return std::vector{Role(0, {U(in, "dim"), U(in, "entries")})};
}
std::expected<SpatialShape, std::string> ChosenShape(const Instance& in, SpatialShape s,
                                                     std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.width != 1 || s.images != 1 || s.height == 0 ||
      s.height > std::uint64_t{INT32_MAX} || s.channels != U(in, "channel") + 2 ||
      U(in, "offset") + U(in, "channel") > U(in, "entries") ||
      !SpatialElements({1, s.height, U(in, "dim"), 1}))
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
  auto shifted = b.Cont(tokens);
  if (const std::uint64_t offset = U(f.instance, "offset"); offset != 0)
    shifted = b.Scale(shifted, 1.0F, static_cast<float>(offset));
  const auto ids = b.Convert(shifted, format::Encoding::kI32);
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
  const std::uint64_t offset = U(io.instance, "offset");
  const auto& table = (*w)[0];
  if (table.size() != d * n) return std::unexpected("a chosen row's lookup table differs");
  io.output.assign(t * d, 0.0);
  for (std::uint64_t p = 0; p < t; ++p) {
    const double code = io.input[p + (t * U(io.instance, "channel"))];
    if (!(code >= 0) || code + static_cast<double>(offset) >= static_cast<double>(n) ||
        code != std::floor(code))
      return std::unexpected("a chosen row's token is outside its table");
    const auto row = static_cast<std::uint64_t>(code) + offset;
    for (std::uint64_t c = 0; c < d; ++c) io.output[p + (t * c)] = table[c + (d * row)];
  }
  return {};
}
// Cont, view, cont, optional scale, convert, rows (and widening), transpose, cont, reshape.
const SpatialOps kChosen{
    .infer_shape = ChosenShape, .emit = ChosenEmit, .reference = ChosenReference, .max_nodes = 11};

// ---------------------------------------------------------------- conv.causal

constexpr std::array kCausalParams{
    Int("in_channels", 1, 65536),         Int("out_channels", 1, 65536),      Int("kernel", 1, 64),
    OptionalInt("dilation", 1, 65536, 1), OptionalInt("groups", 1, 65536, 1), OptionalFlag("bias"),
};
constexpr std::array kConvRoles{WeightRole{.name = "kernel", .encodings = kNormEncodings},
                                WeightRole{.name = "bias", .encodings = kNormEncodings}};
constexpr std::array kConvWnRoles{
    WeightRole{.name = "kernel", .encodings = kNormEncodings},
    WeightRole{.name = "bias", .encodings = kNormEncodings},
    WeightRole{.name = "weight_g", .encodings = kNormEncodings, .small_parameter = true},
};

// PyTorch weight_norm(dim=0): W[o, ...] = g[o] * v[o, ...] / ||v[o, ...]||_2.
// In GGML order, `outer` is the outermost axis (OC for Conv1d, IC for ConvTranspose1d)
// and `inner` is the product of the inner axes (K * IC/g or K * OC/g).
ir::TensorId ApplyWeightNorm(ir::Builder& b, ir::TensorId wv, ir::TensorId wg, std::uint64_t inner,
                             std::uint64_t outer, const format::Shape& out_shape) {
  const auto v2d = b.Reshape(F32(b, wv), ir::ShapeOf({inner, outer}));
  const auto g2d = b.Reshape(F32(b, wg), ir::ShapeOf({1, outer}));
  const auto wn = b.Fused(ir::FusedKind::kWeightNorm, std::array{v2d, g2d}).ids[0];
  return b.Reshape(wn, out_shape);
}
std::vector<float> ApplyWeightNormRef(std::span<const float> wv, std::span<const float> wg,
                                      std::uint64_t inner, std::uint64_t outer) {
  std::vector<float> out(wv.size());
  for (std::uint64_t o = 0; o < outer; ++o) {
    double sum_sq = 0.0;
    const auto base = static_cast<std::size_t>(o * inner);
    for (std::uint64_t i = 0; i < inner; ++i) {
      const auto v = static_cast<double>(wv[base + i]);
      sum_sq += v * v;
    }
    const double s = static_cast<double>(wg[o]) / std::sqrt(sum_sq);
    for (std::uint64_t i = 0; i < inner; ++i) {
      out[base + i] = static_cast<float>(static_cast<double>(wv[base + i]) * s);
    }
  }
  return out;
}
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

constexpr std::array kTransposeParams{
    Int("in_channels", 1, 65536),
    Int("out_channels", 1, 65536),
    Int("kernel", 1, 64),
    Int("stride", 1, 64),
    OptionalInt("padding", 0, 64, 0),
    OptionalInt("output_padding", 0, 64, 0),
    OptionalInt("groups", 1, 65536, 1),
    OptionalFlag("bias"),
    OptionalFlag("weight_norm"),
};
bool TransposeSymmetric(const Instance& in) {
  return U(in, "padding") != 0 || U(in, "output_padding") != 0 || U(in, "groups") != 1;
}
std::expected<std::vector<RoleShape>, std::string> TransposeRoles(const Instance& in) {
  const auto ic = U(in, "in_channels");
  const auto oc = U(in, "out_channels");
  const auto g = U(in, "groups");
  if (in.site != Site::kLayer || g == 0 || ic % g != 0 || oc % g != 0 ||
      (!TransposeSymmetric(in) && U(in, "kernel") < U(in, "stride")))
    return std::unexpected("a transposed convolution requires a layer and valid geometry");
  std::vector roles{Role(0, {U(in, "kernel"), oc / g, ic})};
  if (in.params.Flag("bias")) roles.push_back(Role(1, {oc}));
  if (in.params.Flag("weight_norm")) roles.push_back(Role(2, {1, 1, ic}));
  return roles;
}
std::expected<SpatialShape, std::string> TransposeShape(const Instance& in, SpatialShape s,
                                                        std::optional<SpatialShape> auxiliary) {
  const auto k = U(in, "kernel");
  const auto stride = U(in, "stride");
  const auto pad = U(in, "padding");
  const auto out_pad = U(in, "output_padding");
  const auto g = U(in, "groups");
  const auto ic = U(in, "in_channels");
  const auto oc = U(in, "out_channels");
  if (auxiliary || !Sequence(s, ic) || g == 0 || ic % g != 0 || oc % g != 0)
    return std::unexpected("a transposed convolution reads a sequence [T, 1, in_channels]");
  if (TransposeSymmetric(in)) {
    if (s.width - 1 > std::uint64_t{INT32_MAX} / stride)
      return std::unexpected("a transposed convolution's output length overflows");
    const std::int64_t out_t = static_cast<std::int64_t>((s.width - 1) * stride) -
                               static_cast<std::int64_t>(2 * pad) + static_cast<std::int64_t>(k) +
                               static_cast<std::int64_t>(out_pad);
    if (out_t <= 0 || std::cmp_greater(out_t, INT32_MAX) ||
        !SpatialElements({static_cast<std::uint64_t>(out_t), 1, oc, 1}))
      return std::unexpected("a transposed convolution's output length is invalid");
    return SpatialShape{static_cast<std::uint64_t>(out_t), 1, oc, 1};
  }
  if (k < stride || s.width > (std::uint64_t{INT32_MAX} - k) / stride ||
      !SpatialElements({(s.width * stride) + k, 1, oc, 1}))
    return std::unexpected("a causal transposed convolution reads a sequence [T, 1, in_channels]");
  return SpatialShape{s.width * stride, 1, oc, 1};
}
std::expected<SpatialValue, std::string> TransposeEmit(SpatialFragment& f) {
  auto out = TransposeShape(f.instance, f.shape, std::nullopt);
  const bool bias = f.instance.params.Flag("bias");
  const bool wn = f.instance.params.Flag("weight_norm");
  if (!out || f.weights.size() != 3 || !f.weights[0].valid() || f.weights[1].valid() != bias ||
      f.weights[2].valid() != wn || f.auxiliary || f.carry)
    return std::unexpected("a transposed convolution's operands differ");
  auto& b = f.builder;
  const std::uint64_t t = f.shape.width;
  const std::uint64_t k = U(f.instance, "kernel");
  const std::uint64_t stride = U(f.instance, "stride");
  const std::uint64_t pad = U(f.instance, "padding");
  const std::uint64_t out_pad = U(f.instance, "output_padding");
  const std::uint64_t g = U(f.instance, "groups");
  const std::uint64_t ic = f.shape.channels;
  const std::uint64_t oc = out->channels;
  ir::TensorId kernel = f.weights[0];
  if (wn) {
    kernel =
        ApplyWeightNorm(b, kernel, f.weights[2], k * (oc / g), ic, ir::ShapeOf({k, oc / g, ic}));
  }
  const auto x = b.Reshape(b.Cont(f.input), ir::ShapeOf({t, ic, 1}));
  auto y = b.ConvTranspose1d(kernel, x, bias ? F32(b, f.weights[1]) : ir::TensorId{},
                             {.stride = static_cast<std::uint32_t>(stride),
                              .padding = static_cast<std::uint32_t>(pad),
                              .output_padding = static_cast<std::uint32_t>(out_pad),
                              .dilation = 1,
                              .groups = static_cast<std::uint32_t>(g)});
  if (!TransposeSymmetric(f.instance)) {
    const std::uint64_t full = ((t - 1) * stride) + k;
    if (full != out->width)
      y = b.Cont(
          b.View(y, ir::ShapeOf({out->width, oc}), {4, full * 4, full * oc * 4, full * oc * 4}, 0));
  }
  return SpatialValue{b.Reshape(y, ir::ShapeOf({out->width, 1, oc, 1})), *out};
}
std::expected<void, std::string> TransposeReference(SpatialRefIO& io) {
  auto out = TransposeShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  const bool has_bias = io.instance.params.Flag("bias");
  const bool wn = io.instance.params.Flag("weight_norm");
  if (!out || !w || w->size() != 3 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a transposed convolution reference's operands differ");
  const std::uint64_t t = io.shape.width;
  const std::uint64_t k = U(io.instance, "kernel");
  const std::uint64_t stride = U(io.instance, "stride");
  const std::uint64_t pad = U(io.instance, "padding");
  const std::uint64_t g = U(io.instance, "groups");
  const std::uint64_t ic = io.shape.channels;
  const std::uint64_t oc = out->channels;
  const std::uint64_t icg = ic / g;
  const std::uint64_t ocg = oc / g;
  const std::uint64_t length = out->width;
  std::vector<float> norm_kernel;
  std::span<const float> kernel = (*w)[0];
  const auto& bias = (*w)[1];
  const auto& wg = (*w)[2];
  if (kernel.size() != k * ocg * ic || bias.size() != (has_bias ? oc : 0) ||
      wg.size() != (wn ? ic : 0))
    return std::unexpected("a transposed convolution reference's weights differ");
  if (wn) {
    norm_kernel = ApplyWeightNormRef(kernel, wg, k * ocg, ic);
    kernel = norm_kernel;
  }
  io.output.assign(length * oc, 0.0);
  for (std::uint64_t o = 0; o < oc; ++o)
    for (std::uint64_t p = 0; p < length; ++p) io.output[p + (length * o)] = has_bias ? bias[o] : 0;
  for (std::uint64_t grp = 0; grp < g; ++grp) {
    for (std::uint64_t oi = 0; oi < ocg; ++oi) {
      const std::uint64_t o = (grp * ocg) + oi;
      for (std::uint64_t ii = 0; ii < icg; ++ii) {
        const std::uint64_t i = (grp * icg) + ii;
        for (std::uint64_t j = 0; j < t; ++j)
          for (std::uint64_t tap = 0; tap < k; ++tap) {
            const auto p =
                static_cast<std::int64_t>((j * stride) + tap) - static_cast<std::int64_t>(pad);
            if (p >= 0 && std::cmp_less(p, length))
              io.output[static_cast<std::uint64_t>(p) + (length * o)] +=
                  io.input[j + (t * i)] * kernel[tap + (k * (oi + (ocg * i)))];
          }
      }
    }
  }
  return {};
}

// Cont, reshape, optional weight_norm, bias widening, convolution, optional view/cont, reshape.
constexpr std::uint16_t kTransposeNodes = 20;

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
  const auto alpha = PerChannel(b, f.weights[0], c);
  const auto beta = PerChannel(b, f.weights[1], c);
  const auto x = b.Cont(f.input);
  return SpatialValue{b.Fused(ir::FusedKind::kSnakeBeta, std::array{x, alpha, beta}).ids[0], *out};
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
                                 OptionalInt("blocks", 0, 1 << 16, 0),
                                 OptionalFlag("bidirectional"),
                                 OptionalFlag("block_diagonal")};
constexpr float kHidden = -1.0e30F;
std::expected<SpatialShape, std::string> MaskShape(const Instance& in, SpatialShape s,
                                                   std::optional<SpatialShape> auxiliary) {
  const std::uint64_t blocks = U(in, "blocks");
  const bool bidirectional = in.params.Flag("bidirectional");
  const bool block_diagonal = in.params.Flag("block_diagonal");
  if (bidirectional && blocks != 0)
    return std::unexpected("a bidirectional mask does not take blocks");
  if (block_diagonal && (bidirectional || blocks != 0 || U(in, "window") == 0))
    return std::unexpected("a block-diagonal mask requires window > 0 without bidirectional/blocks");
  const bool fits = blocks == 0 ? Sequence(s, 0)
                                : (s.width == 1 || s.height == 1) && s.images == 1 &&
                                      SpatialElements(s) && s.width * s.height % blocks == 0;
  const std::uint64_t t = blocks == 0 ? s.width : blocks;
  if (auxiliary || !fits || t == 0 || t > (1U << 24U) || !SpatialElements({2 * t, t, 1, 1}))
    return std::unexpected(blocks == 0 ? "a causal mask reads a sequence [T, 1, C]"
                                       : "a blocked causal mask reads whole blocks of rows");
  if (block_diagonal) {
    const std::uint64_t window = U(in, "window");
    const std::uint64_t n_blocks = (t + window - 1) / window;
    if (n_blocks > 12)
      return std::unexpected("a block-diagonal mask exceeds its 12-block node budget");
  }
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
// Symmetric bidirectional local window (T5Gemma2): key c of query p visible iff
// (p >= c && p - c < left) || (c > p && c - p < right), where
// left = (window + 1) / 2, right = window / 2 + 1.
ir::TensorId BidirectionalRows(ir::Builder& b, std::uint64_t t, std::uint64_t window) {
  if (window == 0) return b.Fill(ir::ShapeOf({t, t}), 0.0F);
  const std::uint64_t left = std::min<std::uint64_t>((window + 1) / 2, t);
  const std::uint64_t right = std::min<std::uint64_t>((window / 2) + 1, t);
  const std::uint64_t pre_hidden = t - left;
  const std::uint64_t visible = left + right - 1;
  const std::uint64_t post_hidden = (2 * t) - pre_hidden - visible;
  auto u = b.Fill(ir::ShapeOf({visible}), 0.0F);
  if (pre_hidden > 0) u = b.Concat(b.Fill(ir::ShapeOf({pre_hidden}), kHidden), u, 0);
  if (post_hidden > 0) u = b.Concat(u, b.Fill(ir::ShapeOf({post_hidden}), kHidden), 0);
  const auto rows = b.Repeat(b.Reshape(u, ir::ShapeOf({2 * t, 1})), ir::ShapeOf({2 * t, t}));
  return b.Cont(b.View(rows, ir::ShapeOf({t, t}),
                       {4, ((2 * t) - 1) * 4, 2 * t * t * 4, 2 * t * t * 4}, (t - 1) * 4));
}
// Block-diagonal bidirectional attention mask (Qwen3-Omni AuT audio encoder):
// key c of query p visible iff (p / window) == (c / window).
ir::TensorId BlockDiagonalRows(ir::Builder& b, std::uint64_t t, std::uint64_t window) {
  if (t <= window) return b.Fill(ir::ShapeOf({t, t}), 0.0F);
  const std::uint64_t n_blocks = (t + window - 1) / window;
  ir::TensorId mat{};
  for (std::uint64_t idx = 0; idx < n_blocks; ++idx) {
    const std::uint64_t start = idx * window;
    const std::uint64_t len = std::min(window, t - start);
    const std::uint64_t after = t - start - len;
    ir::TensorId row = b.Fill(ir::ShapeOf({len}), 0.0F);
    if (start > 0) row = b.Concat(b.Fill(ir::ShapeOf({start}), kHidden), row, 0);
    if (after > 0) row = b.Concat(row, b.Fill(ir::ShapeOf({after}), kHidden), 0);
    const ir::TensorId strip =
        b.Repeat(b.Reshape(row, ir::ShapeOf({t, 1})), ir::ShapeOf({t, len}));
    mat = idx == 0 ? strip : b.Concat(mat, strip, 1);
  }
  return mat;
}
std::expected<SpatialValue, std::string> MaskEmit(SpatialFragment& f) {
  auto out = MaskShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("a causal mask's operands differ");
  auto& b = f.builder;
  const std::uint64_t t = out->width;
  ir::TensorId mat{};
  if (f.instance.params.Flag("block_diagonal"))
    mat = BlockDiagonalRows(b, t, U(f.instance, "window"));
  else if (f.instance.params.Flag("bidirectional"))
    mat = BidirectionalRows(b, t, U(f.instance, "window"));
  else
    mat = CausalRows(b, t, Seen(f.instance, t));
  return SpatialValue{b.Reshape(mat, ir::ShapeOf({t, t, 1, 1})), *out};
}
std::expected<void, std::string> MaskReference(SpatialRefIO& io) {
  auto out = MaskShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.kernel.empty() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("a causal mask reference's operands differ");
  const std::uint64_t t = out->width;
  io.output.assign(t * t, kHidden);
  if (io.instance.params.Flag("block_diagonal")) {
    const std::uint64_t window = U(io.instance, "window");
    for (std::uint64_t p = 0; p < t; ++p)
      for (std::uint64_t c = 0; c < t; ++c)
        if ((p / window) == (c / window)) io.output[c + (t * p)] = 0.0;
    return {};
  }
  if (io.instance.params.Flag("bidirectional")) {
    const std::uint64_t window = U(io.instance, "window");
    if (window == 0) {
      std::ranges::fill(io.output, 0.0);
    } else {
      const std::uint64_t left = (window + 1) / 2;
      const std::uint64_t right = (window / 2) + 1;
      for (std::uint64_t p = 0; p < t; ++p)
        for (std::uint64_t c = 0; c < t; ++c)
          if ((p >= c && p - c < left) || (c > p && c - p < right)) io.output[c + (t * p)] = 0.0;
    }
    return {};
  }
  const std::uint64_t seen = Seen(io.instance, t);
  for (std::uint64_t p = 0; p < t; ++p)
    for (std::uint64_t c = 0; c <= p && c < t; ++c)
      if (c + seen > p) io.output[c + (t * p)] = 0.0;
  return {};
}
std::uint16_t MaskMaxNodesRef(const spec::ComponentRef& ref) {
  if (const spec::Param* p = ref.Find("block_diagonal"); p != nullptr) {
    if (const auto* flag = std::get_if<bool>(&p->value); flag != nullptr && *flag) return 96;
  }
  return 32;
}
std::uint16_t MaskMaxNodesInstance(const Instance& in) {
  return in.params.Flag("block_diagonal") ? 96 : 32;
}
// Causal/bidirectional masks need at most 32 nodes; block-diagonal masks up to
// 12 blocks (~7 nodes/block) override to 96 via max_nodes_ref/instance.
const SpatialOps kMask{.infer_shape = MaskShape,
                       .emit = MaskEmit,
                       .reference = MaskReference,
                       .max_nodes = 32,
                       .max_nodes_ref = MaskMaxNodesRef,
                       .max_nodes_instance = MaskMaxNodesInstance};

// -------------------------------------------------------------------- conv.1d

constexpr std::array kConv1dParams{Int("in_channels", 1, 65536),
                                   Int("out_channels", 1, 65536),
                                   Int("kernel", 1, 64),
                                   OptionalInt("stride", 1, 64, 1),
                                   OptionalInt("padding", 0, 64, 0),
                                   OptionalInt("dilation", 1, 64, 1),
                                   OptionalInt("groups", 1, 65536, 1),
                                   OptionalFlag("bias"),
                                   OptionalFlag("reflect"),
                                   OptionalFlag("weight_norm")};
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
  if (in.params.Flag("weight_norm")) roles.push_back(Role(2, {1, 1, U(in, "out_channels")}));
  return roles;
}
std::expected<SpatialShape, std::string> Conv1dShape(const Instance& in, SpatialShape s,
                                                     std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.height != 1 || s.images == 0 ||
      s.channels != U(in, "in_channels") || !Conv1dGeometry(in))
    return std::unexpected("conv.1d reads a sequence [T, 1, in_channels, N]");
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
  if (!SpatialElements({out_t, 1, oc, s.images}))
    return std::unexpected("conv.1d output exceeds spatial bounds");
  return SpatialShape{out_t, 1, oc, s.images};
}
std::expected<SpatialValue, std::string> Conv1dEmit(SpatialFragment& f) {
  auto out = Conv1dShape(f.instance, f.shape, std::nullopt);
  const bool bias = f.instance.params.Flag("bias");
  const bool wn = f.instance.params.Flag("weight_norm");
  if (!out || f.weights.size() != 3 || !f.weights[0].valid() || f.weights[1].valid() != bias ||
      f.weights[2].valid() != wn || f.auxiliary || f.carry)
    return std::unexpected("conv.1d operands differ");
  auto& b = f.builder;
  const auto k = U(f.instance, "kernel");
  const auto stride = static_cast<std::uint32_t>(U(f.instance, "stride"));
  const auto pad = static_cast<std::uint32_t>(U(f.instance, "padding"));
  const auto groups = static_cast<std::uint32_t>(U(f.instance, "groups"));
  const bool reflect = f.instance.params.Flag("reflect");
  const auto ic = f.shape.channels;
  const auto oc = out->channels;
  const auto images = f.shape.images;
  ir::TensorId kernel = f.weights[0];
  if (wn) {
    kernel = ApplyWeightNorm(b, kernel, f.weights[2], k * (ic / groups), oc,
                             ir::ShapeOf({k, ic / groups, oc}));
  }
  // Pointwise k=1, stride=1, pad=0, groups=1: direct MatMul(w [IC, OC], x [IC, T*N])
  // keeps weights in their source encoding and avoids transposed-vector GEMV at T=1.
  if (k == 1 && stride == 1 && pad == 0 && groups == 1) {
    const auto t = f.shape.width;
    const auto w = b.Reshape(kernel, ir::ShapeOf({ic, oc}));
    auto x = b.Cont(f.input);
    if (t == 1 && images == 1) {
      x = b.Reshape(x, ir::ShapeOf({ic, 1}));
    } else if (images == 1) {
      x = b.Cont(b.Transpose(b.Reshape(x, ir::ShapeOf({t, ic}))));
    } else {
      x = b.Reshape(b.Cont(b.Permute(x, {1, 2, 0, 3})), ir::ShapeOf({ic, t * images}));
    }
    auto y = b.MatMul(w, x);
    if (bias) y = b.Add(y, b.Reshape(F32(b, f.weights[1]), ir::ShapeOf({oc, 1})));
    if (t == 1 && images == 1) {
      return SpatialValue{b.Reshape(y, ir::ShapeOf({1, 1, oc, 1})), *out};
    }
    if (images == 1) {
      return SpatialValue{b.Reshape(b.Cont(b.Transpose(y)), ir::ShapeOf({t, 1, oc, 1})), *out};
    }
    return SpatialValue{
        b.Cont(b.Permute(b.Reshape(y, ir::ShapeOf({oc, t, 1, images})), {2, 0, 1, 3})), *out};
  }
  auto x = b.Reshape(b.Cont(f.input), ir::ShapeOf({f.shape.width, ic, images}));
  std::uint32_t conv_pad = pad;
  if (reflect && pad > 0) {
    ir::PadParams p{};
    p.mode = ir::PadMode::kReflect;
    p.lo = {pad, 0, 0, 0};
    p.hi = {pad, 0, 0, 0};
    x = b.Pad(x, p);
    conv_pad = 0;
  }
  const auto y = b.Conv1d(F32(b, kernel), x, bias ? F32(b, f.weights[1]) : ir::TensorId{},
                          {.stride = stride,
                           .padding = conv_pad,
                           .dilation = static_cast<std::uint32_t>(U(f.instance, "dilation")),
                           .groups = groups});
  return SpatialValue{b.Reshape(y, ir::ShapeOf({out->width, 1, oc, images})), *out};
}
std::expected<void, std::string> Conv1dReference(SpatialRefIO& io) {
  if (io.shape.images > 1) return RunPerImageReference(io, Conv1dReference);
  auto out = Conv1dShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  const bool has_bias = io.instance.params.Flag("bias");
  const bool reflect = io.instance.params.Flag("reflect");
  const bool wn = io.instance.params.Flag("weight_norm");
  if (!out || !w || w->size() != 3 || SpatialElements(io.shape) != io.input.size() ||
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
  std::vector<float> norm_kernel;
  std::span<const float> kernel = (*w)[0];
  const auto& bias = (*w)[1];
  const auto& wg = (*w)[2];
  if (kernel.size() != k * icg * oc || bias.size() != (has_bias ? oc : 0) ||
      wg.size() != (wn ? oc : 0))
    return std::unexpected("conv.1d reference weights differ");
  if (wn) {
    norm_kernel = ApplyWeightNormRef(kernel, wg, k * icg, oc);
    kernel = norm_kernel;
  }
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
constexpr std::uint16_t kConv1dNodes = 20;

// ------------------------------------------------------------ gather.sequence

std::expected<SpatialShape, std::string> GatherSeqShape(const Instance& /*in*/, SpatialShape s,
                                                        std::optional<SpatialShape> auxiliary) {
  const bool row_major = Sequence(s, 0) && auxiliary && SpatialElements(*auxiliary) &&
                         auxiliary->height == 1 && auxiliary->channels == 1 &&
                         auxiliary->images == 1 && auxiliary->width > 0;
  const bool height_major = SpatialElements(s) && s.width == 1 && s.height > 0 && s.images == 1 &&
                            auxiliary && SpatialElements(*auxiliary) && auxiliary->width == 1 &&
                            auxiliary->channels == 1 && auxiliary->images == 1 &&
                            auxiliary->height > 0;
  if (!row_major && !height_major)
    return std::unexpected(
        "gather.sequence reads a sequence [T, 1, C] or [1, T, C] and I32 indices");
  return row_major ? SpatialShape{auxiliary->width, 1, s.channels, 1}
                   : SpatialShape{1, auxiliary->height, s.channels, 1};
}
std::expected<SpatialValue, std::string> GatherSeqEmit(SpatialFragment& f) {
  auto out = GatherSeqShape(f.instance, f.shape,
                            f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || !f.auxiliary || f.carry)
    return std::unexpected("gather.sequence operands differ");
  auto& b = f.builder;
  const bool row_major = out->height == 1 && f.shape.height == 1;
  const auto t = row_major ? f.shape.width : f.shape.height;
  const auto c = f.shape.channels;
  const auto n = row_major ? out->width : out->height;
  // [t, c] -> transpose [c, t] -> GetRows([c, t], ids [n]) -> [c, n] -> transpose [n, c]
  const auto ct = b.Cont(b.Transpose(b.Reshape(b.Cont(f.input), ir::ShapeOf({t, c}))));
  const auto ids = b.Reshape(b.Cont(f.auxiliary->tensor), ir::ShapeOf({n}));
  const auto gathered = b.GetRows(ct, ids);
  const auto out_shape = row_major ? ir::ShapeOf({n, 1, c, 1}) : ir::ShapeOf({1, n, c, 1});
  return SpatialValue{b.Reshape(b.Cont(b.Transpose(gathered)), out_shape), *out};
}
std::expected<void, std::string> GatherSeqReference(SpatialRefIO& io) {
  auto out = GatherSeqShape(io.instance, io.shape, io.auxiliary_shape);
  const bool row_major = out && out->height == 1 && io.shape.height == 1;
  std::uint64_t n = 0;
  if (out) n = row_major ? out->width : out->height;
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.weights.empty() ||
      io.auxiliary.size() != n || !io.carry.empty())
    return std::unexpected("gather.sequence reference operands differ");
  const auto t = row_major ? io.shape.width : io.shape.height;
  const auto c = io.shape.channels;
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
  if (!f.auxiliary) return std::unexpected("pool.sequence operands differ");
  const auto w = b.SoftMax(b.Cont(f.auxiliary->tensor), {}, {}, ir::SoftMaxParams{.scale = 1.0F});
  const auto mean = b.SumRows(b.Mul(w, x));
  const auto diff = b.Sub(x, mean);
  const auto var = b.SumRows(b.Mul(w, b.Mul(diff, diff)));
  const auto sd = b.Unary(b.Clamp(var, eps, std::numeric_limits<float>::max()), ir::UnaryFn::kSqrt);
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
          const auto ia =
              static_cast<std::size_t>(w + (a.width * (h + (a.height * (c + (a.channels * n))))));
          const auto ib = static_cast<std::size_t>(
              (w % b.width) +
              (b.width *
               ((h % b.height) + (b.height * ((c % b.channels) + (b.channels * (n % b.images)))))));
          io.output[ia] = io.input[ia] * io.auxiliary[ib];
        }
  return {};
}
const SpatialOps kMulSpatial{.infer_shape = MulSpatialShape,
                             .emit = MulSpatialEmit,
                             .reference = MulSpatialReference,
                             .max_nodes = 4};

// -------------------------------------------------------------- lstm.sequence
// 1-layer unidirectional or bidirectional PyTorch nn.LSTM over [T, 1, C_in, 1]
// -> [T, 1, (bidirectional ? 2 : 1) * hidden, 1], lowered via FusedKind::kLstm.
constexpr std::array kLstmSeqParams{
    Int("in_channels", 1, 65536),
    Int("hidden", 1, 65536),
    OptionalFlag("bidirectional"),
};
constexpr std::array kLstmSeqRoles{
    WeightRole{.name = "weight_ih", .encodings = kNormEncodings},
    WeightRole{.name = "weight_hh", .encodings = kNormEncodings},
    WeightRole{.name = "bias_ih", .encodings = kNormEncodings},
    WeightRole{.name = "bias_hh", .encodings = kNormEncodings},
    WeightRole{.name = "weight_ih_reverse", .encodings = kNormEncodings},
    WeightRole{.name = "weight_hh_reverse", .encodings = kNormEncodings},
    WeightRole{.name = "bias_ih_reverse", .encodings = kNormEncodings},
    WeightRole{.name = "bias_hh_reverse", .encodings = kNormEncodings},
};
std::expected<std::vector<RoleShape>, std::string> LstmSeqRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("lstm.sequence requires a layer");
  const auto ic = U(in, "in_channels");
  const auto h = U(in, "hidden");
  std::vector roles{Role(0, {ic, 4 * h}), Role(1, {h, 4 * h}), Role(2, {4 * h}), Role(3, {4 * h})};
  if (in.params.Flag("bidirectional")) {
    roles.push_back(Role(4, {ic, 4 * h}));
    roles.push_back(Role(5, {h, 4 * h}));
    roles.push_back(Role(6, {4 * h}));
    roles.push_back(Role(7, {4 * h}));
  }
  return roles;
}
std::expected<SpatialShape, std::string> LstmSeqShape(const Instance& in, SpatialShape s,
                                                      std::optional<SpatialShape> auxiliary) {
  const auto ic = U(in, "in_channels");
  const auto h = U(in, "hidden");
  const auto out_c = in.params.Flag("bidirectional") ? 2 * h : h;
  if (auxiliary || !Sequence(s, ic) || !SpatialElements({s.width, 1, out_c, 1}))
    return std::unexpected("lstm.sequence reads [T, 1, in_channels]");
  return SpatialShape{s.width, 1, out_c, 1};
}
std::expected<SpatialValue, std::string> LstmSeqEmit(SpatialFragment& f) {
  auto out = LstmSeqShape(f.instance, f.shape, std::nullopt);
  const bool bidir = f.instance.params.Flag("bidirectional");
  if (!out || f.weights.size() != 8 || !f.weights[0].valid() || !f.weights[1].valid() ||
      !f.weights[2].valid() || !f.weights[3].valid() || f.weights[4].valid() != bidir ||
      f.weights[5].valid() != bidir || f.weights[6].valid() != bidir ||
      f.weights[7].valid() != bidir || f.auxiliary || f.carry)
    return std::unexpected("lstm.sequence operands differ");
  auto& b = f.builder;
  const auto t = f.shape.width;
  const auto ic = f.shape.channels;
  const auto h = U(f.instance, "hidden");
  const auto x_ct = b.Cont(b.Transpose(b.Reshape(b.Cont(f.input), ir::ShapeOf({t, ic}))));
  const auto run_dir = [&](std::size_t base, bool reverse) {
    const auto bias = b.Reshape(b.Add(F32(b, f.weights[base + 2]), F32(b, f.weights[base + 3])),
                                ir::ShapeOf({4 * h, 1}));
    const auto xp =
        b.Reshape(b.Add(b.MatMul(f.weights[base], x_ct), bias), ir::ShapeOf({4 * h, t, 1}));
    return b
        .Fused(ir::FusedKind::kLstm, std::array{xp, f.weights[base + 1]},
               ir::LstmParams{.reverse = reverse, .hidden = static_cast<std::uint32_t>(h)})
        .ids[0];
  };
  ir::TensorId h_seq = run_dir(0, false);  // [H, T, 1]
  if (bidir) {
    const ir::TensorId h_rev = run_dir(4, true);
    h_seq = b.Concat(h_seq, h_rev, 0);  // [2H, T, 1]
  }
  const auto h2d = b.Reshape(h_seq, ir::ShapeOf({out->channels, t}));
  return SpatialValue{b.Reshape(b.Cont(b.Transpose(h2d)), ir::ShapeOf({t, 1, out->channels, 1})),
                      *out};
}
std::expected<void, std::string> LstmSeqReference(SpatialRefIO& io) {
  auto out = LstmSeqShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  const bool bidir = io.instance.params.Flag("bidirectional");
  if (!out || !w || w->size() != 8 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("lstm.sequence reference operands differ");
  const auto t = io.shape.width;
  const auto ic = io.shape.channels;
  const auto h = U(io.instance, "hidden");
  const auto out_c = out->channels;
  io.output.assign(t * out_c, 0.0);
  const auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
  const auto run_dir = [&](std::size_t base, bool reverse, std::uint64_t ch_off) {
    const auto& w_ih = (*w)[base];
    const auto& w_hh = (*w)[base + 1];
    const auto& b_ih = (*w)[base + 2];
    const auto& b_hh = (*w)[base + 3];
    std::vector<double> hs(h, 0.0);
    std::vector<double> cs(h, 0.0);
    std::vector<double> z(4 * h, 0.0);
    for (std::uint64_t step = 0; step < t; ++step) {
      const std::uint64_t pos = reverse ? (t - 1 - step) : step;
      for (std::uint64_t r = 0; r < 4 * h; ++r) {
        double sum = static_cast<double>(b_ih[r]) + static_cast<double>(b_hh[r]);
        for (std::uint64_t j = 0; j < ic; ++j)
          sum += static_cast<double>(w_ih[j + (ic * r)]) * io.input[pos + (t * j)];
        for (std::uint64_t j = 0; j < h; ++j) sum += static_cast<double>(w_hh[j + (h * r)]) * hs[j];
        z[r] = sum;
      }
      for (std::uint64_t j = 0; j < h; ++j) {
        const double i_g = sig(z[j]);
        const double f_g = sig(z[h + j]);
        const double g_g = std::tanh(z[(2 * h) + j]);
        const double o_g = sig(z[(3 * h) + j]);
        cs[j] = (f_g * cs[j]) + (i_g * g_g);
        hs[j] = o_g * std::tanh(cs[j]);
        io.output[pos + (t * (ch_off + j))] = hs[j];
      }
    }
  };
  run_dir(0, false, 0);
  if (bidir) run_dir(4, true, h);
  return {};
}
const SpatialOps kLstmSeq{.infer_shape = LstmSeqShape,
                          .emit = LstmSeqEmit,
                          .reference = LstmSeqReference,
                          .max_nodes = 32};

// ----------------------------------------------------------------- norm.adain
// Adaptive InstanceNorm1d (mode="instance", AdaIN1d) or Adaptive LayerNorm
// (mode="layer", AdaLayerNorm): primary x [T, 1, C, 1], auxiliary style
// s [1, 1, style_dim, 1]; h = fc(s) -> (gamma, beta); (1 + gamma) * norm(x) + beta.
constexpr std::array<std::string_view, 2> kAdainModes{"instance", "layer"};
constexpr std::array kAdainParams{
    Int("channels", 1, 65536),
    Int("style_dim", 1, 65536),
    ParamSpec{.name = "mode", .type = ParamType::kName, .choices = kAdainModes},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-5},
};
constexpr std::array kAdainRoles{
    WeightRole{.name = "weight", .encodings = kNormEncodings},
    WeightRole{.name = "bias", .encodings = kNormEncodings},
};
std::expected<std::vector<RoleShape>, std::string> AdainRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("norm.adain requires a layer");
  return std::vector{Role(0, {U(in, "style_dim"), 2 * U(in, "channels")}),
                     Role(1, {2 * U(in, "channels")})};
}
std::expected<SpatialShape, std::string> AdainShape(const Instance& in, SpatialShape s,
                                                    std::optional<SpatialShape> auxiliary) {
  const auto c = U(in, "channels");
  const auto sd = U(in, "style_dim");
  if (!Sequence(s, c) || !auxiliary || *auxiliary != SpatialShape{1, 1, sd, 1})
    return std::unexpected("norm.adain reads [T, 1, channels] and style [1, 1, style_dim]");
  return s;
}
std::expected<SpatialValue, std::string> AdainEmit(SpatialFragment& f) {
  auto out = AdainShape(f.instance, f.shape,
                        f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || f.weights.size() != 2 || !f.weights[0].valid() || !f.weights[1].valid() ||
      !f.auxiliary || f.carry)
    return std::unexpected("norm.adain operands differ");
  auto& b = f.builder;
  const auto t = f.shape.width;
  const auto c = f.shape.channels;
  const auto sd = U(f.instance, "style_dim");
  const auto eps = static_cast<float>(f.instance.params.Real("eps"));
  const auto style = b.Reshape(b.Cont(f.auxiliary->tensor), ir::ShapeOf({sd, 1}));
  const auto h = b.Add(b.MatMul(f.weights[0], style),
                       b.Reshape(F32(b, f.weights[1]), ir::ShapeOf({2 * c, 1})));
  const auto x = b.Cont(f.input);
  if (f.instance.params.Name("mode") == "instance") {
    const auto y = b.Fused(ir::FusedKind::kInstanceNormAffine, std::array{x, b.Cont(h)},
                           ir::InstanceNormAffineParams{.eps = eps, .gamma_bias = 1.0F})
                       .ids[0];
    return SpatialValue{y, *out};
  }
  const std::array<std::uint64_t, 4> st{4, 4 * c, 4 * c, 4 * c};
  const auto gamma =
      b.Reshape(b.Cont(b.View(h, ir::ShapeOf({c}), st, 0)), ir::ShapeOf({1, 1, c, 1}));
  const auto beta =
      b.Reshape(b.Cont(b.View(h, ir::ShapeOf({c}), st, 4 * c)), ir::ShapeOf({1, 1, c, 1}));
  const auto ct = b.Cont(b.Transpose(b.Reshape(x, ir::ShapeOf({t, c}))));
  const auto ln = b.LayerNorm(ct, eps);
  const auto normed = b.Reshape(b.Cont(b.Transpose(ln)), ir::ShapeOf({t, 1, c, 1}));
  return SpatialValue{b.Add(b.Mul(normed, b.Scale(gamma, 1.0F, 1.0F)), beta), *out};
}
std::expected<void, std::string> AdainReference(SpatialRefIO& io) {
  auto out = AdainShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  if (!out || !w || w->size() != 2 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary_shape || SpatialElements(*io.auxiliary_shape) != io.auxiliary.size() ||
      !io.carry.empty())
    return std::unexpected("norm.adain reference operands differ");
  const auto t = io.shape.width;
  const auto c = io.shape.channels;
  const auto sd = U(io.instance, "style_dim");
  const double eps = static_cast<float>(io.instance.params.Real("eps"));
  const auto& weight = (*w)[0];
  const auto& bias = (*w)[1];
  std::vector<double> gamma(c, 0.0);
  std::vector<double> beta(c, 0.0);
  for (std::uint64_t ch = 0; ch < c; ++ch) {
    double g = bias[ch];
    double be = bias[c + ch];
    for (std::uint64_t j = 0; j < sd; ++j) {
      g += static_cast<double>(weight[j + (sd * ch)]) * io.auxiliary[j];
      be += static_cast<double>(weight[j + (sd * (c + ch))]) * io.auxiliary[j];
    }
    gamma[ch] = g;
    beta[ch] = be;
  }
  io.output.assign(t * c, 0.0);
  if (io.instance.params.Name("mode") == "instance") {
    for (std::uint64_t ch = 0; ch < c; ++ch) {
      double m = 0.0;
      for (std::uint64_t i = 0; i < t; ++i) m += io.input[i + (t * ch)];
      m /= static_cast<double>(t);
      double v = 0.0;
      for (std::uint64_t i = 0; i < t; ++i) {
        const double d = io.input[i + (t * ch)] - m;
        v += d * d;
      }
      const double inv = 1.0 / std::sqrt((v / static_cast<double>(t)) + eps);
      for (std::uint64_t i = 0; i < t; ++i)
        io.output[i + (t * ch)] =
            ((1.0 + gamma[ch]) * ((io.input[i + (t * ch)] - m) * inv)) + beta[ch];
    }
  } else {
    for (std::uint64_t i = 0; i < t; ++i) {
      double m = 0.0;
      for (std::uint64_t ch = 0; ch < c; ++ch) m += io.input[i + (t * ch)];
      m /= static_cast<double>(c);
      double v = 0.0;
      for (std::uint64_t ch = 0; ch < c; ++ch) {
        const double d = io.input[i + (t * ch)] - m;
        v += d * d;
      }
      const double inv = 1.0 / std::sqrt((v / static_cast<double>(c)) + eps);
      for (std::uint64_t ch = 0; ch < c; ++ch)
        io.output[i + (t * ch)] =
            ((1.0 + gamma[ch]) * ((io.input[i + (t * ch)] - m) * inv)) + beta[ch];
    }
  }
  return {};
}
const SpatialOps kAdain{
    .infer_shape = AdainShape, .emit = AdainEmit, .reference = AdainReference, .max_nodes = 28};

// ---------------------------------------------------------------- snake.alpha
// Linear-alpha Snake1D (StyleTTS2 / ISTFTNet): x + (1 / alpha) * sin(alpha * x)^2.
constexpr std::array kSnakeAlphaParams{Int("channels", 1, 65536)};
constexpr std::array kSnakeAlphaRoles{
    WeightRole{.name = "alpha", .encodings = kNormEncodings, .small_parameter = true},
};
std::expected<std::vector<RoleShape>, std::string> SnakeAlphaRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("snake.alpha requires a layer");
  return std::vector{Role(0, {1, U(in, "channels"), 1})};
}
std::expected<SpatialShape, std::string> SnakeAlphaShape(const Instance& in, SpatialShape s,
                                                         std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(s) || s.channels != U(in, "channels"))
    return std::unexpected("snake.alpha reads a value of its channels");
  return s;
}
std::expected<SpatialValue, std::string> SnakeAlphaEmit(SpatialFragment& f) {
  auto out = SnakeAlphaShape(f.instance, f.shape, std::nullopt);
  if (!out || f.weights.size() != 1 || !f.weights[0].valid() || f.auxiliary || f.carry)
    return std::unexpected("snake.alpha operands differ");
  auto& b = f.builder;
  const auto c = out->channels;
  const auto alpha = PerChannel(b, f.weights[0], c);
  const auto x = b.Cont(f.input);
  return SpatialValue{b.Fused(ir::FusedKind::kSnakeAlpha, std::array{x, alpha}).ids[0], *out};
}
std::expected<void, std::string> SnakeAlphaReference(SpatialRefIO& io) {
  auto out = SnakeAlphaShape(io.instance, io.shape, io.auxiliary_shape);
  auto w = RoleWeights(io);
  if (!out || !w || w->size() != 1 || SpatialElements(io.shape) != io.input.size() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("snake.alpha reference operands differ");
  const auto c = out->channels;
  const auto plane = io.shape.width * io.shape.height;
  const auto& alpha = (*w)[0];
  if (alpha.size() != c) return std::unexpected("snake.alpha reference alpha differs");
  io.output.resize(io.input.size());
  for (std::uint64_t n = 0; n < io.shape.images; ++n)
    for (std::uint64_t ch = 0; ch < c; ++ch) {
      const auto a = static_cast<double>(alpha[ch]);
      for (std::uint64_t i = 0; i < plane; ++i) {
        const auto at = i + (plane * (ch + (c * n)));
        const double s = std::sin(io.input[at] * a);
        io.output[at] = io.input[at] + ((s * s) / a);
      }
    }
  return {};
}
const SpatialOps kSnakeAlpha{SnakeAlphaShape, SnakeAlphaEmit, SnakeAlphaReference, 12};

// --------------------------------------------------------------- pad.sequence
// 1-D sequence padding along width [T, 1, C, 1] -> [T + left + right, 1, C, 1].
constexpr std::array<std::string_view, 2> kPadModes{"zero", "reflect"};
constexpr std::array kPadSeqParams{
    OptionalInt("left", 0, 1024, 0),
    OptionalInt("right", 0, 1024, 0),
    ParamSpec{.name = "mode", .type = ParamType::kName, .choices = kPadModes},
};
std::expected<SpatialShape, std::string> PadSeqShape(const Instance& in, SpatialShape s,
                                                     std::optional<SpatialShape> auxiliary) {
  const auto lo = U(in, "left");
  const auto hi = U(in, "right");
  if (auxiliary || !Sequence(s, 0) ||
      (in.params.Name("mode") == "reflect" && (lo >= s.width || hi >= s.width)) ||
      !SpatialElements({s.width + lo + hi, 1, s.channels, 1}))
    return std::unexpected("pad.sequence reads [T, 1, C] with valid pad bounds");
  return SpatialShape{s.width + lo + hi, 1, s.channels, 1};
}
std::expected<SpatialValue, std::string> PadSeqEmit(SpatialFragment& f) {
  auto out = PadSeqShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("pad.sequence operands differ");
  const auto lo = static_cast<std::uint32_t>(U(f.instance, "left"));
  const auto hi = static_cast<std::uint32_t>(U(f.instance, "right"));
  if (lo == 0 && hi == 0) return SpatialValue{f.input, *out};
  ir::PadParams p{};
  p.mode =
      f.instance.params.Name("mode") == "reflect" ? ir::PadMode::kReflect : ir::PadMode::kConstant;
  p.lo = {lo, 0, 0, 0};
  p.hi = {hi, 0, 0, 0};
  return SpatialValue{f.builder.Pad(f.builder.Cont(f.input), p), *out};
}
std::expected<void, std::string> PadSeqReference(SpatialRefIO& io) {
  auto out = PadSeqShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.weights.empty() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("pad.sequence reference operands differ");
  const auto t = io.shape.width;
  const auto c = io.shape.channels;
  const auto lo = U(io.instance, "left");
  const auto to = out->width;
  const bool reflect = io.instance.params.Name("mode") == "reflect";
  io.output.assign(to * c, 0.0);
  for (std::uint64_t ch = 0; ch < c; ++ch) {
    for (std::uint64_t i = 0; i < to; ++i) {
      std::int64_t src = static_cast<std::int64_t>(i) - static_cast<std::int64_t>(lo);
      if (reflect) {
        if (src < 0) src = -src;
        if (std::cmp_greater_equal(src, t)) src = (2 * static_cast<std::int64_t>(t - 1)) - src;
      }
      if (src >= 0 && std::cmp_less(src, t))
        io.output[i + (to * ch)] = io.input[static_cast<std::uint64_t>(src) + (t * ch)];
    }
  }
  return {};
}
const SpatialOps kPadSeq{PadSeqShape, PadSeqEmit, PadSeqReference, 4};

// ---------------------------------------------------------- upsample.sequence
// 1-D nearest-neighbor upsampling along width: [T, 1, C, 1] -> [T * factor, 1, C, 1].
constexpr std::array kUpsampleSeqParams{Int("factor", 1, 1024)};
std::expected<SpatialShape, std::string> UpsampleSeqShape(const Instance& in, SpatialShape s,
                                                          std::optional<SpatialShape> auxiliary) {
  const auto factor = U(in, "factor");
  if (auxiliary || !Sequence(s, 0) || s.width > std::uint64_t{INT32_MAX} / factor ||
      !SpatialElements({s.width * factor, 1, s.channels, 1}))
    return std::unexpected("upsample.sequence reads [T, 1, C]");
  return SpatialShape{s.width * factor, 1, s.channels, 1};
}
std::expected<SpatialValue, std::string> UpsampleSeqEmit(SpatialFragment& f) {
  auto out = UpsampleSeqShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("upsample.sequence operands differ");
  const auto factor = U(f.instance, "factor");
  if (factor == 1) return SpatialValue{f.input, *out};
  auto& b = f.builder;
  const auto t = f.shape.width;
  const auto c = f.shape.channels;
  const auto reshaped = b.Reshape(b.Cont(f.input), ir::ShapeOf({1, t, c, 1}));
  const auto repeated = b.Repeat(reshaped, ir::ShapeOf({factor, t, c, 1}));
  return SpatialValue{b.Reshape(repeated, ir::ShapeOf({t * factor, 1, c, 1})), *out};
}
std::expected<void, std::string> UpsampleSeqReference(SpatialRefIO& io) {
  auto out = UpsampleSeqShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.weights.empty() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("upsample.sequence reference operands differ");
  const auto t = io.shape.width;
  const auto c = io.shape.channels;
  const auto factor = U(io.instance, "factor");
  const auto to = out->width;
  io.output.resize(to * c);
  for (std::uint64_t ch = 0; ch < c; ++ch)
    for (std::uint64_t i = 0; i < to; ++i)
      io.output[i + (to * ch)] = io.input[(i / factor) + (t * ch)];
  return {};
}
const SpatialOps kUpsampleSeq{UpsampleSeqShape, UpsampleSeqEmit, UpsampleSeqReference, 6};

// --------------------------------------------------------- broadcast.sequence
// Broadcasts primary [1, 1, C, 1] along width to match auxiliary [T, 1, *, 1].
std::expected<SpatialShape, std::string> BroadcastSeqShape(const Instance& /*in*/, SpatialShape s,
                                                           std::optional<SpatialShape> auxiliary) {
  if (!Sequence(s, 0) || s.width != 1 || !auxiliary || !Sequence(*auxiliary, 0) ||
      !SpatialElements({auxiliary->width, 1, s.channels, 1}))
    return std::unexpected("broadcast.sequence reads [1, 1, C] and auxiliary [T, 1, *]");
  return SpatialShape{auxiliary->width, 1, s.channels, 1};
}
std::expected<SpatialValue, std::string> BroadcastSeqEmit(SpatialFragment& f) {
  auto out = BroadcastSeqShape(f.instance, f.shape,
                               f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || !f.auxiliary || f.carry)
    return std::unexpected("broadcast.sequence operands differ");
  return SpatialValue{
      f.builder.Repeat(f.builder.Cont(f.input), ir::ShapeOf({out->width, 1, out->channels, 1})),
      *out};
}
std::expected<void, std::string> BroadcastSeqReference(SpatialRefIO& io) {
  auto out = BroadcastSeqShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.auxiliary_shape ||
      SpatialElements(*io.auxiliary_shape) != io.auxiliary.size() || !io.weights.empty() ||
      !io.carry.empty())
    return std::unexpected("broadcast.sequence reference operands differ");
  const auto to = out->width;
  const auto c = out->channels;
  io.output.resize(to * c);
  for (std::uint64_t ch = 0; ch < c; ++ch)
    for (std::uint64_t i = 0; i < to; ++i) io.output[i + (to * ch)] = io.input[ch];
  return {};
}
const SpatialOps kBroadcastSeq{BroadcastSeqShape, BroadcastSeqEmit, BroadcastSeqReference, 4};

// --------------------------------------------------------------- signal.istft
// Inverse STFT over [T, 1, 2*F, 1] (F = n_fft / 2 + 1) and packed F32 constants
// auxiliary [2*F*n_fft + n_fft*n_fft + L, 1, 1, 1] (from ir::MakeIstftConstants).
// mode="exp_sin": mag = exp(x[:F]), ph = sin(x[F:]), re = mag*cos(ph), im = mag*sin(ph).
// mode="rect":    re = x[:F], im = x[F:].
constexpr std::array<std::string_view, 2> kIstftModes{"exp_sin", "rect"};
constexpr std::array kIstftParams{
    Int("n_fft", 2, 16384),
    Int("hop", 1, 16384),
    ParamSpec{.name = "mode", .type = ParamType::kName, .choices = kIstftModes},
};
std::expected<SpatialShape, std::string> IstftShape(const Instance& in, SpatialShape s,
                                                    std::optional<SpatialShape> auxiliary) {
  const auto n = U(in, "n_fft");
  const auto hop = U(in, "hop");
  const auto bins = (n / 2) + 1;
  if (hop > n || !Sequence(s, 2 * bins) || !auxiliary)
    return std::unexpected("signal.istft reads [T, 1, 2*F] and packed constants");
  const auto pad = n / 2;
  const auto full = (hop * (s.width - 1)) + n;
  if (full <= 2 * pad) return std::unexpected("signal.istft output length is non-positive");
  const auto length = full - (2 * pad);
  const auto packed = (2 * bins * n) + (n * n) + length;
  if (*auxiliary != SpatialShape{packed, 1, 1, 1} || !SpatialElements({length, 1, 1, 1}))
    return std::unexpected("signal.istft auxiliary constants size differs");
  return SpatialShape{length, 1, 1, 1};
}
std::expected<SpatialValue, std::string> IstftEmit(SpatialFragment& f) {
  auto out = IstftShape(f.instance, f.shape,
                        f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || !f.auxiliary || f.carry)
    return std::unexpected("signal.istft operands differ");
  auto& b = f.builder;
  const auto n = U(f.instance, "n_fft");
  const auto hop = U(f.instance, "hop");
  const auto bins = (n / 2) + 1;
  const auto t = f.shape.width;
  const auto length = out->width;
  const auto x = b.Reshape(b.Cont(f.input), ir::ShapeOf({t, 2 * bins}));
  const auto xt = b.Cont(b.Transpose(x));  // [2*bins, t]
  const std::array<std::uint64_t, 4> xst{4, std::uint64_t{4} * 2 * bins,
                                         std::uint64_t{4} * 2 * bins * t,
                                         std::uint64_t{4} * 2 * bins * t};
  const auto a = b.Cont(b.View(xt, ir::ShapeOf({bins, t}), xst, 0));
  const auto c = b.Cont(b.View(xt, ir::ShapeOf({bins, t}), xst, 4 * bins));
  ir::TensorId re = a;
  ir::TensorId im = c;
  if (f.instance.params.Name("mode") == "exp_sin") {
    const auto mag = b.Unary(a, ir::UnaryFn::kExp);
    const auto ph = b.Unary(c, ir::UnaryFn::kSin);
    re = b.Mul(mag, b.Unary(ph, ir::UnaryFn::kCos));
    im = b.Mul(mag, b.Unary(ph, ir::UnaryFn::kSin));
  }
  const auto packed = b.Cont(f.auxiliary->tensor);
  const auto basis_elems = 2 * bins * n;
  const auto overlap_elems = n * n;
  const auto slice1d = [&](std::uint64_t off, std::uint64_t count) {
    return b.Cont(
        b.View(packed, ir::ShapeOf({count}), {4, 4 * count, 4 * count, 4 * count}, off * 4));
  };
  const auto basis = b.Reshape(slice1d(0, basis_elems), ir::ShapeOf({2 * bins, n}));
  const auto overlap = b.Reshape(slice1d(basis_elems, overlap_elems), ir::ShapeOf({n, 1, n}));
  const auto envelope = slice1d(basis_elems + overlap_elems, length);
  const auto wav = ir::Istft(b, re, im, basis, overlap, envelope, static_cast<std::uint32_t>(n),
                             static_cast<std::uint32_t>(hop));
  return SpatialValue{b.Reshape(wav, ir::ShapeOf({length, 1, 1, 1})), *out};
}
std::expected<void, std::string> IstftReference(SpatialRefIO& io) {
  auto out = IstftShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || SpatialElements(io.shape) != io.input.size() || !io.auxiliary_shape ||
      SpatialElements(*io.auxiliary_shape) != io.auxiliary.size() || !io.weights.empty() ||
      !io.carry.empty())
    return std::unexpected("signal.istft reference operands differ");
  const auto n = U(io.instance, "n_fft");
  const auto hop = U(io.instance, "hop");
  const auto bins = (n / 2) + 1;
  const auto t = io.shape.width;
  const auto length = out->width;
  const auto pad = n / 2;
  const bool exp_sin = io.instance.params.Name("mode") == "exp_sin";
  const auto basis_off = std::size_t{0};
  const auto overlap_off = static_cast<std::size_t>(2 * bins * n);
  const auto env_off = overlap_off + static_cast<std::size_t>(n * n);
  std::vector<double> acc(length, 0.0);
  for (std::uint64_t f_idx = 0; f_idx < t; ++f_idx) {
    std::vector<double> spec(2 * bins, 0.0);
    for (std::uint64_t k = 0; k < bins; ++k) {
      const double av = io.input[f_idx + (t * k)];
      const double bv = io.input[f_idx + (t * (bins + k))];
      if (exp_sin) {
        const double mag = std::exp(av);
        const double ph = std::sin(bv);
        spec[k] = mag * std::cos(ph);
        spec[bins + k] = mag * std::sin(ph);
      } else {
        spec[k] = av;
        spec[bins + k] = bv;
      }
    }
    std::vector<double> frame(n, 0.0);
    for (std::uint64_t j = 0; j < n; ++j) {
      double s = 0.0;
      for (std::uint64_t k = 0; k < 2 * bins; ++k)
        s += io.auxiliary[basis_off + (j * 2 * bins) + k] * spec[k];
      frame[j] = s;
    }
    for (std::uint64_t tap = 0; tap < n; ++tap) {
      const auto pos =
          static_cast<std::int64_t>((f_idx * hop) + tap) - static_cast<std::int64_t>(pad);
      if (pos < 0 || std::cmp_greater_equal(pos, length)) continue;
      double s = 0.0;
      for (std::uint64_t ch = 0; ch < n; ++ch)
        s += io.auxiliary[overlap_off + tap + (n * ch)] * frame[ch];
      acc[static_cast<std::size_t>(pos)] += s;
    }
  }
  io.output.resize(length);
  for (std::uint64_t i = 0; i < length; ++i) io.output[i] = acc[i] / io.auxiliary[env_off + i];
  return {};
}
const SpatialOps kIstft{IstftShape, IstftEmit, IstftReference, 40};

}  // namespace

const ComponentDef& BroadcastSequence() {
  static const ComponentDef def{
      .kind = "broadcast.sequence", .shapes = NoRoles, .spatial = &kBroadcastSeq};
  return def;
}
const ComponentDef& LstmSequence() {
  static const ComponentDef def{.kind = "lstm.sequence",
                                .params = kLstmSeqParams,
                                .roles = kLstmSeqRoles,
                                .shapes = LstmSeqRoles,
                                .spatial = &kLstmSeq};
  return def;
}
const ComponentDef& NormAdain() {
  static const ComponentDef def{.kind = "norm.adain",
                                .params = kAdainParams,
                                .roles = kAdainRoles,
                                .shapes = AdainRoles,
                                .spatial = &kAdain};
  return def;
}
const ComponentDef& PadSequence() {
  static const ComponentDef def{
      .kind = "pad.sequence", .params = kPadSeqParams, .shapes = NoRoles, .spatial = &kPadSeq};
  return def;
}
const ComponentDef& SignalIstft() {
  static const ComponentDef def{
      .kind = "signal.istft", .params = kIstftParams, .shapes = NoRoles, .spatial = &kIstft};
  return def;
}
const ComponentDef& SnakeAlpha() {
  static const ComponentDef def{.kind = "snake.alpha",
                                .params = kSnakeAlphaParams,
                                .roles = kSnakeAlphaRoles,
                                .shapes = SnakeAlphaRoles,
                                .spatial = &kSnakeAlpha};
  return def;
}
const ComponentDef& UpsampleSequence() {
  static const ComponentDef def{.kind = "upsample.sequence",
                                .params = kUpsampleSeqParams,
                                .shapes = NoRoles,
                                .spatial = &kUpsampleSeq};
  return def;
}

const ComponentDef& PoolSequence() {
  static const ComponentDef def{
      .kind = "pool.sequence", .params = kPoolSeqParams, .shapes = NoRoles, .spatial = &kPoolSeq};
  return def;
}
const ComponentDef& MulSpatial() {
  static const ComponentDef def{.kind = "mul.spatial", .shapes = NoRoles, .spatial = &kMulSpatial};
  return def;
}

const ComponentDef& Conv1d() {
  static const SpatialOps ops{.infer_shape = Conv1dShape,
                              .emit = Conv1dEmit,
                              .reference = Conv1dReference,
                              .max_nodes = kConv1dNodes};
  static const ComponentDef def{.kind = "conv.sequence",
                                .params = kConv1dParams,
                                .roles = kConvWnRoles,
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
                                .roles = kConvWnRoles,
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
