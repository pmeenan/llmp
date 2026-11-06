// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The vision towers' own blocks (slice P3a; docs/engine-components.md,
// "Vision encoders"): what an encoder stage needs besides the shared
// projections, norms, attention, residuals and convolutions.
//
// - image.input: the encoder's input contract and its first work. Its
//   input is the host's fitted image as F32 planes of byte / 255
//   (chat/image_preprocess.h), presented as rows [1, width * height, 3] (a
//   request's typed input); it reshapes them to [width, height, 3] and
//   normalizes each channel,
//   (x - mean) / std, in F32 on the device (the reference's arithmetic,
//   correctly rounded either side). Its parameters also carry the host's
//   resize (filter, pad, pad color) and the text that wraps an image's
//   rows in a prompt (media_begin, media_end), which the serving adapter
//   reads from the stored spec (runtime/engine_vision.h).
// - embedding.position: a learned table added to the rows (a ViT's
//   absolute position embedding), F32 [channels, positions], one row a
//   position in raster order; the rows must be the table's positions.
// - pool.average: a k x k average pool over a spatial value (Gemma 3's
//   projector reduces 64 x 64 patches to 16 x 16). Not the decision head's
//   pool.matrix (decision_head.cc), which weights token rows by a request's
//   host matrix: a fixed window over planes would need a [hw, hw/k^2]
//   matrix staged per image (4 MB for Gemma 3) and a layout round trip,
//   so the two stay distinct (slice P3a's S6 review). The LayerNorm is the
//   shared norm.layer (planes).
//
// Slice P3a-3 (Gemma 4's gemma4v towers) adds:
//
// - image.input's dynamic geometry (`align` > 0): the image keeps its own
//   fitted size (each side a multiple of `align`, at most `max_pixels`), the
//   input then its planes [width, height, 3] (the owner's shape), and
//   `width` x `height` only the first geometry's.
// - embedding.position's two axes (`axes` 2): a table F32 [channels,
//   positions, 2], one row a column's (x) in the first plane and a row's (y)
//   in the second, the patch at (x, y) adding both (llama.cpp gemma4v's
//   pos_x / pos_y lookups, HF Gemma4VisionPatchEmbedder).
// - rope.spatial: a ViT's axial 2-D rotation, each head's first half NEOX by
//   its patch's x, its second half by its y (llama.cpp gemma4v's add_pos,
//   HF Gemma4VisionRotaryEmbedding with apply_multidimensional_rope), the
//   positions the value's own grid (built in the graph).
// - glu.spatial: a gated activation of two values, act(gate) · up (a gated
//   MLP's GLU between its shared projections).
// - standardize.channel: (x - shift) · scale per channel, both learned
//   (HF Gemma4VisionModel's std_bias / std_scale).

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
  if (in.site != Site::kLayer) return std::unexpected("vision blocks require a layer");
  return std::vector<RoleShape>{};
}

// ---------------------------------------------------------------- image.input

constexpr std::array<std::string_view, 3> kFilters{"bilinear", "bicubic", "lanczos"};
constexpr std::array<std::string_view, 3> kPads{"none", "ceil", "nearest"};
constexpr std::array<std::string_view, 3> kSpanLayers{"all", "windowed", "none"};
constexpr ParamSpec Real(std::string_view name) {
  return {.name = name, .type = ParamType::kReal, .least = -1.0e6, .most = 1.0e6};
}
constexpr ParamSpec Byte(std::string_view name) {
  return {.name = name,
          .type = ParamType::kInt,
          .required = false,
          .least = 0,
          .most = 255,
          .fallback = 0};
}
constexpr std::array kInputParams{
    ParamSpec{.name = "width", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "height", .type = ParamType::kInt, .least = 1, .most = 65536},
    Real("mean_r"),
    Real("mean_g"),
    Real("mean_b"),
    Real("std_r"),
    Real("std_g"),
    Real("std_b"),
    ParamSpec{.name = "filter", .type = ParamType::kName, .choices = kFilters},
    ParamSpec{.name = "pad", .type = ParamType::kName, .choices = kPads},
    Byte("pad_r"),
    Byte("pad_g"),
    Byte("pad_b"),
    // The text a prompt places before and after an image's rows (the
    // reference processor's; each one of the language model's control
    // tokens), as UTF-8 bytes: data for serving's chat rendering, no
    // device work.
    ParamSpec{.name = "media_begin",
              .type = ParamType::kInts,
              .required = false,
              .least = 1,
              .most = 255},
    ParamSpec{
        .name = "media_end", .type = ParamType::kInts, .required = false, .least = 1, .most = 255},
    // A dynamic geometry (0: the fixed width x height): each side of the
    // fitted image a multiple of `align` (a patch times the pool), its
    // pixels within [min_pixels, max_pixels] (llama.cpp mtmd's
    // calc_size_preserved_ratio bounds; 0: unbounded). The host's fit,
    // which the serving adapter reads from the stored spec.
    ParamSpec{.name = "align",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    ParamSpec{.name = "min_pixels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1LL << 32,
              .fallback = 0},
    ParamSpec{.name = "max_pixels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1LL << 32,
              .fallback = 0},
    // Which of the language model's attention layers see an image's rows
    // bidirectionally (the reference's rule for this projector, data for
    // serving): "all" (absent; Gemma 3: llama.cpp's
    // LLAMA_NON_CAUSAL_TYPE_ALL) or "windowed", the sliding-window layers
    // only, the full layers causal (Gemma 4 26B-A4B and 31B: llama.cpp's
    // LLAMA_NON_CAUSAL_TYPE_SWA_ONLY, HF's use_bidirectional_attention
    // "vision"), or "none": the rows causal as text (Gemma 4 E2B and E4B,
    // mtmd_decode_use_non_causal).
    ParamSpec{
        .name = "span_layers", .type = ParamType::kName, .required = false, .choices = kSpanLayers},
};
constexpr std::array<std::string_view, 3> kMean{"mean_r", "mean_g", "mean_b"};
constexpr std::array<std::string_view, 3> kStd{"std_r", "std_g", "std_b"};

// The input is the image's pixels as rows, F32 [1, width * height, 3]
// (the same bytes as its planes [width, height, 3]: a request's typed
// input is rows); the output is its planes.
std::expected<SpatialShape, std::string> InputShape(const Instance& in, SpatialShape shape,
                                                    std::optional<SpatialShape> auxiliary) {
  auto w = static_cast<std::uint64_t>(in.params.Int("width"));
  auto h = static_cast<std::uint64_t>(in.params.Int("height"));
  if (const auto align = static_cast<std::uint64_t>(in.params.Int("align")); align != 0) {
    // A dynamic geometry: the owner's planes [w, h, 3], each side whole
    // multiples of the alignment, within the pixel bound.
    const auto most = static_cast<std::uint64_t>(in.params.Int("max_pixels"));
    if (auxiliary || !SpatialElements(shape) || shape.channels != 3 || shape.images != 1 ||
        shape.width == 0 || shape.height == 0 || shape.width % align != 0 ||
        shape.height % align != 0 || (most != 0 && shape.width * shape.height > most))
      return std::unexpected(
          "a dynamic image input is one RGB image's planes, F32 [width, height, 3], each side a "
          "multiple of its alignment, within its pixel bound");
    w = shape.width;
    h = shape.height;
  } else if (auxiliary || !SpatialElements(shape) || shape != SpatialShape{1, w * h, 3, 1}) {
    return std::unexpected("an image input is one RGB image's pixels, F32 [1, width * height, 3]");
  }
  for (const auto name : kStd) {
    const double s = in.params.Real(name);
    if (!std::isfinite(s) || s == 0.0) return std::unexpected("an image input's std is zero");
  }
  return SpatialShape{w, h, 3, 1};
}
std::expected<SpatialValue, std::string> InputEmit(SpatialFragment& f) {
  auto shape = InputShape(f.instance, f.shape, std::nullopt);
  if (!shape || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("an image input's operands differ");
  // Per channel: a view of its plane, (x - mean) / std, joined again.
  const std::uint64_t plane = shape->width * shape->height;
  const auto planes =
      f.builder.Reshape(f.builder.Cont(f.input), ir::ShapeOf({shape->width, shape->height, 3, 1}));
  const std::array<std::uint64_t, 4> strides{4, shape->width * 4, plane * 4, plane * 12};
  ir::TensorId out{};
  for (std::uint64_t c = 0; c < 3; ++c) {
    const auto channel = f.builder.Cont(f.builder.View(
        planes, ir::ShapeOf({shape->width, shape->height, 1, 1}), strides, c * plane * 4));
    const auto one = ir::ShapeOf({1, 1, 1, 1});
    const auto mean = f.builder.Fill(one, static_cast<float>(f.instance.params.Real(kMean[c])));
    const auto sd = f.builder.Fill(one, static_cast<float>(f.instance.params.Real(kStd[c])));
    const auto normalized = f.builder.Div(f.builder.Sub(channel, mean), sd);
    out = c == 0 ? normalized : f.builder.Concat(out, normalized, 2);
  }
  return SpatialValue{out, *shape};
}
std::expected<void, std::string> InputReference(SpatialRefIO& io) {
  auto shape = InputShape(io.instance, io.shape, io.auxiliary_shape);
  if (!shape || io.input.size() != *SpatialElements(io.shape) || !io.kernel.empty() ||
      !io.bias.empty() || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("an image input reference's operands differ");
  const std::uint64_t plane = shape->width * shape->height;
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const std::size_t c = i / plane;
    // F32, as the reference processor and the device compute it.
    const auto x = static_cast<float>(io.input[i]);
    const auto m = static_cast<float>(io.instance.params.Real(kMean[c]));
    const auto s = static_cast<float>(io.instance.params.Real(kStd[c]));
    io.output[i] = (x - m) / s;
  }
  return {};
}
const SpatialOps kInput{InputShape, InputEmit, InputReference, 24};

// --------------------------------------------------------- embedding.position

constexpr std::array kPositionParams{
    ParamSpec{.name = "channels", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "positions", .type = ParamType::kInt, .least = 1, .most = 1U << 24U},
    // 2: a table a plane an axis (x, then y), [channels, positions, 2];
    // the value's patch at (x, y) adds row x of the first and row y of the
    // second. Planes only.
    ParamSpec{.name = "axes",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 2,
              .fallback = 1},
};
constexpr std::array kPositionRoles{WeightRole{.name = "table", .encodings = kNormEncodings}};

bool TwoAxes(const Instance& in) { return in.params.Int("axes") == 2; }

std::expected<std::vector<RoleShape>, std::string> PositionRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a position table requires a layer");
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  const auto n = static_cast<std::uint64_t>(in.params.Int("positions"));
  if (TwoAxes(in)) return std::vector<RoleShape>{Role(0, {c, n, 2})};
  return std::vector<RoleShape>{Role(0, {c, n})};
}
std::expected<FragmentOut, std::string> PositionEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  if (TwoAxes(f.instance))
    return std::unexpected("a two-axis position table needs its value's planes");
  const auto& x = f.b.tensor(f.stream);
  if (!f.stream.valid() ||
      x.ne(0) != static_cast<std::uint64_t>(f.instance.params.Int("channels")) ||
      x.ne(1) != static_cast<std::uint64_t>(f.instance.params.Int("positions")) || x.ne(2) != 1 ||
      x.ne(3) != 1)
    return std::unexpected("a position table's rows are not the stream's");
  return FragmentOut{.stream = f.b.Add(f.stream, NormScale(f.b, f.Weight(0)))};
}
std::expected<void, std::string> PositionReference(RefIO& io) {
  if (TwoAxes(*io.instance))
    return std::unexpected("a two-axis position table's reference needs its value's planes");
  const auto c = static_cast<std::uint64_t>(io.instance->params.Int("channels"));
  const auto n = static_cast<std::uint64_t>(io.instance->params.Int("positions"));
  if (io.rows() != n || io.stream.size() != c * n || io.weights.size() != 1 ||
      io.weights[0].size() != c * n)
    return std::unexpected("a position table reference's extents differ");
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += io.weights[0][i];
  return {};
}
std::expected<SpatialShape, std::string> PositionShape(const Instance& in, SpatialShape shape,
                                                       std::optional<SpatialShape> auxiliary) {
  const auto positions = static_cast<std::uint64_t>(in.params.Int("positions"));
  if (TwoAxes(in)) {
    if (auxiliary || !SpatialElements(shape) || shape.images != 1 ||
        shape.channels != static_cast<std::uint64_t>(in.params.Int("channels")) ||
        shape.width > positions || shape.height > positions)
      return std::unexpected("a two-axis position table's geometry does not hold the value's");
    return shape;
  }
  if (auxiliary || !SpatialElements(shape) ||
      shape.channels != static_cast<std::uint64_t>(in.params.Int("channels")) ||
      shape.width * shape.height * shape.images != positions)
    return std::unexpected("a position table's geometry is not the value's");
  return shape;
}
// Two axes: the value's planes [w, h, c] plus the x table's first w rows
// as [w, 1, c] and the y table's first h rows as [1, h, c] (each
// broadcast: the patch at (x, y) adds x's then y's, llama.cpp's order).
std::expected<SpatialValue, std::string> PositionSpatialEmit(SpatialFragment& f) {
  if (!TwoAxes(f.instance)) return EmitSpatialStream<SpatialStreamLayout::kChannelRows>(f);
  auto shape = PositionShape(f.instance, f.shape, std::nullopt);
  if (!shape || f.weights.size() != 1 || f.auxiliary || f.carry)
    return std::unexpected("a two-axis position table's operands differ");
  auto& b = f.builder;
  const std::uint64_t w = shape->width, h = shape->height, c = shape->channels;
  const auto positions = static_cast<std::uint64_t>(f.instance.params.Int("positions"));
  const auto table = f.weights[0];
  const auto& format = b.tensor(table).format;
  const std::uint64_t e = format::Info(format.encoding).element_bits / 8;
  if (format.layout != format::Layout::kDense || format::Info(format.encoding).quantized || e == 0)
    return std::unexpected("a two-axis position table is not dense");
  const auto axis = [&](std::uint64_t rows, std::uint64_t plane) {
    const auto view = b.View(table, ir::ShapeOf({c, rows}), {e, c * e, c * rows * e, c * rows * e},
                             plane * positions * c * e);
    return NormScale(b, b.Cont(b.Transpose(view)));  // [rows, c]
  };
  const auto x = b.Reshape(axis(w, 0), ir::ShapeOf({w, 1, c, 1}));
  const auto y = b.Reshape(axis(h, 1), ir::ShapeOf({1, h, c, 1}));
  return SpatialValue{b.Add(b.Add(b.Cont(f.input), x), y), *shape};
}
std::expected<void, std::string> PositionSpatialReference(SpatialRefIO& io) {
  if (!TwoAxes(io.instance)) return RunSpatialStreamReference<>(io);
  auto shape = PositionShape(io.instance, io.shape, io.auxiliary_shape);
  const auto table = !io.kernel.empty()
                         ? io.kernel
                         : (io.weights.size() == 1 ? io.weights[0] : std::span<const float>{});
  if (!shape || io.input.size() != *SpatialElements(io.shape) || !io.carry.empty() ||
      !io.auxiliary.empty())
    return std::unexpected("a two-axis position table reference's operands differ");
  const std::uint64_t w = shape->width, h = shape->height, c = shape->channels;
  const auto positions = static_cast<std::uint64_t>(io.instance.params.Int("positions"));
  if (table.size() != c * positions * 2)
    return std::unexpected("a two-axis position table reference's table differs");
  io.output.resize(io.input.size());
  for (std::uint64_t ch = 0; ch < c; ++ch)
    for (std::uint64_t y = 0; y < h; ++y)
      for (std::uint64_t x = 0; x < w; ++x) {
        const auto at = x + w * (y + h * ch);
        io.output[at] = io.input[at] + table[ch + c * x] + table[ch + c * (y + positions)];
      }
  return {};
}
// Two axes: each axis's view, transpose, cont, convert and reshape (10),
// the input's cont and two adds: 13.
const SpatialOps kPosition{.infer_shape = PositionShape,
                           .emit = PositionSpatialEmit,
                           .reference = PositionSpatialReference,
                           .max_nodes = 14};

// --------------------------------------------------------------- pool.average

constexpr std::array kPoolParams{
    ParamSpec{.name = "kernel", .type = ParamType::kInt, .least = 2, .most = 8}};

std::expected<SpatialShape, std::string> PoolShape(const Instance& in, SpatialShape shape,
                                                   std::optional<SpatialShape> auxiliary) {
  const auto k = static_cast<std::uint64_t>(in.params.Int("kernel"));
  if (auxiliary || !SpatialElements(shape) || shape.images != 1 || shape.width % k != 0 ||
      shape.height % k != 0)
    return std::unexpected("an average pool's kernel does not tile its value");
  shape.width /= k;
  shape.height /= k;
  return shape;
}
std::expected<SpatialValue, std::string> PoolEmit(SpatialFragment& f) {
  auto out = PoolShape(f.instance, f.shape, std::nullopt);
  if (!out || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("an average pool's operands differ");
  auto& b = f.builder;
  const auto k = static_cast<std::uint64_t>(f.instance.params.Int("kernel"));
  const std::uint64_t w = f.shape.width, h = f.shape.height, c = f.shape.channels;
  // The k strided views along x summed, then along y, then the average
  // (elementwise adds over views: no reduction op in a stateless graph).
  // Each view keeps a unit step in its first dimension: one column of k
  // (dx) over [k, w / k, h, c], then one row of k (dy) over [w / k, k,
  // h / k, c].
  const auto x = b.Cont(f.input);
  const std::uint64_t wk = w / k, hk = h / k;
  ir::TensorId across{};
  for (std::uint64_t dx = 0; dx < k; ++dx) {
    const auto v = b.View(x, ir::ShapeOf({1, wk, h, c}), {4, k * 4, w * 4, w * h * 4}, dx * 4);
    const auto column = b.Reshape(b.Cont(v), ir::ShapeOf({wk, h, c, 1}));
    across = dx == 0 ? column : b.Add(across, column);
  }
  ir::TensorId down{};
  for (std::uint64_t dy = 0; dy < k; ++dy) {
    const auto v = b.View(across, ir::ShapeOf({wk, 1, hk, c}), {4, wk * 4, wk * k * 4, wk * h * 4},
                          dy * wk * 4);
    const auto row = b.Reshape(b.Cont(v), ir::ShapeOf({wk, hk, c, 1}));
    down = dy == 0 ? row : b.Add(down, row);
  }
  return SpatialValue{b.Scale(down, 1.0F / static_cast<float>(k * k)), *out};
}
std::expected<void, std::string> PoolReference(SpatialRefIO& io) {
  auto out = PoolShape(io.instance, io.shape, io.auxiliary_shape);
  if (!out || io.input.size() != *SpatialElements(io.shape) || !io.kernel.empty() ||
      !io.bias.empty() || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("an average pool reference's operands differ");
  const auto k = static_cast<std::uint64_t>(io.instance.params.Int("kernel"));
  const std::uint64_t w = io.shape.width, h = io.shape.height;
  io.output.assign(static_cast<std::size_t>(*SpatialElements(*out)), 0.0);
  for (std::uint64_t ch = 0; ch < io.shape.channels; ++ch)
    for (std::uint64_t y = 0; y < out->height; ++y)
      for (std::uint64_t x = 0; x < out->width; ++x) {
        double sum = 0;
        for (std::uint64_t dy = 0; dy < k; ++dy)
          for (std::uint64_t dx = 0; dx < k; ++dx)
            sum += io.input[(x * k + dx) + w * ((y * k + dy) + h * ch)];
        io.output[x + out->width * (y + out->height * ch)] = sum / static_cast<double>(k * k);
      }
  return {};
}
// A copy, 2k views, copies and reshapes, 2(k - 1) adds and the scale:
// 1 + 3k + (k - 1) + 3k + (k - 1) + 1 nodes: 64 at k = 8.
const SpatialOps kPool{PoolShape, PoolEmit, PoolReference, 64};

// --------------------------------------------------------------- rope.spatial

constexpr std::array kRopeParams{
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "base", .type = ParamType::kReal, .least = 1.0e-3, .most = 1.0e9},
};

std::expected<SpatialShape, std::string> RopeShape(const Instance& in, SpatialShape shape,
                                                   std::optional<SpatialShape> auxiliary) {
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  // Each head's halves rotate in NEOX pairs: a head of a multiple of 4.
  if (auxiliary || !SpatialElements(shape) || shape.images != 1 || shape.channels % heads != 0 ||
      (shape.channels / heads) % 4 != 0 || shape.width > 65536 || shape.height > 65536 ||
      shape.width * shape.height > std::uint64_t{INT32_MAX})
    return std::unexpected("an axial rotation's heads or grid do not fit its value");
  return shape;
}

// 0, 1, ..., n - 1 in F32 (exact below 2^24): doubled by concatenating
// itself shifted, then the first n (no iota in a stateless graph).
ir::TensorId IotaF32(ir::Builder& b, std::uint64_t n) {
  auto t = b.Fill(ir::ShapeOf({1}), 0.0F);
  std::uint64_t length = 1;
  while (length < n) {
    t = b.Concat(t, b.Scale(t, 1.0F, static_cast<float>(length)), 0);
    length *= 2;
  }
  return t;
}
// The grid's positions along one axis, I32 [w · h] in raster order (x
// fastest): `x` the column's, else the row's.
ir::TensorId GridPositions(ir::Builder& b, ir::TensorId iota, std::uint64_t w, std::uint64_t h,
                           bool x) {
  const std::uint64_t n = x ? w : h;
  const auto first = b.Cont(b.View(iota, ir::ShapeOf({n}), {4, n * 4, n * 4, n * 4}, 0));
  const auto line = b.Reshape(first, x ? ir::ShapeOf({w, 1}) : ir::ShapeOf({1, h}));
  const auto grid = b.Repeat(line, ir::ShapeOf({w, h}));
  return b.Convert(b.Reshape(grid, ir::ShapeOf({w * h})), format::Encoding::kI32);
}

// The value's planes [w, h, heads · d] as [d, heads, w · h] (kRope's
// layout), each head's first d / 2 rotated NEOX by its patch's column and
// its last d / 2 by its row, then its planes again.
std::expected<SpatialValue, std::string> RopeEmit(SpatialFragment& f) {
  auto shape = RopeShape(f.instance, f.shape, std::nullopt);
  if (!shape || !f.weights.empty() || f.auxiliary || f.carry)
    return std::unexpected("an axial rotation's operands differ");
  auto& b = f.builder;
  const std::uint64_t w = shape->width, h = shape->height, n = w * h;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const std::uint64_t d = shape->channels / heads;
  const auto iota = IotaF32(b, std::max(w, h));
  const auto px = GridPositions(b, iota, w, h, true);
  const auto py = GridPositions(b, iota, w, h, false);
  auto x = b.Cont(b.Permute(b.Reshape(b.Cont(f.input), ir::ShapeOf({n, d, heads})), {2, 0, 1, 3}));
  const auto base = static_cast<float>(f.instance.params.Real("base"));
  const auto half = static_cast<std::uint32_t>(d / 2);
  x = b.Rope(x, px, {}, {.mode = ir::RopeMode::kNeox, .dims = half, .offset = 0, .base = base});
  x = b.Rope(x, py, {}, {.mode = ir::RopeMode::kNeox, .dims = half, .offset = half, .base = base});
  const auto planes = b.Cont(b.Permute(x, {1, 2, 0, 3}));
  return SpatialValue{b.Reshape(planes, ir::ShapeOf({w, h, shape->channels, 1})), *shape};
}
// GGML's angle (op.h kRope: each step rounded to F32), the rotation in
// double.
std::expected<void, std::string> RopeReference(SpatialRefIO& io) {
  auto shape = RopeShape(io.instance, io.shape, io.auxiliary_shape);
  if (!shape || io.input.size() != *SpatialElements(io.shape) || !io.kernel.empty() ||
      !io.bias.empty() || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("an axial rotation reference's operands differ");
  const std::uint64_t w = shape->width, n = w * shape->height;
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const std::uint64_t d = shape->channels / heads, dims = d / 2, pairs = dims / 2;
  const auto base = static_cast<float>(io.instance.params.Real("base"));
  const float step = std::pow(base, -2.0F / static_cast<float>(dims));
  io.output.assign(io.input.begin(), io.input.end());
  for (std::uint64_t t = 0; t < n; ++t)
    for (std::uint64_t head = 0; head < heads; ++head)
      for (std::uint64_t axis = 0; axis < 2; ++axis) {
        const auto p = static_cast<float>(axis == 0 ? t % w : t / w);
        // GGML's rope multiplies theta by the step pair after pair in F32.
        float theta = p;
        for (std::uint64_t i = 0; i < pairs; ++i, theta *= step) {
          const double c = std::cos(static_cast<double>(theta));
          const double s = std::sin(static_cast<double>(theta));
          const auto a = t + n * (head * d + axis * dims + i);
          const auto bb = t + n * (head * d + axis * dims + i + pairs);
          const double x0 = io.input[a], x1 = io.input[bb];
          io.output[a] = x0 * c - x1 * s;
          io.output[bb] = x0 * s + x1 * c;
        }
      }
  return {};
}
// Cont, reshape, permute, cont, two rotations, permute, cont, reshape (9);
// the iota (1 + 2 · 16 at most) and each axis's view, cont, reshape,
// repeat, reshape and convert (12): 54.
const SpatialOps kRope{RopeShape, RopeEmit, RopeReference, 54};

// ---------------------------------------------------------------- glu.spatial

// gelu_quick: x · sigmoid(1.702 x) (GGML's GELU_QUICK, ggml_geglu_quick's
// gate; HF's quick_gelu), composed of the primitives.
constexpr std::array<std::string_view, 4> kGluActivations{"gelu_tanh", "gelu_erf", "silu",
                                                          "gelu_quick"};
constexpr float kGeluQuickCoefficient = 1.702F;
bool GeluQuick(const Instance& in) { return in.params.Name("activation") == "gelu_quick"; }
constexpr std::array kGluParams{
    ParamSpec{.name = "activation", .type = ParamType::kName, .choices = kGluActivations}};

std::expected<SpatialShape, std::string> GluShape(const Instance&, SpatialShape shape,
                                                  std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape) || !auxiliary || *auxiliary != shape)
    return std::unexpected("a gated activation's gate and up values differ");
  return shape;
}
ir::GluKind GluKindOf(const Instance& in) {
  const auto a = in.params.Name("activation");
  return a == "gelu_tanh"  ? ir::GluKind::kGeGluTanh
         : a == "gelu_erf" ? ir::GluKind::kGeGluErf
                           : ir::GluKind::kSwiGlu;
}
std::expected<SpatialValue, std::string> GluEmit(SpatialFragment& f) {
  auto shape =
      GluShape(f.instance, f.shape, f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!shape || !f.weights.empty() || f.carry)
    return std::unexpected("a gated activation's operands differ");
  auto& b = f.builder;
  const auto gate = b.Cont(f.input), up = b.Cont(f.auxiliary->tensor);
  if (GeluQuick(f.instance)) {
    const auto sigmoid = b.Unary(b.Scale(gate, kGeluQuickCoefficient), ir::UnaryFn::kSigmoid);
    return SpatialValue{b.Mul(b.Mul(gate, sigmoid), up), *shape};
  }
  return SpatialValue{b.Glu(gate, up, {.kind = GluKindOf(f.instance)}), *shape};
}
std::expected<void, std::string> GluReference(SpatialRefIO& io) {
  auto shape = GluShape(io.instance, io.shape, io.auxiliary_shape);
  if (!shape || io.input.size() != *SpatialElements(io.shape) ||
      io.auxiliary.size() != io.input.size() || !io.kernel.empty() || !io.bias.empty() ||
      !io.carry.empty())
    return std::unexpected("a gated activation reference's operands differ");
  const auto kind = GluKindOf(io.instance);
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const double g = io.input[i];
    double a = 0;
    if (GeluQuick(io.instance))
      a = g / (1 + std::exp(-double{kGeluQuickCoefficient} * g));
    else if (kind == ir::GluKind::kGeGluTanh)
      a = 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
    else if (kind == ir::GluKind::kGeGluErf)
      a = 0.5 * g * (1 + std::erf(g / std::numbers::sqrt2));
    else
      a = g / (1 + std::exp(-g));
    io.output[i] = a * io.auxiliary[i];
  }
  return {};
}
const SpatialOps kGlu{GluShape, GluEmit, GluReference, 6};

// -------------------------------------------------------- standardize.channel

constexpr std::array kStandardizeParams{
    ParamSpec{.name = "channels", .type = ParamType::kInt, .least = 1, .most = 65536}};
constexpr std::array kStandardizeRoles{WeightRole{.name = "shift", .encodings = kNormEncodings},
                                       WeightRole{.name = "scale", .encodings = kNormEncodings}};

std::expected<std::vector<RoleShape>, std::string> StandardizeRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a standardization requires a layer");
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  return std::vector<RoleShape>{Role(0, {c}), Role(1, {c})};
}
std::expected<SpatialShape, std::string> StandardizeShape(const Instance& in, SpatialShape shape,
                                                          std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(shape) ||
      shape.channels != static_cast<std::uint64_t>(in.params.Int("channels")))
    return std::unexpected("a standardization's channels are not the value's");
  return shape;
}
std::expected<SpatialValue, std::string> StandardizeEmit(SpatialFragment& f) {
  auto shape = StandardizeShape(f.instance, f.shape, std::nullopt);
  if (!shape || f.weights.size() != 2 || f.auxiliary || f.carry)
    return std::unexpected("a standardization's operands differ");
  auto& b = f.builder;
  const auto per_channel = ir::ShapeOf({1, 1, shape->channels, 1});
  const auto shift = b.Reshape(NormScale(b, f.weights[0]), per_channel);
  const auto scale = b.Reshape(NormScale(b, f.weights[1]), per_channel);
  return SpatialValue{b.Mul(b.Sub(b.Cont(f.input), shift), scale), *shape};
}
std::expected<void, std::string> StandardizeReference(SpatialRefIO& io) {
  auto shape = StandardizeShape(io.instance, io.shape, io.auxiliary_shape);
  if (!shape || io.input.size() != *SpatialElements(io.shape) || !io.auxiliary.empty() ||
      !io.carry.empty())
    return std::unexpected("a standardization reference's operands differ");
  // The weights by role (shift, scale): bound ones (io.weights, by their
  // bindings), or the two roles in role order as kernel and bias.
  std::vector<std::vector<float>> w;
  if (!io.weights.empty()) {
    auto bound = PrepareSpatialReference(io);
    if (!bound) return std::unexpected(bound.error());
    w = std::move(bound->weights);
  } else {
    w = {{io.kernel.begin(), io.kernel.end()}, {io.bias.begin(), io.bias.end()}};
  }
  if (w.size() != 2 || w[0].size() != shape->channels || w[1].size() != shape->channels)
    return std::unexpected("a standardization reference's weights differ");
  const std::uint64_t plane = shape->width * shape->height;
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const auto c = (i / plane) % shape->channels;
    io.output[i] = (io.input[i] - w[0][c]) * w[1][c];
  }
  return {};
}
// Cont, two (convert, reshape), sub, mul.
const SpatialOps kStandardize{StandardizeShape, StandardizeEmit, StandardizeReference, 7};

}  // namespace

const ComponentDef& RopeSpatial() {
  static const ComponentDef def{
      .kind = "rope.spatial", .params = kRopeParams, .shapes = NoRoles, .spatial = &kRope};
  return def;
}
const ComponentDef& GluSpatial() {
  static const ComponentDef def{
      .kind = "glu.spatial", .params = kGluParams, .shapes = NoRoles, .spatial = &kGlu};
  return def;
}
const ComponentDef& StandardizeChannel() {
  static const ComponentDef def{.kind = "standardize.channel",
                                .params = kStandardizeParams,
                                .roles = kStandardizeRoles,
                                .shapes = StandardizeRoles,
                                .spatial = &kStandardize};
  return def;
}

const ComponentDef& ImageInput() {
  static const ComponentDef def{
      .kind = "image.input", .params = kInputParams, .shapes = NoRoles, .spatial = &kInput};
  return def;
}
const ComponentDef& EmbeddingPosition() {
  static const ComponentDef def{.kind = "embedding.position",
                                .params = kPositionParams,
                                .roles = kPositionRoles,
                                .shapes = PositionRoles,
                                .spatial = &kPosition,
                                .emit = PositionEmit,
                                .reference = PositionReference};
  return def;
}
const ComponentDef& PoolAverage() {
  static const ComponentDef def{
      .kind = "pool.average", .params = kPoolParams, .shapes = NoRoles, .spatial = &kPool};
  return def;
}

}  // namespace llmp::components::defs
