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

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "components/defs.h"
#include "components/spatial.h"
#include "components/spatial_stream.h"

namespace llmp::components::defs {
namespace {

std::expected<std::vector<RoleShape>, std::string> NoRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("vision blocks require a layer");
  return std::vector<RoleShape>{};
}

// ---------------------------------------------------------------- image.input

constexpr std::array<std::string_view, 3> kFilters{"bilinear", "bicubic", "lanczos"};
constexpr std::array<std::string_view, 3> kPads{"none", "ceil", "nearest"};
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
};
constexpr std::array<std::string_view, 3> kMean{"mean_r", "mean_g", "mean_b"};
constexpr std::array<std::string_view, 3> kStd{"std_r", "std_g", "std_b"};

// The input is the image's pixels as rows, F32 [1, width * height, 3]
// (the same bytes as its planes [width, height, 3]: a request's typed
// input is rows); the output is its planes.
std::expected<SpatialShape, std::string> InputShape(const Instance& in, SpatialShape shape,
                                                    std::optional<SpatialShape> auxiliary) {
  const auto w = static_cast<std::uint64_t>(in.params.Int("width"));
  const auto h = static_cast<std::uint64_t>(in.params.Int("height"));
  if (auxiliary || !SpatialElements(shape) || shape != SpatialShape{1, w * h, 3, 1})
    return std::unexpected("an image input is one RGB image's pixels, F32 [1, width * height, 3]");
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
};
constexpr std::array kPositionRoles{WeightRole{.name = "table", .encodings = kNormEncodings}};

std::expected<std::vector<RoleShape>, std::string> PositionRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("a position table requires a layer");
  return std::vector<RoleShape>{Role(0, {static_cast<std::uint64_t>(in.params.Int("channels")),
                                         static_cast<std::uint64_t>(in.params.Int("positions"))})};
}
std::expected<FragmentOut, std::string> PositionEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto& x = f.b.tensor(f.stream);
  if (!f.stream.valid() ||
      x.ne(0) != static_cast<std::uint64_t>(f.instance.params.Int("channels")) ||
      x.ne(1) != static_cast<std::uint64_t>(f.instance.params.Int("positions")) || x.ne(2) != 1 ||
      x.ne(3) != 1)
    return std::unexpected("a position table's rows are not the stream's");
  return FragmentOut{.stream = f.b.Add(f.stream, NormScale(f.b, f.Weight(0)))};
}
std::expected<void, std::string> PositionReference(RefIO& io) {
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
  if (auxiliary || !SpatialElements(shape) ||
      shape.channels != static_cast<std::uint64_t>(in.params.Int("channels")) ||
      shape.width * shape.height * shape.images !=
          static_cast<std::uint64_t>(in.params.Int("positions")))
    return std::unexpected("a position table's geometry is not the value's");
  return shape;
}
const SpatialOps kPosition{.infer_shape = PositionShape,
                           .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows>,
                           .reference = RunSpatialStreamReference<>,
                           .max_nodes = 10};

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

}  // namespace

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
