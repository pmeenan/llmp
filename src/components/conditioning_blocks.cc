// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

#include "components/defs.h"
#include "components/spatial.h"
#include "components/spatial_stream.h"

namespace llmp::components::defs {
namespace {
// hardtanh (Qwen-Image's VAE output, an audio codec's clamp to [-1, 1]),
// silu, relu (Gemma 4's audio subsampling, slice P4) and gelu_erf (a codec's
// ConvNeXt blocks, nn.GELU(), slice P6a-1).
constexpr std::array<std::string_view, 11> kElementwiseActivations{
    "hardtanh", "silu",    "relu",       "relu2", "gelu_erf", "gelu_tanh",
    "tanh",     "sigmoid", "leaky_relu", "exp",   "sin"};
constexpr std::array kElementwiseActivationParams{
    ParamSpec{.name = "activation", .type = ParamType::kName, .choices = kElementwiseActivations},
    ParamSpec{.name = "negative_slope",
              .type = ParamType::kReal,
              .required = false,
              .least = -10.0,
              .most = 10.0,
              .fallback = 0.01}};
std::expected<SpatialShape, std::string> ActivationElementwiseShape(
    const Instance& in, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(shape) ||
      !std::ranges::contains(kElementwiseActivations, in.params.Name("activation")))
    return std::unexpected("elementwise activation parameters or geometry are invalid");
  return shape;
}
std::expected<SpatialValue, std::string> ActivationElementwiseEmit(SpatialFragment& f) {
  auto out = ActivationElementwiseShape(
      f.instance, f.shape, f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || f.carry)
    return std::unexpected("elementwise activation operands differ");
  const auto activation = f.instance.params.Name("activation");
  ir::TensorId value;
  if (activation == "hardtanh") {
    value = f.builder.Clamp(f.input, -1.0F, 1.0F);
  } else if (activation == "relu") {
    value = f.builder.Unary(f.input, ir::UnaryFn::kRelu);
  } else if (activation == "relu2") {
    const auto r = f.builder.Unary(f.input, ir::UnaryFn::kRelu);
    value = f.builder.Mul(r, r);
  } else if (activation == "gelu_erf") {
    value = f.builder.Unary(f.input, ir::UnaryFn::kGeluErf);
  } else if (activation == "gelu_tanh") {
    value = f.builder.Unary(f.input, ir::UnaryFn::kGeluTanh);
  } else if (activation == "tanh") {
    value = f.builder.Unary(f.input, ir::UnaryFn::kTanh);
  } else if (activation == "sigmoid") {
    value = f.builder.Unary(f.input, ir::UnaryFn::kSigmoid);
  } else if (activation == "leaky_relu") {
    const auto slope = static_cast<float>(f.instance.params.Real("negative_slope"));
    const auto pos = f.builder.Unary(f.input, ir::UnaryFn::kRelu);
    const auto neg = f.builder.Sub(f.input, pos);
    value = f.builder.Add(pos, f.builder.Scale(neg, slope));
  } else if (activation == "exp") {
    value = f.builder.Unary(f.input, ir::UnaryFn::kExp);
  } else if (activation == "sin") {
    value = f.builder.Unary(f.input, ir::UnaryFn::kSin);
  } else {
    value = f.builder.Unary(f.input, ir::UnaryFn::kSilu);
  }
  return SpatialValue{value, *out};
}
std::expected<void, std::string> ActivationElementwiseReference(SpatialRefIO& io) {
  auto out = ActivationElementwiseShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !elems || io.input.size() != *elems || !io.auxiliary.empty() || !io.kernel.empty() ||
      !io.bias.empty() || !io.carry.empty())
    return std::unexpected("elementwise activation reference operands differ");
  io.output.resize(io.input.size());
  const auto activation = io.instance.params.Name("activation");
  const double slope = io.instance.params.Real("negative_slope");
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const auto x = static_cast<float>(io.input[i]);
    if (activation == "hardtanh") {
      io.output[i] = std::clamp(x, -1.0F, 1.0F);
    } else if (activation == "relu") {
      io.output[i] = std::max(x, 0.0F);
    } else if (activation == "relu2") {
      const double r = std::max(static_cast<double>(x), 0.0);
      io.output[i] = r * r;
    } else if (activation == "gelu_erf") {
      io.output[i] = static_cast<float>(0.5 * x * (1.0 + std::erf(x / std::numbers::sqrt2)));
    } else if (activation == "gelu_tanh") {
      constexpr double kSqrt2OverPi = 0.7978845608028654;
      const auto xd = static_cast<double>(x);
      io.output[i] = 0.5 * xd * (1.0 + std::tanh(kSqrt2OverPi * (xd + (0.044715 * xd * xd * xd))));
    } else if (activation == "tanh") {
      io.output[i] = std::tanh(x);
    } else if (activation == "sigmoid") {
      io.output[i] = 1.0F / (1.0F + std::exp(-x));
    } else if (activation == "leaky_relu") {
      io.output[i] = x >= 0.0F ? static_cast<double>(x) : slope * static_cast<double>(x);
    } else if (activation == "exp") {
      io.output[i] = std::exp(static_cast<double>(x));
    } else if (activation == "sin") {
      io.output[i] = std::sin(static_cast<double>(x));
    } else {
      io.output[i] = static_cast<float>(x / (1.0F + std::exp(-x)));
    }
  }
  return {};
}
const SpatialOps kActivationElementwise{ActivationElementwiseShape, ActivationElementwiseEmit,
                                        ActivationElementwiseReference, 6};

std::optional<std::uint64_t> Count(SpatialShape s) { return SpatialElements(s); }
std::expected<std::vector<RoleShape>, std::string> NoRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("conditioning fragments require a layer");
  return std::vector<RoleShape>{};
}
constexpr std::array kSelectParams{
    ParamSpec{.name = "quarter", .type = ParamType::kInt, .least = 0, .most = 15},
    ParamSpec{.name = "prefix_rows", .type = ParamType::kInt, .least = 0, .most = 4294967295.0},
    ParamSpec{.name = "quarters",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 16,
              .fallback = 4}};
std::expected<FragmentOut, std::string> SelectTokenEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto aux = f.carry.valid() ? f.carry : f.Side("conditioning");
  if (!f.stream.valid() || !aux.valid() ||
      f.b.tensor(f.stream).format.encoding != format::Encoding::kF32 ||
      f.b.tensor(aux).format.encoding != format::Encoding::kF32 ||
      f.b.tensor(f.stream).segment != f.b.tensor(aux).segment)
    return std::unexpected("conditioning row operands");
  const auto& x = f.b.tensor(f.stream);
  const auto& a = f.b.tensor(aux);
  const bool spatial = f.spatial_layout || f.b.tensor(f.stream).shape().rank > 2;
  const auto c = spatial ? x.ne(2) : x.ne(0);
  const auto rows = x.ne(1);
  const auto quarters = static_cast<std::uint64_t>(f.instance.params.Int("quarters"));
  const auto prefix = static_cast<std::uint64_t>(f.instance.params.Int("prefix_rows"));
  const auto quarter = static_cast<std::uint64_t>(f.instance.params.Int("quarter"));
  const auto auxiliary_elements = a.ne(0) * a.ne(1);
  std::uint64_t selected_rows = (auxiliary_elements == quarters * c) ? 1U : 2U;
  if (spatial) {
    selected_rows = a.ne(1);
  }
  // A spatial stream of several images: each image's rows (ne(1)) select.
  const auto images = spatial ? x.ne(3) : 1;
  if ((spatial && (x.ne(0) != 1 || images == 0 || a.ne(0) != 1 || (a.ne(1) != 1 && a.ne(1) != 2) ||
                   a.ne(2) != quarters * c || a.ne(3) != 1)) ||
      (!spatial && (x.shape().rank > 2 || (auxiliary_elements != quarters * c &&
                                           auxiliary_elements < 2 * quarters * c))) ||
      prefix > rows || quarter >= quarters)
    return std::unexpected("conditioning row selection geometry differs");
  const auto channel_stride = 4 * selected_rows;
  const std::array<std::uint64_t, 4> stride{4, channel_stride, channel_stride * c,
                                            channel_stride * c};
  const auto select = [&](std::uint64_t row, std::uint64_t count) {
    auto v = f.b.View(aux, ir::ShapeOf({1, c}), stride, ((selected_rows * quarter * c) + row) * 4);
    return f.b.Repeat(f.b.Cont(v), ir::ShapeOf({count, c}));
  };
  const auto values = [&] {
    if (selected_rows == 1 || prefix == 0) return select(0, rows);
    if (prefix == rows) return select(1, rows);
    return f.b.Concat(select(1, prefix), select(0, rows - prefix), 0);
  }();
  if (spatial && images > 1)
    return FragmentOut{.stream = f.b.Reshape(f.b.Repeat(values, ir::ShapeOf({rows, c, images})),
                                             ir::ShapeOf({1, rows, c, images}))};
  return FragmentOut{.stream = spatial ? f.b.Reshape(values, ir::ShapeOf({1, rows, c, 1}))
                                       : f.b.Cont(f.b.Transpose(values))};
}
std::expected<void, std::string> SelectTokenReference(RefIO& io) {
  const auto& in = *io.instance;
  const auto& aux = !io.carry.empty() ? io.carry : io.side;
  const auto rows = static_cast<std::uint64_t>(io.rows());
  const auto quarters = static_cast<std::uint64_t>(in.params.Int("quarters"));
  const auto prefix = static_cast<std::uint64_t>(in.params.Int("prefix_rows"));
  const auto quarter = static_cast<std::uint64_t>(in.params.Int("quarter"));
  if (rows == 0 || io.stream.empty() || io.stream.size() % rows != 0 || !io.weights.empty() ||
      prefix > rows || quarter >= quarters)
    return std::unexpected("conditioning row reference extents");
  const auto c = io.stream.size() / rows;
  const auto selected_rows = aux.size() == quarters * c ? 1U : 2U;
  if (aux.size() != selected_rows * quarters * c)
    return std::unexpected("conditioning row reference extents");
  for (std::uint64_t row = 0; row < rows; ++row)
    for (std::uint64_t channel = 0; channel < c; ++channel)
      io.stream[(row * c) + channel] =
          selected_rows == 1 ? aux[(quarter * c) + channel]
                             : aux[(2 * ((quarter * c) + channel)) + (row < prefix ? 1U : 0U)];
  return {};
}
constexpr std::array kConcatParams{ParamSpec{.name = "axis",
                                             .type = ParamType::kInt,
                                             .required = false,
                                             .least = 1,
                                             .most = 2,
                                             .fallback = 2}};
std::expected<FragmentOut, std::string> ConcatTokenEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto aux = f.carry.valid() ? f.carry : f.Side("other");
  const bool spatial = f.spatial_layout || f.b.tensor(f.stream).shape().rank > 2;
  if (!f.stream.valid() || !aux.valid() ||
      f.b.tensor(f.stream).format.encoding != format::Encoding::kF32 ||
      f.b.tensor(aux).format.encoding != format::Encoding::kF32 ||
      f.b.tensor(f.stream).segment != f.b.tensor(aux).segment)
    return std::unexpected("channel concatenation operands");
  const auto& x = f.b.tensor(f.stream);
  const auto& a = f.b.tensor(aux);
  const auto axis = f.instance.params.Int("axis");
  if (spatial) {
    if (x.ne(0) != a.ne(0) || (x.ne(3) != a.ne(3) && x.ne(3) != 1 && a.ne(3) != 1) ||
        (axis == 1 && x.ne(2) != a.ne(2)) || (axis == 2 && x.ne(1) != a.ne(1)))
      return std::unexpected("spatial concatenation geometry differs");
    ir::TensorId lhs = f.stream;
    ir::TensorId rhs = aux;
    const auto out_images = std::max(x.ne(3), a.ne(3));
    if (x.ne(3) != out_images) {
      lhs = f.b.Repeat(lhs, ir::ShapeOf({x.ne(0), x.ne(1), x.ne(2), out_images}));
    }
    if (a.ne(3) != out_images) {
      rhs = f.b.Repeat(rhs, ir::ShapeOf({a.ne(0), a.ne(1), a.ne(2), out_images}));
    }
    return FragmentOut{.stream = f.b.Concat(lhs, rhs, static_cast<std::uint8_t>(axis))};
  }
  if (x.ne(2) != 1 || x.ne(3) != 1 || a.ne(2) != 1 || a.ne(3) != 1)
    return std::unexpected("token concatenation geometry differs");
  const std::uint8_t token_axis = axis == 1 ? 1U : 0U;
  if ((token_axis == 0 && x.ne(1) != a.ne(1)) || (token_axis == 1 && x.ne(0) != a.ne(0)))
    return std::unexpected("token concatenation geometry differs");
  return FragmentOut{.stream = f.b.Concat(f.stream, aux, token_axis)};
}
std::expected<void, std::string> ConcatTokenReference(RefIO& io) {
  const auto& aux = !io.carry.empty() ? io.carry : io.side;
  const auto rows = static_cast<std::size_t>(io.rows());
  if (rows == 0 || io.stream.empty() || aux.empty() || !io.weights.empty())
    return std::unexpected("channel concatenation reference extents");
  if (io.instance->params.Int("axis") == 1) {
    if (io.stream.size() % rows != 0) return std::unexpected("row concatenation reference extents");
    const auto width = io.stream.size() / rows;
    if (aux.size() % width != 0) return std::unexpected("row concatenation reference extents");
    io.stream.insert(io.stream.end(), aux.begin(), aux.end());
    return {};
  }
  if (io.stream.size() % rows != 0 || aux.size() % rows != 0)
    return std::unexpected("channel concatenation reference extents");
  const auto a = io.stream.size() / rows;
  const auto b = aux.size() / rows;
  std::vector<double> out(io.stream.size() + aux.size());
  for (std::size_t r = 0; r < rows; ++r) {
    std::ranges::copy(std::span(io.stream).subspan(r * a, a),
                      out.begin() + static_cast<std::ptrdiff_t>(r * (a + b)));
    std::ranges::copy(std::span(aux).subspan(r * b, b),
                      out.begin() + static_cast<std::ptrdiff_t>((r * (a + b)) + a));
  }
  io.stream = std::move(out);
  return {};
}
constexpr std::array kSliceParams{
    ParamSpec{.name = "start", .type = ParamType::kInt, .least = 0, .most = 4294967295.0},
    // 0 (when blocks == 0): slice from `start` to the end of the axis (in_rows - start).
    ParamSpec{.name = "rows",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4294967295.0,
              .fallback = 0},
    ParamSpec{.name = "input_rows",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4294967295.0,
              .fallback = 0},
    // > 0: `start` and `rows` count blocks of the input's rows / `blocks`
    // (mask.causal's blocks: a step of every sequence).
    ParamSpec{.name = "blocks",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    // Spatial axis to slice: 1 = rows (height, default), 2 = channels.
    ParamSpec{.name = "axis",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 2,
              .fallback = 1}};
// The slice's first row and rows of `in_rows`, nullopt where the blocks do
// not divide them or a dynamic tail slice has no remaining rows.
std::optional<std::pair<std::uint64_t, std::uint64_t>> SliceRows(const Instance& in,
                                                                 std::uint64_t in_rows) {
  const auto start = static_cast<std::uint64_t>(in.params.Int("start"));
  const auto rows = static_cast<std::uint64_t>(in.params.Int("rows"));
  const auto blocks = static_cast<std::uint64_t>(in.params.Int("blocks"));
  if (blocks == 0) {
    if (rows == 0) {
      if (start >= in_rows) return std::nullopt;
      return std::pair{start, in_rows - start};
    }
    return std::pair{start, rows};
  }
  if (rows == 0 || in_rows % blocks != 0) return std::nullopt;
  const std::uint64_t per = in_rows / blocks;
  return std::pair{start * per, rows * per};
}
std::expected<FragmentOut, std::string> SliceTokenEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  if (!f.stream.valid()) return std::unexpected("spatial row slice operands");
  const bool spatial = f.spatial_layout || f.b.tensor(f.stream).shape().rank > 2;
  const auto& x = f.b.tensor(f.stream);
  const auto axis = f.instance.params.Int("axis");
  if (axis == 2) {
    if (!spatial) return std::unexpected("channel slice requires spatial layout");
    const auto in_ch = x.ne(2);
    const auto sliced = SliceRows(f.instance, in_ch);
    if (!sliced) return std::unexpected("spatial channel slice blocks do not divide its input");
    const auto [start, count] = *sliced;
    if (start >= in_ch || count > in_ch - start ||
        (f.instance.params.Int("input_rows") != 0 &&
         std::cmp_not_equal(f.instance.params.Int("input_rows"), in_ch)))
      return std::unexpected("spatial channel slice lies outside its input");
    const auto plane_bytes = 4 * x.ne(0) * x.ne(1);
    const auto view =
        f.b.View(f.stream, ir::ShapeOf({x.ne(0), x.ne(1), count, x.ne(3)}),
                 {4, 4 * x.ne(0), plane_bytes, plane_bytes * in_ch}, start * plane_bytes);
    return FragmentOut{.stream = f.b.Cont(view)};
  }
  const auto in_rows = x.ne(1);
  const auto sliced = SliceRows(f.instance, in_rows);
  if (!sliced) return std::unexpected("spatial row slice blocks do not divide its input");
  const auto [start, rows] = *sliced;
  if (start >= in_rows || rows > in_rows - start ||
      (f.instance.params.Int("input_rows") != 0 &&
       std::cmp_not_equal(f.instance.params.Int("input_rows"), in_rows)))
    return std::unexpected("spatial row slice lies outside its input");
  if (spatial) {
    const auto view =
        f.b.View(f.stream, ir::ShapeOf({x.ne(0), rows, x.ne(2), x.ne(3)}),
                 {4, 4 * x.ne(0), 4 * x.ne(0) * x.ne(1), 4 * x.ne(0) * x.ne(1) * x.ne(2)},
                 start * x.ne(0) * 4);
    return FragmentOut{.stream = f.b.Cont(view)};
  }
  const auto view =
      f.b.View(f.stream, ir::ShapeOf({x.ne(0), rows}),
               {4, 4 * x.ne(0), 4 * x.ne(0) * in_rows, 4 * x.ne(0) * in_rows}, start * x.ne(0) * 4);
  return FragmentOut{.stream = f.b.Cont(view)};
}
std::expected<void, std::string> SliceTokenReference(RefIO& io) {
  const auto& in = *io.instance;
  const auto in_rows = static_cast<std::uint64_t>(io.rows());
  const auto sliced = SliceRows(in, in_rows);
  if (!sliced) return std::unexpected("spatial row slice reference blocks");
  const auto [start, rows] = *sliced;
  if (in_rows == 0 || io.stream.empty() || io.stream.size() % in_rows != 0 || !io.weights.empty() ||
      start >= in_rows || rows > in_rows - start ||
      (in.params.Int("input_rows") != 0 &&
       std::cmp_not_equal(in.params.Int("input_rows"), in_rows)))
    return std::unexpected("spatial row slice reference extents");
  const auto width = io.stream.size() / in_rows;
  std::vector<double> out(static_cast<std::size_t>(width * rows));
  std::ranges::copy(std::span(io.stream).subspan(static_cast<std::size_t>(start * width),
                                                 static_cast<std::size_t>(rows * width)),
                    out.begin());
  io.stream = std::move(out);
  return {};
}
std::expected<FragmentOut, std::string> ScaledTokenEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto scale = f.Side("scale").valid() ? f.Side("scale") : f.carry2;
  if (!f.stream.valid() || !f.carry.valid() || !scale.valid() ||
      f.b.tensor(f.stream).format != f.b.tensor(f.carry).format ||
      f.b.tensor(f.stream).segment != f.b.tensor(f.carry).segment ||
      f.b.tensor(scale).format.encoding != format::Encoding::kF32 ||
      f.b.tensor(scale).segment != f.b.tensor(f.stream).segment)
    return std::unexpected("scaled residual requires its complete original carry");
  return FragmentOut{.stream = f.b.Add(f.carry, f.b.Mul(f.stream, scale))};
}
std::expected<void, std::string> ScaledTokenReference(RefIO& io) {
  const auto& scale = !io.side.empty() ? io.side : io.carry2;
  if (io.stream.empty() || io.carry.size() != io.stream.size() ||
      (scale.size() != 1 && scale.size() != io.rows()) || !io.weights.empty())
    return std::unexpected("scaled residual reference operands differ");
  const auto width = io.stream.size() / std::max<std::size_t>(1, io.rows());
  for (std::size_t i = 0; i < io.stream.size(); ++i)
    io.stream[i] = io.carry[i] + ((scale.size() == 1 ? scale[0] : scale[i / width]) * io.stream[i]);
  return {};
}
// Explicit (width, height), or both 0 with an auxiliary shape-template input
// whose (width, height) are copied dynamically (e.g. restoring a 2-D patch
// grid after a sequence-flattened prefix-token ViT stage).
constexpr std::array kReshapeParams{
    ParamSpec{.name = "width",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4294967295.0,
              .fallback = 0},
    ParamSpec{.name = "height",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4294967295.0,
              .fallback = 0},
    ParamSpec{.name = "interleave_groups",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 64,
              .fallback = 0},
    ParamSpec{
        .name = "unpack_temporal", .type = ParamType::kBool, .required = false, .fallback = false}};
std::expected<SpatialShape, std::string> ReshapeShape(const Instance& in, SpatialShape x,
                                                      std::optional<SpatialShape> auxiliary) {
  auto w = static_cast<std::uint64_t>(in.params.Int("width"));
  auto h = static_cast<std::uint64_t>(in.params.Int("height"));
  const auto groups = static_cast<std::uint64_t>(in.params.Int("interleave_groups"));
  const bool unpack_t = in.params.Flag("unpack_temporal");
  std::uint64_t images = x.images;
  if (unpack_t) {
    if (auxiliary || groups != 0 || w == 0 || h == 0 || x.width != 1 || x.images != 1 ||
        w > UINT64_MAX / h || x.height % (w * h) != 0)
      return std::unexpected(
          "temporal unpack reshape requires [1, T*H*W, C, 1] and positive width/height");
    images = x.height / (w * h);
  } else if (groups > 0) {
    if (auxiliary || w != 0 || h != 0 || x.channels % groups != 0)
      return std::unexpected(
          "interleaved spatial reshape requires zero width/height and channels divisible by "
          "groups");
    w = x.width;
    h = x.height;
  } else if (w == 0 && h == 0) {
    if (!auxiliary || !Count(*auxiliary) || auxiliary->images != x.images)
      return std::unexpected("dynamic spatial reshape requires a matching auxiliary shape");
    w = auxiliary->width;
    h = auxiliary->height;
  } else if (auxiliary || w == 0 || h == 0) {
    return std::unexpected(
        "spatial reshape must specify positive width and height without auxiliary");
  }
  const SpatialShape out{w, h, x.channels, images};
  const auto x_elems = Count(x);
  const auto out_elems = Count(out);
  if (!x_elems || !out_elems || *x_elems != *out_elems)
    return std::unexpected("spatial reshape must retain complete typed storage");
  return out;
}
std::expected<SpatialValue, std::string> ReshapeEmit(SpatialFragment& f) {
  auto out = ReshapeShape(f.instance, f.shape,
                          f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || f.carry)
    return std::unexpected("spatial reshape operands differ");
  if (f.instance.params.Flag("unpack_temporal") && out->images > 1) {
    const auto hw = out->width * out->height;
    const auto split = f.builder.Reshape(f.builder.Cont(f.input),
                                         ir::ShapeOf({hw, out->images, out->channels, 1}));
    const auto permuted = f.builder.Cont(f.builder.Permute(split, {0, 3, 2, 1}));
    return SpatialValue{f.builder.Reshape(permuted, ir::ShapeOf({out->width, out->height,
                                                                 out->channels, out->images})),
                        *out};
  }
  const auto groups = static_cast<std::uint64_t>(f.instance.params.Int("interleave_groups"));
  if (groups > 1) {
    const auto pixels = out->width * out->height;
    const auto per_group = out->channels / groups;
    const auto split = f.builder.Reshape(f.builder.Cont(f.input),
                                         ir::ShapeOf({pixels, per_group, groups, out->images}));
    const auto interleaved = f.builder.Cont(f.builder.Permute(split, {0, 2, 1, 3}));
    return SpatialValue{f.builder.Reshape(interleaved, ir::ShapeOf({out->width, out->height,
                                                                    out->channels, out->images})),
                        *out};
  }
  return SpatialValue{f.builder.Reshape(f.input, ir::ShapeOf({out->width, out->height,
                                                              out->channels, out->images})),
                      *out};
}
std::expected<void, std::string> ReshapeReference(SpatialRefIO& io) {
  auto out = ReshapeShape(io.instance, io.shape, io.auxiliary_shape);
  const auto out_elems = out ? Count(*out) : std::nullopt;
  const auto aux_elems =
      io.auxiliary_shape ? Count(*io.auxiliary_shape) : std::optional<std::uint64_t>{0};
  if (!out || !out_elems || !aux_elems || io.input.size() != *out_elems ||
      io.auxiliary.size() != *aux_elems || !io.kernel.empty() || !io.bias.empty() ||
      !io.carry.empty())
    return std::unexpected("spatial reshape reference operands differ");
  if (io.instance.params.Flag("unpack_temporal") && out->images > 1) {
    const auto hw = static_cast<std::size_t>(out->width * out->height);
    const auto t_count = static_cast<std::size_t>(out->images);
    const auto c_count = static_cast<std::size_t>(out->channels);
    const auto l_total = t_count * hw;
    io.output.resize(io.input.size());
    for (std::size_t t = 0; t < t_count; ++t)
      for (std::size_t c = 0; c < c_count; ++c)
        std::copy_n(io.input.begin() + static_cast<std::ptrdiff_t>((c * l_total) + (t * hw)), hw,
                    io.output.begin() + static_cast<std::ptrdiff_t>(((t * c_count) + c) * hw));
    return {};
  }
  const auto groups = static_cast<std::uint64_t>(io.instance.params.Int("interleave_groups"));
  if (groups > 1) {
    const auto pixels = static_cast<std::size_t>(out->width * out->height);
    const auto per_group = static_cast<std::size_t>(out->channels / groups);
    const auto c_total = static_cast<std::size_t>(out->channels);
    io.output.resize(io.input.size());
    for (std::size_t n = 0; n < out->images; ++n)
      for (std::size_t h = 0; h < per_group; ++h)
        for (std::size_t g = 0; g < groups; ++g) {
          const std::size_t src_c = (g * per_group) + h;
          const std::size_t dst_c = (h * groups) + g;
          std::copy_n(
              io.input.begin() + static_cast<std::ptrdiff_t>(((n * c_total) + src_c) * pixels),
              pixels,
              io.output.begin() + static_cast<std::ptrdiff_t>(((n * c_total) + dst_c) * pixels));
        }
    return {};
  }
  io.output.assign(io.input.begin(), io.input.end());
  return {};
}
std::expected<SpatialShape, std::string> AffineShape(const Instance& /*in*/, SpatialShape x,
                                                     std::optional<SpatialShape> auxiliary) {
  if (!Count(x) || auxiliary != SpatialShape{1, 2, x.channels, 1})
    return std::unexpected("channel affine requires one scale and bias per channel");
  return x;
}
std::expected<SpatialValue, std::string> AffineEmit(SpatialFragment& f) {
  auto out = AffineShape(f.instance, f.shape,
                         f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.auxiliary || !f.weights.empty() || f.carry)
    return std::unexpected("channel affine operands differ");
  const auto shape = ir::ShapeOf({1, 1, out->channels, 1});
  const std::array<std::uint64_t, 4> strides{4, 4, 8, 8 * out->channels};
  auto scale = f.builder.View(f.auxiliary->tensor, shape, strides, 0);
  auto bias = f.builder.View(f.auxiliary->tensor, shape, strides, 4);
  return SpatialValue{f.builder.Add(f.builder.Mul(f.input, scale), bias), *out};
}
std::expected<void, std::string> AffineReference(SpatialRefIO& io) {
  auto out = AffineShape(io.instance, io.shape, io.auxiliary_shape);
  const auto out_elems = out ? Count(*out) : std::nullopt;
  if (!out || !out_elems || io.input.size() != *out_elems ||
      io.auxiliary.size() != 2 * out->channels || !io.kernel.empty() || !io.bias.empty() ||
      !io.carry.empty())
    return std::unexpected("channel affine reference operands differ");
  io.output.resize(io.input.size());
  const auto pixels = out->width * out->height;
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const auto channel = (i / pixels) % out->channels;
    io.output[i] = (io.input[i] * io.auxiliary[2 * channel]) + io.auxiliary[(2 * channel) + 1];
  }
  return {};
}
constexpr std::array kAffineScalarParams{ParamSpec{.name = "scale",
                                                   .type = ParamType::kReal,
                                                   .least = -std::numeric_limits<float>::max(),
                                                   .most = std::numeric_limits<float>::max()},
                                         ParamSpec{.name = "bias",
                                                   .type = ParamType::kReal,
                                                   .least = -std::numeric_limits<float>::max(),
                                                   .most = std::numeric_limits<float>::max()}};
std::expected<SpatialShape, std::string> AffineScalarShape(const Instance& instance,
                                                           SpatialShape shape,
                                                           std::optional<SpatialShape> auxiliary) {
  const auto scale = instance.params.Real("scale");
  const auto bias = instance.params.Real("bias");
  if (auxiliary || !SpatialElements(shape) || !std::isfinite(scale) || !std::isfinite(bias) ||
      !std::isfinite(static_cast<float>(scale)) || !std::isfinite(static_cast<float>(bias)))
    return std::unexpected("scalar affine parameters or geometry are invalid");
  return shape;
}
std::expected<SpatialValue, std::string> AffineScalarEmit(SpatialFragment& f) {
  auto out = AffineScalarShape(f.instance, f.shape,
                               f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || f.carry)
    return std::unexpected("scalar affine operands differ");
  const auto scale = static_cast<float>(f.instance.params.Real("scale"));
  const auto bias = static_cast<float>(f.instance.params.Real("bias"));
  return SpatialValue{f.builder.Scale(f.input, scale, bias), *out};
}
std::expected<void, std::string> AffineScalarReference(SpatialRefIO& io) {
  auto out = AffineScalarShape(io.instance, io.shape, io.auxiliary_shape);
  const auto out_elems = out ? Count(*out) : std::nullopt;
  if (!out || !out_elems || io.input.size() != *out_elems || !io.auxiliary.empty() ||
      !io.kernel.empty() || !io.bias.empty() || !io.carry.empty())
    return std::unexpected("scalar affine reference operands differ");
  const auto scale = static_cast<float>(io.instance.params.Real("scale"));
  const auto bias = static_cast<float>(io.instance.params.Real("bias"));
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i)
    io.output[i] = static_cast<float>((static_cast<float>(io.input[i]) * scale) + bias);
  return {};
}
const SpatialOps kReshape{ReshapeShape, ReshapeEmit, ReshapeReference, 5};
const SpatialOps kAffine{AffineShape, AffineEmit, AffineReference, 4};
const SpatialOps kAffineScalar{AffineScalarShape, AffineScalarEmit, AffineScalarReference, 1};

std::expected<SpatialShape, std::string> ConditionSpatialShape(
    const Instance& instance, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  // Several images (an image batch) each select their own rows' values:
  // the prefix is every image's.
  if (shape.width != 1 || shape.images == 0 || !auxiliary || auxiliary->width != 1 ||
      (auxiliary->height != 1 && auxiliary->height != 2) ||
      auxiliary->channels !=
          static_cast<std::uint64_t>(instance.params.Int("quarters")) * shape.channels ||
      auxiliary->images != 1 ||
      std::cmp_greater(instance.params.Int("prefix_rows"), shape.height) ||
      std::cmp_greater_equal(instance.params.Int("quarter"), instance.params.Int("quarters")))
    return std::unexpected("conditioning row selection geometry differs");
  return shape;
}

std::expected<SpatialShape, std::string> ConcatSpatialShape(const Instance& instance,
                                                            SpatialShape shape,
                                                            std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (!auxiliary || !SpatialElements(*auxiliary) || shape.width != auxiliary->width ||
      (shape.images != auxiliary->images && shape.images != 1 && auxiliary->images != 1))
    return std::unexpected("spatial concatenation geometry differs");
  shape.images = std::max(shape.images, auxiliary->images);
  if (instance.params.Int("axis") == 1) {
    if (shape.channels != auxiliary->channels ||
        __builtin_add_overflow(shape.height, auxiliary->height, &shape.height))
      return std::unexpected("row concatenation geometry differs");
  } else if (shape.height != auxiliary->height ||
             __builtin_add_overflow(shape.channels, auxiliary->channels, &shape.channels)) {
    return std::unexpected("channel concatenation geometry differs");
  }
  if (!SpatialElements(shape))
    return std::unexpected("concatenation output exceeds the value bound");
  return shape;
}

std::expected<SpatialShape, std::string> SliceSpatialShape(const Instance& instance,
                                                           SpatialShape shape,
                                                           std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (instance.params.Int("axis") == 2) {
    const auto sliced = SliceRows(instance, shape.channels);
    if (!sliced) return std::unexpected("spatial channel slice blocks do not divide its input");
    const auto [start, count] = *sliced;
    if (auxiliary || start >= shape.channels || count > shape.channels - start ||
        (instance.params.Int("input_rows") != 0 &&
         std::cmp_not_equal(instance.params.Int("input_rows"), shape.channels)))
      return std::unexpected("spatial channel slice lies outside its input");
    shape.channels = count;
    return shape;
  }
  const auto sliced = SliceRows(instance, shape.height);
  if (!sliced) return std::unexpected("spatial row slice blocks do not divide its input");
  const auto [start, rows] = *sliced;
  if (auxiliary || start >= shape.height || rows > shape.height - start ||
      (instance.params.Int("input_rows") != 0 &&
       std::cmp_not_equal(instance.params.Int("input_rows"), shape.height)))
    return std::unexpected("spatial row slice lies outside its input");
  shape.height = rows;
  return shape;
}

std::expected<SpatialShape, std::string> ScaledSpatialShape(const Instance& /*in*/,
                                                            SpatialShape shape,
                                                            std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (!auxiliary ||
      (*auxiliary != SpatialShape{1, 1, 1, 1} && *auxiliary != SpatialShape{1, shape.height, 1, 1}))
    return std::unexpected("scaled residual requires an explicit scalar or per-row scale");
  return shape;
}

std::expected<void, std::string> SliceSpatialReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  if (!out) return std::unexpected(out.error());
  if (io.instance.params.Int("axis") == 2) {
    const auto sliced = SliceRows(io.instance, io.shape.channels);
    if (!sliced) return std::unexpected("spatial channel slice reference blocks");
    const auto [start, count] = *sliced;
    const auto plane = static_cast<std::size_t>(io.shape.width * io.shape.height);
    const std::size_t in_img = plane * static_cast<std::size_t>(io.shape.channels);
    const std::size_t out_img = plane * static_cast<std::size_t>(count);
    io.output.resize(out_img * static_cast<std::size_t>(io.shape.images));
    for (std::size_t n = 0; n < io.shape.images; ++n) {
      std::copy_n(io.input.begin() + static_cast<std::ptrdiff_t>((n * in_img) + (start * plane)),
                  out_img, io.output.begin() + static_cast<std::ptrdiff_t>(n * out_img));
    }
    return {};
  }
  RefIO ref{.instance = &io.instance};

  const SpatialShape in_planes{1, io.shape.height,
                               io.shape.width * io.shape.channels * io.shape.images, 1};
  const SpatialShape out_planes{1, out->height, out->width * out->channels * out->images, 1};
  ref.segments = {{.rows = static_cast<std::uint32_t>(io.shape.height)}};
  ref.stream = ToChannelRows(io.input, in_planes);
  if (auto r = io.instance.def->reference(ref); !r) return r;
  io.output = FromChannelRows(ref.stream, out_planes);
  return {};
}
std::expected<void, std::string> ConcatSpatialReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  if (!out) return std::unexpected(out.error());
  if (!io.auxiliary_shape) return std::unexpected("concat reference requires auxiliary shape");
  const auto repeat_images = [](std::span<const double> src, std::uint64_t images) {
    std::vector<double> dst;
    dst.reserve(src.size() * static_cast<std::size_t>(images));
    for (std::uint64_t n = 0; n < images; ++n) dst.insert(dst.end(), src.begin(), src.end());
    return dst;
  };
  if (io.instance.params.Int("axis") != 1) {
    if (io.shape.images == io.auxiliary_shape->images)
      return RunSpatialStreamReference<true, true>(io);
    SpatialRefIO expanded = io;
    std::vector<double> in_buf;
    std::vector<double> aux_buf;
    if (expanded.shape.images == 1) {
      in_buf = repeat_images(io.input, out->images);
      expanded.input = in_buf;
      expanded.shape.images = out->images;
    }
    if (expanded.auxiliary_shape->images == 1) {
      aux_buf = repeat_images(io.auxiliary, out->images);
      expanded.auxiliary = aux_buf;
      expanded.auxiliary_shape->images = out->images;
    }
    auto r = RunSpatialStreamReference<true, true>(expanded);
    if (r) io.output = std::move(expanded.output);
    return r;
  }
  RefIO ref{.instance = &io.instance};
  std::vector<double> in_buf;
  std::vector<double> aux_buf;
  std::span<const double> in_span = io.input;
  std::span<const double> aux_span = io.auxiliary;
  if (io.shape.images != out->images) {
    in_buf = repeat_images(io.input, out->images);
    in_span = in_buf;
  }
  if (io.auxiliary_shape->images != out->images) {
    aux_buf = repeat_images(io.auxiliary, out->images);
    aux_span = aux_buf;
  }
  const SpatialShape in_planes{io.shape.width, io.shape.height, io.shape.channels * out->images, 1};
  const SpatialShape aux_planes{io.auxiliary_shape->width, io.auxiliary_shape->height,
                                io.auxiliary_shape->channels * out->images, 1};
  const SpatialShape out_planes{out->width, out->height, out->channels * out->images, 1};
  ref.segments = {{.rows = static_cast<std::uint32_t>(io.shape.width * io.shape.height)}};
  ref.stream = ToChannelRows(in_span, in_planes);
  ref.side = ToChannelRows(aux_span, aux_planes);
  if (auto r = io.instance.def->reference(ref); !r) return r;
  io.output = FromChannelRows(ref.stream, out_planes);
  return {};
}
std::expected<void, std::string> ConditionSpatialReference(SpatialRefIO& io) {
  return RunPerImageReference(io, [](SpatialRefIO& one) -> std::expected<void, std::string> {
    return RunSpatialStreamReference<>(one);
  });
}
std::expected<void, std::string> ScaledSpatialReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  if (!out) return std::unexpected(out.error());
  const auto elems = Count(*out);
  if (!elems || !io.auxiliary_shape || io.input.size() != *elems || io.carry.size() != *elems ||
      !io.kernel.empty() || !io.bias.empty())
    return std::unexpected("scaled residual spatial reference operands differ");
  const bool per_row = io.auxiliary_shape->height == out->height && out->height > 1;
  if (io.auxiliary.size() != (per_row ? out->height : 1))
    return std::unexpected("scaled residual spatial reference scale extent differs");
  io.output.resize(io.input.size());
  const auto w = out->width;
  const auto h = out->height;
  const auto c = out->channels;
  for (std::uint64_t n = 0; n < out->images; ++n)
    for (std::uint64_t ch = 0; ch < c; ++ch)
      for (std::uint64_t y = 0; y < h; ++y) {
        const double s = per_row ? io.auxiliary[static_cast<std::size_t>(y)] : io.auxiliary[0];
        for (std::uint64_t x = 0; x < w; ++x) {
          const auto idx = static_cast<std::size_t>(x + (w * (y + (h * (ch + (c * n))))));
          io.output[idx] = io.carry[idx] + (s * io.input[idx]);
        }
      }
  return {};
}
const SpatialOps kConditionRowsSpatial{.infer_shape = ConditionSpatialShape,
                                       .emit = EmitSpatialStream<>,
                                       .reference = ConditionSpatialReference,
                                       .max_nodes = 8};
const SpatialOps kConcatSpatial{.infer_shape = ConcatSpatialShape,
                                .emit = EmitSpatialStream<>,
                                .reference = ConcatSpatialReference,
                                .max_nodes = 2};
const SpatialOps kSliceSpatial{.infer_shape = SliceSpatialShape,
                               .emit = EmitSpatialStream<>,
                               .reference = SliceSpatialReference,
                               .max_nodes = 2};
const SpatialOps kResidualScaledSpatial{.infer_shape = ScaledSpatialShape,
                                        .emit = EmitSpatialStream<>,
                                        .reference = ScaledSpatialReference,
                                        .max_nodes = 2,
                                        .needs_carry = true};

}  // namespace
const ComponentDef& ConditionRows() {
  static const ComponentDef d{.kind = "condition.rows",
                              .row_local = true,
                              .params = kSelectParams,
                              .shapes = NoRoles,
                              .spatial = &kConditionRowsSpatial,
                              .emit = SelectTokenEmit,
                              .reference = SelectTokenReference};
  return d;
}
const ComponentDef& ConcatSpatial() {
  static const ComponentDef d{.kind = "concat.spatial",
                              .params = kConcatParams,
                              .shapes = NoRoles,
                              .spatial = &kConcatSpatial,
                              .emit = ConcatTokenEmit,
                              .reference = ConcatTokenReference};
  return d;
}
const ComponentDef& SliceSpatial() {
  static const ComponentDef d{.kind = "slice.spatial",
                              .params = kSliceParams,
                              .shapes = NoRoles,
                              .spatial = &kSliceSpatial,
                              .emit = SliceTokenEmit,
                              .reference = SliceTokenReference};
  return d;
}
const ComponentDef& ResidualScaled() {
  static const ComponentDef d{.kind = "residual.scaled",
                              .row_local = true,
                              .shapes = NoRoles,
                              .spatial = &kResidualScaledSpatial,
                              .emit = ScaledTokenEmit,
                              .reference = ScaledTokenReference};
  return d;
}
const ComponentDef& ReshapeSpatial() {
  static const ComponentDef d{
      .kind = "reshape.spatial", .params = kReshapeParams, .shapes = NoRoles, .spatial = &kReshape};
  return d;
}
const ComponentDef& AffineChannel() {
  static const ComponentDef d{.kind = "affine.channel", .shapes = NoRoles, .spatial = &kAffine};
  return d;
}
const ComponentDef& ActivationElementwise() {
  static constexpr std::array kF32Activations{format::Encoding::kF32};
  static constexpr std::array kUnaryAnchors{ir::Primitive(ir::Op::kUnary)};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "activation.gelu_tanh_approx",
                    .change = ir::NumericalChange::kGeluTanhApprox,
                    .anchors = kUnaryAnchors,
                    .encodings = kF32Activations},
  };
  static const ComponentDef d{.kind = "activation.elementwise",
                              .params = kElementwiseActivationParams,
                              .numerical = kNumericalSites,
                              .shapes = NoRoles,
                              .spatial = &kActivationElementwise};
  return d;
}
const ComponentDef& AffineScalar() {
  static const ComponentDef d{.kind = "affine.scalar",
                              .params = kAffineScalarParams,
                              .shapes = NoRoles,
                              .spatial = &kAffineScalar};
  return d;
}

}  // namespace llmp::components::defs
