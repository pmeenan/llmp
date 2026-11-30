// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Stateless image building blocks over the shared channel-first stream.
// norm.channel uses the VAE's L2 denominator and learned scale. This F32
// component does not impose the existing image kernel's BF16 intermediates.
#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/spatial_stream.h"
#include "components/step.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

constexpr std::array kParams{
    ParamSpec{.name = "channels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    ParamSpec{.name = "weight_axis",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 3,
              .fallback = 0},
    ParamSpec{.name = "weight_rank",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 4,
              .fallback = 1},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1.0,
              .fallback = 1e-12},
    ParamSpec{.name = "silu",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
    ParamSpec{.name = "round_bf16",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
};
constexpr std::array kRoles{WeightRole{.name = "weight", .encodings = kNormEncodings}};

std::uint64_t Channels(const Instance& in) {
  const auto explicit_width = in.params.Int("channels");
  return explicit_width == 0 ? in.stage.width : static_cast<std::uint64_t>(explicit_width);
}
std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  if (Channels(in) == 0 || Channels(in) > kMaxStreamWidth || in.stage.streams != 1)
    return std::unexpected("channel norm requires one bounded channel stream");
  const auto axis = static_cast<std::size_t>(in.params.Int("weight_axis"));
  auto role = Role(0, {1});
  role.rank = static_cast<std::uint8_t>(in.params.Int("weight_rank"));
  if (axis >= role.rank) return std::unexpected("channel gamma axis exceeds source rank");
  role.ne[axis] = Channels(in);
  return std::vector{role};
}
ir::TensorId Normalized(ir::Builder& builder, const Instance& in, ir::TensorId input,
                        ir::TensorId weight) {
  auto out = builder.L2Norm(input, F32(in.params.Real("eps")));
  if (in.params.Flag("round_bf16")) {
    out = builder.Convert(out, format::Encoding::kBF16);
    out = builder.Convert(out, format::Encoding::kF32);
  }
  out = builder.Scale(out, F32(std::sqrt(static_cast<double>(Channels(in)))));
  if (in.params.Flag("round_bf16")) {
    out = builder.Convert(out, format::Encoding::kBF16);
    out = builder.Convert(out, format::Encoding::kF32);
  }
  auto scale = NormScale(builder, weight);
  if (builder.tensor(scale).shape().rank != 1)
    scale = builder.Reshape(scale, ir::ShapeOf({Channels(in)}));
  out = builder.Mul(out, scale);
  if (in.params.Flag("round_bf16")) {
    out = builder.Convert(out, format::Encoding::kBF16);
    out = builder.Convert(out, format::Encoding::kF32);
  }
  if (in.params.Flag("silu")) {
    out = builder.Unary(out, ir::UnaryFn::kSilu);
    if (in.params.Flag("round_bf16")) {
      out = builder.Convert(out, format::Encoding::kBF16);
      out = builder.Convert(out, format::Encoding::kF32);
    }
  }
  return out;
}
std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  if (f.b.tensor(f.stream).ne(0) != Channels(f.instance))
    return std::unexpected("token channel norm must retain its configured channel width");
  return FragmentOut{.stream = Normalized(f.b, f.instance, f.stream, f.Weight(0))};
}

std::expected<void, std::string> Reference(RefIO& io) {
  const auto width = Channels(*io.instance);
  if (width == 0 || width > kMaxStreamWidth || io.stream.size() % width != 0 ||
      io.stream.size() / width != io.rows() || io.weights.size() != 1 ||
      io.weights[0].size() != width)
    return std::unexpected("channel norm reference: stream or scale shape differs");
  const double eps = F32(io.instance->params.Real("eps"));
  const double scale = F32(std::sqrt(static_cast<double>(width)));
  for (std::size_t row = 0; row < io.stream.size(); row += width) {
    double squares = 0.0;
    for (std::size_t c = 0; c < width; ++c) squares += io.stream[row + c] * io.stream[row + c];
    const double denominator = std::max(std::sqrt(squares), eps);
    for (std::size_t c = 0; c < width; ++c) {
      const bool round_bf16 = io.instance->params.Flag("round_bf16");
      const auto round = [](double x) {
        auto f = static_cast<float>(x);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        bits += 0x7FFFU + ((bits >> 16U) & 1U);
        bits &= 0xFFFF0000U;
        std::memcpy(&f, &bits, sizeof(f));
        return static_cast<double>(f);
      };
      double value = io.stream[row + c] / denominator;
      if (round_bf16) value = round(value);
      value *= scale;
      if (round_bf16) value = round(value);
      value *= io.weights[0][c];
      if (round_bf16) value = round(value);
      if (io.instance->params.Flag("silu")) {
        value /= 1.0 + std::exp(-value);
        if (round_bf16) value = round(value);
      }
      io.stream[row + c] = value;
    }
  }
  return {};
}

// Generic scale-only modulation, x * (1 + scale). The scale is an explicit
// dynamic side input so it can be produced per request or per owner.
constexpr std::array kModulateParams{ParamSpec{.name = "side", .type = ParamType::kName}};
std::string_view Conditioning(const Instance& in);
bool JoinedRows(const Fragment& f, ir::TensorId id);
bool RefRows(const RefIO& io);
std::expected<std::vector<RoleShape>, std::string> ModulateShapes(const Instance& in) {
  if (in.site != Site::kLayer || in.stage.width == 0 || in.stage.width > kMaxStreamWidth ||
      in.stage.streams != 1 || in.params.Name("side").empty())
    return std::unexpected(
        "scale modulation requires one bounded layer stream and named side input");
  return std::vector<RoleShape>{};
}
std::expected<FragmentOut, std::string> ModulateEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto side = f.Side(Conditioning(f.instance));
  if (!JoinedRows(f, f.stream) || !JoinedRows(f, side))
    return std::unexpected("scale modulation requires matching F32 stream and conditioning rows");
  return FragmentOut{.stream = f.b.Mul(f.stream, f.b.Scale(side, 1.0F, 1.0F))};
}
std::expected<void, std::string> ModulateReference(RefIO& io) {
  if (!RefRows(io))
    return std::unexpected("scale modulation reference: stream or conditioning shape");
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] *= 1.0 + io.side[i];
  return {};
}
std::expected<SpatialShape, std::string> ModulateSpatialShape(
    const Instance& in, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (shape.channels != in.stage.width || !auxiliary || *auxiliary != shape)
    return std::unexpected("scale modulation requires identical stream and condition geometry");
  return shape;
}

// Qwen-Image's DiT uses scale-only adaptive LayerNorm (no shift) and a
// tanh gate. Conditioning is a dynamic operand, never a learned constant.
// The caller supplies rows in the same owner order as the stream. Its
// eventual producer may broadcast per-owner modulation on device instead
// of expanding it on the CPU; this fragment does not prescribe transport.
constexpr std::array kAdaptiveParams{
    ParamSpec{.name = "side", .type = ParamType::kName},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1.0,
              .fallback = 1e-6},
};
constexpr std::array kGatedParams{ParamSpec{.name = "side", .type = ParamType::kName},
                                  ParamSpec{.name = "tanh",
                                            .type = ParamType::kBool,
                                            .required = false,
                                            .least = 0,
                                            .most = 1,
                                            .fallback = 1}};

std::string_view Conditioning(const Instance& in) { return in.params.Name("side"); }

std::expected<std::vector<RoleShape>, std::string> AdaptiveShapes(const Instance& in) {
  if (in.site != Site::kLayer || in.stage.width == 0 || in.stage.width > kMaxStreamWidth ||
      in.stage.streams != 1 || Conditioning(in).empty())
    return std::unexpected(
        "adaptive blocks require one bounded layer stream and a named side input");
  return std::vector<RoleShape>{};
}

bool JoinedRows(const Fragment& f, ir::TensorId id) {
  if (!id.valid()) return false;
  const auto t = f.b.tensor(id);
  return t.format.encoding == format::Encoding::kF32 && t.ne(0) == f.instance.stage.width &&
         t.ne(1) == f.step.rows() && t.ne(2) == 1 && t.ne(3) == 1 &&
         t.segment == f.b.tensor(f.stream).segment;
}

bool MatchingElementwise(const Fragment& f, ir::TensorId a, ir::TensorId b) {
  if (!a.valid() || !b.valid()) return false;
  const auto ta = f.b.tensor(a);
  const auto tb = f.b.tensor(b);
  const bool spatial = f.spatial_layout || f.b.tensor(f.stream).shape().rank > 2;
  return ta.format.encoding == format::Encoding::kF32 && ta.format == tb.format &&
         ta.segment == tb.segment &&
         (spatial ? ta.ne(2) == f.instance.stage.width : JoinedRows(f, a));
}

ir::TensorId AdaptiveMath(ir::Builder& b, ir::TensorId x, ir::TensorId side, float eps) {
  return b.Mul(b.LayerNorm(x, eps), b.Scale(side, 1.0F, 1.0F));
}
ir::TensorId GatedMath(ir::Builder& b, ir::TensorId x, ir::TensorId gate, ir::TensorId carry,
                       bool use_tanh) {
  return b.Add(carry, b.Mul(x, use_tanh ? b.Unary(gate, ir::UnaryFn::kTanh) : gate));
}
std::expected<FragmentOut, std::string> AdaptiveEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto side = f.Side(Conditioning(f.instance));
  if (!JoinedRows(f, f.stream) || !JoinedRows(f, side))
    return std::unexpected(
        "adaptive norm requires matching F32 stream and conditioning owner rows");
  const auto out = AdaptiveMath(f.b, f.stream, side, F32(f.instance.params.Real("eps")));
  // Retain the original stream, before normalization and before the branch.
  return FragmentOut{.stream = out, .carry = f.stream};
}

std::expected<FragmentOut, std::string> GatedEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto gate = f.Side(Conditioning(f.instance));
  if (!MatchingElementwise(f, f.stream, gate) || !MatchingElementwise(f, f.stream, f.carry))
    return std::unexpected(
        "gated residual requires matching F32 branch, gate and saved owner rows");
  return FragmentOut{.stream =
                         GatedMath(f.b, f.stream, gate, f.carry, f.instance.params.Flag("tanh"))};
}

bool RefRows(const RefIO& io) {
  const auto width = io.instance->stage.width;
  return width > 0 && width <= kMaxStreamWidth && io.instance->stage.streams == 1 &&
         io.stream.size() % width == 0 && io.stream.size() / width == io.rows() &&
         io.side.size() == io.stream.size() && io.weights.empty();
}

void AdaptiveScalar(std::vector<double>& output, std::span<const double> side, std::uint64_t width,
                    double eps) {
  for (std::size_t row = 0; row < output.size(); row += width) {
    double mean = 0.0;
    for (std::size_t c = 0; c < width; ++c) mean += output[row + c];
    mean /= static_cast<double>(width);
    double variance = 0.0;
    for (std::size_t c = 0; c < width; ++c) {
      const double d = output[row + c] - mean;
      variance += d * d;
    }
    const double denominator = std::sqrt((variance / static_cast<double>(width)) + eps);
    for (std::size_t c = 0; c < width; ++c)
      output[row + c] = (output[row + c] - mean) / denominator * (1.0 + side[row + c]);
  }
}
std::expected<void, std::string> AdaptiveReference(RefIO& io) {
  if (!RefRows(io)) return std::unexpected("adaptive norm reference: stream or conditioning shape");
  io.carry = io.stream;
  AdaptiveScalar(io.stream, io.side, io.instance->stage.width,
                 F32(io.instance->params.Real("eps")));
  return {};
}

std::expected<void, std::string> GatedReference(RefIO& io) {
  if (!RefRows(io) || io.carry.size() != io.stream.size())
    return std::unexpected("gated residual reference: branch, gate or saved shape");
  const bool use_tanh = io.instance->params.Flag("tanh");
  for (std::size_t i = 0; i < io.stream.size(); ++i)
    io.stream[i] = io.carry[i] + ((use_tanh ? std::tanh(io.side[i]) : io.side[i]) * io.stream[i]);
  return {};
}

std::expected<SpatialShape, std::string> ChannelSpatialShape(
    const Instance& instance, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  const auto explicit_width = instance.params.Int("channels");
  const auto width =
      explicit_width == 0 ? instance.stage.width : static_cast<std::uint64_t>(explicit_width);
  if (auxiliary || shape.channels != width || !instance.def->shapes(instance))
    return std::unexpected("spatial norm input or auxiliary differs");
  return shape;
}

std::expected<SpatialShape, std::string> AdaptiveSpatialShape(
    const Instance& instance, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (shape.channels != instance.stage.width || !auxiliary || *auxiliary != shape)
    return std::unexpected("adaptive spatial operands must have identical owner geometry");
  return shape;
}

std::expected<SpatialShape, std::string> GatedSpatialShape(const Instance& instance,
                                                           SpatialShape shape,
                                                           std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (shape.channels != instance.stage.width || !auxiliary || *auxiliary != shape)
    return std::unexpected("adaptive spatial operands must have identical owner geometry");
  return shape;
}

const SpatialOps kNormChannelSpatial{.infer_shape = ChannelSpatialShape,
                                     .emit = EmitSpatialStream<SpatialStreamLayout::kChannelFirst>,
                                     .reference = RunSpatialStreamReference<>,
                                     .max_nodes = 18};
const SpatialOps kModulateSpatial{
    .infer_shape = ModulateSpatialShape,
    .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows, SpatialStreamLayout::kChannelRows,
                              true>,
    .reference = RunSpatialStreamReference<true, true>,
    .max_nodes = 11};
const SpatialOps kNormAdaptiveSpatial{
    .infer_shape = AdaptiveSpatialShape,
    .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows, SpatialStreamLayout::kChannelRows,
                              true>,
    .reference = RunSpatialStreamReference<true, true>,
    .max_nodes = 16};
const SpatialOps kResidualGatedSpatial{.infer_shape = GatedSpatialShape,
                                       .emit = EmitSpatialStream<>,
                                       .reference = RunSpatialStreamReference<false>,
                                       .max_nodes = 3,
                                       .needs_carry = true};

// ------------------------------------------------------------------ norm.group
// Spatial GroupNorm over [W, H, C, N]: divides C into `groups` groups, normalizes
// each (group, image) over W * H * (C / groups) elements with LayerNorm, applies
// learned per-channel weight and bias, and optionally SiLU.
constexpr std::array kGroupNormParams{
    ParamSpec{.name = "channels", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "groups",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 4096,
              .fallback = 32},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1.0,
              .fallback = 1e-6},
    ParamSpec{.name = "silu",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
};
constexpr std::array kGroupNormRoles{
    WeightRole{.name = "weight", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "bias", .encodings = kNormEncodings, .f32_read = true},
};
std::expected<std::vector<RoleShape>, std::string> GroupNormRoles(const Instance& in) {
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  const auto g = static_cast<std::uint64_t>(in.params.Int("groups"));
  if (in.site != Site::kLayer || c == 0 || g == 0 || c % g != 0)
    return std::unexpected("group norm requires positive channels divisible by groups");
  return std::vector{Role(0, {c}), Role(1, {c})};
}
std::expected<SpatialShape, std::string> GroupNormSpatialShape(
    const Instance& in, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  const auto g = static_cast<std::uint64_t>(in.params.Int("groups"));
  if (auxiliary || !SpatialElements(shape) || shape.channels != c || c % g != 0 ||
      shape.images == 0)
    return std::unexpected("group norm input geometry or groups differ");
  return shape;
}
std::expected<SpatialValue, std::string> GroupNormSpatialEmit(SpatialFragment& f) {
  auto out = GroupNormSpatialShape(f.instance, f.shape,
                                   f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || f.weights.size() != 2 || f.carry)
    return std::unexpected("group norm spatial operands differ");
  auto& b = f.builder;
  const auto x = b.Cont(f.input);
  const auto w = NormScale(b, f.weights[0]);
  const auto bias = NormScale(b, f.weights[1]);
  const ir::GroupNormParams params{
      .groups = static_cast<std::uint32_t>(f.instance.params.Int("groups")),
      .eps = F32(f.instance.params.Real("eps")),
      .silu = f.instance.params.Flag("silu")};
  const std::array inputs{x, w, bias};
  return SpatialValue{b.Fused(ir::FusedKind::kGroupNorm, inputs, params).ids[0], *out};
}
std::expected<void, std::string> GroupNormSpatialReference(SpatialRefIO& io) {
  auto out = GroupNormSpatialShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  const auto w_span = !io.weights.empty() ? io.weights[0] : io.kernel;
  const auto b_span = io.weights.size() >= 2 ? io.weights[1] : io.bias;
  if (!out || !elems || io.input.size() != *elems || w_span.size() != out->channels ||
      b_span.size() != out->channels || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("group norm reference operands differ");
  const auto g = static_cast<std::uint64_t>(io.instance.params.Int("groups"));
  const auto cpg = out->channels / g;
  const auto plane = static_cast<std::size_t>(out->width * out->height);
  const auto group_elems = static_cast<std::size_t>(plane * cpg);
  const auto img_elems = static_cast<std::size_t>(plane * out->channels);
  const double eps = F32(io.instance.params.Real("eps"));
  const bool silu = io.instance.params.Flag("silu");
  io.output.resize(io.input.size());
  for (std::uint64_t n = 0; n < out->images; ++n) {
    for (std::uint64_t gi = 0; gi < g; ++gi) {
      const std::size_t base =
          (static_cast<std::size_t>(n) * img_elems) + (static_cast<std::size_t>(gi) * group_elems);
      double mean = 0.0;
      for (std::size_t i = 0; i < group_elems; ++i) mean += io.input[base + i];
      mean /= static_cast<double>(group_elems);
      double var = 0.0;
      for (std::size_t i = 0; i < group_elems; ++i) {
        const double d = io.input[base + i] - mean;
        var += d * d;
      }
      const double denom = std::sqrt((var / static_cast<double>(group_elems)) + eps);
      for (std::uint64_t ci = 0; ci < cpg; ++ci) {
        const auto c = static_cast<std::size_t>((gi * cpg) + ci);
        const double w = w_span[c];
        const double bias = b_span[c];
        for (std::size_t p = 0; p < plane; ++p) {
          const std::size_t idx = base + (static_cast<std::size_t>(ci) * plane) + p;
          double v = (((io.input[idx] - mean) / denom) * w) + bias;
          if (silu) v /= 1.0 + std::exp(-v);
          io.output[idx] = v;
        }
      }
    }
  }
  return {};
}
const SpatialOps kNormGroupSpatial{GroupNormSpatialShape, GroupNormSpatialEmit,
                                   GroupNormSpatialReference, 14};

// ------------------------------------------------------------------- norm.head
// Per-head RMSNorm over spatial [W, H, heads * head_dim, images] with weight [head_dim].
constexpr std::array kHeadNormParams{
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "head_dim", .type = ParamType::kInt, .least = 2, .most = 4096},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1.0,
              .fallback = 1e-6},
    ParamSpec{.name = "weightless", .type = ParamType::kBool, .required = false, .fallback = false},
};
constexpr std::array kHeadNormRoles{
    WeightRole{.name = "weight", .encodings = kNormEncodings, .f32_read = true},
};
std::expected<std::vector<RoleShape>, std::string> HeadNormRoles(const Instance& in) {
  const auto d = static_cast<std::uint64_t>(in.params.Int("head_dim"));
  if (in.site != Site::kLayer || d == 0)
    return std::unexpected("head norm requires a layer and positive head_dim");
  if (in.params.Flag("weightless")) return std::vector<RoleShape>{};
  return std::vector{Role(0, {d})};
}
std::expected<SpatialShape, std::string> HeadNormSpatialShape(
    const Instance& in, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  const auto h = static_cast<std::uint64_t>(in.params.Int("heads"));
  const auto d = static_cast<std::uint64_t>(in.params.Int("head_dim"));
  if (auxiliary || !SpatialElements(shape) || shape.channels != h * d || shape.images == 0)
    return std::unexpected("head norm input geometry differs from heads * head_dim");
  return shape;
}
std::expected<SpatialValue, std::string> HeadNormSpatialEmit(SpatialFragment& f) {
  auto out = HeadNormSpatialShape(f.instance, f.shape,
                                  f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  const bool weightless = f.instance.params.Flag("weightless");
  const bool has_weight = !f.weights.empty() && f.weights[0].valid();
  if (!out || has_weight == weightless || f.carry)
    return std::unexpected("head norm spatial operands differ");
  auto& b = f.builder;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const auto d = static_cast<std::uint64_t>(f.instance.params.Int("head_dim"));
  const auto n = out->width * out->height;
  const auto c = out->channels;
  const auto imgs = out->images;
  const auto x = b.Reshape(b.Cont(f.input), ir::ShapeOf({n, c, imgs}));
  const auto rows = b.Cont(b.Transpose(x));  // [c, n, imgs]
  const auto per_head = b.Reshape(rows, ir::ShapeOf({d, heads, n, imgs}));
  ir::TensorId normed = b.RmsNorm(per_head, F32(f.instance.params.Real("eps")));
  if (!weightless) normed = b.Mul(normed, NormScale(b, f.weights[0]));
  const auto back = b.Reshape(normed, ir::ShapeOf({c, n, imgs}));
  const auto planes = b.Cont(b.Transpose(back), ir::ShapeOf({out->width, out->height, c, imgs}));
  return SpatialValue{planes, *out};
}
std::expected<void, std::string> HeadNormSpatialReference(SpatialRefIO& io) {
  auto out = HeadNormSpatialShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const auto d = static_cast<std::uint64_t>(io.instance.params.Int("head_dim"));
  const bool weightless = io.instance.params.Flag("weightless");
  const auto w_span = !io.weights.empty() ? io.weights[0] : io.kernel;
  if (!out || !elems || io.input.size() != *elems || (!weightless && w_span.size() != d) ||
      (weightless && !w_span.empty()) || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("head norm reference operands differ");
  const auto n = static_cast<std::size_t>(out->width * out->height);
  const auto c = static_cast<std::size_t>(out->channels);
  const double eps = F32(io.instance.params.Real("eps"));
  io.output.resize(io.input.size());
  for (std::uint64_t img = 0; img < out->images; ++img) {
    const auto img_base = static_cast<std::size_t>(img) * n * c;
    for (std::size_t row = 0; row < n; ++row) {
      for (std::uint64_t hi = 0; hi < heads; ++hi) {
        double sq = 0.0;
        for (std::uint64_t k = 0; k < d; ++k) {
          const double v = io.input[img_base + row + (n * static_cast<std::size_t>((hi * d) + k))];
          sq += v * v;
        }
        const double inv = 1.0 / std::sqrt((sq / static_cast<double>(d)) + eps);
        for (std::uint64_t k = 0; k < d; ++k) {
          const std::size_t idx = img_base + row + (n * static_cast<std::size_t>((hi * d) + k));
          const double scale = weightless ? 1.0 : w_span[static_cast<std::size_t>(k)];
          io.output[idx] = io.input[idx] * inv * scale;
        }
      }
    }
  }
  return {};
}
const SpatialOps kNormHeadSpatial{HeadNormSpatialShape, HeadNormSpatialEmit,
                                  HeadNormSpatialReference, 12};

// ---------------------------------------------------------------- denorm.batch
// BatchNorm denormalization: x * sqrt(var + eps) + mean, with weight-backed
// running_mean [channels] and running_var [channels] (e.g. AutoencoderKLFlux2).
constexpr std::array kDenormBatchParams{
    ParamSpec{.name = "channels", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-4},
};
constexpr std::array kDenormBatchRoles{
    WeightRole{.name = "mean", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "var", .encodings = kNormEncodings, .f32_read = true},
};
std::expected<std::vector<RoleShape>, std::string> DenormBatchRoles(const Instance& in) {
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  if (in.site != Site::kLayer || c == 0)
    return std::unexpected("batch denorm requires a layer and positive channels");
  return std::vector{Role(0, {c}), Role(1, {c})};
}
std::expected<SpatialShape, std::string> DenormBatchShape(const Instance& in, SpatialShape shape,
                                                          std::optional<SpatialShape> auxiliary) {
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  if (auxiliary || !SpatialElements(shape) || shape.channels != c || shape.images == 0)
    return std::unexpected("batch denorm input geometry differs from channels");
  return shape;
}
std::expected<SpatialValue, std::string> DenormBatchEmit(SpatialFragment& f) {
  auto out = DenormBatchShape(f.instance, f.shape,
                              f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || f.weights.size() != 2 || f.carry)
    return std::unexpected("batch denorm operands differ");
  auto& b = f.builder;
  const auto c = out->channels;
  const auto mean = b.Reshape(NormScale(b, f.weights[0]), ir::ShapeOf({1, 1, c, 1}));
  const auto var = NormScale(b, f.weights[1]);
  const auto std_dev =
      b.Reshape(b.Unary(b.Scale(var, 1.0F, F32(f.instance.params.Real("eps"))), ir::UnaryFn::kSqrt),
                ir::ShapeOf({1, 1, c, 1}));
  return SpatialValue{b.Add(b.Mul(f.input, std_dev), mean), *out};
}
std::expected<void, std::string> DenormBatchReference(SpatialRefIO& io) {
  auto out = DenormBatchShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  const auto mean_span = !io.weights.empty() ? io.weights[0] : io.kernel;
  const auto var_span = io.weights.size() >= 2 ? io.weights[1] : io.bias;
  if (!out || !elems || io.input.size() != *elems || mean_span.size() != out->channels ||
      var_span.size() != out->channels || !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("batch denorm reference operands differ");
  const auto plane = static_cast<std::size_t>(out->width * out->height);
  const double eps = F32(io.instance.params.Real("eps"));
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i) {
    const auto c = (i / plane) % static_cast<std::size_t>(out->channels);
    const double s = std::sqrt(static_cast<double>(var_span[c]) + eps);
    io.output[i] = (io.input[i] * s) + static_cast<double>(mean_span[c]);
  }
  return {};
}
const SpatialOps kDenormBatchSpatial{DenormBatchShape, DenormBatchEmit, DenormBatchReference, 10};

// ---------------------------------------------------------- unpatchify.spatial
// Supports two modes:
//   1. 2D spatial pixel-shuffle (patch_size > 0): [W, H, C*p*p, N] -> [W*p, H*p, C, N].
//   2. Flat-grid sequence unpatchify (patch_h/patch_w/grid_h/grid_w/channels > 0):
//      [1, gh*gw, ph*pw*ch, 1] -> [1, (gh*ph)*(gw*pw), ch, 1].
constexpr std::array kUnpatchifyParams{
    ParamSpec{.name = "patch_size",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 16,
              .fallback = 0},
    ParamSpec{.name = "patch_h",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 64,
              .fallback = 0},
    ParamSpec{.name = "patch_w",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 64,
              .fallback = 0},
    ParamSpec{.name = "grid_h",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4096,
              .fallback = 0},
    ParamSpec{.name = "grid_w",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4096,
              .fallback = 0},
    ParamSpec{.name = "channels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    ParamSpec{.name = "patch_first",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
};
bool UnpatchifyIsFlatGrid(const Instance& in) {
  return in.params.Int("patch_h") > 0 || in.params.Int("patch_w") > 0 ||
         in.params.Int("grid_h") > 0 || in.params.Int("grid_w") > 0 ||
         in.params.Int("channels") > 0;
}
std::expected<std::vector<RoleShape>, std::string> UnpatchifyRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("unpatchify requires a layer");
  return std::vector<RoleShape>{};
}
std::expected<SpatialShape, std::string> UnpatchifyShape(const Instance& in, SpatialShape shape,
                                                         std::optional<SpatialShape> auxiliary) {
  if (auxiliary) return std::unexpected("unpatchify.spatial takes no side inputs");
  if (UnpatchifyIsFlatGrid(in)) {
    const auto ph = static_cast<std::uint64_t>(in.params.Int("patch_h"));
    const auto pw = static_cast<std::uint64_t>(in.params.Int("patch_w"));
    const auto gh = static_cast<std::uint64_t>(in.params.Int("grid_h"));
    const auto gw = static_cast<std::uint64_t>(in.params.Int("grid_w"));
    const auto ch = static_cast<std::uint64_t>(in.params.Int("channels"));
    if (in.params.Int("patch_size") != 0 || ph == 0 || pw == 0 || gh == 0 || gw == 0 || ch == 0)
      return std::unexpected("unpatchify.spatial flat-grid parameters incomplete or conflicting");
    if (shape.width != 1 || shape.images != 1 || shape.height != gh * gw ||
        shape.channels != ph * pw * ch)
      return std::unexpected("unpatchify.spatial input shape differs from patch grid");
    return SpatialShape{
        .width = 1, .height = (gh * ph) * (gw * pw), .channels = ch, .images = shape.images};
  }
  const auto p =
      static_cast<std::uint64_t>(in.params.Int("patch_size") > 0 ? in.params.Int("patch_size") : 2);
  const auto pp = p * p;
  if (!SpatialElements(shape) || shape.images == 0 || shape.channels % pp != 0)
    return std::unexpected("unpatchify input channels must be divisible by patch_size^2");
  const SpatialShape out{shape.width * p, shape.height * p, shape.channels / pp, shape.images};
  if (!SpatialElements(out)) return std::unexpected("unpatchify output exceeds spatial bounds");
  return out;
}
std::expected<SpatialValue, std::string> UnpatchifyEmit(SpatialFragment& f) {
  auto out = UnpatchifyShape(f.instance, f.shape,
                             f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty() || f.carry)
    return std::unexpected("unpatchify spatial operands differ");
  auto& b = f.builder;
  if (UnpatchifyIsFlatGrid(f.instance)) {
    const auto ph = static_cast<std::uint64_t>(f.instance.params.Int("patch_h"));
    const auto pw = static_cast<std::uint64_t>(f.instance.params.Int("patch_w"));
    const auto gh = static_cast<std::uint64_t>(f.instance.params.Int("grid_h"));
    const auto gw = static_cast<std::uint64_t>(f.instance.params.Int("grid_w"));
    const auto ch = static_cast<std::uint64_t>(f.instance.params.Int("channels"));
    const ir::TensorId a = b.Reshape(f.input, Shape({gw, gh, pw * ch, ph}));
    const ir::TensorId b1 = b.Cont(b.Permute(a, {0, 2, 3, 1}));
    const ir::TensorId c = b.Reshape(b1, Shape({gw, gh * ph, ch, pw}));
    const ir::TensorId d = b.Cont(b.Permute(c, {1, 2, 3, 0}));
    const ir::TensorId res = b.Reshape(d, Shape({1, (gh * ph) * (gw * pw), ch, 1}));
    return SpatialValue{.tensor = res, .shape = *out};
  }
  const auto p = static_cast<std::uint64_t>(
      f.instance.params.Int("patch_size") > 0 ? f.instance.params.Int("patch_size") : 2);
  const auto w = f.shape.width;
  const auto h = f.shape.height;
  const auto c_out = out->channels;
  const auto n = out->images;
  auto src = b.Cont(f.input);
  if (f.instance.params.Flag("patch_first")) {
    // Channel layout [ph, pw, C_out] (C_out fastest) -> [C_out, ph, pw] (pw fastest).
    const auto split = b.Reshape(src, ir::ShapeOf({w * h, c_out, p * p, n}));
    src = b.Cont(b.Permute(split, {0, 2, 1, 3}));
  }
  // [W, H, p_w, p_h * C_out * N] -> [p_w, W, H, p_h * C_out * N] -> [W*p, H, p_h, C_out*N]
  // -> [W*p, p_h, H, C_out*N] -> [W*p, H*p, C_out, N]
  const auto a = b.Reshape(src, ir::ShapeOf({w, h, p, p * c_out * n}));
  const auto b1 = b.Cont(b.Permute(a, {1, 2, 0, 3}));
  const auto c1 = b.Reshape(b1, ir::ShapeOf({w * p, h, p, c_out * n}));
  const auto d1 = b.Cont(b.Permute(c1, {0, 2, 1, 3}));
  return SpatialValue{b.Reshape(d1, ir::ShapeOf({w * p, h * p, c_out, n})), *out};
}
std::expected<void, std::string> UnpatchifyReference(SpatialRefIO& io) {
  auto out = UnpatchifyShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !elems || io.input.size() != *elems || !io.kernel.empty() || !io.bias.empty() ||
      !io.auxiliary.empty() || !io.carry.empty())
    return std::unexpected("unpatchify reference operands differ");
  if (UnpatchifyIsFlatGrid(io.instance)) {
    const auto ph = static_cast<std::size_t>(io.instance.params.Int("patch_h"));
    const auto pw = static_cast<std::size_t>(io.instance.params.Int("patch_w"));
    const auto gh = static_cast<std::size_t>(io.instance.params.Int("grid_h"));
    const auto gw = static_cast<std::size_t>(io.instance.params.Int("grid_w"));
    const auto ch = static_cast<std::size_t>(io.instance.params.Int("channels"));
    const std::size_t in_rows = gh * gw;
    const std::size_t out_w = gw * pw;
    const std::size_t out_rows = (gh * ph) * out_w;
    io.output.assign(out_rows * ch, 0.0);
    for (std::size_t ht = 0; ht < gh; ++ht)
      for (std::size_t wt = 0; wt < gw; ++wt)
        for (std::size_t p_y = 0; p_y < ph; ++p_y)
          for (std::size_t p_x = 0; p_x < pw; ++p_x)
            for (std::size_t c = 0; c < ch; ++c) {
              const std::size_t src =
                  ((ht * gw) + wt) + (in_rows * ((((p_y * pw) + p_x) * ch) + c));
              const std::size_t dst =
                  (((ht * ph) + p_y) * out_w) + ((wt * pw) + p_x) + (out_rows * c);
              io.output[dst] = io.input[src];
            }
    return {};
  }
  const auto p = static_cast<std::uint64_t>(
      io.instance.params.Int("patch_size") > 0 ? io.instance.params.Int("patch_size") : 2);
  const auto w = io.shape.width;
  const auto h = io.shape.height;
  const auto c_in = io.shape.channels;
  const auto c_out = out->channels;
  const auto ow = out->width;
  const auto oh = out->height;
  const bool patch_first = io.instance.params.Flag("patch_first");
  io.output.resize(io.input.size());
  for (std::uint64_t n = 0; n < out->images; ++n)
    for (std::uint64_t c = 0; c < c_out; ++c)
      for (std::uint64_t y = 0; y < h; ++y)
        for (std::uint64_t ph = 0; ph < p; ++ph)
          for (std::uint64_t x = 0; x < w; ++x)
            for (std::uint64_t pw = 0; pw < p; ++pw) {
              const auto ci =
                  patch_first ? (((ph * p) + pw) * c_out) + c : (c * p * p) + (ph * p) + pw;
              const auto in_idx = x + (w * (y + (h * (ci + (c_in * n)))));
              const auto out_idx =
                  ((x * p) + pw) + (ow * (((y * p) + ph) + (oh * (c + (c_out * n)))));
              io.output[static_cast<std::size_t>(out_idx)] =
                  io.input[static_cast<std::size_t>(in_idx)];
            }
  return {};
}
const SpatialOps kUnpatchifySpatial{UnpatchifyShape, UnpatchifyEmit, UnpatchifyReference, 11};

// ------------------------------------------------------------ norm.pixel
// Weightless per-pixel RMSNorm along channels: x / sqrt(mean(x^2, dim=C) + eps),
// with optional SiLU activation (LTX-2.5 CausalVideoAutoencoder PerChannelRMSNorm).
constexpr std::array kPixelNormParams{
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1.0,
              .fallback = 1e-8},
    ParamSpec{.name = "silu",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
};
std::expected<std::vector<RoleShape>, std::string> PixelNormRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("pixel norm requires a layer");
  return std::vector<RoleShape>{};
}
std::expected<SpatialShape, std::string> PixelNormShape(const Instance& /*in*/, SpatialShape shape,
                                                        std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(shape))
    return std::unexpected("pixel norm takes one bounded spatial tensor");
  return shape;
}
std::expected<SpatialValue, std::string> PixelNormEmit(SpatialFragment& f) {
  auto out = PixelNormShape(f.instance, f.shape,
                            f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty()) return std::unexpected("pixel norm roles or shape differ");
  auto& b = f.builder;
  const auto eps = F32(f.instance.params.Real("eps"));
  // WHCN [W, H, C, N] -> [C, W, H, N] -> RmsNorm(dim=0) -> [W, H, C, N]
  ir::TensorId t = b.Cont(b.Permute(f.input, {1, 2, 0, 3}));
  t = b.RmsNorm(t, eps);
  if (f.instance.params.Flag("silu")) t = b.Unary(t, ir::UnaryFn::kSilu);
  t = b.Cont(b.Permute(t, {2, 0, 1, 3}));
  return SpatialValue{t, *out};
}
std::expected<void, std::string> PixelNormReference(SpatialRefIO& io) {
  auto out = PixelNormShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  if (!out || !elems || io.input.size() != *elems)
    return std::unexpected("pixel norm reference sizes differ");
  const double eps = F32(io.instance.params.Real("eps"));
  const bool silu = io.instance.params.Flag("silu");
  const auto w = out->width;
  const auto h = out->height;
  const auto c = out->channels;
  const auto n = out->images;
  io.output.assign(io.input.size(), 0.0);
  for (std::uint64_t ni = 0; ni < n; ++ni)
    for (std::uint64_t y = 0; y < h; ++y)
      for (std::uint64_t x = 0; x < w; ++x) {
        double mean_sq = 0.0;
        for (std::uint64_t ci = 0; ci < c; ++ci) {
          const double v = io.input[x + (w * (y + (h * (ci + (c * ni)))))];
          mean_sq += v * v;
        }
        mean_sq /= static_cast<double>(c);
        const double inv = 1.0 / std::sqrt(mean_sq + eps);
        for (std::uint64_t ci = 0; ci < c; ++ci) {
          const auto idx = x + (w * (y + (h * (ci + (c * ni)))));
          double v = io.input[idx] * inv;
          if (silu) v /= 1.0 + std::exp(-v);
          io.output[idx] = v;
        }
      }
  return {};
}
const SpatialOps kNormPixelSpatial{PixelNormShape, PixelNormEmit, PixelNormReference, 6};

// ------------------------------------------------ upsample.depth_to_space_3d
// 3D spatiotemporal depth-to-space (pixel shuffle) over WHCN [W, H, C_in, T]:
// C_in = C_out * stride_t * stride_h * stride_w -> [W*sw, H*sh, C_out, T*st - trim_t].
// When swap_hw is true, the innermost spatial sub-indices are (sh, sw) instead of (sw, sh)
// (matching LTX2VideoDecoder3d conv_out unpatchify permute(0, 1, 5, 2, 6, 4, 7, 3)).
constexpr std::array kD2s3dParams{
    ParamSpec{.name = "stride_t",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 4,
              .fallback = 1},
    ParamSpec{.name = "stride_h",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 8,
              .fallback = 1},
    ParamSpec{.name = "stride_w",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 8,
              .fallback = 1},
    ParamSpec{.name = "trim_t",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 3,
              .fallback = 0},
    ParamSpec{.name = "swap_hw",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
};
std::expected<std::vector<RoleShape>, std::string> D2s3dRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("depth_to_space_3d requires a layer");
  return std::vector<RoleShape>{};
}
std::expected<SpatialShape, std::string> D2s3dShape(const Instance& in, SpatialShape shape,
                                                    std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(shape))
    return std::unexpected("depth_to_space_3d takes one bounded spatial tensor");
  const auto st = static_cast<std::uint64_t>(in.params.Int("stride_t"));
  const auto sh = static_cast<std::uint64_t>(in.params.Int("stride_h"));
  const auto sw = static_cast<std::uint64_t>(in.params.Int("stride_w"));
  const auto trim_t = static_cast<std::uint64_t>(in.params.Int("trim_t"));
  const auto factor = st * sh * sw;
  if (shape.channels % factor != 0 || shape.images * st <= trim_t)
    return std::unexpected("depth_to_space_3d channels or frames incompatible with strides");
  SpatialShape out{shape.width * sw, shape.height * sh, shape.channels / factor,
                   (shape.images * st) - trim_t};
  if (!SpatialElements(out)) return std::unexpected("depth_to_space_3d output exceeds bound");
  return out;
}
std::expected<SpatialValue, std::string> D2s3dEmit(SpatialFragment& f) {
  auto out = D2s3dShape(f.instance, f.shape,
                        f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty()) return std::unexpected("depth_to_space_3d roles or shape differ");
  auto& b = f.builder;
  const auto st = static_cast<std::uint64_t>(f.instance.params.Int("stride_t"));
  const auto sh = static_cast<std::uint64_t>(f.instance.params.Int("stride_h"));
  const auto sw = static_cast<std::uint64_t>(f.instance.params.Int("stride_w"));
  const auto trim_t = static_cast<std::uint64_t>(f.instance.params.Int("trim_t"));
  const bool swap_hw = f.instance.params.Flag("swap_hw");
  const auto w = f.shape.width;
  const auto h = f.shape.height;
  const auto t = f.shape.images;
  const auto c_out = out->channels;
  ir::TensorId x = b.Cont(f.input);
  if (swap_hw && sh > 1 && sw > 1) {
    // Channel order is (sh fastest, then sw, then st*c_out) -> swap sh and sw.
    x = b.Reshape(x, ir::ShapeOf({w * h, sh, sw, st * c_out * t}));
    x = b.Cont(b.Permute(x, {0, 2, 1, 3}));
    x = b.Reshape(x, ir::ShapeOf({w, h, sw * sh * st * c_out, t}));
  }
  const auto c1 = sh * st * c_out;
  // 1. Expand W -> W * sw: [W, H, sw*c1, T] -> [W*sw, c1, H, T]
  if (sw > 1) {
    x = b.Cont(b.Permute(x, {0, 2, 1, 3}));
    x = b.Reshape(x, ir::ShapeOf({w, sw, c1, h * t}));
    x = b.Cont(b.Permute(x, {1, 0, 2, 3}));
    x = b.Reshape(x, ir::ShapeOf({w * sw, c1, h, t}));
  } else {
    x = b.Cont(b.Permute(x, {0, 2, 1, 3}));
  }
  const auto w2 = w * sw;
  const auto c2 = st * c_out;
  // 2. Expand H -> H * sh: [W2, sh*c2, H, T] -> [W2, T, H*sh, c2]
  if (sh > 1) {
    x = b.Cont(b.Permute(x, {0, 2, 3, 1}));
    x = b.Reshape(x, ir::ShapeOf({w2 * t, sh, c2, h}));
    x = b.Cont(b.Permute(x, {0, 1, 3, 2}));
    x = b.Reshape(x, ir::ShapeOf({w2, t, h * sh, c2}));
  } else {
    x = b.Cont(b.Permute(x, {0, 3, 2, 1}));
  }
  const auto h2 = h * sh;
  // 3. Expand T -> T * st: [W2, T, H2, st*c_out] -> [W2, H2, c_out, T*st]
  x = b.Cont(b.Permute(x, {0, 2, 1, 3}));
  if (st > 1) {
    x = b.Reshape(x, ir::ShapeOf({w2 * h2, t, st, c_out}));
    x = b.Cont(b.Permute(x, {0, 2, 1, 3}));
    x = b.Reshape(x, ir::ShapeOf({w2, h2, st * t, c_out}));
  }
  x = b.Cont(b.Permute(x, {0, 1, 3, 2}));
  // 4. Optional temporal trim
  if (trim_t > 0) {
    const std::uint64_t t2 = t * st;
    const std::uint64_t frame_bytes = w2 * h2 * c_out * 4;
    const std::array<std::uint64_t, format::kMaxDims> strides{4, w2 * 4, w2 * h2 * 4, frame_bytes};
    x = b.Cont(b.View(x, ir::ShapeOf({w2, h2, c_out, t2 - trim_t}), strides, trim_t * frame_bytes));
  }
  return SpatialValue{x, *out};
}
std::expected<void, std::string> D2s3dReference(SpatialRefIO& io) {
  auto out = D2s3dShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  const auto in_elems = SpatialElements(io.shape);
  if (!out || !elems || !in_elems || io.input.size() != *in_elems)
    return std::unexpected("depth_to_space_3d reference sizes differ");
  const auto st = static_cast<std::uint64_t>(io.instance.params.Int("stride_t"));
  const auto sh = static_cast<std::uint64_t>(io.instance.params.Int("stride_h"));
  const auto sw = static_cast<std::uint64_t>(io.instance.params.Int("stride_w"));
  const auto trim_t = static_cast<std::uint64_t>(io.instance.params.Int("trim_t"));
  const bool swap_hw = io.instance.params.Flag("swap_hw");
  const auto w = io.shape.width;
  const auto h = io.shape.height;
  const auto c_in = io.shape.channels;
  const auto t = io.shape.images;
  const auto ow = out->width;
  const auto oh = out->height;
  const auto c_out = out->channels;
  io.output.assign(static_cast<std::size_t>(*elems), 0.0);
  for (std::uint64_t ti = 0; ti < t; ++ti)
    for (std::uint64_t dt = 0; dt < st; ++dt) {
      const std::uint64_t ot = (ti * st) + dt;
      if (ot < trim_t) continue;
      const std::uint64_t ot_trimmed = ot - trim_t;
      for (std::uint64_t co = 0; co < c_out; ++co)
        for (std::uint64_t y = 0; y < h; ++y)
          for (std::uint64_t dy = 0; dy < sh; ++dy)
            for (std::uint64_t x = 0; x < w; ++x)
              for (std::uint64_t dx = 0; dx < sw; ++dx) {
                const auto ci = swap_hw ? dy + (sh * (dx + (sw * (dt + (st * co)))))
                                        : dx + (sw * (dy + (sh * (dt + (st * co)))));
                const auto in_idx = x + (w * (y + (h * (ci + (c_in * ti)))));
                const auto out_idx =
                    ((x * sw) + dx) + (ow * (((y * sh) + dy) + (oh * (co + (c_out * ot_trimmed)))));
                io.output[static_cast<std::size_t>(out_idx)] =
                    io.input[static_cast<std::size_t>(in_idx)];
              }
    }
  return {};
}
const SpatialOps kD2s3dSpatial{D2s3dShape, D2s3dEmit, D2s3dReference, 28};

// ---------------------------------------------- downsample.space_to_depth_3d
// Inverse of upsample.depth_to_space_3d over WHCN [W, H, C_in, T]:
// prepends pad_t copies of frame 0, folds (stride_t, stride_h, stride_w) into
// channels, and optionally averages consecutive groups of group_mean channels
// (LTX-2.5 CausalVideoAutoencoder input patchify and SpaceToDepthDownsample).
constexpr std::array kS2d3dParams{
    ParamSpec{.name = "stride_t",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 4,
              .fallback = 1},
    ParamSpec{.name = "stride_h",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 8,
              .fallback = 1},
    ParamSpec{.name = "stride_w",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 8,
              .fallback = 1},
    ParamSpec{.name = "pad_t",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 3,
              .fallback = 0},
    ParamSpec{.name = "swap_hw",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
    ParamSpec{.name = "group_mean",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 16,
              .fallback = 1},
};
std::expected<std::vector<RoleShape>, std::string> S2d3dRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("space_to_depth_3d requires a layer");
  return std::vector<RoleShape>{};
}
std::expected<SpatialShape, std::string> S2d3dShape(const Instance& in, SpatialShape shape,
                                                    std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(shape))
    return std::unexpected("space_to_depth_3d takes one bounded spatial tensor");
  const auto st = static_cast<std::uint64_t>(in.params.Int("stride_t"));
  const auto sh = static_cast<std::uint64_t>(in.params.Int("stride_h"));
  const auto sw = static_cast<std::uint64_t>(in.params.Int("stride_w"));
  const auto pad_t = static_cast<std::uint64_t>(in.params.Int("pad_t"));
  const auto group_mean = static_cast<std::uint64_t>(in.params.Int("group_mean"));
  const auto t_pad = shape.images + pad_t;
  const auto factor = st * sh * sw;
  std::uint64_t c_packed = 0;
  if (shape.width % sw != 0 || shape.height % sh != 0 || t_pad % st != 0 ||
      __builtin_mul_overflow(shape.channels, factor, &c_packed) || c_packed % group_mean != 0)
    return std::unexpected("space_to_depth_3d shape incompatible with strides or group_mean");
  const SpatialShape packed{shape.width / sw, shape.height / sh, c_packed, t_pad / st};
  const SpatialShape out{packed.width, packed.height, c_packed / group_mean, packed.images};
  if (!SpatialElements(packed) || !SpatialElements(out))
    return std::unexpected("space_to_depth_3d output exceeds bound");
  return out;
}
std::expected<SpatialValue, std::string> S2d3dEmit(SpatialFragment& f) {
  auto out = S2d3dShape(f.instance, f.shape,
                        f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.weights.empty()) return std::unexpected("space_to_depth_3d roles or shape differ");
  auto& b = f.builder;
  const auto st = static_cast<std::uint64_t>(f.instance.params.Int("stride_t"));
  const auto sh = static_cast<std::uint64_t>(f.instance.params.Int("stride_h"));
  const auto sw = static_cast<std::uint64_t>(f.instance.params.Int("stride_w"));
  const auto pad_t = static_cast<std::uint64_t>(f.instance.params.Int("pad_t"));
  const bool swap_hw = f.instance.params.Flag("swap_hw");
  const auto group_mean = static_cast<std::uint64_t>(f.instance.params.Int("group_mean"));
  const auto w = f.shape.width;
  const auto h = f.shape.height;
  const auto c_in = f.shape.channels;
  const auto w2 = out->width;
  const auto h2 = out->height;
  const auto t_out = out->images;
  const auto c_out = out->channels;
  ir::TensorId x = b.Cont(f.input);
  if (pad_t > 0) {
    const std::uint64_t frame_bytes = w * h * c_in * 4;
    const std::array<std::uint64_t, format::kMaxDims> strides{4, w * 4, w * h * 4, frame_bytes};
    const ir::TensorId first = b.View(x, ir::ShapeOf({w, h, c_in, 1}), strides, 0);
    ir::TensorId pad = first;
    for (std::uint64_t i = 1; i < pad_t; ++i) pad = b.Concat(pad, first, 3);
    x = b.Cont(b.Concat(pad, x, 3));
  }
  const auto c1 = st * c_in;
  if (st > 1) {
    x = b.Reshape(x, ir::ShapeOf({w * h, c_in, st, t_out}));
    x = b.Cont(b.Permute(x, {0, 2, 1, 3}));
    x = b.Reshape(x, ir::ShapeOf({w, h, c1, t_out}));
  }
  const auto c2 = sh * c1;
  if (sh > 1) {
    x = b.Reshape(x, ir::ShapeOf({w, sh, h2, c1 * t_out}));
    x = b.Cont(b.Permute(x, {0, 2, 1, 3}));
    x = b.Reshape(x, ir::ShapeOf({w, h2, c2, t_out}));
  }
  const auto c_packed = sw * c2;
  if (sw > 1) {
    x = b.Reshape(x, ir::ShapeOf({sw, w2, h2, c2 * t_out}));
    x = b.Cont(b.Permute(x, {2, 0, 1, 3}));
    x = b.Reshape(x, ir::ShapeOf({w2, h2, c_packed, t_out}));
  }
  if (swap_hw && sh > 1 && sw > 1) {
    x = b.Reshape(x, ir::ShapeOf({w2 * h2, sw, sh, c1 * t_out}));
    x = b.Cont(b.Permute(x, {0, 2, 1, 3}));
    x = b.Reshape(x, ir::ShapeOf({w2, h2, c_packed, t_out}));
  }
  if (group_mean > 1) {
    x = b.Reshape(x, ir::ShapeOf({w2 * h2, group_mean, c_out, t_out}));
    x = b.Cont(b.Permute(x, {1, 0, 2, 3}));
    x = b.SumRows(x);
    x = b.Scale(x, 1.0F / static_cast<float>(group_mean));
    x = b.Reshape(x, ir::ShapeOf({w2, h2, c_out, t_out}));
  }
  return SpatialValue{x, *out};
}
std::expected<void, std::string> S2d3dReference(SpatialRefIO& io) {
  auto out = S2d3dShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  const auto in_elems = SpatialElements(io.shape);
  if (!out || !elems || !in_elems || io.input.size() != *in_elems)
    return std::unexpected("space_to_depth_3d reference sizes differ");
  const auto st = static_cast<std::uint64_t>(io.instance.params.Int("stride_t"));
  const auto sh = static_cast<std::uint64_t>(io.instance.params.Int("stride_h"));
  const auto sw = static_cast<std::uint64_t>(io.instance.params.Int("stride_w"));
  const auto pad_t = static_cast<std::uint64_t>(io.instance.params.Int("pad_t"));
  const bool swap_hw = io.instance.params.Flag("swap_hw");
  const auto group_mean = static_cast<std::uint64_t>(io.instance.params.Int("group_mean"));
  const auto w = io.shape.width;
  const auto h = io.shape.height;
  const auto c_in = io.shape.channels;
  const auto w2 = out->width;
  const auto h2 = out->height;
  const auto c_out = out->channels;
  const auto t_out = out->images;
  const auto c_packed = c_out * group_mean;
  std::vector<double> packed(static_cast<std::size_t>(w2 * h2 * c_packed * t_out), 0.0);
  for (std::uint64_t ot = 0; ot < t_out; ++ot)
    for (std::uint64_t dt = 0; dt < st; ++dt) {
      const std::uint64_t pt = (ot * st) + dt;
      const std::uint64_t ti = pt < pad_t ? 0 : pt - pad_t;
      for (std::uint64_t ci = 0; ci < c_in; ++ci)
        for (std::uint64_t oy = 0; oy < h2; ++oy)
          for (std::uint64_t dy = 0; dy < sh; ++dy)
            for (std::uint64_t ox = 0; ox < w2; ++ox)
              for (std::uint64_t dx = 0; dx < sw; ++dx) {
                const auto cp = swap_hw ? dy + (sh * (dx + (sw * (dt + (st * ci)))))
                                        : dx + (sw * (dy + (sh * (dt + (st * ci)))));
                const auto in_idx =
                    ((ox * sw) + dx) + (w * (((oy * sh) + dy) + (h * (ci + (c_in * ti)))));
                const auto pack_idx = ox + (w2 * (oy + (h2 * (cp + (c_packed * ot)))));
                packed[static_cast<std::size_t>(pack_idx)] =
                    io.input[static_cast<std::size_t>(in_idx)];
              }
    }
  if (group_mean == 1) {
    io.output = std::move(packed);
    return {};
  }
  io.output.assign(static_cast<std::size_t>(*elems), 0.0);
  const auto plane = w2 * h2;
  const double inv_g = 1.0 / static_cast<double>(group_mean);
  for (std::uint64_t ot = 0; ot < t_out; ++ot)
    for (std::uint64_t co = 0; co < c_out; ++co)
      for (std::uint64_t p = 0; p < plane; ++p) {
        double sum = 0.0;
        for (std::uint64_t g = 0; g < group_mean; ++g) {
          const auto cp = g + (group_mean * co);
          sum += packed[static_cast<std::size_t>(p + (plane * (cp + (c_packed * ot))))];
        }
        io.output[static_cast<std::size_t>(p + (plane * (co + (c_out * ot))))] = sum * inv_g;
      }
  return {};
}
const SpatialOps kS2d3dSpatial{S2d3dShape, S2d3dEmit, S2d3dReference, 32};

// ---------------------------------------------------------------- bias.add
// Adds a learned 1D or 2D table weight [cols, rows] (rows * cols == channels)
// along the channel axis of [W, H, C, N] (e.g. LTX-2.5 AdaLN scale_shift_table).
constexpr std::array kBiasAddParams{
    ParamSpec{.name = "cols", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "rows",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 64,
              .fallback = 1},
};
constexpr std::array kBiasAddRoles{
    WeightRole{.name = "bias", .encodings = kNormEncodings, .f32_read = true},
};
std::expected<std::vector<RoleShape>, std::string> BiasAddRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("bias.add requires a layer");
  const auto cols = static_cast<std::uint64_t>(in.params.Int("cols"));
  const auto rows = static_cast<std::uint64_t>(in.params.Int("rows"));
  if (rows == 1) return std::vector{Role(0, {cols})};
  return std::vector{Role(0, {cols, rows})};
}
std::expected<SpatialShape, std::string> BiasAddShape(const Instance& in, SpatialShape shape,
                                                      std::optional<SpatialShape> auxiliary) {
  const auto cols = static_cast<std::uint64_t>(in.params.Int("cols"));
  const auto rows = static_cast<std::uint64_t>(in.params.Int("rows"));
  if (auxiliary || !SpatialElements(shape) || shape.channels != cols * rows)
    return std::unexpected("bias.add channels must equal cols * rows");
  return shape;
}
std::expected<SpatialValue, std::string> BiasAddEmit(SpatialFragment& f) {
  auto out = BiasAddShape(f.instance, f.shape,
                          f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || f.weights.size() != 1) return std::unexpected("bias.add roles or shape differ");
  auto& b = f.builder;
  ir::TensorId bias = NormScale(b, f.weights[0]);
  bias = b.Reshape(b.Cont(bias), ir::ShapeOf({1, 1, out->channels, 1}));
  return SpatialValue{b.Add(f.input, bias), *out};
}
std::expected<void, std::string> BiasAddReference(SpatialRefIO& io) {
  auto out = BiasAddShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  const auto w = !io.weights.empty() ? io.weights[0] : io.kernel;
  if (!out || !elems || io.input.size() != *elems || w.size() != out->channels)
    return std::unexpected("bias.add reference sizes differ");
  const auto plane = out->width * out->height;
  io.output.resize(io.input.size());
  for (std::uint64_t n = 0; n < out->images; ++n)
    for (std::uint64_t c = 0; c < out->channels; ++c)
      for (std::uint64_t p = 0; p < plane; ++p) {
        const auto idx = p + (plane * (c + (out->channels * n)));
        io.output[idx] = io.input[idx] + w[static_cast<std::size_t>(c)];
      }
  return {};
}
const SpatialOps kBiasAddSpatial{BiasAddShape, BiasAddEmit, BiasAddReference, 5};

// ------------------------------------------------------------- denorm.stats
// Weight-backed per-channel affine normalization on [W, H, C, N]:
//   invert = false: x * std + mean (VAE decoder denormalization)
//   invert = true:  (x - mean) / std (VAE encoder normalization)
constexpr std::array kDenormStatsParams{
    ParamSpec{.name = "channels", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "invert",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
};
constexpr std::array kDenormStatsRoles{
    WeightRole{.name = "mean", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "std", .encodings = kNormEncodings, .f32_read = true},
};
std::expected<std::vector<RoleShape>, std::string> DenormStatsRoles(const Instance& in) {
  if (in.site != Site::kLayer) return std::unexpected("denorm.stats requires a layer");
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  return std::vector{Role(0, {c}), Role(1, {c})};
}
std::expected<SpatialShape, std::string> DenormStatsShape(const Instance& in, SpatialShape shape,
                                                          std::optional<SpatialShape> auxiliary) {
  const auto c = static_cast<std::uint64_t>(in.params.Int("channels"));
  if (auxiliary || !SpatialElements(shape) || shape.channels != c)
    return std::unexpected("denorm.stats channels differ");
  return shape;
}
std::expected<SpatialValue, std::string> DenormStatsEmit(SpatialFragment& f) {
  auto out = DenormStatsShape(f.instance, f.shape,
                              f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || f.weights.size() != 2) return std::unexpected("denorm.stats roles or shape differ");
  auto& b = f.builder;
  const ir::TensorId mean =
      b.Reshape(NormScale(b, f.weights[0]), ir::ShapeOf({1, 1, out->channels, 1}));
  const ir::TensorId st =
      b.Reshape(NormScale(b, f.weights[1]), ir::ShapeOf({1, 1, out->channels, 1}));
  if (f.instance.params.Flag("invert")) {
    return SpatialValue{b.Div(b.Sub(f.input, mean), st), *out};
  }
  return SpatialValue{b.Add(b.Mul(f.input, st), mean), *out};
}
std::expected<void, std::string> DenormStatsReference(SpatialRefIO& io) {
  auto out = DenormStatsShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  const auto mean_span = io.weights.size() >= 2 ? io.weights[0] : io.kernel;
  const auto std_span = io.weights.size() >= 2 ? io.weights[1] : io.bias;
  if (!out || !elems || io.input.size() != *elems || mean_span.size() != out->channels ||
      std_span.size() != out->channels)
    return std::unexpected("denorm.stats reference sizes differ");
  const bool invert = io.instance.params.Flag("invert");
  const auto plane = out->width * out->height;
  io.output.resize(io.input.size());
  for (std::uint64_t n = 0; n < out->images; ++n)
    for (std::uint64_t c = 0; c < out->channels; ++c)
      for (std::uint64_t p = 0; p < plane; ++p) {
        const auto idx = p + (plane * (c + (out->channels * n)));
        const double m = mean_span[static_cast<std::size_t>(c)];
        const double s = std_span[static_cast<std::size_t>(c)];
        io.output[idx] = invert ? ((io.input[idx] - m) / s) : ((io.input[idx] * s) + m);
      }
  return {};
}
const SpatialOps kDenormStatsSpatial{DenormStatsShape, DenormStatsEmit, DenormStatsReference, 8};

// Applies precomputed cos/sin partial RoPE (rotate_half over the leading
// rotary_dim channels of each head, passing the remaining head_dim - rotary_dim
// channels through unchanged).
// Input:     [W, H, heads * head_dim, images] F32
// Auxiliary: [W * H, 1, 2 * rotary_dim, 1 or images] F32 (first rotary_dim = cos,
//            second rotary_dim = sin)
constexpr std::array kRopeTableParams{
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "head_dim", .type = ParamType::kInt, .least = 2, .most = 4096},
    ParamSpec{.name = "rotary_dim", .type = ParamType::kInt, .least = 2, .most = 4096},
};
std::expected<std::vector<RoleShape>, std::string> RopeTableRoles(const Instance& in) {
  const auto d = static_cast<std::uint64_t>(in.params.Int("head_dim"));
  const auto r = static_cast<std::uint64_t>(in.params.Int("rotary_dim"));
  if (in.site != Site::kLayer || d == 0 || r == 0 || (r % 2) != 0 || r > d)
    return std::unexpected("rope.table requires a layer and even rotary_dim <= head_dim");
  return std::vector<RoleShape>{};
}
std::expected<SpatialShape, std::string> RopeTableShape(const Instance& in, SpatialShape shape,
                                                        std::optional<SpatialShape> auxiliary) {
  const auto h = static_cast<std::uint64_t>(in.params.Int("heads"));
  const auto d = static_cast<std::uint64_t>(in.params.Int("head_dim"));
  const auto r = static_cast<std::uint64_t>(in.params.Int("rotary_dim"));
  const auto pixels = shape.width * shape.height;
  const bool aux_ok = auxiliary && (*auxiliary == SpatialShape{pixels, 1, 2 * r, 1} ||
                                    *auxiliary == SpatialShape{pixels, 1, 2 * r, shape.images} ||
                                    *auxiliary == SpatialShape{1, pixels, 2 * r, 1} ||
                                    *auxiliary == SpatialShape{1, pixels, 2 * r, shape.images});
  if (!SpatialElements(shape) || shape.channels != h * d || shape.images == 0 || (r % 2) != 0 ||
      r > d || !aux_ok)
    return std::unexpected("rope.table input or cos/sin table geometry differs");
  return shape;
}
std::expected<SpatialValue, std::string> RopeTableEmit(SpatialFragment& f) {
  auto out = RopeTableShape(f.instance, f.shape,
                            f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || !f.auxiliary || !f.weights.empty() || f.carry)
    return std::unexpected("rope.table spatial operands differ");
  auto& b = f.builder;
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const auto dim = static_cast<std::uint64_t>(f.instance.params.Int("head_dim"));
  const auto rdim = static_cast<std::uint64_t>(f.instance.params.Int("rotary_dim"));
  const auto half = rdim / 2;
  const auto pixels = out->width * out->height;
  const auto channels = out->channels;
  const auto imgs = out->images;
  const auto c_imgs = f.auxiliary->shape.images;

  // x: [W, H, C, imgs] -> [pixels, C, imgs] -> [C, pixels, imgs] -> [dim, heads, pixels, imgs]
  // -> permute [dim, pixels, heads, imgs] so dim=0 is channel and dim=1 is pixel (broadcasts
  // cos/sin).
  const auto x_rows =
      b.Cont(b.Transpose(b.Reshape(b.Cont(f.input), ir::ShapeOf({pixels, channels, imgs}))));
  const auto x = b.Cont(b.Permute(b.Reshape(x_rows, ir::ShapeOf({dim, heads, pixels, imgs})),
                                  {0, 2, 1, 3}));  // [dim, pixels, heads, imgs]

  // auxiliary: [pixels, 1, 2*rdim, c_imgs] -> [2*rdim, pixels, c_imgs]
  const auto tbl = b.Cont(
      b.Transpose(b.Reshape(b.Cont(f.auxiliary->tensor), ir::ShapeOf({pixels, 2 * rdim, c_imgs}))));
  const std::array<std::uint64_t, 4> t_nb{4, 2 * rdim * 4, 2 * rdim * pixels * 4,
                                          2 * rdim * pixels * 4};
  const auto cos_t = b.Reshape(b.Cont(b.View(tbl, ir::ShapeOf({rdim, pixels, c_imgs}), t_nb, 0)),
                               ir::ShapeOf({rdim, pixels, 1, c_imgs}));
  const auto sin_t =
      b.Reshape(b.Cont(b.View(tbl, ir::ShapeOf({rdim, pixels, c_imgs}), t_nb, rdim * 4)),
                ir::ShapeOf({rdim, pixels, 1, c_imgs}));

  const std::array<std::uint64_t, 4> x_nb{4, dim * 4, dim * pixels * 4, dim * pixels * heads * 4};
  const auto x_rot =
      rdim == dim ? x : b.Cont(b.View(x, ir::ShapeOf({rdim, pixels, heads, imgs}), x_nb, 0));
  const std::array<std::uint64_t, 4> r_nb{4, rdim * 4, rdim * pixels * 4,
                                          rdim * pixels * heads * 4};
  const auto x1 = b.Cont(b.View(x_rot, ir::ShapeOf({half, pixels, heads, imgs}), r_nb, 0));
  const auto x2 = b.Cont(b.View(x_rot, ir::ShapeOf({half, pixels, heads, imgs}), r_nb, half * 4));
  const auto x_half = b.Concat(b.Scale(x2, -1.0F), x1, 0);
  auto rotated = b.Add(b.Mul(x_rot, cos_t), b.Mul(x_half, sin_t));
  if (rdim < dim) {
    const auto x_pass =
        b.Cont(b.View(x, ir::ShapeOf({dim - rdim, pixels, heads, imgs}), x_nb, rdim * 4));
    rotated = b.Concat(rotated, x_pass, 0);
  }
  // Back to [dim, heads, pixels, imgs] -> [C, pixels, imgs] -> [W, H, C, imgs]
  const auto back =
      b.Reshape(b.Cont(b.Permute(rotated, {0, 2, 1, 3})), ir::ShapeOf({channels, pixels, imgs}));
  const auto planes =
      b.Cont(b.Transpose(back), ir::ShapeOf({out->width, out->height, channels, imgs}));
  return SpatialValue{planes, *out};
}
std::expected<void, std::string> RopeTableReference(SpatialRefIO& io) {
  auto out = RopeTableShape(io.instance, io.shape, io.auxiliary_shape);
  const auto elems = out ? SpatialElements(*out) : std::nullopt;
  const auto aux_elems = io.auxiliary_shape ? SpatialElements(*io.auxiliary_shape) : std::nullopt;
  if (!out || !elems || !aux_elems || io.input.size() != *elems ||
      io.auxiliary.size() != *aux_elems || !io.weights.empty() || !io.carry.empty())
    return std::unexpected("rope.table reference operands differ");
  const auto heads = static_cast<std::uint64_t>(io.instance.params.Int("heads"));
  const auto dim = static_cast<std::uint64_t>(io.instance.params.Int("head_dim"));
  const auto rdim = static_cast<std::uint64_t>(io.instance.params.Int("rotary_dim"));
  const auto half = rdim / 2;
  const auto pixels = out->width * out->height;
  const auto c_imgs = io.auxiliary_shape->images;
  io.output.assign(io.input.begin(), io.input.end());
  for (std::uint64_t img = 0; img < out->images; ++img) {
    const auto in_base = img * pixels * out->channels;
    const auto aux_base = (c_imgs == 1 ? 0ULL : img) * pixels * 2 * rdim;
    for (std::uint64_t t = 0; t < pixels; ++t) {
      for (std::uint64_t h = 0; h < heads; ++h) {
        for (std::uint64_t i = 0; i < half; ++i) {
          const double c0 = io.auxiliary[static_cast<std::size_t>(aux_base + t + (pixels * i))];
          const double s0 =
              io.auxiliary[static_cast<std::size_t>(aux_base + t + (pixels * (rdim + i)))];
          const double c1 =
              io.auxiliary[static_cast<std::size_t>(aux_base + t + (pixels * (half + i)))];
          const double s1 =
              io.auxiliary[static_cast<std::size_t>(aux_base + t + (pixels * (rdim + half + i)))];
          const auto i0 = in_base + t + (pixels * ((h * dim) + i));
          const auto i1 = in_base + t + (pixels * ((h * dim) + half + i));
          const double x0 = io.input[static_cast<std::size_t>(i0)];
          const double x1 = io.input[static_cast<std::size_t>(i1)];
          io.output[static_cast<std::size_t>(i0)] = (x0 * c0) - (x1 * s0);
          io.output[static_cast<std::size_t>(i1)] = (x1 * c1) + (x0 * s1);
        }
      }
    }
  }
  return {};
}
const SpatialOps kRopeTableSpatial{RopeTableShape, RopeTableEmit, RopeTableReference, 36};

}  // namespace

const ComponentDef& NormChannel() {
  static const ComponentDef def{
      .kind = "norm.channel",
      .version = 1,
      .row_local = true,
      .params = kParams,
      .roles = kRoles,
      .shapes = Shapes,
      .spatial = &kNormChannelSpatial,
      .emit = Emit,
      .reference = Reference,
  };
  return def;
}

const ComponentDef& NormAdaptive() {
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "residual.bf16_carry",
                    .change = ir::NumericalChange::kBf16ResidualCarry,
                    .anchors = numerics::kCarryAnchors,
                    .encodings = numerics::kFloatEncodings,
                    .origins = numerics::kMultiplyAnchors},
  };

  static const ComponentDef def{
      .kind = "norm.adaptive",
      .version = 1,
      .row_local = true,
      .side_input = Conditioning,
      .params = kAdaptiveParams,
      .numerical = kNumericalSites,
      .shapes = AdaptiveShapes,
      .spatial = &kNormAdaptiveSpatial,
      .emit = AdaptiveEmit,
      .reference = AdaptiveReference,
  };
  return def;
}

const ComponentDef& ModulateScale() {
  static const ComponentDef def{.kind = "modulate.scale",
                                .version = 1,
                                .row_local = true,
                                .side_input = Conditioning,
                                .params = kModulateParams,
                                .shapes = ModulateShapes,
                                .spatial = &kModulateSpatial,
                                .emit = ModulateEmit,
                                .reference = ModulateReference};
  return def;
}

const ComponentDef& ResidualGated() {
  static const ComponentDef def{
      .kind = "residual.gated",
      .version = 1,
      .row_local = true,
      .side_input = Conditioning,
      .params = kGatedParams,
      .shapes = AdaptiveShapes,
      .spatial = &kResidualGatedSpatial,
      .emit = GatedEmit,
      .reference = GatedReference,
  };
  return def;
}

const ComponentDef& NormGroup() {
  static const ComponentDef def{
      .kind = "norm.group",
      .version = 1,
      .params = kGroupNormParams,
      .roles = kGroupNormRoles,
      .shapes = GroupNormRoles,
      .spatial = &kNormGroupSpatial,
  };
  return def;
}

const ComponentDef& NormHead() {
  static const ComponentDef def{
      .kind = "norm.head",
      .version = 1,
      .params = kHeadNormParams,
      .roles = kHeadNormRoles,
      .shapes = HeadNormRoles,
      .spatial = &kNormHeadSpatial,
  };
  return def;
}

const ComponentDef& DenormBatch() {
  static const ComponentDef def{
      .kind = "denorm.batch",
      .version = 1,
      .params = kDenormBatchParams,
      .roles = kDenormBatchRoles,
      .shapes = DenormBatchRoles,
      .spatial = &kDenormBatchSpatial,
  };
  return def;
}

const ComponentDef& UnpatchifySpatial() {
  static const ComponentDef def{
      .kind = "unpatchify.spatial",
      .version = 1,
      .params = kUnpatchifyParams,
      .shapes = UnpatchifyRoles,
      .spatial = &kUnpatchifySpatial,
  };
  return def;
}

const ComponentDef& NormPixel() {
  static const ComponentDef def{
      .kind = "norm.pixel",
      .version = 1,
      .params = kPixelNormParams,
      .shapes = PixelNormRoles,
      .spatial = &kNormPixelSpatial,
  };
  return def;
}

const ComponentDef& UpsampleDepthToSpace3d() {
  static const ComponentDef def{
      .kind = "upsample.depth_to_space_3d",
      .version = 1,
      .params = kD2s3dParams,
      .shapes = D2s3dRoles,
      .spatial = &kD2s3dSpatial,
  };
  return def;
}

const ComponentDef& DownsampleSpaceToDepth3d() {
  static const ComponentDef def{
      .kind = "downsample.space_to_depth_3d",
      .version = 1,
      .params = kS2d3dParams,
      .shapes = S2d3dRoles,
      .spatial = &kS2d3dSpatial,
  };
  return def;
}

const ComponentDef& BiasAdd() {
  static const ComponentDef def{
      .kind = "bias.add",
      .version = 1,
      .params = kBiasAddParams,
      .roles = kBiasAddRoles,
      .shapes = BiasAddRoles,
      .spatial = &kBiasAddSpatial,
  };
  return def;
}

const ComponentDef& DenormStats() {
  static const ComponentDef def{
      .kind = "denorm.stats",
      .version = 1,
      .params = kDenormStatsParams,
      .roles = kDenormStatsRoles,
      .shapes = DenormStatsRoles,
      .spatial = &kDenormStatsSpatial,
  };
  return def;
}

const ComponentDef& RopeTable() {
  static const ComponentDef def{
      .kind = "rope.table",
      .version = 1,
      .params = kRopeTableParams,
      .shapes = RopeTableRoles,
      .spatial = &kRopeTableSpatial,
  };
  return def;
}

}  // namespace llmp::components::defs
