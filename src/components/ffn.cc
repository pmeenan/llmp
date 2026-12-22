// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// ffn.glu, version 1: a gated feed-forward block with its norms. Pre- or
// sandwich-normed; gate and up products of the normalized stream; the GLU
// (GELU-tanh: Gemma's GeGLU; or SiLU); the down product; the post norm and
// the residual add. Emitted in today's builders' order: the gate product
// before the up product (the GLU's first operand is visited first). An
// optional conv.dynamic wraps it (`conv_taps`, components/dynamic_conv.h:
// DFlash2's mlp_conv): its side 0 of the normed input, its side 1 of the
// down product, before the residual add; such an instance reads its block's
// earlier rows (ComponentDef::mixes_rows).

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/dynamic_conv.h"
#include "components/moe.h"
#include "components/spatial_stream.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

constexpr std::array<std::string_view, 3> kPlacements{"sandwich", "pre", "bare"};
constexpr std::array<std::string_view, 4> kActivations{"gelu_tanh", "silu", "silu_clamp", "relu2"};

constexpr ParamSpec Flag(std::string_view name, double fallback = 0.0) {
  return {.name = name,
          .type = ParamType::kBool,
          .required = false,
          .least = 0.0,
          .most = 1.0,
          .fallback = fallback};
}

constexpr std::array kParams{
    kNormZeroCentered,
    kNormKind,
    ParamSpec{.name = "placement", .type = ParamType::kName, .choices = kPlacements},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    // The sandwich's post-norm epsilon when it differs from `eps` (Muse
    // Glimmer's 1e-8); 0: `eps`.
    ParamSpec{.name = "post_eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 0.0},
    ParamSpec{.name = "activation", .type = ParamType::kName, .choices = kActivations},
    ParamSpec{.name = "hidden", .type = ParamType::kInt, .least = 1, .most = 1 << 20},
    Flag("parallel"),
    Flag("gated", 1.0),
    Flag("ungated"),
    ParamSpec{.name = "conv_taps",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 16,
              .fallback = 0},
    ParamSpec{.name = "conv_group",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    // Scales the FFN output before the residual add (uP / Granite
    // residual_scale); 1.0 is a no-op (no node emitted).
    ParamSpec{.name = "residual_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 1.0},
    // SwiGLU clamp bound (silu_clamp: min(gate, limit), clamp(up, -limit, limit)).
    ParamSpec{.name = "limit",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 0.0},
    // Tanh-clamped squared ReLU scale (relu2: max(0, BF16(c * tanh(x / c)))^2).
    ParamSpec{.name = "clamp_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 0.0},
};

enum : std::uint16_t { kNorm, kGate, kUp, kDown, kPostNorm, kConvBase, kConvProj };
constexpr std::array kRoles{
    WeightRole{.name = "norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "gate"},
    WeightRole{.name = "up"},
    WeightRole{.name = "down"},
    WeightRole{.name = "post_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "conv_base", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "conv_proj"},
};

bool Sandwich(const Instance& in) { return in.params.Name("placement") == "sandwich"; }
bool Bare(const Instance& in) { return in.params.Name("placement") == "bare"; }
bool Parallel(const Instance& in) { return in.params.Flag("parallel"); }
bool Gated(const Instance& in) { return in.params.Flag("gated"); }
bool Ungated(const Instance& in) { return in.params.Flag("ungated"); }
bool LayerNormKind(const Instance& in) { return in.params.Name("norm") == "layer"; }
float PostEps(const Instance& in) {
  const double post = in.params.Real("post_eps");
  return F32(post > 0.0 ? post : in.params.Real("eps"));
}
std::uint64_t Hidden(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("hidden"));
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  if (NormOffsetContradictsFold(in))
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  const bool parallel = Parallel(in);
  if (parallel && (Bare(in) || Sandwich(in)))
    return std::unexpected("parallel FFN requires pre placement");
  const bool ungated = Ungated(in);
  const std::string_view act = in.params.Name("activation");
  if (ungated && act != "relu2") {
    return std::unexpected("ungated FFN requires relu2 activation");
  }
  if (act == "silu_clamp" && in.params.Real("limit") <= 0.0) {
    return std::unexpected("silu_clamp FFN requires limit > 0");
  }
  if (act != "silu_clamp" && in.params.Given("limit")) {
    return std::unexpected("limit applies to silu_clamp FFN only");
  }
  if (act != "relu2" && in.params.Real("clamp_scale") > 0.0) {
    return std::unexpected("clamp_scale applies to relu2 FFN only");
  }
  if (!ungated && in.params.Real("clamp_scale") > 0.0) {
    return std::unexpected("clamp_scale on ffn.glu currently requires ungated=true");
  }
  const std::uint64_t w = in.stage.width;
  const std::uint64_t h = Hidden(in);
  const bool gated = Gated(in);
  std::vector<RoleShape> out;
  if (!Bare(in) && !parallel) out.push_back(Role(kNorm, {w}));
  if (ungated) {
    out.push_back(Role(kUp, {w, h}));
  } else if (gated) {
    out.push_back(Role(kGate, {w, h}));
    out.push_back(Role(kUp, {w, h}));
  } else {
    out.push_back(Role(kUp, {w, 2 * h}));
  }
  out.push_back(Role(kDown, {h, w}));
  if (Sandwich(in)) out.push_back(Role(kPostNorm, {w}));
  const DynamicConv conv = DynamicConvOf(in);
  if (auto checked = CheckDynamicConv(conv); !checked) return std::unexpected(checked.error());
  if (conv.enabled()) {
    if (parallel || Bare(in)) {
      return std::unexpected("a dynamic convolution wraps a pre- or sandwich-normed FFN");
    }
    out.push_back(Role(kConvBase, {w, conv.taps, 2}));
    out.push_back(Role(kConvProj, {w, conv.coefficients()}));
  }
  return out;
}

bool MixesRows(const Instance& in) { return DynamicConvOf(in).enabled(); }

// By the hidden columns: the gate and up products by their output rows, the
// down product by its input columns (whole blocks of its encoding, which the
// partitioner checks); the down product's partial sums reduce. Fused gate_up
// (gated == false && ungated == false, e.g. Phi-3) packs [gate; up] along
// dim 1 of `up`, so slicing `up` along dim 1 is invalid and refused via units.
constexpr std::array kColumnRoles{
    RoleSplit{.role = kGate, .dim = 1},        RoleSplit{.role = kUp, .dim = 1},
    RoleSplit{.role = kDown, .dim = 0},        RoleSplit{.role = kNorm, .dim = 0xFF},
    RoleSplit{.role = kPostNorm, .dim = 0xFF},
};
std::uint32_t ColumnUnits(const Instance& in) {
  if (!Gated(in) && !Ungated(in)) return 0;
  return static_cast<std::uint32_t>(Hidden(in));
}
constexpr std::array kSplits{SplitOption{.kind = SplitKind::kColumns,
                                         .collective = ir::Op::kAllReduce,
                                         .units = ColumnUnits,
                                         .bytes_per_step = [](const SplitStep& s) -> std::uint64_t {
                                           return s.instance->stage.width * s.rows * 4;
                                         },
                                         .weights = kColumnRoles,
                                         .state = {}}};

ir::GluKind Kind(const Instance& in) {
  const std::string_view act = in.params.Name("activation");
  if (act == "silu") return ir::GluKind::kSwiGlu;
  if (act == "silu_clamp") return ir::GluKind::kSwiGluClamp;
  return ir::GluKind::kGeGluTanh;
}

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  ir::Builder& b = f.b;
  const float eps = F32(f.instance.params.Real("eps"));
  F32Parameters<kRoles.size()> parameters(f);
  const auto w = [&](std::uint16_t role) {
    return role == kNorm || role == kPostNorm ? parameters.Norm(role) : f.Weight(role);
  };
  const ir::TensorId x = f.stream;
  const bool parallel = Parallel(f.instance);
  const bool layer_norm = LayerNormKind(f.instance);
  ir::TensorId h{};
  if (parallel) {
    if (!f.carry.valid()) return std::unexpected("parallel FFN requires valid carry");
    h = f.carry;
  } else if (Bare(f.instance)) {
    h = x;
  } else {
    const ir::TensorId normed = layer_norm ? b.LayerNorm(x, eps) : b.RmsNorm(x, eps);
    h = b.Mul(normed, NormScale(b, w(kNorm)));
  }
  const DynamicConv conv = DynamicConvOf(f.instance);
  ir::TensorId conv_coefficients{};
  if (conv.enabled()) {
    conv_coefficients = EmitDynamicConvCoefficients(b, w(kConvProj), h);
    h = EmitDynamicConvSide(b, f.step.segments(), conv, h, conv_coefficients, w(kConvBase), 0);
  }
  const bool gated = Gated(f.instance);
  const std::string_view act = f.instance.params.Name("activation");
  const bool ungated = Ungated(f.instance);
  ir::TensorId down{};
  if (act == "relu2") {
    const std::uint64_t hidden = Hidden(f.instance);
    const std::uint64_t width = Desc(b, h).ne(0);
    const float clamp_scale = F32(f.instance.params.Real("clamp_scale"));
    if (ungated) {
      ir::TensorId u = defs::Linear(b, w(kUp), h, hidden);
      if (clamp_scale > 0.0F) {
        // Use Scale -> Tanh -> Scale (matching blocks.cc softcap) so CUDA lowers cleanly.
        u = b.Scale(u, 1.0F / clamp_scale);
        u = b.Unary(u, ir::UnaryFn::kTanh);
        u = b.Scale(u, clamp_scale);
        u = b.Convert(b.Convert(u, format::Encoding::kBF16), format::Encoding::kF32);
      }
      const ir::TensorId r = b.Unary(u, ir::UnaryFn::kRelu);
      down = defs::Linear(b, w(kDown), b.Mul(r, r), width);
    } else {
      ir::TensorId g{};
      ir::TensorId u{};
      if (gated) {
        g = defs::Linear(b, w(kGate), h, hidden);
        u = defs::Linear(b, w(kUp), h, hidden);
      } else {
        const ir::TensorId pair = defs::Linear(b, w(kUp), h, 2 * hidden);
        const ir::TensorDesc pd = Desc(b, pair);
        const std::uint64_t half_hidden = pd.ne(0) / 2;
        const std::uint64_t rows = pd.ne(1);
        const format::Shape half = Shape({half_hidden, rows});
        g = b.Cont(b.View(pair, half, ViewStrides(pd.nb[0], pd.nb[1], 0, half), 0));
        u = b.Cont(
            b.View(pair, half, ViewStrides(pd.nb[0], pd.nb[1], 0, half), half_hidden * pd.nb[0]));
      }
      const ir::TensorId r = b.Unary(g, ir::UnaryFn::kRelu);
      down = defs::Linear(b, w(kDown), b.Mul(b.Mul(r, r), u), width);
    }
  } else {
    const ir::TensorId gate = gated ? w(kGate) : ir::TensorId{};
    const float limit = F32(f.instance.params.Real("limit"));
    down = moe::EmitGlu(b, h, gate, w(kUp), w(kDown), Kind(f.instance), limit, Hidden(f.instance));
  }
  if (conv.enabled()) {
    down =
        EmitDynamicConvSide(b, f.step.segments(), conv, down, conv_coefficients, w(kConvBase), 1);
  }
  if (Bare(f.instance)) return FragmentOut{.stream = down};
  const float residual_scale = F32(f.instance.params.Real("residual_scale"));
  const auto scale_res = [&](ir::TensorId t) {
    return residual_scale == 1.0F ? t : b.Scale(t, residual_scale);
  };
  if (parallel) return FragmentOut{.stream = b.Add(scale_res(down), x)};
  if (!Sandwich(f.instance)) return FragmentOut{.stream = b.Add(scale_res(down), x)};
  const float post_eps = PostEps(f.instance);
  const ir::TensorId normed_down =
      layer_norm ? b.LayerNorm(down, post_eps) : b.RmsNorm(down, post_eps);
  return FragmentOut{.stream = b.Add(scale_res(b.Mul(normed_down, w(kPostNorm))), x)};
}

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  const std::uint64_t hidden = Hidden(in);
  if (io.stream.size() != width * io.rows()) {
    return std::unexpected("ffn reference: a stream of another shape");
  }
  const bool bare = Bare(in);
  const bool parallel = Parallel(in);
  const bool layer_norm = LayerNormKind(in);
  const bool gated = Gated(in);
  if (parallel && io.carry.size() != width * io.rows()) {
    return std::unexpected("parallel ffn reference: carry of another shape");
  }
  std::array<std::vector<float>, kRoles.size()> adjusted;
  if (!bare && !parallel && in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kNorm, kPostNorm}) {
      if (role < io.weights.size() && !io.weights.at(role).empty()) {
        adjusted[role] = io.weights.at(role);
        for (float& value : adjusted[role]) value += 1.0F;
      }
    }
  }
  const auto weight = [&](std::uint16_t role) -> std::span<const float> {
    if (role >= io.weights.size() || io.weights.at(role).empty()) return {};
    return adjusted[role].empty() ? io.weights.at(role) : adjusted[role];
  };
  const double eps = F32(in.params.Real("eps"));
  std::vector<double> h;
  if (parallel) {
    h = io.carry;
  } else {
    h = io.stream;
    if (!bare) {
      if (layer_norm) {
        LayerRows(h, width, eps, weight(kNorm));
      } else {
        RmsRows(h, width, eps, weight(kNorm));
      }
    }
  }
  const DynamicConv conv = DynamicConvOf(in);
  std::vector<double> conv_coefficients;
  if (conv.enabled()) {
    conv_coefficients = DynamicConvCoefficients(conv, io.weights.at(kConvProj), h);
    h = DynamicConvSide(conv, io.segments, h, conv_coefficients, io.weights.at(kConvBase), 0);
  }
  std::vector<double> down;
  const std::string_view act = in.params.Name("activation");
  const bool ungated = Ungated(in);
  if (act == "relu2") {
    const float clamp_scale = F32(in.params.Real("clamp_scale"));
    if (ungated) {
      const std::vector<double> u = defs::Product(io.weights.at(kUp), width, hidden, h);
      std::vector<double> sq(u.size());
      for (std::size_t i = 0; i < u.size(); ++i) {
        double x = u[i];
        if (clamp_scale > 0.0F) {
          float clamped = clamp_scale * std::tanh(static_cast<float>(x) / clamp_scale);
          std::uint32_t bits = 0;
          std::memcpy(&bits, &clamped, sizeof(bits));
          if ((bits & 0x7F800000U) == 0x7F800000U) {
            if ((bits & 0x007FFFFFU) != 0U) bits |= 0x00400000U;
            bits &= 0xFFFF0000U;
          } else {
            bits = (bits + (0x00007FFFU + ((bits >> 16U) & 1U))) & 0xFFFF0000U;
          }
          std::memcpy(&clamped, &bits, sizeof(clamped));
          x = static_cast<double>(clamped);
        }
        const double r = std::max(0.0, x);
        sq[i] = r * r;
      }
      down = defs::Product(io.weights.at(kDown), hidden, width, sq);
    } else {
      std::vector<double> g;
      std::vector<double> u;
      if (gated) {
        g = defs::Product(io.weights.at(kGate), width, hidden, h);
        u = defs::Product(io.weights.at(kUp), width, hidden, h);
      } else {
        const std::vector<double> pair = defs::Product(io.weights.at(kUp), width, 2 * hidden, h);
        const std::size_t rows = h.size() / width;
        g.resize(rows * hidden);
        u.resize(rows * hidden);
        for (std::size_t r = 0; r < rows; ++r) {
          for (std::size_t i = 0; i < hidden; ++i) {
            g[(r * hidden) + i] = pair[(r * 2 * hidden) + i];
            u[(r * hidden) + i] = pair[(r * 2 * hidden) + hidden + i];
          }
        }
      }
      std::vector<double> act_val(u.size());
      for (std::size_t i = 0; i < u.size(); ++i) {
        const double r = std::max(0.0, g[i]);
        act_val[i] = (r * r) * u[i];
      }
      down = defs::Product(io.weights.at(kDown), hidden, width, act_val);
    }
  } else {
    std::span<const float> gate_w = gated ? io.weights.at(kGate) : std::span<const float>{};
    const float limit = F32(in.params.Real("limit"));
    down = moe::GluReference(h, gate_w, io.weights.at(kUp), io.weights.at(kDown), width, hidden,
                             Kind(in), limit);
  }
  if (conv.enabled()) {
    down = DynamicConvSide(conv, io.segments, down, conv_coefficients, io.weights.at(kConvBase), 1);
  }
  if (bare) {
    io.stream = std::move(down);
    return {};
  }
  const auto residual_scale = static_cast<double>(F32(in.params.Real("residual_scale")));
  if (parallel) {
    for (std::size_t i = 0; i < down.size(); ++i) io.stream[i] += down[i] * residual_scale;
    return {};
  }
  if (Sandwich(in)) {
    if (layer_norm) {
      LayerRows(down, width, PostEps(in), weight(kPostNorm));
    } else {
      RmsRows(down, width, PostEps(in), weight(kPostNorm));
    }
  }
  for (std::size_t i = 0; i < down.size(); ++i) io.stream[i] += down[i] * residual_scale;
  return {};
}

std::expected<SpatialShape, std::string> GluSpatialShape(const Instance& instance,
                                                         SpatialShape shape,
                                                         std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  // Row-local: several images' rows are rows (an image batch).
  if (auxiliary || shape.width != 1 || shape.images == 0 ||
      shape.channels != instance.stage.width || !instance.def->shapes(instance))
    return std::unexpected("spatial FFN GLU input or parameters differ");
  return shape;
}

std::uint64_t GluSpatialTemporaries(const Instance& instance, SpatialShape shape) {
  return 3ULL * shape.height * shape.images *
         static_cast<std::uint64_t>(instance.params.Int("hidden"));
}
const SpatialOps kFfnGluSpatial{.infer_shape = GluSpatialShape,
                                .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows>,
                                .reference = RunSpatialStreamReference<>,
                                .max_nodes = 20,
                                .temporary_values = GluSpatialTemporaries};

}  // namespace

const ComponentDef& FfnGlu() {
  static constexpr std::array kNumericalProductRoles{
      std::string_view{"gate"}, std::string_view{"up"}, std::string_view{"down"}};
  static constexpr std::array kSwiGluNumerical{NumericalCondition{"activation", "silu"}};
  static constexpr std::array kBf16ResultEncodings{
      format::Encoding::kF32,   format::Encoding::kF16,    format::Encoding::kBF16,
      format::Encoding::kNvfp4, format::Encoding::kAffine, format::Encoding::kFp8Scaled};
  static constexpr std::array kAffineEncodings{format::Encoding::kAffine};
  static constexpr std::array kMxfp8InputEncodings{
      format::Encoding::kMxfp8, format::Encoding::kNvfp4, format::Encoding::kExl3Trellis};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.block32_q8",
                    .change = ir::NumericalChange::kQ8VectorReduction,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kBlockWeightEncodings},
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = kMxfp8InputEncodings},
      NumericalSite{.semantic = "product.bf16_input_and_result",
                    .change = ir::NumericalChange::kBf16ProductInputAndResult,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = kBf16ResultEncodings},
      NumericalSite{.semantic = "glu.silu_bf16_intermediates",
                    .change = ir::NumericalChange::kBf16SwiGluIntermediates,
                    .anchors = numerics::kGluAnchors,
                    .encodings = numerics::kFloatEncodings,
                    .when = kSwiGluNumerical},
      NumericalSite{.semantic = "product.block32_i16",
                    .change = ir::NumericalChange::kBlock32I16ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kI16WeightEncodings},
      NumericalSite{.semantic = "product.bf16_vector_input",
                    .change = ir::NumericalChange::kBf16VectorProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = kAffineEncodings},
      NumericalSite{.semantic = "product.f16_result",
                    .change = ir::NumericalChange::kF16ProductResult,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kTrellisEncoding},
  };
  static const ComponentDef def{
      .kind = "ffn.glu",
      .version = 1,
      .row_local = true,
      .params = kParams,
      .roles = kRoles,
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = nullptr,

      .batching = nullptr,
      .splits = kSplits,

      .masks = nullptr,
      .spatial = &kFfnGluSpatial,
      .emit = Emit,
      .reference = Reference,
      .mixes_rows = MixesRows,
  };
  return def;
}

}  // namespace llmp::components::defs
