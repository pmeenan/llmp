// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// attention.kda, version 1: Kimi Delta Attention / GLM-5.3 KDA linear
// attention. Supports separate q, k, v projections, causal depthwise
// convolutions (q_conv, k_conv, v_conv), low-rank decay projections
// (f_a -> f_b) with per-channel dt_bias and per-head a (with optional
// gate_lower_bound clamping), low-rank output gating (g_a -> g_b), and
// GatedDeltaNet over recurrent state.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/numerics.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

constexpr std::array<std::string_view, 3> kPlacements{"none", "pre", "sandwich"};
constexpr std::array<std::string_view, 2> kOutputGates{"sigmoid", "silu"};

constexpr ParamSpec Flag(std::string_view name) {
  return {.name = name,
          .type = ParamType::kBool,
          .required = false,
          .least = 0,
          .most = 1,
          .fallback = 0.0};
}

constexpr std::array kParams{
    ParamSpec{.name = "output_gate",
              .type = ParamType::kName,
              .required = false,
              .choices = kOutputGates},
    kNormZeroCentered,
    ParamSpec{
        .name = "placement", .type = ParamType::kName, .required = false, .choices = kPlacements},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "head_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "conv", .type = ParamType::kInt, .least = 2, .most = 64},
    ParamSpec{.name = "f_rank", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "g_rank", .type = ParamType::kInt, .least = 1, .most = 4096},
    Flag("a_log"),
    Flag("fused_qkv"),
    ParamSpec{.name = "gate_lower_bound",
              .type = ParamType::kReal,
              .required = false,
              .least = -1e6,
              .most = 0.0,
              .fallback = 0.0},
    // Separate epsilon for Q/K L2 normalization when it differs from o_norm's
    // rms_norm_eps (GLM-5.3-Flash uses 1e-6 for L2 norm and 1e-5 for o_norm);
    // 0 falls back to eps.
    ParamSpec{.name = "qk_eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 0.0},
};

enum : std::uint16_t {
  kQ,
  kK,
  kV,
  kQConv,
  kKConv,
  kVConv,
  kFa,
  kFb,
  kDtBias,
  kA,
  kBeta,
  kGa,
  kGb,
  kNorm,
  kOutput,
  kInputNorm,
  kPostNorm,
  kQkv,
  kConv,
};

constexpr std::array kRoles{
    WeightRole{.name = "q"},
    WeightRole{.name = "k"},
    WeightRole{.name = "v"},
    WeightRole{.name = "q_conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b011}},
    WeightRole{.name = "k_conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b011}},
    WeightRole{.name = "v_conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b011}},
    WeightRole{.name = "f_a"},
    WeightRole{.name = "f_b"},
    WeightRole{.name = "dt_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "a",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kLogDecay,
               .import_transform = {.squeeze_rank = 2, .squeeze_axes = 0b001}},
    WeightRole{.name = "beta"},
    WeightRole{.name = "g_a"},
    WeightRole{.name = "g_b"},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "output"},
    WeightRole{.name = "input_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "post_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "qkv"},
    WeightRole{.name = "conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b011}},
};

struct Dims {
  std::uint64_t width = 0;
  std::uint64_t heads = 0;
  std::uint64_t head_dim = 0;
  std::uint64_t conv = 0;
  std::uint64_t f_rank = 0;
  std::uint64_t g_rank = 0;
  float eps = 1e-6F;
  float qk_eps = 1e-6F;
  float gate_lower_bound = 0.0F;
  std::string_view placement;
  std::string_view output_gate;
  bool a_log = false;
  bool fused_qkv = false;
  std::uint64_t hd() const { return heads * head_dim; }
  std::uint64_t channels() const { return 3 * hd(); }
};

Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  const float eps = F32(p.Real("eps"));
  const float qk_eps_raw = F32(p.Real("qk_eps"));
  return {
      .width = in.stage.width,
      .heads = static_cast<std::uint64_t>(p.Int("heads")),
      .head_dim = static_cast<std::uint64_t>(p.Int("head_dim")),
      .conv = static_cast<std::uint64_t>(p.Int("conv")),
      .f_rank = static_cast<std::uint64_t>(p.Int("f_rank")),
      .g_rank = static_cast<std::uint64_t>(p.Int("g_rank")),
      .eps = eps,
      .qk_eps = qk_eps_raw > 0.0F ? qk_eps_raw : eps,
      .gate_lower_bound = F32(p.Real("gate_lower_bound")),
      .placement = p.Name("placement"),
      .output_gate = p.Name("output_gate"),
      .a_log = p.Flag("a_log"),
      .fused_qkv = p.Flag("fused_qkv"),
  };
}

bool Folded(const Instance& in, std::string_view fold) {
  return std::ranges::find(in.stage.folds, fold) != in.stage.folds.end();
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  const Dims d = DimsOf(in);
  if (d.eps <= 0.0F) {
    return std::unexpected("attention.kda requires eps > 0");
  }
  if (in.params.Flag("a_log") == Folded(in, "ssm.a_neg_exp")) {
    return std::unexpected("logarithmic A and the ssm.a_neg_exp fold must be exclusive");
  }
  if (d.placement == "none") {
    if (in.params.Flag("norm_zero_centered")) {
      return std::unexpected(
          "attention.kda does not support norm_zero_centered when placement is none");
    }
  } else if (NormOffsetContradictsFold(in)) {
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  }
  const std::uint64_t w = d.width;
  const std::uint64_t hd = d.hd();
  std::vector<RoleShape> out;
  if (d.fused_qkv) {
    out.push_back(Role(kQkv, {w, d.channels()}));
    out.push_back(Role(kConv, {d.conv, d.channels()}));
  } else {
    out.push_back(Role(kQ, {w, hd}));
    out.push_back(Role(kK, {w, hd}));
    out.push_back(Role(kV, {w, hd}));
    out.push_back(Role(kQConv, {d.conv, hd}));
    out.push_back(Role(kKConv, {d.conv, hd}));
    out.push_back(Role(kVConv, {d.conv, hd}));
  }
  out.push_back(Role(kFa, {w, d.f_rank}));
  out.push_back(Role(kFb, {d.f_rank, hd}));
  out.push_back(Role(kDtBias, {hd}));
  out.push_back(Role(kA, {d.heads}));
  out.push_back(Role(kBeta, {w, d.heads}));
  out.push_back(Role(kGa, {w, d.g_rank}));
  out.push_back(Role(kGb, {d.g_rank, hd}));
  out.push_back(Role(kNorm, {d.head_dim}));
  out.push_back(Role(kOutput, {hd, w}));
  if (d.placement == "pre" || d.placement == "sandwich") {
    out.push_back(Role(kInputNorm, {w}));
  }
  if (d.placement == "sandwich") {
    out.push_back(Role(kPostNorm, {w}));
  }
  return out;
}

model::StateTensorContract Fixed(std::string name, model::StateKind kind, std::uint64_t bytes) {
  return {.name = std::move(name),
          .kind = kind,
          .encoding = format::Encoding::kF32,
          .cell_bytes = bytes,
          .cells = model::CellRule::kFixed,
          .fixed_cells = 1,
          .rollback = model::Rollback::kCommit};
}

model::StateContract State(const Instance& in) {
  const Dims d = DimsOf(in);
  return {
      .tensors =
          {
              Fixed("conv", model::StateKind::kConvolution, (d.conv - 1) * d.channels() * 4),
              Fixed("recurrent", model::StateKind::kRecurrent,
                    d.head_dim * d.head_dim * d.heads * 4),
          },
  };
}

constexpr std::array kHeadRoles{
    RoleSplit{.role = kQ, .dim = 1},           RoleSplit{.role = kK, .dim = 1},
    RoleSplit{.role = kV, .dim = 1},           RoleSplit{.role = kQConv, .dim = 1},
    RoleSplit{.role = kKConv, .dim = 1},       RoleSplit{.role = kVConv, .dim = 1},
    RoleSplit{.role = kFa, .dim = 0xFF},       RoleSplit{.role = kFb, .dim = 1},
    RoleSplit{.role = kDtBias, .dim = 0},      RoleSplit{.role = kA, .dim = 0},
    RoleSplit{.role = kBeta, .dim = 1},        RoleSplit{.role = kGa, .dim = 0xFF},
    RoleSplit{.role = kGb, .dim = 1},          RoleSplit{.role = kNorm, .dim = 0xFF},
    RoleSplit{.role = kOutput, .dim = 0},      RoleSplit{.role = kInputNorm, .dim = 0xFF},
    RoleSplit{.role = kPostNorm, .dim = 0xFF}, RoleSplit{.role = kQkv, .dim = 0xFF},
    RoleSplit{.role = kConv, .dim = 0xFF},
};
constexpr std::uint32_t kConvState = 0;
constexpr std::uint32_t kState = 1;
constexpr std::array kHeadState{StateSplit{.tensor = kConvState, .dim = 0},
                                StateSplit{.tensor = kState, .dim = 2}};
std::uint32_t HeadUnits(const Instance& in) {
  if (in.params.Flag("fused_qkv")) return 0;
  return static_cast<std::uint32_t>(in.params.Int("heads"));
}
std::uint64_t StreamBytes(const SplitStep& s) { return s.instance->stage.width * s.rows * 4; }
constexpr std::array kSplits{SplitOption{.kind = SplitKind::kHeads,
                                         .collective = ir::Op::kAllReduce,
                                         .units = HeadUnits,
                                         .bytes_per_step = StreamBytes,
                                         .weights = kHeadRoles,
                                         .state = kHeadState}};

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const Dims d = DimsOf(in);
  F32Parameters<kRoles.size()> parameters(f);
  const auto w = [&](std::uint16_t role) {
    if (role == kInputNorm || role == kPostNorm) return parameters.Norm(role);
    if (role == kA) return parameters.Get(role, in.params.Flag("a_log"));
    if (role == kQConv || role == kKConv || role == kVConv || role == kConv || role == kDtBias ||
        role == kNorm) {
      return parameters.Get(role, false);
    }
    return f.Weight(role);
  };
  const std::uint64_t rows = f.step.rows();
  const ir::TensorId x = f.stream;

  const ir::TensorId in_stream = (d.placement == "pre" || d.placement == "sandwich")
                                     ? b.Mul(b.RmsNorm(x, d.eps), parameters.Norm(kInputNorm))
                                     : x;
  const std::uint64_t hd = d.hd();
  const std::uint64_t ch = d.channels();
  const std::uint64_t hist = d.conv - 1;
  const auto segments = f.step.segments();
  const bool verify = f.step.phase() == planner::Phase::kVerify;
  const bool one = segments.size() == 1;

  const auto rows_of = [&](ir::TensorId t, std::size_t s, std::size_t dim) {
    if (one) return t;
    const ir::TensorDesc td = Desc(b, t);
    format::Shape shape = td.shape();
    shape.ne.at(dim) = segments[s].rows;
    auto nb = td.nb;
    for (std::size_t d_idx = dim + 1; d_idx < nb.size(); ++d_idx) {
      nb.at(d_idx) = nb.at(d_idx - 1) * shape.ne.at(d_idx - 1);
    }
    return b.View(t, shape, nb, segments[s].first_row * td.nb.at(dim));
  };

  const std::uint64_t el = 4;
  std::vector<ir::TensorId> in_q(segments.size());
  std::vector<ir::TensorId> in_k(segments.size());
  std::vector<ir::TensorId> in_v(segments.size());
  std::vector<ir::TensorId> conv_inputs(segments.size());
  bool any_seg_verify = verify;
  bool all_segs_gdn_conv_fit = true;
  for (const SegmentRows& seg : segments) {
    if (seg.origin_phase == planner::Phase::kVerify) any_seg_verify = true;
    if (seg.rows == 0 || seg.rows > 65535 ||
        ch > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) / seg.rows) {
      all_segs_gdn_conv_fit = false;
    }
  }
  const ir::TensorDesc qkv_wd = d.fused_qkv ? Desc(b, w(kQkv)) : ir::TensorDesc{};
  const bool f16_qkv_out =
      d.fused_qkv && !any_seg_verify && all_segs_gdn_conv_fit && !f.step.row_invariant() &&
      rows >= 128 && d.conv == 4 && d.head_dim == 128 && (ch % 128 == 0) &&
      (f.step.device_features() & (execution::kHwFp8 | execution::kBlockScaledMma)) ==
          (execution::kHwFp8 | execution::kBlockScaledMma) &&
      qkv_wd.format.encoding == format::Encoding::kExl3Trellis && qkv_wd.ne(0) >= 128 &&
      qkv_wd.ne(1) >= 128 && (qkv_wd.ne(0) % 128 == 0) && (qkv_wd.ne(1) % 128 == 0);
  std::vector<ir::TensorId> history(segments.size());
  if (!f16_qkv_out) {
    for (std::size_t s = 0; s < segments.size(); ++s) {
      b.SetOwner(static_cast<std::uint8_t>(s));
      history[s] =
          b.Reshape(f.State(s, 0), d.fused_qkv ? Shape({hist, ch, 1}) : Shape({hist, 3, hd, 1}));
      b.SetJoined();
    }
  }
  ir::TensorId qkv_f16{};
  if (d.fused_qkv) {
    if (f16_qkv_out) {
      // Emit F16 QKV directly from EXL3 MXFP8 prefill into kGdnConv / kGdnHistory.
      ir::TensorDesc f16_req;
      f16_req.format.encoding = format::Encoding::kF16;
      f16_req.format.layout = format::Layout::kDense;
      const ir::ProductParams prod{};
      const ir::TensorId qkv_mat =
          b.Emit(ir::Primitive(ir::Op::kMatMul), ir::ToBytes(prod), std::array{w(kQkv), in_stream},
                 std::span(&f16_req, 1))[0];
      qkv_f16 = b.Reshape(qkv_mat, Shape({ch, rows, 1}));
    } else {
      // Emit fused QKV in channel-major [ch, rows, 1] and flat [hist, ch, 1] conv history so
      // GdnHistoryMatch / GdnConvMatch fuse Transpose + Concat + SsmConv + SiLU + Q/K L2 norms.
      const ir::TensorId qkv = b.Reshape(b.MatMul(w(kQkv), in_stream), Shape({ch, rows, 1}));
      for (std::size_t s = 0; s < segments.size(); ++s) {
        b.SetOwner(static_cast<std::uint8_t>(s));
        const std::uint64_t n = segments[s].rows;
        const bool seg_verify = verify || segments[s].origin_phase == planner::Phase::kVerify;
        if (seg_verify) {
          f.step.Save(in, "qkv", b.Reshape(rows_of(qkv, s, 1), Shape({ch, n})),
                      static_cast<std::uint8_t>(s));
        }
        const ir::TensorId cols = b.Cont(b.Transpose(rows_of(qkv, s, 1)));
        conv_inputs[s] = b.Concat(history[s], cols, 0);
        if (!seg_verify) {
          const ir::TensorDesc it = Desc(b, conv_inputs[s]);
          const ir::TensorId tail =
              b.View(conv_inputs[s], Shape({hist, ch, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                     (it.ne(0) - hist) * it.nb[0]);
          const ir::TensorId kept = b.Reshape(b.Cont(tail), Shape({hist * ch, 1}));
          b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
        }
        b.SetJoined();
      }
    }
  } else {
    const ir::TensorId q_proj = b.Reshape(b.MatMul(w(kQ), in_stream), Shape({hd, rows, 1}));
    const ir::TensorId k_proj = b.Reshape(b.MatMul(w(kK), in_stream), Shape({hd, rows, 1}));
    const ir::TensorId v_proj = b.Reshape(b.MatMul(w(kV), in_stream), Shape({hd, rows, 1}));
    const auto hist_part = [&](std::size_t s, std::uint64_t idx) {
      return b.Reshape(
          b.Cont(b.View(history[s], Shape({hist, 1, hd, 1}),
                        {el, hist * el, hist * 3 * el, hist * ch * el}, idx * hist * el)),
          Shape({hist, hd, 1}));
    };
    const auto tail_part = [&](ir::TensorId in_part) {
      const ir::TensorDesc it = Desc(b, in_part);
      const ir::TensorId tail =
          b.View(in_part, Shape({hist, hd, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                 (it.ne(0) - hist) * it.nb[0]);
      return b.Reshape(b.Cont(tail), Shape({hist, 1, hd, 1}));
    };
    for (std::size_t s = 0; s < segments.size(); ++s) {
      b.SetOwner(static_cast<std::uint8_t>(s));
      const std::uint64_t n = segments[s].rows;
      const bool seg_verify = verify || segments[s].origin_phase == planner::Phase::kVerify;
      if (seg_verify) {
        const ir::TensorId q_seg = b.Reshape(b.Cont(rows_of(q_proj, s, 1)), Shape({hd, n}));
        const ir::TensorId k_seg = b.Reshape(b.Cont(rows_of(k_proj, s, 1)), Shape({hd, n}));
        const ir::TensorId v_seg = b.Reshape(b.Cont(rows_of(v_proj, s, 1)), Shape({hd, n}));
        const ir::TensorId qkv_seg = b.Concat(b.Concat(q_seg, k_seg, 0), v_seg, 0);
        f.step.Save(in, "qkv", qkv_seg, static_cast<std::uint8_t>(s));
      }
      in_q[s] = b.Concat(hist_part(s, 0), b.Cont(b.Transpose(rows_of(q_proj, s, 1))), 0);
      in_k[s] = b.Concat(hist_part(s, 1), b.Cont(b.Transpose(rows_of(k_proj, s, 1))), 0);
      in_v[s] = b.Concat(hist_part(s, 2), b.Cont(b.Transpose(rows_of(v_proj, s, 1))), 0);
      if (!seg_verify) {
        const ir::TensorId tail_qkv =
            b.Concat(b.Concat(tail_part(in_q[s]), tail_part(in_k[s]), 1), tail_part(in_v[s]), 1);
        const ir::TensorId kept = b.Reshape(tail_qkv, Shape({hist * ch, 1}));
        b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
      }
      b.SetJoined();
    }
  }

  // Emit f_a, beta, g_a back-to-back over in_stream before consuming any of them so
  // Bf16SiblingProductsMatch merges them into one sibling launch.
  const ir::TensorId fa_prod = b.MatMul(w(kFa), in_stream);
  const ir::TensorId beta_raw = b.MatMul(w(kBeta), in_stream);
  const ir::TensorId ga_prod = f.stream_needed ? b.MatMul(w(kGa), in_stream) : ir::TensorId{};

  const ir::TensorId alpha_raw = b.MatMul(w(kFb), fa_prod);
  const ir::TensorId alpha = b.Reshape(alpha_raw, Shape({d.head_dim, d.heads, rows, 1}));
  const ir::TensorId dt_b = b.Reshape(w(kDtBias), Shape({d.head_dim, d.heads, 1, 1}));
  const ir::TensorId a_h = b.Reshape(w(kA), Shape({1, d.heads, 1, 1}));
  const ir::TensorId g_raw = b.Add(alpha, dt_b);
  ir::TensorId gate{};
  if (d.gate_lower_bound < 0.0F) {
    const ir::TensorId exp_a = b.Scale(a_h, -1.0F);
    gate = b.Scale(b.Unary(b.Mul(g_raw, exp_a), ir::UnaryFn::kSigmoid), d.gate_lower_bound);
  } else {
    gate = b.Mul(b.Unary(g_raw, ir::UnaryFn::kSoftplus), a_h);
  }
  const ir::TensorId beta =
      b.Unary(b.Reshape(beta_raw, Shape({1, d.heads, rows, 1})), ir::UnaryFn::kSigmoid);
  const ir::TensorId gb_prod = f.stream_needed ? b.MatMul(w(kGb), ga_prod) : ir::TensorId{};

  std::vector<ir::TensorId> outputs;
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    const std::uint64_t n = segments[s].rows;
    const bool seg_verify = verify || segments[s].origin_phase == planner::Phase::kVerify;
    const auto l2 = [&](ir::TensorId t) {
      const auto dims = static_cast<float>(d.head_dim);
      return b.Scale(b.RmsNorm(d.fused_qkv ? b.Cont(t) : t, d.qk_eps / dims),
                     1.0F / std::sqrt(dims));
    };
    ir::TensorId q{};
    ir::TensorId k{};
    ir::TensorId v{};
    if (d.fused_qkv) {
      if (f16_qkv_out) {
        const ir::TensorId seg_rows = b.Reshape(rows_of(qkv_f16, s, 1), Shape({ch, n}));
        const auto dims = static_cast<float>(d.head_dim);
        const ir::GdnConvParams conv_params{.eps = d.qk_eps / dims,
                                            .scale = 1.0F / std::sqrt(dims),
                                            .qk_channels = static_cast<std::uint32_t>(2 * hd),
                                            .head = static_cast<std::uint32_t>(d.head_dim)};
        const ir::TensorId conv = b.Fused(
            ir::FusedKind::kGdnConv, std::array{seg_rows, f.State(s, 0), w(kConv)}, conv_params)[0];
        const ir::GdnHistoryParams hist_params{.taps = static_cast<std::uint32_t>(hist)};
        const bool with_history = n < hist;
        const ir::TensorId kept = b.Fused(
            ir::FusedKind::kGdnHistory,
            std::array{seg_rows, with_history ? f.State(s, 0) : ir::TensorId{}}, hist_params)[0];
        b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
        const auto head = [&](std::uint64_t first) {
          const format::Shape shape = Shape({d.head_dim, d.heads, n, 1});
          return b.View(conv, shape, {el, d.head_dim * el, ch * el, ch * n * el}, first * el);
        };
        q = head(0);
        k = head(hd);
        v = head(2 * hd);
      } else {
        const ir::TensorId conv = b.Unary(b.SsmConv(conv_inputs[s], w(kConv)), ir::UnaryFn::kSilu);
        const auto head = [&](std::uint64_t first) {
          const format::Shape shape = Shape({d.head_dim, d.heads, n, 1});
          return b.View(conv, shape, {el, d.head_dim * el, ch * el, ch * n * el}, first * el);
        };
        q = l2(head(0));
        k = l2(head(hd));
        v = head(2 * hd);
        if (seg_verify) {
          const ir::TensorId q_rows = b.Reshape(q, Shape({hd, n}));
          const ir::TensorId k_rows = b.Reshape(k, Shape({hd, n}));
          const ir::TensorId both = b.Concat(q_rows, k_rows, 0);
          const format::Shape v_shape = Shape({hd, n});
          const ir::TensorId v_view =
              b.View(conv, v_shape, ViewStrides(el, ch * el, 0, v_shape), 2 * hd * el);
          const ir::TensorId v_rows = b.Cont(v_view);
          f.step.Save(in, "conv", b.Concat(both, v_rows, 0), static_cast<std::uint8_t>(s));
        }
      }
    } else {
      const ir::TensorId conv_q = b.Unary(b.SsmConv(in_q[s], w(kQConv)), ir::UnaryFn::kSilu);
      const ir::TensorId conv_k = b.Unary(b.SsmConv(in_k[s], w(kKConv)), ir::UnaryFn::kSilu);
      const ir::TensorId conv_v = b.Unary(b.SsmConv(in_v[s], w(kVConv)), ir::UnaryFn::kSilu);
      q = l2(b.Reshape(conv_q, Shape({d.head_dim, d.heads, n, 1})));
      k = l2(b.Reshape(conv_k, Shape({d.head_dim, d.heads, n, 1})));
      v = b.Reshape(conv_v, Shape({d.head_dim, d.heads, n, 1}));
      if (seg_verify) {
        const ir::TensorId q_rows = b.Reshape(q, Shape({hd, n}));
        const ir::TensorId k_rows = b.Reshape(k, Shape({hd, n}));
        const ir::TensorId both = b.Concat(q_rows, k_rows, 0);
        const ir::TensorId v_rows = b.Reshape(v, Shape({hd, n}));
        f.step.Save(in, "conv", b.Concat(both, v_rows, 0), static_cast<std::uint8_t>(s));
      }
    }
    if (seg_verify) {
      f.step.Save(in, "gate", b.Reshape(rows_of(gate, s, 2), Shape({hd, n})),
                  static_cast<std::uint8_t>(s));
      f.step.Save(in, "beta", b.Reshape(rows_of(beta, s, 2), Shape({d.heads, n})),
                  static_cast<std::uint8_t>(s));
    }

    const ir::TensorId state =
        b.Reshape(f.State(s, 1), Shape({d.head_dim, d.head_dim, d.heads, 1}));
    const ir::Outputs ran =
        b.GatedDeltaNet(q, k, v, rows_of(gate, s, 2), rows_of(beta, s, 2), state);
    if (!seg_verify) {
      const ir::TensorId recurrent =
          b.Reshape(ran[1], Shape({d.head_dim * d.head_dim * d.heads, 1}));
      b.CacheStore(f.State(s, 1), recurrent, f.step.StateRow());
    }
    outputs.push_back(ran[0]);
    b.SetJoined();
  }

  if (!f.stream_needed) return FragmentOut{.stream = x};
  ir::TensorId out = outputs.front();
  for (std::size_t s = 1; s < outputs.size(); ++s) out = b.Concat(out, outputs[s], 2);

  const ir::TensorId normed = b.Mul(b.RmsNorm(out, d.eps), w(kNorm));
  const ir::TensorId z = b.Reshape(gb_prod, Shape({d.head_dim, d.heads, rows, 1}));
  const auto gate_fn = d.output_gate == "silu" ? ir::UnaryFn::kSilu : ir::UnaryFn::kSigmoid;
  const ir::TensorId gated = b.Mul(normed, b.Unary(z, gate_fn));
  ir::TensorId projected = b.MatMul(w(kOutput), b.Reshape(gated, Shape({hd, rows})));

  if (d.placement == "sandwich") {
    projected = b.Mul(b.RmsNorm(projected, d.eps), parameters.Norm(kPostNorm));
  }
  if (d.placement == "pre" || d.placement == "sandwich") {
    projected = b.Add(projected, x);
  }
  return FragmentOut{.stream = projected};
}

std::expected<void, std::string> Commit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const Dims d = DimsOf(in);
  const std::uint64_t hd = d.hd();
  const std::uint64_t ch = d.channels();
  const std::uint64_t hist = d.conv - 1;
  const auto segments = f.step.segments();
  const bool runtime_keep =
      f.step.row_invariant() && !segments.empty() && d.fused_qkv && d.head_dim == 128 &&
      hist == 3 && std::ranges::all_of(segments, [&](const SegmentRows& seg) {
        return seg.rows == segments.front().rows && seg.rows > 0 && seg.rows <= 16;
      });
  if (runtime_keep) {
    const auto max_rows = static_cast<std::uint32_t>(segments.front().rows);
    const ir::TensorId pos = f.step.Positions();
    const std::size_t total = segments.size();
    b.SetJoined();
    for (std::size_t first = 0; first < total; first += ir::kGdnOwnersCommitHistMax) {
      const auto count = static_cast<std::uint32_t>(
          std::min<std::size_t>(ir::kGdnOwnersCommitHistMax, total - first));
      std::array<ir::TensorId, 1 + (2 * ir::kGdnOwnersCommitHistMax)> srcs{};
      srcs[0] = pos;
      for (std::uint32_t o = 0; o < count; ++o) {
        const std::size_t s = first + o;
        srcs[1 + (2 * o)] = f.State(s, 0);
        srcs[2 + (2 * o)] = f.step.Saved(in, "qkv", s, ch);
      }
      b.Fused(ir::FusedKind::kGdnOwnersCommitHist,
              std::span(srcs).first(1 + (2 * std::size_t{count})),
              ir::GdnOwnersCommitHistParams{.owners = count,
                                            .max_rows = max_rows,
                                            .first_owner = static_cast<std::uint32_t>(first),
                                            .taps = static_cast<std::uint32_t>(hist)});
    }
    for (std::size_t first = 0; first < total; first += ir::kGdnOwnersCommitStepMax) {
      const auto count = static_cast<std::uint32_t>(
          std::min<std::size_t>(ir::kGdnOwnersCommitStepMax, total - first));
      std::array<ir::TensorId, 1 + (4 * ir::kGdnOwnersCommitStepMax)> srcs{};
      srcs[0] = pos;
      for (std::uint32_t o = 0; o < count; ++o) {
        const std::size_t s = first + o;
        srcs[1 + (4 * o)] = f.State(s, 1);
        srcs[2 + (4 * o)] = f.step.Saved(in, "conv", s, ch);
        srcs[3 + (4 * o)] = f.step.Saved(in, "gate", s, hd);
        srcs[4 + (4 * o)] = f.step.Saved(in, "beta", s, d.heads);
      }
      b.Fused(ir::FusedKind::kGdnOwnersCommitStep,
              std::span(srcs).first(1 + (4 * std::size_t{count})),
              ir::GdnOwnersCommitStepParams{.owners = count,
                                            .k_heads = static_cast<std::uint32_t>(d.heads),
                                            .head = static_cast<std::uint32_t>(d.head_dim),
                                            .max_rows = max_rows,
                                            .first_owner = static_cast<std::uint32_t>(first),
                                            .grouped = false});
    }
    return {};
  }

  for (std::size_t s = 0; s < segments.size(); ++s) {
    const std::uint64_t n = segments[s].rows;
    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId qkv = f.step.Saved(in, "qkv", s, ch);
    if (d.fused_qkv) {
      const ir::TensorId history = b.Reshape(f.State(s, 0), Shape({hist, ch, 1}));
      const ir::TensorId in_qkv = b.Concat(history, b.Cont(b.Transpose(qkv)), 0);
      const ir::TensorDesc it = Desc(b, in_qkv);
      const ir::TensorId tail =
          b.View(in_qkv, Shape({hist, ch, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                 (it.ne(0) - hist) * it.nb[0]);
      const ir::TensorId kept = b.Reshape(b.Cont(tail), Shape({hist * ch, 1}));
      b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
    } else {
      const ir::TensorId history = b.Reshape(f.State(s, 0), Shape({hist, 3, hd, 1}));
      const std::uint64_t el = 4;
      const auto hist_part = [&](std::uint64_t idx) {
        return b.Reshape(
            b.Cont(b.View(history, Shape({hist, 1, hd, 1}),
                          {el, hist * el, hist * 3 * el, hist * ch * el}, idx * hist * el)),
            Shape({hist, hd, 1}));
      };
      const auto qkv_part = [&](std::uint64_t idx) {
        return b.Cont(
            b.View(qkv, Shape({hd, n, 1}), {el, ch * el, ch * n * el, ch * n * el}, idx * hd * el));
      };
      const auto tail_part = [&](std::uint64_t idx) {
        const ir::TensorId in_part =
            b.Concat(hist_part(idx), b.Cont(b.Transpose(qkv_part(idx))), 0);
        const ir::TensorDesc it = Desc(b, in_part);
        const ir::TensorId tail =
            b.View(in_part, Shape({hist, hd, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                   (it.ne(0) - hist) * it.nb[0]);
        return b.Reshape(b.Cont(tail), Shape({hist, 1, hd, 1}));
      };
      const ir::TensorId tail_qkv =
          b.Concat(b.Concat(tail_part(0), tail_part(1), 1), tail_part(2), 1);
      const ir::TensorId kept = b.Reshape(tail_qkv, Shape({hist * ch, 1}));
      b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
    }

    const ir::TensorId conv = f.step.Saved(in, "conv", s, ch);
    const auto head = [&](std::uint64_t heads, std::uint64_t first) {
      return b.View(conv, Shape({d.head_dim, heads, n, 1}), {4, d.head_dim * 4, ch * 4, ch * n * 4},
                    first * 4);
    };
    const ir::TensorId q = head(d.heads, 0);
    const ir::TensorId k = head(d.heads, hd);
    const ir::TensorId v = head(d.heads, 2 * hd);
    const ir::TensorId gate =
        b.Reshape(f.step.Saved(in, "gate", s, hd), Shape({d.head_dim, d.heads, n, 1}));
    const ir::TensorId beta =
        b.Reshape(f.step.Saved(in, "beta", s, d.heads), Shape({1, d.heads, n, 1}));
    const ir::TensorId state =
        b.Reshape(f.State(s, 1), Shape({d.head_dim, d.head_dim, d.heads, 1}));
    const ir::Outputs ran = b.GatedDeltaNet(q, k, v, gate, beta, state);
    const ir::TensorId recurrent = b.Reshape(ran[1], Shape({d.head_dim * d.head_dim * d.heads, 1}));
    b.CacheStore(f.State(s, 1), recurrent, f.step.StateRow());
    b.SetJoined();
  }
  return {};
}

double Softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
double Sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const Dims d = DimsOf(in);
  const std::uint64_t w = d.width;
  const std::uint64_t hd = d.hd();
  const std::uint64_t ch = d.channels();
  const std::uint64_t hist = d.conv - 1;
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows || io.state.size() != io.segments.size()) {
    return std::unexpected("kda reference: stream or state shape mismatch");
  }

  std::array<std::vector<float>, kRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kInputNorm, kPostNorm}) {
      if (role < io.weights.size() && !io.weights.at(role).empty()) {
        adjusted[role] = io.weights.at(role);
        for (float& value : adjusted[role]) value += 1.0F;
      }
    }
  }
  const auto weight = [&](std::uint16_t role) {
    return std::span<const float>(adjusted[role].empty() ? io.weights.at(role) : adjusted[role]);
  };

  const std::vector<double> residual = io.stream;
  std::vector<double> in_stream = io.stream;
  if (d.placement == "pre" || d.placement == "sandwich") {
    RmsRows(in_stream, w, d.eps, weight(kInputNorm));
  }

  std::vector<double> qkv;
  if (d.fused_qkv) {
    qkv = Product(weight(kQkv), w, ch, in_stream);
  } else {
    const std::vector<double> q_proj = Product(weight(kQ), w, hd, in_stream);
    const std::vector<double> k_proj = Product(weight(kK), w, hd, in_stream);
    const std::vector<double> v_proj = Product(weight(kV), w, hd, in_stream);

    qkv.resize(rows * ch);
    for (std::uint64_t r = 0; r < rows; ++r) {
      std::copy_n(&q_proj[r * hd], hd, &qkv[r * ch]);
      std::copy_n(&k_proj[r * hd], hd, &qkv[(r * ch) + hd]);
      std::copy_n(&v_proj[r * hd], hd, &qkv[(r * ch) + (2 * hd)]);
    }
  }

  // Decay projections: f_a -> f_b
  const std::vector<double> fa_prod = Product(weight(kFa), w, d.f_rank, in_stream);
  const std::vector<double> alpha = Product(weight(kFb), d.f_rank, hd, fa_prod);
  const std::vector<double> braw = Product(weight(kBeta), w, d.heads, in_stream);

  // Gate projections: g_a -> g_b
  const std::vector<double> ga_prod = Product(weight(kGa), w, d.g_rank, in_stream);
  const std::vector<double> z = Product(weight(kGb), d.g_rank, hd, ga_prod);

  // Combined conv weight
  std::vector<float> conv_w(d.conv * ch);
  if (d.fused_qkv) {
    const auto cw = weight(kConv);
    std::copy(cw.begin(), cw.end(), conv_w.begin());
  } else {
    for (std::uint64_t c = 0; c < hd; ++c) {
      for (std::uint64_t j = 0; j < d.conv; ++j) {
        conv_w[(c * d.conv) + j] = weight(kQConv)[(c * d.conv) + j];
        conv_w[((hd + c) * d.conv) + j] = weight(kKConv)[(c * d.conv) + j];
        conv_w[(((2 * hd) + c) * d.conv) + j] = weight(kVConv)[(c * d.conv) + j];
      }
    }
  }

  std::vector<double> out(rows * hd, 0.0);
  std::uint64_t first = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& history = io.state[si].at(0);
    auto& recurrent = io.state[si].at(1);

    std::vector<double> sx((hist + seg.rows) * ch);
    for (std::uint64_t c = 0; c < ch; ++c) {
      const std::uint64_t hist_ch = d.fused_qkv ? c : (((c % hd) * 3) + (c / hd));
      for (std::uint64_t j = 0; j < hist; ++j) {
        sx[(c * (hist + seg.rows)) + j] = history[(hist_ch * hist) + j];
      }
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        sx[(c * (hist + seg.rows)) + hist + t] = qkv[((first + t) * ch) + c];
      }
    }
    for (std::uint64_t c = 0; c < ch; ++c) {
      const std::uint64_t hist_ch = d.fused_qkv ? c : (((c % hd) * 3) + (c / hd));
      for (std::uint64_t j = 0; j < hist; ++j) {
        history[(hist_ch * hist) + j] =
            Stored(format::Encoding::kF32, sx[(c * (hist + seg.rows)) + seg.rows + j]);
      }
    }

    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = first + t;
      std::vector<double> conv(ch);
      for (std::uint64_t c = 0; c < ch; ++c) {
        double s = 0.0;
        for (std::uint64_t j = 0; j < d.conv; ++j) {
          s += sx[(c * (hist + seg.rows)) + t + j] * static_cast<double>(conv_w[(c * d.conv) + j]);
        }
        conv[c] = Silu(s);
      }

      const auto l2 = [&](std::uint64_t at) {
        double ss = 0.0;
        for (std::uint64_t i = 0; i < d.head_dim; ++i) ss += conv[at + i] * conv[at + i];
        const double inv = 1.0 / std::sqrt(ss + static_cast<double>(d.qk_eps));
        for (std::uint64_t i = 0; i < d.head_dim; ++i) conv[at + i] *= inv;
      };
      for (std::uint64_t h = 0; h < 2 * d.heads; ++h) l2(h * d.head_dim);

      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const double* q = &conv[h * d.head_dim];
        const double* k = &conv[(d.heads + h) * d.head_dim];
        const double* v = &conv[(2 * hd) + (h * d.head_dim)];
        const double beta = Sigmoid(braw[(r * d.heads) + h]);
        const double a_val = d.a_log ? -static_cast<double>(std::exp(weight(kA)[h]))
                                     : static_cast<double>(weight(kA)[h]);

        double* s = &recurrent[h * d.head_dim * d.head_dim];
        for (std::uint64_t i = 0; i < d.head_dim; ++i) {
          const double g_raw = alpha[(r * hd) + ((h * d.head_dim) + i)] +
                               static_cast<double>(weight(kDtBias)[(h * d.head_dim) + i]);
          const double g = d.gate_lower_bound < 0.0F
                               ? static_cast<double>(d.gate_lower_bound) * Sigmoid((-a_val) * g_raw)
                               : Softplus(g_raw) * a_val;
          const double decay = std::exp(g);
          for (std::uint64_t c = 0; c < d.head_dim; ++c) {
            s[i + (d.head_dim * c)] *= decay;
          }
        }

        for (std::uint64_t c = 0; c < d.head_dim; ++c) {
          double kv = 0.0;
          for (std::uint64_t i = 0; i < d.head_dim; ++i) kv += s[i + (d.head_dim * c)] * k[i];
          const double delta = beta * (v[c] - kv);
          for (std::uint64_t i = 0; i < d.head_dim; ++i) s[i + (d.head_dim * c)] += k[i] * delta;
        }

        double* o = &out[(r * hd) + (h * d.head_dim)];
        const double scale = 1.0 / std::sqrt(static_cast<double>(d.head_dim));
        for (std::uint64_t c = 0; c < d.head_dim; ++c) {
          double a_out = 0.0;
          for (std::uint64_t i = 0; i < d.head_dim; ++i) a_out += s[i + (d.head_dim * c)] * q[i];
          o[c] = a_out * scale;
        }
      }
    }
    for (double& val : recurrent) val = Stored(format::Encoding::kF32, val);
    first += seg.rows;
  }

  RmsRows(out, d.head_dim, d.eps, weight(kNorm));
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] *= d.output_gate == "silu" ? Silu(z[i]) : Sigmoid(z[i]);
  }
  std::vector<double> projected = Product(weight(kOutput), hd, w, out);
  if (d.placement == "sandwich") {
    RmsRows(projected, w, d.eps, weight(kPostNorm));
  }
  if (d.placement == "pre" || d.placement == "sandwich") {
    for (std::size_t i = 0; i < projected.size(); ++i) {
      projected[i] += residual[i];
    }
  }
  io.stream = std::move(projected);
  return {};
}

}  // namespace

const ComponentDef& AttentionKda() {
  static constexpr std::array kNumericalProductRoles{
      std::string_view{"q"},     std::string_view{"k"},   std::string_view{"v"},
      std::string_view{"qkv"},   std::string_view{"f_a"}, std::string_view{"f_b"},
      std::string_view{"beta"},  std::string_view{"g_a"}, std::string_view{"g_b"},
      std::string_view{"output"}};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kTrellisEncoding},
  };
  static const ComponentDef def{
      .kind = "attention.kda",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 2,
      .splits = kSplits,
      .emit = Emit,
      .reference = Reference,
      .commit = Commit,
      .max_commit_saves = 4,
  };
  return def;
}

}  // namespace llmp::components::defs
