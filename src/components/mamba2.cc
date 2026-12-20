// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// attention.mamba2, version 1: Mamba2 SSD state-space mixer (Nemotron 3
// Super / Nemotron 3.5 Lightning). Supports fused input projection (z, xbc,
// dt), causal depthwise convolution with optional bias, native FusedKind::kSsmScan
// SSD recurrence over [state_size, head_dim, heads, 1] recurrent state, skip
// connection d, and grouped gated RMSNorm.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

constexpr std::array<std::string_view, 3> kPlacements{"none", "pre", "sandwich"};
// The recurrent state's stored encoding (an alias's recurrent_state_encoding,
// components/state_encoding.h): every kernel computes in F32 and rounds the
// state once a pass. The first choice ("q16_0") is the default when
// state_size == 128 (else "f32").
constexpr std::array<std::string_view, 3> kStateEncodings{"q16_0", "f32", "f16"};

constexpr ParamSpec Flag(std::string_view name) {
  return {.name = name,
          .type = ParamType::kBool,
          .required = false,
          .least = 0,
          .most = 1,
          .fallback = 0.0};
}

constexpr std::array kParams{
    kNormZeroCentered,
    ParamSpec{
        .name = "placement", .type = ParamType::kName, .required = false, .choices = kPlacements},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "head_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "state_size", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "groups", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "conv", .type = ParamType::kInt, .least = 2, .most = 64},
    ParamSpec{.name = "dt_min",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 0.0},
    ParamSpec{.name = "dt_max",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 0.0},
    Flag("a_log"),
    Flag("conv_bias"),
    ParamSpec{.name = "state_encoding",
              .type = ParamType::kName,
              .required = false,
              .choices = kStateEncodings},
};

enum : std::uint16_t {
  kInProj,
  kConv,
  kConvBias,
  kDtBias,
  kA,
  kD,
  kNorm,
  kOutput,
  kInputNorm,
  kPostNorm,
};

constexpr std::array kRoles{
    WeightRole{.name = "in_proj"},
    WeightRole{.name = "conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b011}},
    WeightRole{.name = "conv_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "dt_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "a",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kLogDecay,
               .import_transform = {.squeeze_rank = 2, .squeeze_axes = 0b01}},
    WeightRole{.name = "d",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 2, .squeeze_axes = 0b01}},
    WeightRole{.name = "norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.flatten_1d = true}},
    WeightRole{.name = "output"},
    WeightRole{.name = "input_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "post_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
};

struct Dims {
  std::uint64_t width = 0;
  std::uint64_t heads = 0;
  std::uint64_t head_dim = 0;
  std::uint64_t state_size = 0;
  std::uint64_t groups = 0;
  std::uint64_t conv = 0;
  float eps = 1e-6F;
  float dt_min = 0.0F;
  float dt_max = 0.0F;
  std::string_view placement;
  bool a_log = false;
  bool conv_bias = false;
  format::Encoding state = format::Encoding::kF32;
  std::uint64_t d_inner() const { return heads * head_dim; }
  std::uint64_t conv_ch() const { return d_inner() + (2 * groups * state_size); }
  std::uint64_t total_in_proj() const { return d_inner() + conv_ch() + heads; }
  std::uint64_t state_cell_bytes() const {
    if (state == format::Encoding::kQ16_0) return (state_size * head_dim * heads / 128) * 260;
    return state_size * head_dim * heads * (state == format::Encoding::kF16 ? 2 : 4);
  }
};

Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  const std::uint64_t state_size = static_cast<std::uint64_t>(p.Int("state_size"));
  const bool explicit_enc = p.Given("state_encoding");
  const std::string_view enc = p.Name("state_encoding");
  format::Encoding state = format::Encoding::kF32;
  if (!explicit_enc) {
    state = (state_size == 128) ? format::Encoding::kQ16_0 : format::Encoding::kF32;
  } else if (enc == "f16") {
    state = format::Encoding::kF16;
  } else if (enc == "q16_0") {
    state = format::Encoding::kQ16_0;
  }
  return {
      .width = in.stage.width,
      .heads = static_cast<std::uint64_t>(p.Int("heads")),
      .head_dim = static_cast<std::uint64_t>(p.Int("head_dim")),
      .state_size = state_size,
      .groups = static_cast<std::uint64_t>(p.Int("groups")),
      .conv = static_cast<std::uint64_t>(p.Int("conv")),
      .eps = F32(p.Real("eps")),
      .dt_min = F32(p.Real("dt_min")),
      .dt_max = F32(p.Real("dt_max")),
      .placement = p.Name("placement"),
      .a_log = p.Flag("a_log"),
      .conv_bias = p.Flag("conv_bias"),
      .state = state,
  };
}

ir::TensorId Widened(ir::Builder& b, ir::TensorId state, const Dims& d) {
  const ir::TensorId shaped = b.Reshape(state, Shape({d.state_size, d.head_dim, d.heads, 1}));
  return d.state == format::Encoding::kF32 ? shaped : b.Convert(shaped, format::Encoding::kF32);
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  const Dims d = DimsOf(in);
  if (d.heads % d.groups != 0) return std::unexpected("heads must be a multiple of groups");
  if (d.state == format::Encoding::kQ16_0 && d.state_size != 128) {
    return std::unexpected("q16_0 state_encoding requires state_size == 128");
  }
  if (d.eps <= 0.0F) {
    return std::unexpected("attention.mamba2 requires eps > 0");
  }
  if (d.placement == "none") {
    if (in.params.Flag("norm_zero_centered")) {
      return std::unexpected(
          "attention.mamba2 does not support norm_zero_centered when placement is none");
    }
  } else if (NormOffsetContradictsFold(in)) {
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  }
  const std::uint64_t w = d.width;
  const std::uint64_t d_inner = d.d_inner();
  const std::uint64_t conv_ch = d.conv_ch();
  const std::uint64_t tot = d.total_in_proj();
  std::vector<RoleShape> out{
      Role(kInProj, {w, tot}),
      Role(kConv, {d.conv, conv_ch}),
  };
  if (d.conv_bias) {
    out.push_back(Role(kConvBias, {conv_ch}));
  }
  out.push_back(Role(kDtBias, {d.heads}));
  out.push_back(Role(kA, {d.heads}));
  out.push_back(Role(kD, {d.heads}));
  out.push_back(Role(kNorm, {d_inner}));
  out.push_back(Role(kOutput, {d_inner, w}));
  if (d.placement == "pre" || d.placement == "sandwich") {
    out.push_back(Role(kInputNorm, {w}));
  }
  if (d.placement == "sandwich") {
    out.push_back(Role(kPostNorm, {w}));
  }
  return out;
}

model::StateTensorContract Fixed(std::string name, model::StateKind kind, std::uint64_t bytes,
                                 format::Encoding encoding = format::Encoding::kF32) {
  return {.name = std::move(name),
          .kind = kind,
          .encoding = encoding,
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
              Fixed("conv", model::StateKind::kConvolution, (d.conv - 1) * d.conv_ch() * 4),
              Fixed("recurrent", model::StateKind::kRecurrent, d.state_cell_bytes(), d.state),
          },
  };
}

constexpr std::array kHeadRoles{
    RoleSplit{.role = kInProj, .dim = 0xFF},
    RoleSplit{.role = kConv, .dim = 0xFF},
    RoleSplit{.role = kConvBias, .dim = 0xFF},
    RoleSplit{.role = kDtBias, .dim = 0},
    RoleSplit{.role = kA, .dim = 0},
    RoleSplit{.role = kD, .dim = 0},
    RoleSplit{.role = kNorm, .dim = 0},
    RoleSplit{.role = kOutput, .dim = 0},
    RoleSplit{.role = kInputNorm, .dim = 0xFF},
    RoleSplit{.role = kPostNorm, .dim = 0xFF},
};
constexpr std::uint32_t kState = 1;
constexpr std::array kHeadState{StateSplit{.tensor = kState, .dim = 2}};
std::uint32_t GroupUnits(const Instance& in) {
  return static_cast<std::uint32_t>(in.params.Int("groups"));
}
std::uint64_t StreamBytes(const SplitStep& s) { return s.instance->stage.width * s.rows * 4; }
constexpr std::array kSplits{SplitOption{.kind = SplitKind::kHeads,
                                         .collective = ir::Op::kAllReduce,
                                         .units = GroupUnits,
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
    if (role == kConv || role == kDtBias || role == kD || role == kNorm || role == kConvBias) {
      return parameters.Get(role, false);
    }
    return f.Weight(role);
  };
  const std::uint64_t rows = f.step.rows();
  const ir::TensorId x = f.stream;

  const ir::TensorId in_stream = (d.placement == "pre" || d.placement == "sandwich")
                                     ? b.Mul(b.RmsNorm(x, d.eps), parameters.Norm(kInputNorm))
                                     : x;
  const std::uint64_t d_inner = d.d_inner();
  const std::uint64_t conv_ch = d.conv_ch();
  const std::uint64_t tot = d.total_in_proj();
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

  std::vector<ir::TensorId> history(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    history[s] = b.Reshape(f.State(s, 0), Shape({hist, conv_ch, 1}));
    b.SetJoined();
  }

  // in_proj product: [tot, rows]
  const ir::TensorId proj = b.MatMul(w(kInProj), in_stream);
  const std::uint64_t el = 4;
  const ir::TensorId z = b.View(proj, Shape({d_inner, rows}), {el, tot * el}, 0);
  const ir::TensorId xbc = b.View(proj, Shape({conv_ch, rows, 1}),
                                  {el, tot * el, tot * rows * el, tot * rows * el}, d_inner * el);
  const ir::TensorId dt_raw =
      b.View(proj, Shape({d.heads, rows, 1}), {el, tot * el, tot * rows * el, tot * rows * el},
             (d_inner + conv_ch) * el);

  float eff_dt_max = 0.0F;
  if (d.dt_max > 0.0F) {
    eff_dt_max = d.dt_max;
  } else if (d.dt_min > 0.0F) {
    eff_dt_max = 1.0e30F;
  }
  const bool has_dt_clamp = eff_dt_max > d.dt_min && eff_dt_max > 0.0F;
  const auto emit_dt = [&](ir::TensorId raw, std::uint64_t n_rows) {
    ir::TensorId dt_t = b.Unary(b.Add(raw, w(kDtBias)), ir::UnaryFn::kSoftplus);
    if (has_dt_clamp) {
      dt_t = b.Clamp(dt_t, d.dt_min, eff_dt_max);
    }
    const ir::TensorId dt_h = b.Reshape(dt_t, Shape({1, d.heads, n_rows, 1}));
    return std::pair{dt_t, dt_h};
  };
  const auto emit_dt_gate = [&](ir::TensorId raw, std::uint64_t n_rows) {
    const auto [dt_t, dt_h] = emit_dt(raw, n_rows);
    const ir::TensorId a_h = b.Reshape(w(kA), Shape({1, d.heads, 1, 1}));
    const ir::TensorId g = b.Mul(dt_h, a_h);
    return std::tuple{dt_t, dt_h, g};
  };

  // Single-segment graphs and all-single-row decode cohorts (matched by
  // SsmOwnersMatch) compute dt/gate once across all rows. Multi-segment
  // verify cohorts share one dt computation across all rows (fused by
  // SsmDtMatch) and emit per-segment gate = Mul(seg_dt_heads, a_h) (fused into
  // each segment's kSsmScan by SsmScanMulAMatch). Multi-segment joined_prefill
  // computes dt/gate per segment from zero-copy dt_raw slices so SsmChunkMatch
  // fuses dt+gate (fused_dt=true) on every prefill segment.
  const bool all_single_row =
      std::ranges::all_of(segments, [](const auto& seg) { return seg.rows == 1; });
  const bool all_verify = verify || std::ranges::all_of(segments, [](const auto& seg) {
                            return seg.origin_phase == planner::Phase::kVerify;
                          });
  const bool shared_dt_gate = one || all_single_row;
  const bool shared_dt_only = !shared_dt_gate && all_verify;
  ir::TensorId dt{};
  ir::TensorId dt_heads{};
  ir::TensorId gate{};
  if (shared_dt_gate) {
    std::tie(dt, dt_heads, gate) = emit_dt_gate(dt_raw, rows);
  } else if (shared_dt_only) {
    std::tie(dt, dt_heads) = emit_dt(dt_raw, rows);
  }

  std::vector<ir::TensorId> inputs(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    const bool seg_verify = verify || segments[s].origin_phase == planner::Phase::kVerify;
    const bool seg_verify_one = seg_verify && segments[s].rows == 1;
    if (seg_verify) {
      const ir::TensorId xbc_save =
          seg_verify_one
              ? b.View(proj, Shape({conv_ch, 1}), {el, conv_ch * el, conv_ch * el, conv_ch * el},
                       ((segments[s].first_row * tot) + d_inner) * el)
              : b.Reshape(b.Cont(rows_of(xbc, s, 1)), Shape({conv_ch, segments[s].rows}));
      f.step.Save(in, "xbc", xbc_save, static_cast<std::uint8_t>(s));
    }
    // ParseMamba2Segment (fusions.cc) matches !seg_verify graphs via
    // Cont(Transpose(rows_of(xbc))); for seg_verify with rows == 1 (anchor-only
    // or 1-row verify), a 1-row transpose is already contiguous in memory.
    const ir::TensorId cols =
        seg_verify_one ? b.View(proj, Shape({1, conv_ch, 1}), {el, el, conv_ch * el, conv_ch * el},
                                ((segments[s].first_row * tot) + d_inner) * el)
                       : b.Cont(b.Transpose(rows_of(xbc, s, 1)));
    inputs[s] = b.Concat(history[s], cols, 0);
    if (!seg_verify) {
      const ir::TensorDesc it = Desc(b, inputs[s]);
      const ir::TensorId tail =
          b.View(inputs[s], Shape({hist, conv_ch, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                 (it.ne(0) - hist) * it.nb[0]);
      const ir::TensorId kept = b.Reshape(b.Cont(tail), Shape({hist * conv_ch, 1}));
      b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
    }
    b.SetJoined();
  }

  std::vector<ir::TensorId> outputs;
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    ir::TensorId conv_raw = b.SsmConv(inputs[s], w(kConv));
    if (d.conv_bias) {
      conv_raw = b.Add(conv_raw, b.Reshape(w(kConvBias), Shape({conv_ch, 1, 1})));
    }
    const ir::TensorId conv = b.Unary(conv_raw, ir::UnaryFn::kSilu);
    const std::uint64_t n = segments[s].rows;

    const bool seg_verify = verify || segments[s].origin_phase == planner::Phase::kVerify;
    const bool seg_verify_one = seg_verify && n == 1;
    const ir::TensorId x_ssm =
        seg_verify_one ? b.View(conv, Shape({d.head_dim, d.heads, 1, 1}),
                                {el, d.head_dim * el, d_inner * el, d_inner * el}, 0)
                       : b.View(conv, Shape({d.head_dim, d.heads, n, 1}),
                                {el, d.head_dim * el, conv_ch * el, conv_ch * n * el}, 0);
    const ir::TensorId b_ssm =
        seg_verify_one
            ? b.View(conv, Shape({d.state_size, d.groups, 1, 1}),
                     {el, d.state_size * el, d.groups * d.state_size * el,
                      d.groups * d.state_size * el},
                     d_inner * el)
            : b.View(conv, Shape({d.state_size, d.groups, n, 1}),
                     {el, d.state_size * el, conv_ch * el, conv_ch * n * el}, d_inner * el);
    const ir::TensorId c_ssm = seg_verify_one
                                   ? b.View(conv, Shape({d.state_size, d.groups, 1, 1}),
                                            {el, d.state_size * el, d.groups * d.state_size * el,
                                             d.groups * d.state_size * el},
                                            (d_inner + (d.groups * d.state_size)) * el)
                                   : b.View(conv, Shape({d.state_size, d.groups, n, 1}),
                                            {el, d.state_size * el, conv_ch * el, conv_ch * n * el},
                                            (d_inner + (d.groups * d.state_size)) * el);

    ir::TensorId seg_dt{};
    ir::TensorId seg_dt_heads{};
    ir::TensorId seg_gate{};
    if (shared_dt_gate) {
      seg_dt = rows_of(dt, s, 1);
      seg_dt_heads = rows_of(dt_heads, s, 2);
      seg_gate = rows_of(gate, s, 2);
    } else if (shared_dt_only) {
      seg_dt = rows_of(dt, s, 1);
      seg_dt_heads = rows_of(dt_heads, s, 2);
      const ir::TensorId a_h = b.Reshape(w(kA), Shape({1, d.heads, 1, 1}));
      seg_gate = b.Mul(seg_dt_heads, a_h);
    } else {
      std::tie(seg_dt, seg_dt_heads, seg_gate) = emit_dt_gate(rows_of(dt_raw, s, 1), n);
    }

    if (seg_verify) {
      // conv (output of Unary(kSilu)) is already contiguous.
      f.step.Save(in, "conv", b.Reshape(conv, Shape({conv_ch, n})), static_cast<std::uint8_t>(s));
      f.step.Save(in, "dt", b.Reshape(seg_dt, Shape({d.heads, n})), static_cast<std::uint8_t>(s));
    }

    const ir::TensorId state = Widened(b, f.State(s, 1), d);
    const ir::Outputs ran = b.Fused(
        ir::FusedKind::kSsmScan,
        std::array{seg_verify_one ? c_ssm : b.Cont(c_ssm), seg_verify_one ? b_ssm : b.Cont(b_ssm),
                   seg_verify_one ? x_ssm : b.Cont(x_ssm), seg_gate, seg_dt_heads, state},
        ir::SsmScanParams{});
    const bool tag_post_scan = one && f.stream_needed && !seg_verify;
    const std::uint8_t prev_branch = b.branch();
    if (!seg_verify) {
      if (tag_post_scan) b.SetBranch(2);
      const ir::TensorId recurrent =
          b.Reshape(ran[1], Shape({d.state_size * d.head_dim * d.heads, 1}));
      b.CacheStore(f.State(s, 1), recurrent, f.step.StateRow());
    }

    // Skip connection: ran[0] + x_ssm * d
    if (tag_post_scan) b.SetBranch(1);
    const ir::TensorId d_head = b.Reshape(w(kD), Shape({1, d.heads, 1, 1}));
    const ir::TensorId with_skip = b.Add(ran[0], b.Mul(x_ssm, d_head));
    outputs.push_back(with_skip);
    b.SetJoined();
    if (!tag_post_scan) b.SetBranch(prev_branch);
  }

  if (!f.stream_needed) return FragmentOut{.stream = x};
  const bool tagged_out = one && !verify && segments[0].origin_phase != planner::Phase::kVerify;
  // Balanced binary-tree Concat avoids quadratic O(C^2) copies across C
  // segments during multi-request joined_prefill.
  std::vector<ir::TensorId> level = std::move(outputs);
  while (level.size() > 1) {
    std::vector<ir::TensorId> next;
    next.reserve((level.size() + 1) / 2);
    for (std::size_t i = 0; i < level.size(); i += 2) {
      if (i + 1 < level.size()) {
        next.push_back(b.Concat(level[i], level[i + 1], 2));
      } else {
        next.push_back(level[i]);
      }
    }
    level = std::move(next);
  }
  const ir::TensorId out = level.front();

  const ir::TensorId out_flat = b.Reshape(out, Shape({d_inner, rows}));
  const ir::TensorId gate_z = b.Unary(b.Cont(z), ir::UnaryFn::kSilu);
  const ir::TensorId gated = b.Mul(out_flat, gate_z);
  ir::TensorId normed_unscaled{};
  if (d.groups > 1 && d_inner % d.groups == 0) {
    const ir::TensorId gated_3d = b.Reshape(gated, Shape({d_inner / d.groups, d.groups, rows}));
    normed_unscaled = b.Reshape(b.RmsNorm(gated_3d, d.eps), Shape({d_inner, rows}));
  } else {
    normed_unscaled = b.RmsNorm(gated, d.eps);
  }
  const ir::TensorId normed = b.Mul(normed_unscaled, w(kNorm));
  ir::TensorId projected = b.MatMul(w(kOutput), normed);
  if (tagged_out) b.SetBranch(0);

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
  F32Parameters<kRoles.size()> parameters(f);
  const auto w = [&](std::uint16_t role) {
    if (role == kA) return parameters.Get(role, in.params.Flag("a_log"));
    if (role == kDtBias || role == kD || role == kNorm || role == kConvBias) {
      return parameters.Get(role, false);
    }
    return f.Weight(role);
  };
  const std::uint64_t d_inner = d.d_inner();
  const std::uint64_t conv_ch = d.conv_ch();
  const std::uint64_t hist = d.conv - 1;
  const auto segments = f.step.segments();

  for (std::size_t s = 0; s < segments.size(); ++s) {
    const std::uint64_t n = segments[s].rows;
    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId history = b.Reshape(f.State(s, 0), Shape({hist, conv_ch, 1}));
    const ir::TensorId xbc = b.Reshape(f.step.Saved(in, "xbc", s, conv_ch), Shape({conv_ch, n, 1}));
    const ir::TensorId input = b.Concat(history, b.Cont(b.Transpose(xbc)), 0);
    const ir::TensorDesc it = Desc(b, input);
    const ir::TensorId tail =
        b.View(input, Shape({hist, conv_ch, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
               (it.ne(0) - hist) * it.nb[0]);
    const ir::TensorId kept = b.Reshape(b.Cont(tail), Shape({hist * conv_ch, 1}));
    b.CacheStore(f.State(s, 0), kept, f.step.StateRow());

    const ir::TensorId conv = f.step.Saved(in, "conv", s, conv_ch);
    const std::uint64_t el = 4;
    const ir::TensorId x_ssm = b.View(conv, Shape({d.head_dim, d.heads, n, 1}),
                                      {el, d.head_dim * el, conv_ch * el, conv_ch * n * el}, 0);
    const ir::TensorId b_ssm =
        b.View(conv, Shape({d.state_size, d.groups, n, 1}),
               {el, d.state_size * el, conv_ch * el, conv_ch * n * el}, d_inner * el);
    const ir::TensorId c_ssm = b.View(conv, Shape({d.state_size, d.groups, n, 1}),
                                      {el, d.state_size * el, conv_ch * el, conv_ch * n * el},
                                      (d_inner + (d.groups * d.state_size)) * el);

    const ir::TensorId dt_saved = f.step.Saved(in, "dt", s, d.heads);
    const ir::TensorId dt_heads = b.Reshape(dt_saved, Shape({1, d.heads, n, 1}));
    const ir::TensorId a_head = b.Reshape(w(kA), Shape({1, d.heads, 1, 1}));
    const ir::TensorId gate = b.Mul(dt_heads, a_head);

    const ir::TensorId state = Widened(b, f.State(s, 1), d);
    const ir::Outputs ran =
        b.Fused(ir::FusedKind::kSsmScan,
                std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), gate, dt_heads, state},
                ir::SsmScanParams{});
    const ir::TensorId recurrent =
        b.Reshape(ran[1], Shape({d.state_size * d.head_dim * d.heads, 1}));
    b.CacheStore(f.State(s, 1), recurrent, f.step.StateRow());
    b.SetJoined();
  }
  return {};
}

double Softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const Dims d = DimsOf(in);
  const std::uint64_t w = d.width;
  const std::uint64_t d_inner = d.d_inner();
  const std::uint64_t conv_ch = d.conv_ch();
  const std::uint64_t tot = d.total_in_proj();
  const std::uint64_t hist = d.conv - 1;
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows || io.state.size() != io.segments.size()) {
    return std::unexpected("mamba2 reference: stream or state shape mismatch");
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

  const std::vector<double> proj = Product(weight(kInProj), w, tot, in_stream);

  std::vector<double> z(rows * d_inner);
  std::vector<double> xbc(rows * conv_ch);
  std::vector<double> dt_raw(rows * d.heads);
  for (std::uint64_t r = 0; r < rows; ++r) {
    std::copy_n(&proj[r * tot], d_inner, &z[r * d_inner]);
    std::copy_n(&proj[(r * tot) + d_inner], conv_ch, &xbc[r * conv_ch]);
    std::copy_n(&proj[(r * tot) + d_inner + conv_ch], d.heads, &dt_raw[r * d.heads]);
  }

  const auto conv_w = weight(kConv);
  std::vector<double> out(rows * d_inner, 0.0);
  std::uint64_t first = 0;

  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& history = io.state[si].at(0);
    auto& recurrent = io.state[si].at(1);

    std::vector<double> sx((hist + seg.rows) * conv_ch);
    for (std::uint64_t c = 0; c < conv_ch; ++c) {
      for (std::uint64_t j = 0; j < hist; ++j) {
        sx[(c * (hist + seg.rows)) + j] = history[(c * hist) + j];
      }
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        sx[(c * (hist + seg.rows)) + hist + t] = xbc[((first + t) * conv_ch) + c];
      }
    }
    for (std::uint64_t c = 0; c < conv_ch; ++c) {
      for (std::uint64_t j = 0; j < hist; ++j) {
        history[(c * hist) + j] =
            Stored(format::Encoding::kF32, sx[(c * (hist + seg.rows)) + seg.rows + j]);
      }
    }

    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = first + t;
      std::vector<double> conv(conv_ch);
      for (std::uint64_t c = 0; c < conv_ch; ++c) {
        double s = 0.0;
        for (std::uint64_t j = 0; j < d.conv; ++j) {
          s += sx[(c * (hist + seg.rows)) + t + j] * static_cast<double>(conv_w[(c * d.conv) + j]);
        }
        if (d.conv_bias) {
          s += static_cast<double>(weight(kConvBias)[c]);
        }
        conv[c] = Silu(s);
      }

      // Slices from conv: x_ssm [head_dim, heads], b_ssm [state_size, groups], c_ssm [state_size,
      // groups]
      const double* x_ssm = conv.data();
      const double* b_ssm = &conv[d_inner];
      const double* c_ssm = &conv[d_inner + (d.groups * d.state_size)];

      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const std::uint64_t gh = h / (d.heads / d.groups);
        const double* q = &c_ssm[gh * d.state_size];
        const double* k = &b_ssm[gh * d.state_size];
        const double* v = &x_ssm[h * d.head_dim];

        double dt_val =
            Softplus(dt_raw[(r * d.heads) + h] + static_cast<double>(weight(kDtBias)[h]));
        double eff_dt_max = 0.0;
        if (d.dt_max > 0.0F) {
          eff_dt_max = static_cast<double>(d.dt_max);
        } else if (d.dt_min > 0.0F) {
          eff_dt_max = static_cast<double>(1.0e30F);
        }
        if (eff_dt_max > static_cast<double>(d.dt_min) && eff_dt_max > 0.0) {
          dt_val = std::clamp(dt_val, static_cast<double>(d.dt_min), eff_dt_max);
        }
        const double a_val = d.a_log ? -static_cast<double>(std::exp(weight(kA)[h]))
                                     : static_cast<double>(weight(kA)[h]);
        const double decay = std::exp(dt_val * a_val);

        double* s = &recurrent[h * d.state_size * d.head_dim];
        for (std::uint64_t i = 0; i < d.state_size * d.head_dim; ++i) s[i] *= decay;

        for (std::uint64_t c = 0; c < d.head_dim; ++c) {
          const double delta = dt_val * v[c];
          for (std::uint64_t i = 0; i < d.state_size; ++i)
            s[i + (d.state_size * c)] += k[i] * delta;
        }

        double* o = &out[(r * d_inner) + (h * d.head_dim)];
        const double d_mult = static_cast<double>(weight(kD)[h]);
        for (std::uint64_t c = 0; c < d.head_dim; ++c) {
          double a_out = 0.0;
          for (std::uint64_t i = 0; i < d.state_size; ++i)
            a_out += s[i + (d.state_size * c)] * q[i];
          o[c] = a_out + (v[c] * d_mult);
        }
      }
    }
    if (d.state == format::Encoding::kQ16_0) {
      for (std::size_t b = 0; b + 128 <= recurrent.size(); b += 128) {
        float amax = 0.0F;
        for (std::size_t i = 0; i < 128; ++i) {
          amax = std::max(amax, std::fabs(static_cast<float>(recurrent[b + i])));
        }
        if (amax > 1e-30F && std::isfinite(amax)) {
          const float sc = amax * (1.0F / 32767.0F);
          const float inv = 32767.0F / amax;
          for (std::size_t i = 0; i < 128; ++i) {
            const float vf = static_cast<float>(recurrent[b + i]);
            const float q = std::isfinite(vf)
                                ? std::nearbyint(std::clamp(vf * inv, -32767.0F, 32767.0F))
                                : 0.0F;
            recurrent[b + i] = static_cast<double>(q * sc);
          }
        } else {
          for (std::size_t i = 0; i < 128; ++i) recurrent[b + i] = 0.0;
        }
      }
    } else {
      for (double& val : recurrent) val = Stored(d.state, val);
    }
    first += seg.rows;
  }

  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] *= Silu(z[i]);
  }
  const std::uint64_t group_size =
      (d.groups > 1 && d_inner % d.groups == 0) ? (d_inner / d.groups) : d_inner;
  RmsRows(out, group_size, d.eps, {});
  const auto norm_w = weight(kNorm);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t c = 0; c < d_inner; ++c) {
      out[(r * d_inner) + c] *= static_cast<double>(norm_w[c]);
    }
  }
  std::vector<double> projected = Product(weight(kOutput), d_inner, w, out);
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

const ComponentDef& AttentionMamba2() {
  static const ComponentDef def{
      .kind = "attention.mamba2",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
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
