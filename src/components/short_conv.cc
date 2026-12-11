// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// conv.short, version 1: a causal depthwise convolution of the stream over
// its last `kernel - 1` rows before each row (the convolution state), with
// an optional residual and an output scale (Inkling 2's
// Inkling2LoopShortConvolution around the attention and MLP outputs,
// transformers PR #51050 modeling_inkling2_loop.py:330-392):
//
//   y[t, c] = scale · (Σ_{j < kernel} w[c, j] · x[t - kernel + 1 + j, c] + residual · x[t, c])
//
// in F32 (the PR keeps the convolution F32), where a row before the
// request's first reads 0 (an empty history) and the history holds the
// previous steps' last `kernel - 1` input rows. The weight is F32 [kernel,
// width] (a converter's [width, 1, kernel], the unit axis dropped: tap j of
// channel c at c · kernel + j). Its state is one fixed cell, the history F32
// [(kernel - 1) · width] (time fastest), committed after a verify from the
// kept rows the verify saved, as attention.gdn's convolution history.

#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

constexpr std::array kParams{
    ParamSpec{.name = "kernel", .type = ParamType::kInt, .least = 2, .most = 64},
    // The output's scale (Inkling 2: 1 / sqrt(kernel + 1)).
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e6,
              .fallback = 1.0},
    // The input added to the convolution before the scale.
    ParamSpec{.name = "residual",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};

enum : std::uint16_t { kWeight };
constexpr std::array kRoles{
    WeightRole{.name = "weight",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b011}},
};

struct Dims {
  std::uint64_t width, kernel;
  float scale;
  bool residual;
  [[nodiscard]] std::uint64_t history() const { return kernel - 1; }
};
Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  return {.width = in.stage.width,
          .kernel = static_cast<std::uint64_t>(p.Int("kernel")),
          .scale = F32(p.Real("scale")),
          .residual = p.Flag("residual")};
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  const Dims d = DimsOf(in);
  return std::vector<RoleShape>{Role(kWeight, {d.kernel, d.width})};
}

model::StateContract State(const Instance& in) {
  const Dims d = DimsOf(in);
  return {.tensors = {{.name = "conv",
                       .kind = model::StateKind::kConvolution,
                       .encoding = format::Encoding::kF32,
                       .cell_bytes = d.history() * d.width * 4,
                       .cells = model::CellRule::kFixed,
                       .fixed_cells = 1,
                       .rollback = model::Rollback::kCommit}}};
}

// Every channel is its own: the weight and the history split by channels
// would need the stream split too, so it stays whole on every device.

// The history after rows `cols` [n, width, 1] of an owner: its input's last
// `history` rows, stored to its cell.
void StoreHistory(Fragment& f, const Dims& d, std::size_t s, ir::TensorId input) {
  ir::Builder& b = f.b;
  const ir::TensorDesc it = Desc(b, input);
  const std::uint64_t hist = d.history();
  const ir::TensorId tail =
      b.View(input, Shape({hist, d.width, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
             (it.ne(0) - hist) * it.nb[0]);
  b.CacheStore(f.State(s, 0), b.Reshape(b.Cont(tail), Shape({hist * d.width, 1})),
               f.step.StateRow());
}

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const Dims d = DimsOf(in);
  F32Parameters<kRoles.size()> parameters(f);
  const ir::TensorId w = parameters.Get(kWeight);
  const ir::TensorId x = f.stream;
  const std::uint64_t rows = f.step.rows();
  const std::uint64_t hist = d.history();
  const auto segments = f.step.segments();
  const bool verify = f.step.phase() == planner::Phase::kVerify;
  const bool fused_ok =
      !segments.empty() && !verify &&
      std::ranges::all_of(segments, [&](const SegmentRows& s) {
        return s.origin_phase != planner::Phase::kVerify && s.rows == segments[0].rows;
      });
  if (fused_ok) {
    const std::uint64_t seg_rows = segments[0].rows;
    ir::TensorId joined{};
    for (std::size_t first = 0; first < segments.size(); first += ir::kShortConvOwnersMax) {
      const std::size_t count = std::min(ir::kShortConvOwnersMax, segments.size() - first);
      ir::TensorId x_chunk = x;
      if (count < segments.size()) {
        const ir::TensorDesc xd = Desc(b, x);
        const format::Shape shape = Shape({d.width, count * seg_rows});
        x_chunk = b.View(x, shape,
                         ViewStrides(xd.nb[0], xd.nb[1], xd.nb[1] * count * seg_rows, shape),
                         first * seg_rows * xd.nb[1]);
      }
      std::vector<ir::TensorId> srcs;
      srcs.reserve(5 + count);
      srcs.push_back(x_chunk);
      srcs.push_back(w);
      srcs.push_back(f.step.StateRow());
      srcs.push_back(ir::TensorId{});
      srcs.push_back(ir::TensorId{});
      for (std::size_t o = 0; o < count; ++o) {
        srcs.push_back(f.State(first + o, 0));
      }
      const ir::ShortConvParams params{.scale = d.scale,
                                       .dynamic_heads = 0,
                                       .owners = static_cast<std::uint8_t>(count),
                                       .residual = static_cast<std::uint8_t>(d.residual ? 1 : 0)};
      const ir::TensorId out = b.Fused(ir::FusedKind::kShortConv, srcs, params)[0];
      joined = joined.valid() ? b.Concat(joined, out, 1) : out;
    }
    return FragmentOut{.stream = joined};
  }
  const ir::TensorId x3 = b.Reshape(x, Shape({d.width, rows, 1}));
  const auto rows_of = [&](std::size_t s) {
    if (segments.size() == 1) return x3;
    const ir::TensorDesc td = Desc(b, x3);
    const format::Shape shape = Shape({d.width, segments[s].rows, 1});
    return b.View(x3, shape, ViewStrides(td.nb[0], td.nb[1], td.nb[1] * segments[s].rows, shape),
                  segments[s].first_row * td.nb[1]);
  };
  // The histories first (the stores read them first).
  std::vector<ir::TensorId> history(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    history[s] = b.Reshape(f.State(s, 0), Shape({hist, d.width, 1}));
    b.SetJoined();
  }
  std::vector<ir::TensorId> outputs;
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    const bool seg_verify = verify || segments[s].origin_phase == planner::Phase::kVerify;
    const ir::TensorId mine = rows_of(s);
    if (seg_verify) {
      f.step.Save(in, "x", b.Reshape(b.Cont(mine), Shape({d.width, segments[s].rows})),
                  static_cast<std::uint8_t>(s));
    }
    const ir::TensorId input = b.Concat(history[s], b.Cont(b.Transpose(mine)), 0);
    if (!seg_verify) StoreHistory(f, d, s, input);
    ir::TensorId y = b.SsmConv(input, w);  // [width, n, 1]
    if (d.residual) y = b.Add(y, mine);
    if (d.scale != 1.0F) y = b.Scale(y, d.scale);
    outputs.push_back(y);
    b.SetJoined();
  }
  ir::TensorId out = outputs.front();
  for (std::size_t s = 1; s < outputs.size(); ++s) out = b.Concat(out, outputs[s], 1);
  return FragmentOut{.stream = b.Reshape(out, Shape({d.width, rows}))};
}

// A verify's kept rows into the history: the old history, then the rows the
// verify saved.
std::expected<void, std::string> Commit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const Dims d = DimsOf(in);
  const std::uint64_t hist = d.history();
  const auto segments = f.step.segments();
  const bool runtime_keep =
      f.step.row_invariant() && !segments.empty() && hist >= 1 && hist <= 16 &&
      (d.width % 128 == 0) &&
      std::ranges::all_of(segments, [&](const SegmentRows& seg) {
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
        srcs[2 + (2 * o)] = f.step.Saved(in, "x", s, d.width);
      }
      b.Fused(ir::FusedKind::kGdnOwnersCommitHist,
              std::span(srcs).first(1 + (2 * std::size_t{count})),
              ir::GdnOwnersCommitHistParams{.owners = count,
                                            .max_rows = max_rows,
                                            .first_owner = static_cast<std::uint32_t>(first),
                                            .taps = static_cast<std::uint32_t>(hist)});
    }
    return {};
  }
  for (std::size_t s = 0; s < segments.size(); ++s) {
    const std::uint64_t n = segments[s].rows;
    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId history = b.Reshape(f.State(s, 0), Shape({hist, d.width, 1}));
    const ir::TensorId kept = b.Reshape(f.step.Saved(in, "x", s, d.width), Shape({d.width, n, 1}));
    StoreHistory(f, d, s, b.Concat(history, b.Cont(b.Transpose(kept)), 0));
    b.SetJoined();
  }
  return {};
}

// ------------------------------------------------------------- reference

std::expected<void, std::string> Reference(RefIO& io) {
  const Dims d = DimsOf(*io.instance);
  const std::uint64_t w = d.width;
  const std::uint64_t hist = d.history();
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows || io.state.size() != io.segments.size()) {
    return std::unexpected("conv.short reference: a stream or state of another shape");
  }
  const std::span<const float> taps = io.weights.at(kWeight);  // tap j of channel c at c·K + j
  std::vector<double> out(io.stream.size());
  std::uint64_t first = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& history = io.state[si].at(0);  // [hist, width]: time fastest
    // The input of channel c at time t of [history, rows].
    const auto at = [&](std::uint64_t c, std::uint64_t t) {
      return t < hist ? history[(c * hist) + t] : io.stream[((first + t - hist) * w) + c];
    };
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      for (std::uint64_t c = 0; c < w; ++c) {
        double sum = 0.0;
        for (std::uint64_t j = 0; j < d.kernel; ++j)
          sum += static_cast<double>(taps[(c * d.kernel) + j]) * at(c, t + j);
        if (d.residual) sum += io.stream[((first + t) * w) + c];
        out[((first + t) * w) + c] = sum * static_cast<double>(d.scale);
      }
    }
    std::vector<double> next(hist * w);
    for (std::uint64_t c = 0; c < w; ++c)
      for (std::uint64_t j = 0; j < hist; ++j)
        next[(c * hist) + j] = Stored(format::Encoding::kF32, at(c, seg.rows + j));
    history = std::move(next);
    first += seg.rows;
  }
  io.stream = std::move(out);
  return {};
}

}  // namespace

const ComponentDef& ConvShort() {
  static const ComponentDef def{
      .kind = "conv.short",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 1,
      .emit = Emit,
      .reference = Reference,
      .commit = Commit,
      .max_commit_saves = 1,
  };
  return def;
}

// ------------------------------------------------------------ conv.gated_short

// conv.gated_short, version 1: LFM2/LFM2.5 gated causal depthwise short
// convolution block (llama.cpp src/models/lfm-base.cpp build_lfm_shortconv):
//
//   h   = placement == "pre" ? RMSNorm(stream, input_norm, eps) : stream
//   bcx = in_proj(h)                         // [3 * W, rows]
//   (B, C, x) = split(bcx, 3)               // each [W, rows]
//   bx  = B * x                              // pre-conv input; last K-1 kept in state
//   y   = C * causal_conv1d(bx, conv_w)      // conv_w [K, W], F32
//   out = out_proj(y) + (placement == "pre" ? stream : 0)
//
// Runs the split + B*x + causal_conv1d + C*conv_out + history update (or
// read-only verify bx save for kCommit) in a single fused llmp.gated_short_conv
// op across kDecode, kPrefill, and kVerify.
namespace gated {

constexpr std::array<std::string_view, 2> kPlacements{"pre", "none"};

constexpr std::array kGatedParams{
    ParamSpec{.name = "kernel", .type = ParamType::kInt, .least = 2, .most = 64},
    ParamSpec{
        .name = "placement", .type = ParamType::kName, .required = false, .choices = kPlacements},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-5},
};

enum : std::uint16_t { kGatedInProj, kGatedConv, kGatedOutProj, kGatedInputNorm };
constexpr std::array kGatedRoles{
    WeightRole{.name = "in_proj"},
    WeightRole{.name = "conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b011}},
    WeightRole{.name = "out_proj"},
    WeightRole{.name = "input_norm", .encodings = kNormEncodings, .f32_read = true},
};

struct GatedDims {
  std::uint64_t width, kernel;
  float eps;
  bool pre_norm;
  [[nodiscard]] std::uint64_t history() const { return kernel - 1; }
};

GatedDims GatedDimsOf(const Instance& in) {
  const Params& p = in.params;
  const std::string_view placement = p.Name("placement");
  return {.width = in.stage.width,
          .kernel = static_cast<std::uint64_t>(p.Int("kernel")),
          .eps = F32(p.Real("eps")),
          .pre_norm = placement.empty() || placement == "pre"};
}

std::expected<std::vector<RoleShape>, std::string> GatedShapes(const Instance& in) {
  const GatedDims d = GatedDimsOf(in);
  if (d.pre_norm && d.eps <= 0.0F) {
    return std::unexpected("conv.gated_short pre-norm placement requires eps > 0");
  }
  std::vector<RoleShape> out{
      Role(kGatedInProj, {d.width, 3 * d.width}),
      Role(kGatedConv, {d.kernel, d.width}),
      Role(kGatedOutProj, {d.width, d.width}),
  };
  if (d.pre_norm) {
    out.push_back(Role(kGatedInputNorm, {d.width}));
  }
  return out;
}

model::StateContract GatedState(const Instance& in) {
  const GatedDims d = GatedDimsOf(in);
  return {.tensors = {{.name = "conv",
                       .kind = model::StateKind::kConvolution,
                       .encoding = format::Encoding::kF32,
                       .cell_bytes = d.history() * d.width * 4,
                       .cells = model::CellRule::kFixed,
                       .fixed_cells = 1,
                       .rollback = model::Rollback::kCommit}}};
}

void StoreGatedHistory(Fragment& f, const GatedDims& d, std::size_t s, ir::TensorId input) {
  ir::Builder& b = f.b;
  const ir::TensorDesc it = Desc(b, input);
  const std::uint64_t hist = d.history();
  const ir::TensorId tail =
      b.View(input, Shape({hist, d.width, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
             (it.ne(0) - hist) * it.nb[0]);
  b.CacheStore(f.State(s, 0), b.Reshape(b.Cont(tail), Shape({hist * d.width, 1})),
               f.step.StateRow());
}

std::expected<FragmentOut, std::string> GatedEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const GatedDims d = GatedDimsOf(in);
  F32Parameters<kGatedRoles.size()> parameters(f);
  const ir::TensorId x = f.stream;
  const ir::TensorId h =
      d.pre_norm ? b.Mul(b.RmsNorm(x, d.eps), NormScale(b, parameters.Get(kGatedInputNorm))) : x;
  const ir::TensorId bcx = Linear(b, f.Weight(kGatedInProj), h, 3 * d.width);
  const ir::TensorId conv_w = parameters.Get(kGatedConv);
  const auto segments = f.step.segments();
  const bool step_verify = f.step.phase() == planner::Phase::kVerify;
  const ir::TensorDesc bcx_desc = Desc(b, bcx);

  ir::TensorId joined{};
  std::size_t first = 0;
  while (first < segments.size()) {
    const std::uint64_t seg_rows = segments[first].rows;
    const bool seg_verify = step_verify || segments[first].origin_phase == planner::Phase::kVerify;
    std::size_t count = 1;
    while (first + count < segments.size() && count < ir::kGatedShortConvOwnersMax &&
           segments[first + count].rows == seg_rows &&
           (step_verify || segments[first + count].origin_phase == planner::Phase::kVerify) ==
               seg_verify) {
      ++count;
    }
    ir::TensorId bcx_chunk = bcx;
    if (first != 0 || count < segments.size()) {
      const format::Shape shape = Shape({3 * d.width, count * seg_rows});
      bcx_chunk =
          b.View(bcx, shape,
                 ViewStrides(bcx_desc.nb[0], bcx_desc.nb[1], bcx_desc.nb[1] * count * seg_rows,
                             shape),
                 segments[first].first_row * bcx_desc.nb[1]);
    }
    std::vector<ir::TensorId> srcs;
    srcs.reserve(3 + count);
    srcs.push_back(bcx_chunk);
    srcs.push_back(conv_w);
    srcs.push_back(f.step.StateRow());
    for (std::size_t o = 0; o < count; ++o) {
      srcs.push_back(f.State(first + o, 0));
    }
    const ir::GatedShortConvParams params{
        .owners = static_cast<std::uint8_t>(count),
        .save_bx = static_cast<std::uint8_t>(seg_verify ? 1 : 0),
    };
    if (count == 1) {
      b.SetOwner(static_cast<std::uint8_t>(first));
    } else {
      b.SetJoined();
    }
    const auto outs = b.Fused(ir::FusedKind::kGatedShortConv, srcs, params);
    const ir::TensorId y_chunk = outs[0];
    if (seg_verify) {
      const ir::TensorId bx_chunk = outs[1];
      const ir::TensorDesc bx_desc = Desc(b, bx_chunk);
      for (std::size_t o = 0; o < count; ++o) {
        ir::TensorId owner_bx = bx_chunk;
        if (count > 1) {
          const format::Shape shape = Shape({d.width, seg_rows});
          owner_bx = b.Cont(b.View(
              bx_chunk, shape,
              ViewStrides(bx_desc.nb[0], bx_desc.nb[1], bx_desc.nb[1] * seg_rows, shape),
              o * seg_rows * bx_desc.nb[1]));
        }
        f.step.Save(in, "bx", owner_bx, static_cast<std::uint8_t>(first + o));
      }
    }
    b.SetJoined();
    joined = joined.valid() ? b.Concat(joined, y_chunk, 1) : y_chunk;
    first += count;
  }

  ir::TensorId out = Linear(b, f.Weight(kGatedOutProj), joined, d.width);
  if (d.pre_norm) {
    out = b.Add(x, out);
  }
  return FragmentOut{.stream = out};
}

std::expected<void, std::string> GatedCommit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const GatedDims d = GatedDimsOf(in);
  const std::uint64_t hist = d.history();
  const auto segments = f.step.segments();
  const bool runtime_keep =
      f.step.row_invariant() && !segments.empty() && hist >= 1 && hist <= 16 &&
      (d.width % 128 == 0) &&
      std::ranges::all_of(segments, [&](const SegmentRows& seg) {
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
        srcs[2 + (2 * o)] = f.step.Saved(in, "bx", s, d.width);
      }
      b.Fused(ir::FusedKind::kGdnOwnersCommitHist,
              std::span(srcs).first(1 + (2 * std::size_t{count})),
              ir::GdnOwnersCommitHistParams{.owners = count,
                                            .max_rows = max_rows,
                                            .first_owner = static_cast<std::uint32_t>(first),
                                            .taps = static_cast<std::uint32_t>(hist)});
    }
    return {};
  }
  for (std::size_t s = 0; s < segments.size(); ++s) {
    const std::uint64_t n = segments[s].rows;
    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId history = b.Reshape(f.State(s, 0), Shape({hist, d.width, 1}));
    const ir::TensorId kept = b.Reshape(f.step.Saved(in, "bx", s, d.width), Shape({d.width, n, 1}));
    StoreGatedHistory(f, d, s, b.Concat(history, b.Cont(b.Transpose(kept)), 0));
    b.SetJoined();
  }
  return {};
}

std::expected<void, std::string> GatedReference(RefIO& io) {
  const GatedDims d = GatedDimsOf(*io.instance);
  const std::uint64_t w = d.width;
  const std::uint64_t hist = d.history();
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows || io.state.size() != io.segments.size()) {
    return std::unexpected("conv.gated_short reference: a stream or state of another shape");
  }
  std::vector<double> h = io.stream;
  if (d.pre_norm) {
    RmsRows(h, w, d.eps, io.weights.at(kGatedInputNorm));
  }
  const std::vector<double> bcx = Product(io.weights.at(kGatedInProj), w, 3 * w, h);
  const std::span<const float> taps = io.weights.at(kGatedConv);  // c * K + j
  std::vector<double> y(w * rows);
  std::uint64_t first = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& history = io.state[si].at(0);  // [hist, w]: time fastest
    std::vector<double> bx(seg.rows * w);
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t row = first + t;
      for (std::uint64_t c = 0; c < w; ++c) {
        const double b_val = bcx[(row * 3 * w) + c];
        const double x_val = bcx[(row * 3 * w) + (2 * w) + c];
        bx[(t * w) + c] = b_val * x_val;
      }
    }
    const auto at = [&](std::uint64_t c, std::uint64_t t) {
      return t < hist ? history[(c * hist) + t] : bx[((t - hist) * w) + c];
    };
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t row = first + t;
      for (std::uint64_t c = 0; c < w; ++c) {
        double sum = 0.0;
        for (std::uint64_t j = 0; j < d.kernel; ++j) {
          sum += static_cast<double>(taps[(c * d.kernel) + j]) * at(c, t + j);
        }
        const double c_val = bcx[(row * 3 * w) + w + c];
        y[(row * w) + c] = c_val * sum;
      }
    }
    std::vector<double> next(hist * w);
    for (std::uint64_t c = 0; c < w; ++c) {
      for (std::uint64_t j = 0; j < hist; ++j) {
        next[(c * hist) + j] = Stored(format::Encoding::kF32, at(c, seg.rows + j));
      }
    }
    history = std::move(next);
    first += seg.rows;
  }
  std::vector<double> out = Product(io.weights.at(kGatedOutProj), w, w, y);
  if (d.pre_norm) {
    for (std::size_t i = 0; i < out.size(); ++i) {
      out[i] += io.stream[i];
    }
  }
  io.stream = std::move(out);
  return {};
}

}  // namespace gated

const ComponentDef& ConvGatedShort() {
  static const ComponentDef def{
      .kind = "conv.gated_short",
      .version = 1,
      .params = gated::kGatedParams,
      .roles = gated::kGatedRoles,
      .shapes = gated::GatedShapes,
      .state = gated::GatedState,
      .max_state_tensors = 1,
      .emit = gated::GatedEmit,
      .reference = gated::GatedReference,
      .commit = gated::GatedCommit,
      .max_commit_saves = 1,
  };
  return def;
}

}  // namespace llmp::components::defs
