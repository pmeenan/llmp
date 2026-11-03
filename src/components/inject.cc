// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// embedding.inject, version 1: a block drafter's input (DeepSeek V4's
// DSpark: llama.cpp's dflash.cpp graph_dsv4, the retired kernels/ggml/dsv4_graph.cc's
// DraftTrunk and Inject). In its own steps, its rows of a token table (its
// target's, bound by stage), scaled: a draft block's anchor and mask
// tokens. In its target's steps, its injection (ComponentDef::inject): the
// target's features at every committed row, the `taps` taps it reads
// ("<tap>_0" and on: the mean of the target's streams entering each of
// the target layers it names) joined per row in order, each segment's last
// rows (as many as its rings hold, `cells`) projected by `fc` and
// RMS-normed with its weight: the input from which each of its attention
// layers writes its ring (attention.mqa's injection).
//
// The fragments emit what the retired dsv4_graph.cc's reference form recorded: the
// injection after the target's head, the features joined as each tap is
// made (llama.cpp's layer_inp extraction), then the projection.

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

constexpr std::array kParams{
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e6,
              .fallback = 1.0},
    // The taps its injection reads: "<tap>_0" to "<tap>_<taps - 1>".
    ParamSpec{.name = "tap", .type = ParamType::kName},
    ParamSpec{.name = "taps", .type = ParamType::kInt, .least = 1, .most = 16},
    // The rows of each segment it injects: its rings' cells.
    ParamSpec{.name = "cells", .type = ParamType::kInt, .least = 1, .most = 1 << 24},
};
enum : std::uint16_t { kTable, kFc, kNorm };
constexpr std::array kRoles{WeightRole{.name = "table", .import_transform = {.row_table = true}},
                            WeightRole{.name = "fc"},
                            WeightRole{.name = "norm", .encodings = kF32Only}};

std::uint64_t Taps(const Instance& in) { return static_cast<std::uint64_t>(in.params.Int("taps")); }

std::vector<std::string> Reads(const Instance& in) {
  std::vector<std::string> out;
  for (std::uint64_t i = 0; i < Taps(in); ++i) {
    out.push_back(std::format("{}_{}", in.params.Name("tap"), i));
  }
  return out;
}

std::uint32_t Rows(const Instance& in) {
  return static_cast<std::uint32_t>(in.params.Int("cells"));
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  const std::uint64_t w = in.stage.width;
  return std::vector<RoleShape>{Role(kTable, {w, 0}), Role(kFc, {w * Taps(in), w}),
                                Role(kNorm, {w})};
}

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  const ir::TensorId rows = f.b.GetRows(f.Weight(kTable), f.step.Tokens());
  const float scale = F32(f.instance.params.Real("scale"));
  return FragmentOut{.stream = scale == 1.0F ? rows : f.b.Scale(rows, scale)};
}

std::expected<FragmentOut, std::string> Inject(Fragment& f) {
  ir::Builder& b = f.b;
  const std::vector<std::string> taps = Reads(f.instance);
  // The features: each tap as it is made, joined per row.
  ir::TensorId features{};
  for (const std::string& name : taps) {
    const ir::TensorId tap = f.Side(name);
    if (!tap.valid())
      return std::unexpected(std::format("the injection's tap {} is not made", name));
    features = features.valid() ? b.Concat(features, tap, 0) : tap;
  }
  // Each segment's last rows, joined (all of one segment's: the features).
  const auto segments = f.step.segments();
  const std::uint64_t cells = Rows(f.instance);
  ir::TensorId x{};
  if (std::ranges::all_of(segments, [&](const SegmentRows& seg) { return seg.rows <= cells; })) {
    x = features;
  } else {
    const ir::TensorDesc fd = Desc(b, features);
    for (const SegmentRows& seg : segments) {
      const std::uint64_t kept = std::min<std::uint64_t>(seg.rows, cells);
      const format::Shape shape = Shape({fd.ne(0), kept});
      const ir::TensorId one = b.View(features, shape, ViewStrides(fd.nb[0], fd.nb[1], 0, shape),
                                      (std::uint64_t{seg.first_row} + seg.rows - kept) * fd.nb[1]);
      x = x.valid() ? b.Concat(x, one, 1) : one;
    }
  }
  const float eps = F32(f.instance.params.Real("eps"));
  return FragmentOut{.stream = b.Mul(b.RmsNorm(b.MatMul(f.Weight(kFc), x), eps), f.Weight(kNorm))};
}

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t w = in.stage.width;
  if (io.tokens.size() != io.rows()) return std::unexpected("inject embedding reference: tokens");
  const std::span<const float> table = io.weights.at(kTable);
  const double scale = F32(in.params.Real("scale"));
  io.stream.assign(w * io.rows(), 0.0);
  for (std::size_t r = 0; r < io.tokens.size(); ++r) {
    const auto t = static_cast<std::uint64_t>(io.tokens[r]);
    if (io.tokens[r] < 0 || (t + 1) * w > table.size()) {
      return std::unexpected("inject embedding reference: a token");
    }
    for (std::uint64_t i = 0; i < w; ++i) {
      io.stream[(r * w) + i] = static_cast<double>(table[(t * w) + i]) * scale;
    }
  }
  return {};
}

// --------------------------------------------------------- embedding.eagle3

constexpr std::array kEagleParams{
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-6},
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e6,
              .fallback = 1.0},
    ParamSpec{.name = "taps",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 32,
              .fallback = 3},
    ParamSpec{.name = "feature_width",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 20,
              .fallback = 0},
    ParamSpec{.name = "has_table",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    ParamSpec{.name = "norm_before_fc",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    ParamSpec{.name = "norm_after_fc",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    ParamSpec{.name = "fc_bias",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    ParamSpec{.name = "add_token",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};
enum : std::uint16_t { kEagleTable, kEagleFc, kEagleInputNorm, kEagleNorm, kEagleFcBias };
constexpr std::array kEagleRoles{
    WeightRole{.name = "table", .import_transform = {.row_table = true}},
    WeightRole{.name = "fc"},
    WeightRole{.name = "input_norm", .encodings = kNormEncodings},
    WeightRole{.name = "norm", .encodings = kNormEncodings},
    WeightRole{.name = "fc_bias", .encodings = kNormEncodings},
};

std::uint64_t EagleFeatureWidth(const Instance& in) {
  const auto fw = static_cast<std::uint64_t>(in.params.Int("feature_width"));
  if (fw != 0) return fw;
  return in.stage.width * static_cast<std::uint64_t>(in.params.Int("taps"));
}

std::expected<std::vector<RoleShape>, std::string> EagleShapes(const Instance& in) {
  const std::uint64_t w = in.stage.width;
  const std::uint64_t in_w = EagleFeatureWidth(in);
  std::vector<RoleShape> out;
  if (in.params.Flag("has_table")) out.push_back(Role(kEagleTable, {w, 0}));
  out.push_back(Role(kEagleFc, {in_w, w}));
  if (in.params.Flag("norm_before_fc")) out.push_back(Role(kEagleInputNorm, {in_w}));
  if (in.params.Flag("norm_after_fc")) out.push_back(Role(kEagleNorm, {w}));
  if (in.params.Flag("fc_bias")) out.push_back(Role(kEagleFcBias, {w}));
  return out;
}

std::expected<FragmentOut, std::string> EagleEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t in_w = EagleFeatureWidth(in);
  const float eps = F32(in.params.Real("eps"));
  ir::TensorId feat = f.step.Features(in_w);
  if (in.params.Flag("norm_before_fc")) {
    feat = b.Mul(b.RmsNorm(feat, eps), NormScale(b, f.Weight(kEagleInputNorm)));
  }
  ir::TensorId h = b.MatMul(f.Weight(kEagleFc), feat);
  if (in.params.Flag("fc_bias")) {
    h = b.Add(h, NormScale(b, f.Weight(kEagleFcBias)));
  }
  if (in.params.Flag("norm_after_fc")) {
    h = b.Mul(b.RmsNorm(h, eps), NormScale(b, f.Weight(kEagleNorm)));
  }
  if (!in.params.Flag("has_table")) {
    return FragmentOut{.stream = h, .residual = h};
  }
  ir::TensorId tok = b.GetRows(f.Weight(kEagleTable), f.step.Tokens());
  const float scale = F32(in.params.Real("scale"));
  if (scale != 1.0F) tok = b.Scale(tok, scale);
  if (in.params.Flag("add_token")) {
    return FragmentOut{.stream = b.Add(tok, h)};
  }
  return FragmentOut{.stream = h, .residual = tok};
}

std::expected<void, std::string> EagleReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t in_w = EagleFeatureWidth(in);
  const std::uint64_t rows = io.rows();
  if (io.features.size() != in_w * rows) {
    return std::unexpected("embedding.eagle3 reference: features shape mismatch");
  }
  std::vector<double> feat = io.features;
  const double eps = in.params.Real("eps");
  if (in.params.Flag("norm_before_fc")) {
    RmsRows(feat, in_w, eps, io.weights.at(kEagleInputNorm));
  }
  std::vector<double> h = Product(io.weights.at(kEagleFc), in_w, w, feat);
  if (in.params.Flag("fc_bias")) {
    const auto bias = io.weights.at(kEagleFcBias);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t c = 0; c < w; ++c) {
        h[r * w + c] += static_cast<double>(bias[c]);
      }
    }
  }
  if (in.params.Flag("norm_after_fc")) {
    RmsRows(h, w, eps, io.weights.at(kEagleNorm));
  }
  if (!in.params.Flag("has_table")) {
    io.residual = h;
    io.stream = std::move(h);
    return {};
  }
  if (io.tokens.size() != rows) {
    return std::unexpected("embedding.eagle3 reference: tokens count mismatch");
  }
  const std::span<const float> table = io.weights.at(kEagleTable);
  const double scale = F32(in.params.Real("scale"));
  std::vector<double> tok(w * rows, 0.0);
  for (std::size_t r = 0; r < io.tokens.size(); ++r) {
    const auto t = static_cast<std::uint64_t>(io.tokens[r]);
    if (io.tokens[r] < 0 || (t + 1) * w > table.size()) {
      return std::unexpected("embedding.eagle3 reference: token out of range");
    }
    for (std::uint64_t i = 0; i < w; ++i) {
      tok[(r * w) + i] = static_cast<double>(table[(t * w) + i]) * scale;
    }
  }
  if (in.params.Flag("add_token")) {
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += tok[i];
    io.stream = std::move(h);
    return {};
  }
  io.stream = std::move(h);
  io.residual = std::move(tok);
  return {};
}

// ------------------------------------------------------------- conv.dynamic

constexpr std::array kConvDynamicParams{
    ParamSpec{.name = "group_size",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1024,
              .fallback = 16},
    ParamSpec{.name = "kernel",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 8,
              .fallback = 2},
};
enum : std::uint16_t { kConvBaseKernel, kConvProjection };
constexpr std::array kConvDynamicRoles{
    WeightRole{.name = "base_kernel", .encodings = kNormEncodings},
    WeightRole{.name = "projection"},
};

std::expected<std::vector<RoleShape>, std::string> ConvDynamicShapes(const Instance& in) {
  const std::uint64_t w = in.stage.width;
  const auto gs = static_cast<std::uint64_t>(in.params.Int("group_size"));
  const auto ks = static_cast<std::uint64_t>(in.params.Int("kernel"));
  if (gs == 0 || w % gs != 0) {
    return std::unexpected("conv.dynamic requires stage width divisible by group_size");
  }
  const std::uint64_t groups = w / gs;
  const std::uint64_t factor_dim = 2ULL * groups * ks;
  return std::vector<RoleShape>{
      Role(kConvBaseKernel, {w, ks, 2}),
      Role(kConvProjection, {w, factor_dim}),
  };
}

std::expected<FragmentOut, std::string> ConvDynamicEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t w = in.stage.width;
  const auto gs = static_cast<std::uint64_t>(in.params.Int("group_size"));
  const auto ks = static_cast<std::uint64_t>(in.params.Int("kernel"));
  const std::uint64_t groups = w / gs;
  const std::uint64_t factor_dim = 2ULL * groups * ks;
  const std::uint64_t rows = f.step.rows();

  const ir::TensorId x = f.stream;
  const ir::TensorId bk = NormScale(b, f.Weight(kConvBaseKernel));
  const ir::TensorId proj = f.Weight(kConvProjection);
  const ir::TensorId p = b.MatMul(proj, x);

  ir::TensorId acc{};
  for (std::uint64_t k = 0; k < ks; ++k) {
    const std::uint64_t tap_offset = (ks - 1ULL) - k;
    const ir::TensorId w0_k =
        b.View(bk, Shape({w, 1}), {4, w * 4ULL, w * 4ULL, w * 4ULL}, (0ULL * ks + k) * w * 4ULL);
    const ir::TensorId w1_k =
        b.View(bk, Shape({w, 1}), {4, w * 4ULL, w * 4ULL, w * 4ULL}, (1ULL * ks + k) * w * 4ULL);
    const ir::TensorId w0_rep = b.Repeat(w0_k, Shape({w, rows}));
    const ir::TensorId w1_rep = b.Repeat(w1_k, Shape({w, rows}));

    const ir::TensorId p0_view =
        b.Cont(b.View(p, Shape({groups, rows}),
                      {4, factor_dim * 4ULL, factor_dim * rows * 4ULL, factor_dim * rows * 4ULL},
                      (k * 2ULL + 0ULL) * groups * 4ULL));
    const ir::TensorId p1_view =
        b.Cont(b.View(p, Shape({groups, rows}),
                      {4, factor_dim * 4ULL, factor_dim * rows * 4ULL, factor_dim * rows * 4ULL},
                      (k * 2ULL + 1ULL) * groups * 4ULL));

    const ir::TensorId p0_rep =
        b.Reshape(b.Repeat(b.Reshape(p0_view, Shape({1, groups, rows})), Shape({gs, groups, rows})),
                  Shape({w, rows}));
    const ir::TensorId p1_rep =
        b.Reshape(b.Repeat(b.Reshape(p1_view, Shape({1, groups, rows})), Shape({gs, groups, rows})),
                  Shape({w, rows}));

    const ir::TensorId dyn_w =
        b.Add(b.Mul(w0_rep, b.Scale(p0_rep, 1.0F, 1.0F)), b.Mul(w1_rep, p1_rep));

    ir::TensorId x_k{};
    if (tap_offset == 0) {
      x_k = x;
    } else if (tap_offset >= rows) {
      x_k = b.Scale(x, 0.0F);
    } else {
      const ir::TensorId zeros =
          b.Scale(b.Cont(b.View(x, Shape({w, tap_offset}),
                                {4, w * 4ULL, w * tap_offset * 4ULL, w * tap_offset * 4ULL}, 0)),
                  0.0F);
      const std::uint64_t kept = rows - tap_offset;
      const ir::TensorId prev =
          b.Cont(b.View(x, Shape({w, kept}), {4, w * 4ULL, w * kept * 4ULL, w * kept * 4ULL}, 0));
      x_k = b.Concat(zeros, prev, 1);
    }
    const ir::TensorId term = b.Mul(dyn_w, x_k);
    acc = acc.valid() ? b.Add(acc, term) : term;
  }
  return FragmentOut{.stream = acc};
}

std::expected<void, std::string> ConvDynamicReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t w = in.stage.width;
  const auto gs = static_cast<std::uint64_t>(in.params.Int("group_size"));
  const auto ks = static_cast<std::uint64_t>(in.params.Int("kernel"));
  const std::uint64_t groups = w / gs;
  const std::uint64_t factor_dim = 2ULL * groups * ks;
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows) {
    return std::unexpected("conv.dynamic reference: stream shape mismatch");
  }
  const std::span<const float> bk = io.weights.at(kConvBaseKernel);
  const std::vector<double> p = Product(io.weights.at(kConvProjection), w, factor_dim, io.stream);

  std::vector<double> out(w * rows, 0.0);
  for (std::uint64_t t = 0; t < rows; ++t) {
    const double* p_t = &p[t * factor_dim];
    for (std::uint64_t c = 0; c < w; ++c) {
      const std::uint64_t g = c / gs;
      double sum = 0.0;
      for (std::uint64_t k = 0; k < ks; ++k) {
        const std::uint64_t tap_offset = (ks - 1ULL) - k;
        if (t < tap_offset) continue;
        const std::uint64_t src_t = t - tap_offset;
        const double x_val = io.stream[src_t * w + c];
        const double w0 = static_cast<double>(bk[(0ULL * ks + k) * w + c]);
        const double w1 = static_cast<double>(bk[(1ULL * ks + k) * w + c]);
        const std::size_t idx0 = (k * 2ULL + 0ULL) * groups + g;
        const std::size_t idx1 = (k * 2ULL + 1ULL) * groups + g;
        const double dyn_w = w0 * (1.0 + p_t[idx0]) + w1 * p_t[idx1];
        sum += dyn_w * x_val;
      }
      out[t * w + c] = sum;
    }
  }
  io.stream = std::move(out);
  return {};
}

// ------------------------------------------------------------ head.lilicorr

constexpr std::array kLiliParams{
    ParamSpec{.name = "gather",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    ParamSpec{.name = "hidden",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1 << 20,
              .fallback = 1024},
    ParamSpec{.name = "factor_dim",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1 << 20,
              .fallback = 1024},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-5},
    ParamSpec{.name = "layer_mode",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    ParamSpec{.name = "has_features",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    ParamSpec{.name = "heads",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1024,
              .fallback = 8},
};
enum : std::uint16_t {
  kLiliContextProj,
  kLiliContextBias,
  kLiliPassProj,
  kLiliPassBias,
  kLiliTokenProj,
  kLiliTokenBias,
  kLiliFactorProj,
  kLiliFactorBias,
  kLiliInHead,
  kLiliInBias,
  kLiliOutputNorm,
  kLiliOutHead,
  kLiliOutBias,
  kLiliAnchorNorm,
  kLiliAnchorHead,
  kLiliAnchorBias,
  kLiliFeatureNormWeight,
  kLiliFeatureNormBias,
  kLiliFeatureUpWeight,
  kLiliFeatureUpBias,
  kLiliFeatureDownWeight,
  kLiliFeatureDownBias,
  kLiliRankEmbedding,
  kLiliSlotEmbedding,
  kLiliRelativeSlotBias,
  kLiliSameSlotBias,
  kLiliAttnNorm,
  kLiliInProjWeight,
  kLiliInProjBias,
  kLiliOutProjWeight,
  kLiliOutProjBias,
  kLiliMlpNorm,
};
constexpr std::array kLiliRoles{
    WeightRole{.name = "context_proj"},
    WeightRole{.name = "context_bias", .encodings = kNormEncodings},
    WeightRole{.name = "pass_proj"},
    WeightRole{.name = "pass_bias", .encodings = kNormEncodings},
    WeightRole{.name = "token_proj"},
    WeightRole{.name = "token_bias", .encodings = kNormEncodings},
    WeightRole{.name = "factor_proj"},
    WeightRole{.name = "factor_bias", .encodings = kNormEncodings},
    WeightRole{.name = "in_head"},
    WeightRole{.name = "in_bias", .encodings = kNormEncodings},
    WeightRole{.name = "output_norm", .encodings = kNormEncodings},
    WeightRole{.name = "out_head"},
    WeightRole{.name = "out_bias", .encodings = kNormEncodings},
    WeightRole{.name = "anchor_norm", .encodings = kNormEncodings},
    WeightRole{.name = "anchor_head"},
    WeightRole{.name = "anchor_bias", .encodings = kNormEncodings},
    WeightRole{.name = "feature_norm_weight", .encodings = kNormEncodings},
    WeightRole{.name = "feature_norm_bias", .encodings = kNormEncodings},
    WeightRole{.name = "feature_up_weight"},
    WeightRole{.name = "feature_up_bias", .encodings = kNormEncodings},
    WeightRole{.name = "feature_down_weight"},
    WeightRole{.name = "feature_down_bias", .encodings = kNormEncodings},
    WeightRole{.name = "rank_embedding", .encodings = kNormEncodings},
    WeightRole{.name = "slot_embedding", .encodings = kNormEncodings},
    WeightRole{.name = "relative_slot_bias", .encodings = kNormEncodings},
    WeightRole{.name = "same_slot_bias", .encodings = kNormEncodings},
    WeightRole{.name = "attn_norm", .encodings = kNormEncodings},
    WeightRole{.name = "in_proj_weight"},
    WeightRole{.name = "in_proj_bias", .encodings = kNormEncodings},
    WeightRole{.name = "out_proj_weight"},
    WeightRole{.name = "out_proj_bias", .encodings = kNormEncodings},
    WeightRole{.name = "mlp_norm", .encodings = kNormEncodings},
};

std::expected<std::vector<RoleShape>, std::string> LiliShapes(const Instance& in) {
  const std::uint64_t w = in.stage.width;
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("hidden"));
  const auto factor_dim = static_cast<std::uint64_t>(in.params.Int("factor_dim"));
  if (hidden > w) {
    return std::unexpected("head.lilicorr requires hidden <= stage width");
  }
  if (in.params.Flag("layer_mode")) {
    const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
    if (heads == 0 || hidden % heads != 0) {
      return std::unexpected("head.lilicorr layer_mode requires hidden divisible by heads");
    }
    return std::vector<RoleShape>{
        Role(kLiliAttnNorm, {hidden}),
        Role(kLiliInProjWeight, {hidden, 3ULL * hidden}),
        Role(kLiliInProjBias, {3ULL * hidden}),
        Role(kLiliOutProjWeight, {hidden, hidden}),
        Role(kLiliOutProjBias, {hidden}),
        Role(kLiliMlpNorm, {hidden}),
        Role(kLiliFeatureUpWeight, {hidden, 2ULL * hidden}),
        Role(kLiliFeatureUpBias, {2ULL * hidden}),
        Role(kLiliFeatureDownWeight, {2ULL * hidden, hidden}),
        Role(kLiliFeatureDownBias, {hidden}),
    };
  }
  std::vector<RoleShape> out{
      Role(kLiliContextProj, {w, hidden}),
      Role(kLiliContextBias, {hidden}),
      Role(kLiliPassProj, {w, hidden}),
      Role(kLiliPassBias, {hidden}),
      Role(kLiliTokenProj, {w, hidden}),
      Role(kLiliTokenBias, {hidden}),
      Role(kLiliFactorProj, {3ULL * hidden, hidden}),
      Role(kLiliFactorBias, {hidden}),
      Role(kLiliInHead, {hidden, factor_dim}),
      Role(kLiliInBias, {factor_dim}),
      Role(kLiliOutputNorm, {hidden}),
      Role(kLiliOutHead, {hidden, factor_dim}),
      Role(kLiliOutBias, {factor_dim}),
      Role(kLiliAnchorNorm, {hidden}),
      Role(kLiliAnchorHead, {hidden, factor_dim}),
      Role(kLiliAnchorBias, {factor_dim}),
  };
  if (in.params.Flag("has_features")) {
    if (w < 5) {
      return std::unexpected("head.lilicorr has_features requires stage width >= 5");
    }
    out.push_back(Role(kLiliFeatureNormWeight, {5}));
    out.push_back(Role(kLiliFeatureNormBias, {5}));
    out.push_back(Role(kLiliFeatureUpWeight, {5, hidden}));
    out.push_back(Role(kLiliFeatureUpBias, {hidden}));
    out.push_back(Role(kLiliFeatureDownWeight, {hidden, hidden}));
    out.push_back(Role(kLiliFeatureDownBias, {hidden}));
    out.push_back(Role(kLiliRankEmbedding, {hidden, 0, 1, 1}));
    out.push_back(Role(kLiliSlotEmbedding, {hidden, 1, 0, 1}));
    out.push_back(Role(kLiliRelativeSlotBias, {0, 0}));
    out.push_back(Role(kLiliSameSlotBias, {0}));
  }
  return out;
}

std::expected<FragmentOut, std::string> LiliEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t w = in.stage.width;
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("hidden"));
  const float eps = F32(in.params.Real("eps"));
  if (in.params.Flag("layer_mode")) {
    if (!f.stream_needed) return FragmentOut{.stream = f.stream};
    const std::uint64_t rows = f.step.rows();
    ir::TensorId h = (hidden == w)
                         ? f.stream
                         : b.Cont(b.View(f.stream, Shape({hidden, rows}),
                                         {4, w * 4ULL, w * rows * 4ULL, w * rows * 4ULL}, 0));
    const ir::TensorId an = b.Mul(b.RmsNorm(h, eps), NormScale(b, f.Weight(kLiliAttnNorm)));
    const ir::TensorId qkv =
        b.Add(b.MatMul(f.Weight(kLiliInProjWeight), an), NormScale(b, f.Weight(kLiliInProjBias)));
    const ir::TensorId q = b.Cont(b.View(
        qkv, Shape({hidden, rows}),
        {4, 3ULL * hidden * 4ULL, 3ULL * hidden * rows * 4ULL, 3ULL * hidden * rows * 4ULL}, 0));
    const ir::TensorId k = b.Cont(
        b.View(qkv, Shape({hidden, rows}),
               {4, 3ULL * hidden * 4ULL, 3ULL * hidden * rows * 4ULL, 3ULL * hidden * rows * 4ULL},
               hidden * 4ULL));
    const ir::TensorId v = b.Cont(
        b.View(qkv, Shape({hidden, rows}),
               {4, 3ULL * hidden * 4ULL, 3ULL * hidden * rows * 4ULL, 3ULL * hidden * rows * 4ULL},
               2ULL * hidden * 4ULL));
    const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
    const std::uint64_t head_dim = hidden / heads;
    const ir::TensorId q_perm =
        b.Cont(b.Permute(b.Reshape(q, Shape({head_dim, heads, rows})), {0, 2, 1, 3}));
    const ir::TensorId k_perm =
        b.Cont(b.Permute(b.Reshape(k, Shape({head_dim, heads, rows})), {0, 2, 1, 3}));
    const ir::TensorId v_perm =
        b.Cont(b.Permute(b.Reshape(v, Shape({head_dim, heads, rows})), {0, 2, 1, 3}));
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    ir::TensorId scores{};
    if (rows > 1 && rows % 2 != 0) {
      const ir::TensorId k_pad_row = b.Cont(
          b.View(k_perm, Shape({head_dim, 1, heads}),
                 {4, head_dim * 4ULL, head_dim * rows * 4ULL, head_dim * rows * heads * 4ULL}, 0));
      const ir::TensorId k_padded = b.Concat(k_perm, k_pad_row, 1);
      const ir::TensorId scores_padded = b.MatMul(k_padded, q_perm);
      const std::uint64_t padded_rows = rows + 1;
      scores = b.Cont(b.View(
          scores_padded, Shape({rows, rows, heads}),
          {4, padded_rows * 4ULL, padded_rows * rows * 4ULL, padded_rows * rows * heads * 4ULL},
          0));
    } else {
      scores = b.MatMul(k_perm, q_perm);
    }
    const ir::TensorId probs = b.SoftMax(scores, {}, {}, ir::SoftMaxParams{.scale = scale});
    const ir::TensorId v_t = b.Cont(b.Transpose(v_perm));
    const ir::TensorId attn_mix =
        b.Reshape(b.Cont(b.Permute(b.MatMul(v_t, probs), {0, 2, 1, 3})), Shape({hidden, rows}));
    const ir::TensorId attn_out = b.Add(b.MatMul(f.Weight(kLiliOutProjWeight), attn_mix),
                                        NormScale(b, f.Weight(kLiliOutProjBias)));
    h = b.Add(h, attn_out);
    const ir::TensorId mn = b.Mul(b.RmsNorm(h, eps), NormScale(b, f.Weight(kLiliMlpNorm)));
    const ir::TensorId up = b.Unary(b.Add(b.MatMul(f.Weight(kLiliFeatureUpWeight), mn),
                                          NormScale(b, f.Weight(kLiliFeatureUpBias))),
                                    ir::UnaryFn::kSilu);
    const ir::TensorId down = b.Add(b.MatMul(f.Weight(kLiliFeatureDownWeight), up),
                                    NormScale(b, f.Weight(kLiliFeatureDownBias)));
    h = b.Add(h, down);
    if (hidden < w) {
      const ir::TensorId rest =
          b.Cont(b.View(f.stream, Shape({w - hidden, rows}),
                        {4, w * 4ULL, w * rows * 4ULL, w * rows * 4ULL}, hidden * 4ULL));
      h = b.Concat(h, rest, 0);
    }
    return FragmentOut{.stream = h};
  }
  if (f.step.outputs() == 0) return FragmentOut{};
  const bool gather = in.params.Flag("gather");
  const ir::TensorId x = !gather || f.step.outputs() == f.step.rows()
                             ? f.stream
                             : b.GetRows(f.stream, f.step.OutputRows());

  const ir::TensorId ctx = b.Unary(
      b.Add(b.MatMul(f.Weight(kLiliContextProj), x), NormScale(b, f.Weight(kLiliContextBias))),
      ir::UnaryFn::kSilu);
  const ir::TensorId pass =
      b.Unary(b.Add(b.MatMul(f.Weight(kLiliPassProj), x), NormScale(b, f.Weight(kLiliPassBias))),
              ir::UnaryFn::kSilu);
  const ir::TensorId tok =
      b.Unary(b.Add(b.MatMul(f.Weight(kLiliTokenProj), x), NormScale(b, f.Weight(kLiliTokenBias))),
              ir::UnaryFn::kSilu);

  const ir::TensorId cat = b.Concat(b.Concat(ctx, pass, 0), tok, 0);
  ir::TensorId fac = b.Unary(
      b.Add(b.MatMul(f.Weight(kLiliFactorProj), cat), NormScale(b, f.Weight(kLiliFactorBias))),
      ir::UnaryFn::kSilu);
  if (in.params.Flag("has_features")) {
    const std::uint64_t out_rows = f.step.outputs();
    const ir::TensorId feat_in = b.Cont(b.View(
        x, Shape({5, out_rows}), {4, w * 4ULL, w * out_rows * 4ULL, w * out_rows * 4ULL}, 0));
    const ir::TensorId fn =
        b.Add(b.Mul(b.RmsNorm(feat_in, eps), NormScale(b, f.Weight(kLiliFeatureNormWeight))),
              NormScale(b, f.Weight(kLiliFeatureNormBias)));
    const ir::TensorId f_up = b.Unary(b.Add(b.MatMul(f.Weight(kLiliFeatureUpWeight), fn),
                                            NormScale(b, f.Weight(kLiliFeatureUpBias))),
                                      ir::UnaryFn::kSilu);
    const ir::TensorId f_down = b.Add(b.MatMul(f.Weight(kLiliFeatureDownWeight), f_up),
                                      NormScale(b, f.Weight(kLiliFeatureDownBias)));
    const ir::TensorId rank0 =
        b.View(NormScale(b, f.Weight(kLiliRankEmbedding)), Shape({hidden, 1}),
               {4, hidden * 4ULL, hidden * 4ULL, hidden * 4ULL}, 0);
    const ir::TensorId slot0 =
        b.View(NormScale(b, f.Weight(kLiliSlotEmbedding)), Shape({hidden, 1}),
               {4, hidden * 4ULL, hidden * 4ULL, hidden * 4ULL}, 0);
    const ir::TensorId rel0 =
        b.View(NormScale(b, f.Weight(kLiliRelativeSlotBias)), Shape({1, 1}), {4, 4, 4, 4}, 0);
    const ir::TensorId same0 =
        b.View(NormScale(b, f.Weight(kLiliSameSlotBias)), Shape({1, 1}), {4, 4, 4, 4}, 0);
    const ir::TensorId slot_bias0 = b.Add(rel0, same0);
    fac = b.Add(fac, b.Add(f_down, b.Add(b.Add(rank0, slot0), slot_bias0)));
  }

  const ir::TensorId in_f =
      b.Add(b.MatMul(f.Weight(kLiliInHead), fac), NormScale(b, f.Weight(kLiliInBias)));
  const ir::TensorId out_n = b.Mul(b.RmsNorm(fac, eps), NormScale(b, f.Weight(kLiliOutputNorm)));
  const ir::TensorId out_f =
      b.Add(b.MatMul(f.Weight(kLiliOutHead), out_n), NormScale(b, f.Weight(kLiliOutBias)));
  const ir::TensorId anc_n = b.Mul(b.RmsNorm(ctx, eps), NormScale(b, f.Weight(kLiliAnchorNorm)));
  const ir::TensorId anc_f =
      b.Add(b.MatMul(f.Weight(kLiliAnchorHead), anc_n), NormScale(b, f.Weight(kLiliAnchorBias)));

  return FragmentOut{.logits = b.Add(b.Add(in_f, out_f), anc_f)};
}

std::expected<void, std::string> LiliReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t w = in.stage.width;
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("hidden"));
  const auto factor_dim = static_cast<std::uint64_t>(in.params.Int("factor_dim"));
  const double eps = in.params.Real("eps");
  const bool gather = in.params.Flag("gather");
  if (io.stream.size() != w * io.rows()) {
    return std::unexpected("head.lilicorr reference: stream shape mismatch");
  }
  if (in.params.Flag("layer_mode")) {
    const std::size_t rows = io.rows();
    const auto heads = static_cast<std::size_t>(in.params.Int("heads"));
    const std::size_t head_dim = hidden / heads;
    const double scale = static_cast<double>(1.0F / std::sqrt(static_cast<float>(head_dim)));
    std::vector<double> h(rows * hidden);
    for (std::size_t r = 0; r < rows; ++r) {
      std::copy_n(&io.stream[r * w], hidden, &h[r * hidden]);
    }
    std::vector<double> an = h;
    RmsRows(an, hidden, eps, io.weights.at(kLiliAttnNorm));
    std::vector<double> qkv = Product(io.weights.at(kLiliInProjWeight), hidden, 3 * hidden, an);
    const auto in_bias = io.weights.at(kLiliInProjBias);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < 3 * hidden; ++c) {
        qkv[r * 3 * hidden + c] += static_cast<double>(in_bias[c]);
      }
    }
    std::vector<double> attn_mix(rows * hidden, 0.0);
    for (std::size_t head = 0; head < heads; ++head) {
      const std::size_t h_off = head * head_dim;
      for (std::size_t qr = 0; qr < rows; ++qr) {
        std::vector<double> scores(rows, 0.0);
        double max_score = -std::numeric_limits<double>::infinity();
        for (std::size_t kr = 0; kr < rows; ++kr) {
          double dot = 0.0;
          for (std::size_t d = 0; d < head_dim; ++d) {
            const double q_val = qkv[qr * 3 * hidden + h_off + d];
            const double k_val = qkv[kr * 3 * hidden + hidden + h_off + d];
            dot += q_val * k_val;
          }
          scores[kr] = dot * scale;
          max_score = std::max(max_score, scores[kr]);
        }
        double sum_exp = 0.0;
        for (std::size_t kr = 0; kr < rows; ++kr) {
          scores[kr] = std::exp(scores[kr] - max_score);
          sum_exp += scores[kr];
        }
        for (std::size_t d = 0; d < head_dim; ++d) {
          double val = 0.0;
          for (std::size_t kr = 0; kr < rows; ++kr) {
            const double v_val = qkv[kr * 3 * hidden + 2 * hidden + h_off + d];
            val += (scores[kr] / sum_exp) * v_val;
          }
          attn_mix[qr * hidden + h_off + d] = val;
        }
      }
    }
    std::vector<double> attn_out =
        Product(io.weights.at(kLiliOutProjWeight), hidden, hidden, attn_mix);
    const auto out_bias = io.weights.at(kLiliOutProjBias);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < hidden; ++c) {
        h[r * hidden + c] += attn_out[r * hidden + c] + static_cast<double>(out_bias[c]);
      }
    }
    std::vector<double> mn = h;
    RmsRows(mn, hidden, eps, io.weights.at(kLiliMlpNorm));
    std::vector<double> up = Product(io.weights.at(kLiliFeatureUpWeight), hidden, 2 * hidden, mn);
    const auto up_bias = io.weights.at(kLiliFeatureUpBias);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < 2 * hidden; ++c) {
        up[r * 2 * hidden + c] = Silu(up[r * 2 * hidden + c] + static_cast<double>(up_bias[c]));
      }
    }
    std::vector<double> down =
        Product(io.weights.at(kLiliFeatureDownWeight), 2 * hidden, hidden, up);
    const auto down_bias = io.weights.at(kLiliFeatureDownBias);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < hidden; ++c) {
        io.stream[r * w + c] =
            h[r * hidden + c] + down[r * hidden + c] + static_cast<double>(down_bias[c]);
      }
    }
    return {};
  }
  std::vector<double> x;
  std::uint64_t first = 0;
  for (const RefSegment& s : io.segments) {
    if (!gather && s.outputs != s.rows) {
      return std::unexpected("head.lilicorr reference: rows that are not all outputs");
    }
    for (std::uint64_t i = gather ? (s.rows - s.outputs) : 0; i < s.rows; ++i) {
      const auto row = std::span(io.stream).subspan((first + i) * w, w);
      x.insert(x.end(), row.begin(), row.end());
    }
    first += s.rows;
  }
  if (x.empty()) {
    io.logits.clear();
    return {};
  }
  const std::size_t out_rows = x.size() / w;
  const auto linear_silu = [&](std::uint16_t w_role, std::uint16_t b_role, std::size_t in_dim,
                               std::size_t out_dim, const std::vector<double>& inp) {
    std::vector<double> res = Product(io.weights.at(w_role), in_dim, out_dim, inp);
    const auto bias = io.weights.at(b_role);
    for (std::size_t r = 0; r < out_rows; ++r) {
      for (std::size_t c = 0; c < out_dim; ++c) {
        res[r * out_dim + c] = Silu(res[r * out_dim + c] + static_cast<double>(bias[c]));
      }
    }
    return res;
  };
  const auto linear_add = [&](std::uint16_t w_role, std::uint16_t b_role, std::size_t in_dim,
                              std::size_t out_dim, const std::vector<double>& inp) {
    std::vector<double> res = Product(io.weights.at(w_role), in_dim, out_dim, inp);
    const auto bias = io.weights.at(b_role);
    for (std::size_t r = 0; r < out_rows; ++r) {
      for (std::size_t c = 0; c < out_dim; ++c) {
        res[r * out_dim + c] += static_cast<double>(bias[c]);
      }
    }
    return res;
  };

  std::vector<double> ctx = linear_silu(kLiliContextProj, kLiliContextBias, w, hidden, x);
  std::vector<double> pass = linear_silu(kLiliPassProj, kLiliPassBias, w, hidden, x);
  std::vector<double> tok = linear_silu(kLiliTokenProj, kLiliTokenBias, w, hidden, x);

  std::vector<double> cat(out_rows * 3 * hidden);
  for (std::size_t r = 0; r < out_rows; ++r) {
    std::copy_n(&ctx[r * hidden], hidden, &cat[r * 3 * hidden]);
    std::copy_n(&pass[r * hidden], hidden, &cat[r * 3 * hidden + hidden]);
    std::copy_n(&tok[r * hidden], hidden, &cat[r * 3 * hidden + 2 * hidden]);
  }
  std::vector<double> fac = linear_silu(kLiliFactorProj, kLiliFactorBias, 3 * hidden, hidden, cat);
  if (in.params.Flag("has_features")) {
    std::vector<double> fn(out_rows * 5);
    for (std::size_t r = 0; r < out_rows; ++r) {
      std::copy_n(&x[r * w], 5, &fn[r * 5]);
    }
    RmsRows(fn, 5, eps, io.weights.at(kLiliFeatureNormWeight));
    const auto fn_bias = io.weights.at(kLiliFeatureNormBias);
    for (std::size_t r = 0; r < out_rows; ++r) {
      for (std::size_t c = 0; c < 5; ++c) {
        fn[r * 5 + c] += static_cast<double>(fn_bias[c]);
      }
    }
    std::vector<double> f_up = linear_silu(kLiliFeatureUpWeight, kLiliFeatureUpBias, 5, hidden, fn);
    std::vector<double> f_down =
        linear_add(kLiliFeatureDownWeight, kLiliFeatureDownBias, hidden, hidden, f_up);
    const auto rank0 = io.weights.at(kLiliRankEmbedding);
    const auto slot0 = io.weights.at(kLiliSlotEmbedding);
    const auto rel0 = io.weights.at(kLiliRelativeSlotBias);
    const auto same0 = io.weights.at(kLiliSameSlotBias);
    const double slot_bias0 = static_cast<double>(rel0[0]) + static_cast<double>(same0[0]);
    for (std::size_t r = 0; r < out_rows; ++r) {
      for (std::size_t c = 0; c < hidden; ++c) {
        fac[r * hidden + c] += f_down[r * hidden + c] + static_cast<double>(rank0[c]) +
                               static_cast<double>(slot0[c]) + slot_bias0;
      }
    }
  }
  std::vector<double> in_f = linear_add(kLiliInHead, kLiliInBias, hidden, factor_dim, fac);

  std::vector<double> out_n = fac;
  RmsRows(out_n, hidden, eps, io.weights.at(kLiliOutputNorm));
  std::vector<double> out_f = linear_add(kLiliOutHead, kLiliOutBias, hidden, factor_dim, out_n);

  std::vector<double> anc_n = ctx;
  RmsRows(anc_n, hidden, eps, io.weights.at(kLiliAnchorNorm));
  std::vector<double> anc_f =
      linear_add(kLiliAnchorHead, kLiliAnchorBias, hidden, factor_dim, anc_n);

  io.logits.resize(out_rows * factor_dim);
  for (std::size_t i = 0; i < io.logits.size(); ++i) {
    io.logits[i] = in_f[i] + out_f[i] + anc_f[i];
  }
  return {};
}

}  // namespace

const ComponentDef& EmbeddingInject() {
  static const ComponentDef def{
      .kind = "embedding.inject",
      .version = 1,
      .row_local = true,
      .params = kParams,
      .roles = kRoles,
      .shapes = Shapes,

      .emit = Emit,
      .reference = Reference,
      .inject = Inject,
      .inject_reads = Reads,
      .inject_rows = Rows,
  };
  return def;
}

const ComponentDef& EmbeddingEagle3() {
  static const ComponentDef def{
      .kind = "embedding.eagle3",
      .version = 1,
      .row_local = true,
      .params = kEagleParams,
      .roles = kEagleRoles,
      .shapes = EagleShapes,

      .emit = EagleEmit,
      .reference = EagleReference,
  };
  return def;
}

const ComponentDef& ConvDynamic() {
  static const ComponentDef def{
      .kind = "conv.dynamic",
      .version = 1,
      .params = kConvDynamicParams,
      .roles = kConvDynamicRoles,
      .shapes = ConvDynamicShapes,

      .emit = ConvDynamicEmit,
      .reference = ConvDynamicReference,
  };
  return def;
}

const ComponentDef& HeadLiLiCorr() {
  static const ComponentDef def{
      .kind = "head.lilicorr",
      .version = 1,
      .params = kLiliParams,
      .roles = kLiliRoles,
      .shapes = LiliShapes,

      .emit = LiliEmit,
      .reference = LiliReference,
  };
  return def;
}

}  // namespace llmp::components::defs
