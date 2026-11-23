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
#include "components/numerics.h"
#include "components/step.h"
#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

constexpr std::uint32_t kRnnFeatureCells = 32;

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
    // The rows of each segment it injects: its rings' cells (0: all rows,
    // when layers have global injected caches and slice their own rings).
    ParamSpec{.name = "cells", .type = ParamType::kInt, .least = 0, .most = 1 << 24},
    // Pass raw concatenated taps to layers instead of projecting via fc + norm.
    ParamSpec{.name = "raw_taps",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // RMS-normalize the looked-up anchor token embedding (role embed_norm).
    ParamSpec{.name = "norm_weight",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // Replace non-anchor block rows (rows 1..seg.rows-1) with a learned
    // mask_embed vector instead of looking up a mask token in the table.
    ParamSpec{.name = "mask_embed",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // Compute and store per-anchor mixed+normed target features for a recurrent
    // Markov head (roles fuse_weight, rnn_norm; requires raw_taps).
    ParamSpec{.name = "rnn_features",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};
enum : std::uint16_t { kTable, kFc, kNorm, kEmbedNorm, kMaskEmbed, kFuseWeight, kRnnNorm };
constexpr std::array kRoles{
    WeightRole{.name = "table", .import_transform = {.row_table = true}},
    WeightRole{.name = "fc"},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "embed_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "mask_embed", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "fuse_weight", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "rnn_norm", .encodings = kNormEncodings, .f32_read = true}};

std::uint64_t Taps(const Instance& in) { return static_cast<std::uint64_t>(in.params.Int("taps")); }

std::vector<std::string> Reads(const Instance& in) {
  const std::uint64_t taps = Taps(in);
  std::vector<std::string> out;
  out.reserve(taps);
  for (std::uint64_t i = 0; i < taps; ++i) {
    out.push_back(std::format("{}_{}", in.params.Name("tap"), i));
  }
  return out;
}

std::uint32_t Rows(const Instance& in) {
  return static_cast<std::uint32_t>(in.params.Int("cells"));
}

model::StateContract InjectState(const Instance& in) {
  if (!in.params.Flag("rnn_features")) return {};
  return {.tensors = {{.name = "f_rnn",
                       .kind = model::StateKind::kFeatures,
                       .encoding = format::Encoding::kF32,
                       .cell_bytes = in.stage.width * 4,
                       .cells = model::CellRule::kPositionRing,
                       .fixed_cells = kRnnFeatureCells,
                       .rollback = model::Rollback::kTruncate,
                       .target_writes = true}}};
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  const std::uint64_t w = in.stage.width;
  const bool raw = in.params.Flag("raw_taps");
  const bool rnn = in.params.Flag("rnn_features");
  if (!raw && Rows(in) == 0) {
    return std::unexpected("embedding.inject requires positive cells unless raw_taps is set");
  }
  if (rnn && !raw) {
    return std::unexpected("embedding.inject rnn_features requires raw_taps");
  }
  std::vector<RoleShape> out{Role(kTable, {w, 0})};
  if (!raw) {
    out.push_back(Role(kFc, {w * Taps(in), w}));
    out.push_back(Role(kNorm, {w}));
  }
  if (in.params.Flag("norm_weight")) out.push_back(Role(kEmbedNorm, {w}));
  if (in.params.Flag("mask_embed")) out.push_back(Role(kMaskEmbed, {w}));
  if (rnn) {
    out.push_back(Role(kFuseWeight, {Taps(in), 0}));
    out.push_back(Role(kRnnNorm, {w}));
  }
  return out;
}

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t w = in.stage.width;
  const float eps = F32(in.params.Real("eps"));
  const float scale = F32(in.params.Real("scale"));
  const bool norm_w = in.params.Flag("norm_weight");
  const bool use_mask = in.params.Flag("mask_embed");
  ir::TensorId stream{};
  if (!use_mask) {
    stream = b.GetRows(f.Weight(kTable), f.step.Tokens());
    if (norm_w) stream = b.Mul(b.RmsNorm(stream, eps), NormScale(b, f.Weight(kEmbedNorm)));
    if (scale != 1.0F) stream = b.Scale(stream, scale);
  } else {
    const ir::TensorId mask_col = b.Reshape(NormScale(b, f.Weight(kMaskEmbed)), Shape({w, 1}));
    const ir::TensorId embed_norm = norm_w ? NormScale(b, f.Weight(kEmbedNorm)) : ir::TensorId{};
    for (const SegmentRows& seg : f.step.segments()) {
      const ir::TensorId tok0 = b.View(f.step.Tokens(), Shape({1}), {4, 4, 4, 4},
                                       std::uint64_t{seg.first_row} * 4);
      ir::TensorId anchor = b.GetRows(f.Weight(kTable), tok0);
      if (norm_w) anchor = b.Mul(b.RmsNorm(anchor, eps), embed_norm);
      if (scale != 1.0F) anchor = b.Scale(anchor, scale);
      ir::TensorId seg_rows = anchor;
      if (seg.rows > 1) {
        const ir::TensorId masks =
            b.Add(b.Fill(Shape({w, static_cast<std::uint64_t>(seg.rows - 1)}), 0.0F), mask_col);
        seg_rows = b.Concat(anchor, masks, 1);
      }
      stream = stream.valid() ? b.Concat(stream, seg_rows, 1) : seg_rows;
    }
  }
  ir::TensorId features{};
  if (in.params.Flag("rnn_features")) {
    const CellKey ring{.capacity = kRnnFeatureCells, .ring = true, .recent = true};
    for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
      b.SetOwner(static_cast<std::uint8_t>(s));
      const ir::TensorId cell = f.step.HostInput({.def = &AnchorCellInput()}, s, ring);
      const ir::TensorId row = b.GetRows(f.State(s, 0), cell);
      b.SetJoined();
      features = features.valid() ? b.Concat(features, row, 1) : row;
    }
  }
  return FragmentOut{.stream = stream, .features = features};
}

std::expected<FragmentOut, std::string> Inject(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::vector<std::string> taps = Reads(in);
  const auto segments = f.step.segments();
  // The features: each tap as it is made, joined per row.
  std::vector<ir::TensorId> tap_tensors;
  tap_tensors.reserve(taps.size());
  ir::TensorId features{};
  for (const std::string& name : taps) {
    const ir::TensorId tap = f.Side(name);
    if (!tap.valid())
      return std::unexpected(std::format("the injection's tap {} is not made", name));
    tap_tensors.push_back(tap);
    features = features.valid() ? b.Concat(features, tap, 0) : tap;
  }
  const std::uint64_t cells = Rows(in);
  ir::TensorId x{};
  if (cells == 0 ||
      std::ranges::all_of(segments, [&](const SegmentRows& seg) { return seg.rows <= cells; })) {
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
  const float eps = F32(in.params.Real("eps"));
  if (!in.params.Flag("raw_taps")) {
    // The norm's weight as F32 (a transformers checkpoint's is BF16).
    return FragmentOut{
        .stream = b.Mul(b.RmsNorm(b.MatMul(f.Weight(kFc), x), eps), NormScale(b, f.Weight(kNorm)))};
  }
  ir::TensorId rnn_out{};
  if (in.params.Flag("rnn_features")) {
    // Mix the last row of softmax(fuse_weight) across the raw taps, sliced to
    // the last min(seg.rows, kRnnFeatureCells) rows per segment, then RMSNorm.
    const ir::TensorId fuse = NormScale(b, f.Weight(kFuseWeight));
    const ir::TensorDesc fsd = Desc(b, fuse);
    const std::uint64_t n_taps = taps.size();
    const ir::TensorId alpha = b.SoftMax(fuse, {}, {}, ir::SoftMaxParams{.scale = 1.0F});
    const ir::TensorDesc ad = Desc(b, alpha);
    const std::uint64_t last_row = fsd.ne(1) - 1;
    ir::TensorId mixed{};
    for (std::uint64_t t = 0; t < n_taps; ++t) {
      ir::TensorId tap_kept{};
      if (std::ranges::all_of(segments, [](const SegmentRows& seg) {
            return seg.rows <= kRnnFeatureCells;
          })) {
        tap_kept = tap_tensors[t];
      } else {
        const ir::TensorDesc td = Desc(b, tap_tensors[t]);
        for (const SegmentRows& seg : segments) {
          const std::uint64_t kept = std::min<std::uint64_t>(seg.rows, kRnnFeatureCells);
          const format::Shape shape = Shape({td.ne(0), kept});
          const ir::TensorId one =
              b.View(tap_tensors[t], shape, ViewStrides(td.nb[0], td.nb[1], 0, shape),
                     (std::uint64_t{seg.first_row} + seg.rows - kept) * td.nb[1]);
          tap_kept = tap_kept.valid() ? b.Concat(tap_kept, one, 1) : one;
        }
      }
      const ir::TensorId a_t =
          b.View(alpha, Shape({1, 1}), {4, 4, 4, 4}, (last_row * ad.nb[1]) + (t * 4));
      const ir::TensorId term = b.Mul(tap_kept, a_t);
      mixed = mixed.valid() ? b.Add(mixed, term) : term;
    }
    rnn_out = b.Mul(b.RmsNorm(mixed, eps), NormScale(b, f.Weight(kRnnNorm)));
  }
  return FragmentOut{.stream = x, .features = rnn_out};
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
    // The taps its target-side projection reads: "<tap>_0" to "<tap>_<taps - 1>",
    // and the name of its target_writes kFeatures state tensor.
    ParamSpec{.name = "tap", .type = ParamType::kName},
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
    WeightRole{.name = "input_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "fc_bias", .encodings = kNormEncodings, .f32_read = true},
};

std::uint64_t EagleFeatureWidth(const Instance& in) {
  const auto fw = static_cast<std::uint64_t>(in.params.Int("feature_width"));
  if (fw != 0) return fw;
  return in.stage.width * static_cast<std::uint64_t>(in.params.Int("taps"));
}

std::expected<std::vector<RoleShape>, std::string> EagleShapes(const Instance& in) {
  const std::uint64_t w = in.stage.width;
  const std::uint64_t in_w = EagleFeatureWidth(in);
  // The layer's attention reads [norm(token embedding) ; norm(fc output)]:
  // a drafter without a token table (the target's, bound by stage) would
  // have the hidden state stand in for the embedding, which is another model.
  if (!in.params.Flag("has_table")) {
    return std::unexpected("embedding.eagle3 requires the token embedding table (own or borrowed)");
  }
  std::vector<RoleShape> out;
  out.push_back(Role(kEagleTable, {w, 0}));
  out.push_back(Role(kEagleFc, {in_w, w}));
  if (in.params.Flag("norm_before_fc")) out.push_back(Role(kEagleInputNorm, {in_w}));
  if (in.params.Flag("norm_after_fc")) out.push_back(Role(kEagleNorm, {w}));
  if (in.params.Flag("fc_bias")) out.push_back(Role(kEagleFcBias, {w}));
  return out;
}

std::vector<std::string> EagleReads(const Instance& in) {
  const std::string_view tap = in.params.Name("tap");
  const auto count = static_cast<std::uint64_t>(in.params.Int("taps"));
  std::vector<std::string> out;
  out.reserve(count);
  for (std::uint64_t i = 0; i < count; ++i) {
    out.push_back(std::format("{}_{}", tap, i));
  }
  return out;
}

model::StateContract EagleState(const Instance& in) {
  return {.tensors = {{.name = std::string(in.params.Name("tap")),
                       .kind = model::StateKind::kFeatures,
                       .encoding = format::Encoding::kF32,
                       .cell_bytes = in.stage.width * 4,
                       .cells = model::CellRule::kPerRow,
                       .row_carry = 1,
                       .rollback = model::Rollback::kSnapshot,
                       .target_writes = true}}};
}

// Target-side feature fusion (vLLM's combine_hidden_states): joins the target's
// `taps` layer streams along dim 0, applies optional input_norm, projects by fc
// (with optional fc_bias and norm_after_fc) into the drafter's stream width,
// and writes the result into this embedding's target_writes kFeatures tensor.
std::expected<FragmentOut, std::string> EagleInject(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::vector<std::string> taps = EagleReads(in);
  ir::TensorId feat{};
  for (const std::string& name : taps) {
    const ir::TensorId tap = f.Side(name);
    if (!tap.valid()) {
      return std::unexpected(std::format("the eagle3 feature tap {} is not made", name));
    }
    feat = feat.valid() ? b.Concat(feat, tap, 0) : tap;
  }
  const std::uint64_t in_w = EagleFeatureWidth(in);
  if (Desc(b, feat).ne(0) != in_w) {
    return std::unexpected(
        std::format("embedding.eagle3 joined tap width {} does not match feature_width {}",
                    Desc(b, feat).ne(0), in_w));
  }
  const float eps = F32(in.params.Real("eps"));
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
  return FragmentOut{.stream = h};
}

// Drafter-side embedding (vLLM's LlamaModel.forward): reads the already-projected
// [width, rows] feature input (from the target's EagleInject tap on pass 0, or
// from the drafter's carried pre-norm hidden state on subsequent passes) and
// looks up the token embedding table.
std::expected<FragmentOut, std::string> EagleEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  if (!in.params.Flag("has_table")) {
    return std::unexpected("embedding.eagle3 requires the token embedding table");
  }
  ir::TensorId h = f.step.Features(in.stage.width);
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
  const std::uint64_t rows = io.rows();
  if (io.features.size() != w * rows) {
    return std::unexpected("embedding.eagle3 reference: features shape mismatch");
  }
  if (!in.params.Flag("has_table")) {
    return std::unexpected("embedding.eagle3 reference: requires the token embedding table");
  }
  if (io.tokens.size() != rows) {
    return std::unexpected("embedding.eagle3 reference: tokens count mismatch");
  }
  std::vector<double> h = io.features;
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

}  // namespace

const ComponentDef& EmbeddingInject() {
  // The injection's projection of the target's features (DSpark's Q8_0 fc),
  // which runs in its target's steps. Its block32 signed-16 evidence is its
  // own record's (D3a-h remainder: drafter acceptance on fixed target tokens).
  static constexpr std::array<std::string_view, 1> kI16ProductRoles{"fc"};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.block32_i16",
                    .change = ir::NumericalChange::kBlock32I16ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kI16ProductRoles,
                    .encodings = numerics::kI16WeightEncodings},
  };
  static const ComponentDef def{
      .kind = "embedding.inject",
      .version = 1,
      .row_local = true,
      .params = kParams,
      .roles = kRoles,
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = InjectState,
      .max_state_tensors = 1,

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
      .state = EagleState,
      .max_state_tensors = 1,

      .emit = EagleEmit,
      .reference = EagleReference,
      .inject = EagleInject,
      .inject_reads = EagleReads,
  };
  return def;
}

}  // namespace llmp::components::defs
