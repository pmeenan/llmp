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
#include <cmath>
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
    // When true, fuse_weight already holds post-softmax mixing probabilities
    // (e.g. GGUF @8078d149 markov_ctx_mix.weight) rather than pre-softmax logits.
    ParamSpec{.name = "fuse_normalized",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // GIDD log-SNR conditioning (PrismML Bonsai DSpark: LogSnrEmbed, 128-dim
    // sinusoidal features for anchor=max_log_snr and mask=min_log_snr mapped
    // through log_snr_fc1 (+bias) -> SiLU -> log_snr_fc2 (+bias) and added to
    // the draft token embeddings).
    ParamSpec{.name = "log_snr",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    ParamSpec{.name = "min_log_snr",
              .type = ParamType::kReal,
              .required = false,
              .least = -1e6,
              .most = 1e6,
              .fallback = -9.0},
    ParamSpec{.name = "max_log_snr",
              .type = ParamType::kReal,
              .required = false,
              .least = -1e6,
              .most = 1e6,
              .fallback = 9.0},
};
enum : std::uint16_t {
  kTable,
  kFc,
  kNorm,
  kEmbedNorm,
  kMaskEmbed,
  kFuseWeight,
  kRnnNorm,
  kLogSnrFc1,
  kLogSnrFc1Bias,
  kLogSnrFc2,
  kLogSnrFc2Bias,
};
constexpr std::array kRoles{
    WeightRole{.name = "table", .import_transform = {.row_table = true}},
    WeightRole{.name = "fc"},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "embed_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "mask_embed", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "fuse_weight", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "rnn_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "log_snr_fc1"},
    WeightRole{.name = "log_snr_fc1_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "log_snr_fc2"},
    WeightRole{.name = "log_snr_fc2_bias", .encodings = kNormEncodings, .f32_read = true}};

constexpr std::uint64_t kLogSnrFreqs = 128;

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
  std::vector<RoleShape> out{Role(kTable, {w, 0})};
  if (!raw) {
    out.push_back(Role(kFc, {w * Taps(in), w}));
    out.push_back(Role(kNorm, {w}));
  }
  if (in.params.Flag("norm_weight")) out.push_back(Role(kEmbedNorm, {w}));
  if (in.params.Flag("mask_embed")) out.push_back(Role(kMaskEmbed, {w, 0}));
  if (rnn && raw) {
    out.push_back(Role(kFuseWeight, {Taps(in), 0}));
    out.push_back(Role(kRnnNorm, {w}));
  }
  if (in.params.Flag("log_snr")) {
    const double min_snr = in.params.Real("min_log_snr");
    const double max_snr = in.params.Real("max_log_snr");
    if (!std::isfinite(min_snr) || !std::isfinite(max_snr) || !(max_snr > min_snr)) {
      return std::unexpected("embedding.inject log_snr requires finite max_log_snr > min_log_snr");
    }
    out.push_back(Role(kLogSnrFc1, {kLogSnrFreqs, w}));
    out.push_back(Role(kLogSnrFc1Bias, {w}));
    out.push_back(Role(kLogSnrFc2, {w, w}));
    out.push_back(Role(kLogSnrFc2Bias, {w}));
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
    const ir::TensorId me = NormScale(b, f.Weight(kMaskEmbed));
    const ir::TensorDesc med = Desc(b, me);
    const ir::TensorId mask_col = med.ne(1) > 1 ? ir::TensorId{} : b.Reshape(me, Shape({w, 1}));
    const ir::TensorId embed_norm = norm_w ? NormScale(b, f.Weight(kEmbedNorm)) : ir::TensorId{};
    for (const SegmentRows& seg : f.step.segments()) {
      const ir::TensorId tok0 =
          b.View(f.step.Tokens(), Shape({1}), {4, 4, 4, 4}, std::uint64_t{seg.first_row} * 4);
      ir::TensorId anchor = b.GetRows(f.Weight(kTable), tok0);
      if (norm_w) anchor = b.Mul(b.RmsNorm(anchor, eps), embed_norm);
      if (scale != 1.0F) anchor = b.Scale(anchor, scale);
      ir::TensorId seg_rows = anchor;
      if (seg.rows > 1) {
        const std::uint64_t n_masks = static_cast<std::uint64_t>(seg.rows - 1);
        ir::TensorId masks{};
        if (med.ne(1) > 1) {
          if (n_masks > med.ne(1)) {
            return std::unexpected(
                "embedding.inject 2D mask_embed has fewer rows than block mask positions");
          }
          const format::Shape msh = Shape({w, n_masks});
          masks = b.View(me, msh, ViewStrides(med.nb[0], med.nb[1], 0, msh), 0);
        } else {
          masks = b.Add(b.Fill(Shape({w, n_masks}), 0.0F), mask_col);
        }
        seg_rows = b.Concat(anchor, masks, 1);
      }
      stream = stream.valid() ? b.Concat(stream, seg_rows, 1) : seg_rows;
    }
  }
  if (in.params.Flag("log_snr")) {
    // Anchor row: t = (max_snr - min_snr) / (max_snr - min_snr) * 1000 = 1000.
    // Mask rows:  t = (min_snr - min_snr) / (max_snr - min_snr) * 1000 = 0
    //   -> sin(0) = 0, cos(0) = 1.
    constexpr std::uint64_t kHalf = kLogSnrFreqs / 2;
    std::vector<ir::TensorId> anchor_angles;
    anchor_angles.reserve(kHalf);
    for (std::uint64_t i = 0; i < kHalf; ++i) {
      const float freq =
          std::exp(-std::log(10000.0F) * static_cast<float>(i) / static_cast<float>(kHalf));
      anchor_angles.push_back(b.Fill(Shape({1, 1}), 1000.0F * freq));
    }
    while (anchor_angles.size() > 1) {
      std::vector<ir::TensorId> next;
      next.reserve((anchor_angles.size() + 1) / 2);
      for (std::size_t i = 0; i < anchor_angles.size(); i += 2) {
        if (i + 1 < anchor_angles.size()) {
          next.push_back(b.Concat(anchor_angles[i], anchor_angles[i + 1], 0));
        } else {
          next.push_back(anchor_angles[i]);
        }
      }
      anchor_angles = std::move(next);
    }
    const ir::TensorId anchor_feat = b.Concat(b.Unary(anchor_angles[0], ir::UnaryFn::kSin),
                                              b.Unary(anchor_angles[0], ir::UnaryFn::kCos), 0);
    const ir::TensorId mask_feat =
        b.Concat(b.Fill(Shape({kHalf, 1}), 0.0F), b.Fill(Shape({kHalf, 1}), 1.0F), 0);
    const ir::TensorId snr_feat = b.Concat(anchor_feat, mask_feat, 1);
    const ir::TensorId snr_h = b.Unary(
        b.Add(b.MatMul(f.Weight(kLogSnrFc1), snr_feat), NormScale(b, f.Weight(kLogSnrFc1Bias))),
        ir::UnaryFn::kSilu);
    const ir::TensorId snr_emb =
        b.Add(b.MatMul(f.Weight(kLogSnrFc2), snr_h), NormScale(b, f.Weight(kLogSnrFc2Bias)));
    const ir::TensorDesc sd = Desc(b, snr_emb);
    const format::Shape col_shape = Shape({w, 1});
    const ir::TensorId anchor_snr =
        b.View(snr_emb, col_shape, ViewStrides(sd.nb[0], sd.nb[1], 0, col_shape), 0);
    const ir::TensorId mask_snr =
        b.View(snr_emb, col_shape, ViewStrides(sd.nb[0], sd.nb[1], 0, col_shape), sd.nb[1]);
    ir::TensorId snr_all{};
    for (const SegmentRows& seg : f.step.segments()) {
      ir::TensorId seg_snr = anchor_snr;
      if (seg.rows > 1) {
        const ir::TensorId masks =
            b.Add(b.Fill(Shape({w, static_cast<std::uint64_t>(seg.rows - 1)}), 0.0F), mask_snr);
        seg_snr = b.Concat(anchor_snr, masks, 1);
      }
      snr_all = snr_all.valid() ? b.Concat(snr_all, seg_snr, 1) : seg_snr;
    }
    stream = b.Add(stream, snr_all);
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
  // The features: each tap as it is made, sliced to the ring tail before
  // joining per row so Concat never allocates unused rows.
  const std::uint64_t cells = Rows(in);
  const bool needs_slice = cells != 0 && std::ranges::any_of(segments, [&](const SegmentRows& seg) {
                             return seg.rows > cells;
                           });
  std::uint64_t total_kept = 0;
  if (needs_slice) {
    for (const SegmentRows& seg : segments) {
      total_kept += std::min<std::uint64_t>(seg.rows, cells);
    }
  }
  std::vector<ir::TensorId> tap_tensors;
  tap_tensors.reserve(taps.size());
  ir::TensorId features{};
  for (const std::string& name : taps) {
    const ir::TensorId tap = f.Side(name);
    if (!tap.valid())
      return std::unexpected(std::format("the injection's tap {} is not made", name));
    tap_tensors.push_back(tap);
    ir::TensorId part = tap;
    if (needs_slice) {
      const ir::TensorDesc td = Desc(b, tap);
      // If step.cc already tail-sliced this tap at capture time, `td.ne(1)`
      // already equals `total_kept`; otherwise slice before Concat.
      if (td.ne(1) != total_kept) {
        ir::TensorId sliced{};
        for (const SegmentRows& seg : segments) {
          const std::uint64_t kept = std::min<std::uint64_t>(seg.rows, cells);
          const format::Shape shape = Shape({td.ne(0), kept});
          const ir::TensorId one =
              b.View(tap, shape, ViewStrides(td.nb[0], td.nb[1], 0, shape),
                     (std::uint64_t{seg.first_row} + seg.rows - kept) * td.nb[1]);
          sliced = sliced.valid() ? b.Concat(sliced, one, 1) : one;
        }
        part = sliced;
      }
    }
    features = features.valid() ? b.Concat(features, part, 0) : part;
  }
  const ir::TensorId x = features;
  const float eps = F32(in.params.Real("eps"));
  if (!in.params.Flag("raw_taps")) {
    // The norm's weight as F32 (a transformers checkpoint's is BF16).
    const ir::TensorId normed =
        b.Mul(b.RmsNorm(b.MatMul(f.Weight(kFc), x), eps), NormScale(b, f.Weight(kNorm)));
    ir::TensorId anchor_out{};
    if (in.params.Flag("rnn_features")) {
      // Per-anchor context feature ring (`f_rnn`): the last min(seg_in,
      // kRnnFeatureCells) rows per segment of `hidden_norm(fc(taps))` (used by
      // LiLiCorr's anchor_hidden).
      const ir::TensorDesc nd = Desc(b, normed);
      std::uint64_t col = 0;
      for (const SegmentRows& seg : segments) {
        const std::uint64_t seg_in =
            cells == 0 ? seg.rows : std::min<std::uint64_t>(seg.rows, cells);
        const std::uint64_t kept = std::min<std::uint64_t>(seg_in, kRnnFeatureCells);
        const format::Shape shape = Shape({nd.ne(0), kept});
        const ir::TensorId one = b.View(normed, shape, ViewStrides(nd.nb[0], nd.nb[1], 0, shape),
                                        (col + seg_in - kept) * nd.nb[1]);
        anchor_out = anchor_out.valid() ? b.Concat(anchor_out, one, 1) : one;
        col += seg_in;
      }
    }
    return FragmentOut{.stream = normed, .features = anchor_out};
  }
  ir::TensorId rnn_out{};
  if (in.params.Flag("rnn_features")) {
    // Mix the last row of softmax(fuse_weight) across the raw taps, sliced to
    // the last min(seg.rows, kRnnFeatureCells) rows per segment, then RMSNorm.
    const ir::TensorId fuse = NormScale(b, f.Weight(kFuseWeight));
    const ir::TensorDesc fsd = Desc(b, fuse);
    const std::uint64_t n_taps = taps.size();
    const ir::TensorId alpha = in.params.Flag("fuse_normalized")
                                   ? fuse
                                   : b.SoftMax(fuse, {}, {}, ir::SoftMaxParams{.scale = 1.0F});
    const ir::TensorDesc ad = Desc(b, alpha);
    const std::uint64_t last_row = fsd.ne(1) - 1;
    ir::TensorId mixed{};
    for (std::uint64_t t = 0; t < n_taps; ++t) {
      ir::TensorId tap_kept{};
      if (std::ranges::all_of(
              segments, [](const SegmentRows& seg) { return seg.rows <= kRnnFeatureCells; })) {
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
  const double eps = in.params.Real("eps");
  const double scale = F32(in.params.Real("scale"));
  const bool norm_w = in.params.Flag("norm_weight");
  const bool use_mask = in.params.Flag("mask_embed");
  const std::span<const float> embed_norm =
      norm_w ? io.weights.at(kEmbedNorm) : std::span<const float>{};
  const std::span<const float> mask_embed =
      use_mask ? io.weights.at(kMaskEmbed) : std::span<const float>{};
  const std::uint64_t mask_rows = use_mask ? mask_embed.size() / w : 0;
  if (use_mask && (mask_rows == 0 || mask_embed.size() != w * mask_rows)) {
    return std::unexpected("inject embedding reference: mask_embed shape");
  }
  io.stream.assign(w * io.rows(), 0.0);
  std::uint64_t row0 = 0;
  for (const RefSegment& seg : io.segments) {
    for (std::uint32_t i = 0; i < seg.rows; ++i) {
      const std::uint64_t r = row0 + i;
      if (use_mask && i > 0) {
        const std::uint64_t mr = mask_rows > 1 ? static_cast<std::uint64_t>(i - 1) : 0;
        if (mr >= mask_rows) {
          return std::unexpected("inject embedding reference: 2D mask_embed too short for block");
        }
        for (std::uint64_t j = 0; j < w; ++j) {
          io.stream[(r * w) + j] = static_cast<double>(mask_embed[(mr * w) + j]);
        }
        continue;
      }
      const auto t = static_cast<std::uint64_t>(io.tokens[r]);
      if (io.tokens[r] < 0 || (t + 1) * w > table.size()) {
        return std::unexpected("inject embedding reference: a token");
      }
      double sum_sq = 0.0;
      for (std::uint64_t j = 0; j < w; ++j) {
        const double v = static_cast<double>(table[(t * w) + j]);
        io.stream[(r * w) + j] = v;
        sum_sq += v * v;
      }
      if (norm_w) {
        const double inv = 1.0 / std::sqrt((sum_sq / static_cast<double>(w)) + eps);
        for (std::uint64_t j = 0; j < w; ++j) {
          io.stream[(r * w) + j] *= inv * static_cast<double>(embed_norm[j]);
        }
      }
      if (scale != 1.0) {
        for (std::uint64_t j = 0; j < w; ++j) {
          io.stream[(r * w) + j] *= scale;
        }
      }
    }
    row0 += seg.rows;
  }
  if (in.params.Flag("log_snr")) {
    constexpr std::uint64_t kHalf = kLogSnrFreqs / 2;
    std::vector<double> snr_feat(2 * kLogSnrFreqs, 0.0);
    for (std::uint64_t i = 0; i < kHalf; ++i) {
      const double freq =
          std::exp(-std::log(10000.0) * static_cast<double>(i) / static_cast<double>(kHalf));
      const double angle = 1000.0 * freq;
      snr_feat[i] = std::sin(angle);
      snr_feat[kHalf + i] = std::cos(angle);
      snr_feat[kLogSnrFreqs + i] = 0.0;
      snr_feat[kLogSnrFreqs + kHalf + i] = 1.0;
    }
    std::vector<double> snr_h = Product(io.weights.at(kLogSnrFc1), kLogSnrFreqs, w, snr_feat);
    const std::span<const float> b1 = io.weights.at(kLogSnrFc1Bias);
    for (std::uint64_t row = 0; row < 2; ++row) {
      for (std::uint64_t j = 0; j < w; ++j) {
        const double v = snr_h[(row * w) + j] + static_cast<double>(b1[j]);
        snr_h[(row * w) + j] = v / (1.0 + std::exp(-v));
      }
    }
    std::vector<double> snr_emb = Product(io.weights.at(kLogSnrFc2), w, w, snr_h);
    const std::span<const float> b2 = io.weights.at(kLogSnrFc2Bias);
    for (std::uint64_t row = 0; row < 2; ++row) {
      for (std::uint64_t j = 0; j < w; ++j) {
        snr_emb[(row * w) + j] += static_cast<double>(b2[j]);
      }
    }
    row0 = 0;
    for (const RefSegment& seg : io.segments) {
      for (std::uint32_t i = 0; i < seg.rows; ++i) {
        const std::uint64_t r = row0 + i;
        const std::uint64_t src = i == 0 ? 0 : 1;
        for (std::uint64_t j = 0; j < w; ++j) {
          io.stream[(r * w) + j] += snr_emb[(src * w) + j];
        }
      }
      row0 += seg.rows;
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
    // Mistral-4 EAGLE / EAGLE-1 fusion: pass the single target feature tap
    // through on the target side and project [embed; hidden] by eagle_linear
    // ([2*width, width]) on the drafter side without normalizing either input.
    ParamSpec{.name = "fuse_linear",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};
enum : std::uint16_t {
  kEagleTable,
  kEagleFc,
  kEagleInputNorm,
  kEagleNorm,
  kEagleFcBias,
  kEagleLinear,
};
constexpr std::array kEagleRoles{
    WeightRole{.name = "table", .import_transform = {.row_table = true}},
    WeightRole{.name = "fc"},
    WeightRole{.name = "input_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "fc_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "eagle_linear"},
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
  if (in.params.Flag("fuse_linear")) {
    if (in_w != w) {
      return std::unexpected(
          "embedding.eagle3 fuse_linear requires a single tap matching stage width");
    }
    if (in.params.Flag("norm_before_fc") || in.params.Flag("norm_after_fc") ||
        in.params.Flag("fc_bias") || in.params.Flag("add_token")) {
      return std::unexpected(
          "embedding.eagle3 fuse_linear cannot combine with fc norms, fc_bias, or add_token");
    }
    out.push_back(Role(kEagleLinear, {2 * w, w}));
    return out;
  }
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
  if (in.params.Flag("fuse_linear")) {
    return FragmentOut{.stream = feat};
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
  if (in.params.Flag("fuse_linear")) {
    // EagleMistralLarge3Model.forward: self.fc(torch.cat((inputs_embeds, hidden_states), dim=-1))
    return FragmentOut{.stream = b.MatMul(f.Weight(kEagleLinear), b.Concat(tok, h, 0))};
  }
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
  if (in.params.Flag("fuse_linear")) {
    const std::span<const float> lin = io.weights.at(kEagleLinear);
    if (lin.size() != (2 * w) * w) {
      return std::unexpected("embedding.eagle3 reference: eagle_linear shape mismatch");
    }
    std::vector<double> out(w * rows, 0.0);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t o = 0; o < w; ++o) {
        double acc = 0.0;
        const std::uint64_t w_off = o * (2 * w);
        for (std::uint64_t i = 0; i < w; ++i) {
          acc += static_cast<double>(lin[w_off + i]) * tok[(r * w) + i];
        }
        for (std::uint64_t i = 0; i < w; ++i) {
          acc += static_cast<double>(lin[w_off + w + i]) * h[(r * w) + i];
        }
        out[(r * w) + o] = acc;
      }
    }
    io.stream = std::move(out);
    io.residual.clear();
    return {};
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
