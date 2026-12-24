// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Qwen3.8's n-gram embedding (PLE; llama.cpp's qwen4exp build_ple and
// llm_graph_input_ple, kernels/ggml/qwen38_graph.cc's Ple), and its MTP
// drafter's input.
//
// side.ngram, version 1: a side input (spec.h SideInput): for each step row
// `heads` rows of a table, named by a hash of the row's token and the
// ngram - 1 before it (llama.cpp's set_input: an EOS, or the sequence's
// start, cuts every token at or before it, which then reads as EOS; head
// g of the n-gram size n reads row (mixed mod vocab[g]) + offset[g], where
// mixed is the XOR of each context token times its multiplier), joined
// into one row of heads · row values. The table is read by rows on demand
// (WeightRole::rows_on_demand, engine/ple_rows.h); the rows are a step
// input the engine computes (InputKind::kSideRows, ComponentDef::
// side_rows). The hash's constants are its parameters (a GGUF
// checkpoint's metadata; the ModelOpt artifact keeps them as tensors too).
//
// residual.ple, version 1: the n-gram layer's block, which reads the side
// input and adds to every stream (before the layer's first mix): a key
// (its own product of the side input, each stream RMS-normed) against the
// streams (each RMS-normed), a gate sigmoid(sgn(s) · sqrt(max(|s|, 1e-6)))
// of each stream's s = key · query / sqrt(width), the value product times
// the gate, normed per stream, then a depthwise causal convolution over the
// last (conv - 1) · ngram rows (dilated by the n-gram size) and SiLU; the
// gated value and the convolution added to the streams. Its state is the
// convolution's history, fixed, which a verify never writes (it saves the
// convolution's input rows for the commit instead).
//
// embedding.mtp, version 1: an MTP drafter's input (Qwen3.8's
// Qwen3_8FlashNextMultiTokenPredictor, qwen38_graph.cc's MtpPass): each
// row's next token's row of its target's token table, RMS-normed and
// projected (fc_embd), added to every stream of the feature it reads (its
// target's streams before the head's mix, or its own last pass's: a step
// input the engine binds, InputKind::kFeatures), the feature RMS-normed
// over all its streams together and each stream projected (fc_hidden). Its
// state is the tap its target's steps write: every row's streams, a cell a
// chunk row (CellRule::kPerRow, the rows before the chunk first), from
// which the engine binds a pass's feature.
// Its `joined` form, a stage of one stream (llama.cpp's qwen35 graph_mtp,
// DeepSeek V3's NextN): the token's row RMS-normed (norm_embd) beside the
// feature RMS-normed (norm_hidden), the two joined [embedding; feature] and
// projected by one matrix (fc, [2 · width, width]) to the stream. Its
// feature is its target's final norm's output (or its own last pass's).
//
// The fragments emit what the unfused form records, in GGML's graph order.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

// ---------------------------------------------------------------- side.ngram

constexpr double kInt64 = 9.2e18;
constexpr std::array kNgramParams{
    // The n-gram size (each row's token and the n - 1 before it).
    ParamSpec{.name = "ngram", .type = ParamType::kInt, .least = 2, .most = 16},
    // Heads a size from 2 to ngram (rows a step row reads: (ngram - 1) · this).
    ParamSpec{.name = "heads_per_ngram", .type = ParamType::kInt, .least = 1, .most = 64},
    // Values a table row holds.
    ParamSpec{.name = "row", .type = ParamType::kInt, .least = 1, .most = 1 << 16},
    ParamSpec{.name = "declared_width",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = kInt64},
    // The token that cuts the context (EOS).
    ParamSpec{.name = "eos", .type = ParamType::kInt, .least = 0, .most = kInt64},
    // The token ID hashed at an injected encoder row (a media row whose
    // history key is below -1; absent or 0 falls back to EOS, matching
    // llama.cpp's llm_graph_input_ple).
    ParamSpec{.name = "media_token",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = kInt64},
    // The hash: a multiplier a context place, an offset and a vocabulary a head.
    // Required unless `dead_cuts_media` is set (DeepSeek-V4.1 Engram derives its
    // hash tables deterministically from the external engram-token-map.bin /
    // PCG64 seed rather than embedding them in config.json).
    ParamSpec{.name = "multipliers",
              .type = ParamType::kInts,
              .required = false,
              .least = -kInt64,
              .most = kInt64},
    ParamSpec{
        .name = "offsets", .type = ParamType::kInts, .required = false, .least = 0, .most = kInt64},
    ParamSpec{
        .name = "vocab", .type = ParamType::kInts, .required = false, .least = 1, .most = kInt64},
    // Optional per-head bias added to each head's decoded row (EXL3 ring-trellis n-gram tables).
    ParamSpec{.name = "head_bias", .type = ParamType::kBool, .required = false},
    // When true (DeepSeek-V4.1 Engram), negative history entries (DEAD / media
    // spans) cut lookback to `eos` (compressed pad ID) instead of hashing a
    // fixed `media_token`, matching inference/engram.py NgramHashState.
    ParamSpec{.name = "dead_cuts_media", .type = ParamType::kBool, .required = false},
};
constexpr std::array kNgramRoles{
    WeightRole{.name = "table", .rows_on_demand = true, .import_transform = {.row_table = true}},
    WeightRole{.name = "head_bias",
               .encodings = kNormEncodings,
               .f32_read = true,
               .small_parameter = true}};

std::uint64_t NgramHeads(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("ngram") - 1) *
         static_cast<std::uint64_t>(in.params.Int("heads_per_ngram"));
}

std::expected<std::vector<RoleShape>, std::string> NgramShapes(const Instance& in) {
  const std::uint64_t heads = NgramHeads(in);
  if (in.params.Given("declared_width") &&
      static_cast<std::uint64_t>(in.params.Int("declared_width")) !=
          heads * static_cast<std::uint64_t>(in.params.Int("row")))
    return std::unexpected("declared side width disagrees with its heads and table row width");
  const bool external_hash = in.params.Flag("dead_cuts_media") && !in.params.Given("multipliers") &&
                             !in.params.Given("offsets") && !in.params.Given("vocab");
  if (!external_hash &&
      (in.params.Ints("multipliers").size() != static_cast<std::size_t>(in.params.Int("ngram")) ||
       in.params.Ints("offsets").size() != heads || in.params.Ints("vocab").size() != heads)) {
    return std::unexpected("a multiplier a context place, an offset and a vocabulary a head");
  }
  // A row's heads are each row's width (side input heads · row).
  const auto row = static_cast<std::uint64_t>(in.params.Int("row"));
  std::vector<RoleShape> out{Role(0, {row, 0})};
  if (in.params.Flag("head_bias")) {
    out.push_back(Role(1, {row, heads}));
  }
  return out;
}

std::expected<FragmentOut, std::string> NgramEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t heads = NgramHeads(in);
  const ir::TensorId table = f.Weight(0);
  // Every head's rows inside the table (I32 rows, as the lookup takes).
  const std::uint64_t rows = Desc(b, table).ne(1);
  const auto offsets = in.params.Ints("offsets");
  const auto vocab = in.params.Ints("vocab");
  for (std::size_t g = 0; g < offsets.size(); ++g) {
    const auto end = static_cast<std::uint64_t>(offsets[g]) + static_cast<std::uint64_t>(vocab[g]);
    if (end > rows || end > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
      return std::unexpected("an n-gram head's rows past the table");
    }
  }
  const ir::TensorId picked = b.GetRows(table, f.step.SideRows(in.index, heads));
  const auto width = heads * static_cast<std::uint64_t>(in.params.Int("row"));
  ir::TensorId stream = b.Reshape(picked, Shape({width, f.step.rows()}));
  if (in.params.Flag("head_bias")) {
    F32Parameters<kNgramRoles.size()> parameters(f);
    stream = b.Add(stream, b.Reshape(parameters.Get(1), Shape({width})));
  }
  return FragmentOut{.stream = stream};
}

std::expected<void, std::string> NgramRows(const Instance& in,
                                           std::span<const std::int32_t> history,
                                           std::uint32_t position, std::span<std::int32_t> out) {
  const auto n_gram = static_cast<std::uint32_t>(in.params.Int("ngram"));
  const auto per = static_cast<std::uint32_t>(in.params.Int("heads_per_ngram"));
  const auto eos = static_cast<std::uint64_t>(in.params.Int("eos"));
  const auto media = in.params.Given("media_token") && in.params.Int("media_token") != 0
                         ? static_cast<std::uint64_t>(in.params.Int("media_token"))
                         : eos;
  const auto mult = in.params.Ints("multipliers");
  const auto offsets = in.params.Ints("offsets");
  const auto vocab = in.params.Ints("vocab");
  const bool dead_cuts = in.params.Flag("dead_cuts_media");
  if (position >= history.size() || out.size() != NgramHeads(in) || n_gram > 16 ||
      (!dead_cuts && history[position] == -1)) {
    return std::unexpected("n-gram rows past the history, or of another count");
  }
  std::array<std::uint64_t, 16> ctx{};
  bool cut = false;
  if (dead_cuts && history[position] < 0) {
    cut = true;
    ctx[0] = eos;
  } else {
    ctx[0] = history[position] < -1 ? media : static_cast<std::uint64_t>(history[position]);
  }
  for (std::uint32_t s = 1; s < n_gram; ++s) {
    // The predecessor s positions back; missing (before the sequence) or
    // an EOS cuts everything at or before it, which then reads as EOS.
    // A media row (history key below -1) hashes as `media` (ple.image_token_id,
    // or EOS when absent), matching llama.cpp's llm_graph_input_ple — unless
    // `dead_cuts_media` is set (DeepSeek-V4.1 Engram), in which case any
    // negative history entry cuts lookback to EOS (compressed pad ID).
    const bool missing = s > position;
    const std::int64_t h = missing ? -1 : history[static_cast<std::size_t>(position - s)];
    const bool is_media = h < -1;
    const bool is_missing = h == -1;
    const std::uint64_t tok =
        dead_cuts ? (h < 0 ? eos : static_cast<std::uint64_t>(h))
                  : (is_media ? media : (is_missing ? eos : static_cast<std::uint64_t>(h)));
    cut = cut || is_missing || (dead_cuts ? h < 0 : tok == eos);
    ctx[s] = cut ? eos : tok;
  }
  for (std::uint32_t n = 2; n <= n_gram; ++n) {
    std::uint64_t mixed = ctx[0] * static_cast<std::uint64_t>(mult[0]);
    for (std::uint32_t j = 1; j < n; ++j) mixed ^= ctx[j] * static_cast<std::uint64_t>(mult[j]);
    for (std::uint32_t g = 0; g < per; ++g) {
      const std::uint32_t head = ((n - 2) * per) + g;
      out[head] = static_cast<std::int32_t>((mixed % static_cast<std::uint64_t>(vocab[head])) +
                                            static_cast<std::uint64_t>(offsets[head]));
    }
  }
  return {};
}

std::uint64_t NgramCount(const Instance& in) { return NgramHeads(in); }

std::expected<void, std::string> NgramReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t heads = NgramHeads(in);
  const auto row = static_cast<std::uint64_t>(in.params.Int("row"));
  const std::span<const float> table = io.weights.at(0);
  const std::uint64_t rows = io.rows();
  if (io.side_rows.size() != heads * rows) return std::unexpected("ngram reference: its rows");
  io.stream.assign(heads * row * rows, 0.0);
  const bool has_bias = in.params.Flag("head_bias");
  const std::span<const float> bias = has_bias ? io.weights.at(1) : std::span<const float>{};
  if (has_bias && bias.size() != heads * row) {
    return std::unexpected("ngram reference: its head_bias");
  }
  for (std::size_t i = 0; i < io.side_rows.size(); ++i) {
    const auto r = static_cast<std::uint64_t>(io.side_rows[i]);
    if (io.side_rows[i] < 0 || (r + 1) * row > table.size()) {
      return std::unexpected("ngram reference: a row past the table");
    }
    const std::uint64_t head = i % heads;
    for (std::uint64_t j = 0; j < row; ++j) {
      double v = static_cast<double>(table[(r * row) + j]);
      if (has_bias) v += static_cast<double>(bias[(head * row) + j]);
      io.stream[(i * row) + j] = v;
    }
  }
  return {};
}

// --------------------------------------------------------------- residual.ple

constexpr std::array kPleParams{
    kNormZeroCentered,
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    // The side input it reads (spec.h SideInput; its width is the key and
    // value products' input's).
    ParamSpec{.name = "input", .type = ParamType::kName},
    ParamSpec{.name = "input_width",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = kInt64},
    // The convolution's kernel and its dilation (the n-gram size).
    ParamSpec{.name = "conv", .type = ParamType::kInt, .least = 2, .most = 64},
    ParamSpec{.name = "dilation", .type = ParamType::kInt, .least = 1, .most = 64},
};
enum : std::uint16_t { kKey, kValue, kNormKey, kNormQuery, kNormConv, kConvW };
constexpr std::array kPleRoles{
    WeightRole{.name = "key"},
    WeightRole{.name = "value"},
    WeightRole{.name = "norm_key",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "norm_query",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "norm_conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    // A converter's [channels, 1, kernel] convolution: the unit axis dropped.
    WeightRole{.name = "conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_rank = 3, .squeeze_axes = 0b011}},
};

struct PleDims {
  std::uint64_t width, hc, conv, dil;
  float eps;
  std::uint64_t hw() const { return width * hc; }
  std::uint64_t history() const { return (conv - 1) * dil; }
};
PleDims PleDimsOf(const Instance& in) {
  return {.width = in.stage.width,
          .hc = in.stage.streams,
          .conv = static_cast<std::uint64_t>(in.params.Int("conv")),
          .dil = static_cast<std::uint64_t>(in.params.Int("dilation")),
          .eps = F32(in.params.Real("eps"))};
}

std::string_view PleInput(const Instance& in) { return in.params.Name("input"); }

std::expected<std::vector<RoleShape>, std::string> PleShapes(const Instance& in) {
  if (NormOffsetContradictsFold(in))
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  const PleDims d = PleDimsOf(in);
  if (d.hc < 2) return std::unexpected("an n-gram block in a stage of one stream");
  const auto input = static_cast<std::uint64_t>(in.params.Int("input_width"));
  return std::vector<RoleShape>{Role(kKey, {input, d.hw()}), Role(kValue, {input, d.width}),
                                Role(kNormKey, {d.hw()}),    Role(kNormQuery, {d.hw()}),
                                Role(kNormConv, {d.hw()}),   Role(kConvW, {d.conv, d.hw()})};
}

model::StateContract PleState(const Instance& in) {
  const PleDims d = PleDimsOf(in);
  return {.tensors = {{.name = "ple_conv",
                       .kind = model::StateKind::kConvolution,
                       .encoding = format::Encoding::kF32,
                       .cell_bytes = d.history() * d.hw() * 4,
                       .cells = model::CellRule::kFixed,
                       .fixed_cells = 1,
                       .rollback = model::Rollback::kCommit}}};
}

std::expected<FragmentOut, std::string> PleEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const PleDims d = PleDimsOf(in);
  F32Parameters<kPleRoles.size()> parameters(f);
  const ir::TensorId emb = f.Side(PleInput(in));
  if (!emb.valid() || !f.residual.valid())
    return std::unexpected("an n-gram block without its input");
  const std::uint64_t rows = f.step.rows();
  const std::uint64_t hw = d.hw();
  if (hw == 0) {
    return std::unexpected("ple reference: zero hidden width");
  }
  const std::uint64_t hist = d.history();
  const auto segments = f.step.segments();
  const bool one = segments.size() == 1;
  const bool verify = f.step.phase() == planner::Phase::kVerify;
  // Each stream RMS-normed, then the streams as one row times the weight.
  const auto grouped = [&](ir::TensorId x, std::uint16_t role) {
    ir::TensorId t = b.RmsNorm(b.Reshape(x, Shape({d.width, d.hc, rows})), d.eps);
    t = b.Reshape(t, Shape({hw, rows}));
    t = b.Mul(t, parameters.Norm(role));
    return b.Reshape(t, Shape({d.width, d.hc, rows}));
  };
  // The convolution's histories first (their stores read them first).
  std::vector<ir::TensorId> history(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    history[s] = b.Reshape(f.State(s, 0), Shape({hist, hw, 1}));
    b.SetJoined();
  }
  const ir::TensorId value = b.MatMul(f.Weight(kValue), emb);
  const ir::TensorId v3 =
      b.Repeat(b.Reshape(value, Shape({d.width, 1, rows})), Shape({d.width, d.hc, rows}));
  const ir::TensorId key = grouped(b.MatMul(f.Weight(kKey), emb), kNormKey);
  const ir::TensorId query = grouped(f.residual, kNormQuery);
  const ir::TensorId s =
      b.Scale(b.SumRows(b.Mul(key, query)), 1.0F / std::sqrt(static_cast<float>(d.width)));
  // PLE uses sign(0) = 0, so an orthogonal key and query give a gate
  // of exactly 0.5. Engram's copysign convention is local to EngramEmit.
  const ir::TensorId sign = b.Unary(s, ir::UnaryFn::kSgn);
  const ir::TensorId magnitude =
      b.Unary(b.Clamp(b.Unary(s, ir::UnaryFn::kAbs), 1e-6F, std::numeric_limits<float>::infinity()),
              ir::UnaryFn::kSqrt);
  const ir::TensorId gate = b.Unary(b.Mul(sign, magnitude), ir::UnaryFn::kSigmoid);
  const ir::TensorId gated = b.Mul(v3, gate);
  ir::TensorId normalized = grouped(b.Reshape(gated, Shape({hw, rows})), kNormConv);
  normalized = b.Reshape(normalized, Shape({hw, rows}));
  const ir::TensorId x = b.Reshape(normalized, Shape({hw, rows, 1}));
  // Each owner's convolution over its history and rows.
  std::vector<ir::TensorId> outs;
  for (std::size_t si = 0; si < segments.size(); ++si) {
    b.SetOwner(static_cast<std::uint8_t>(si));
    const std::uint64_t n = segments[si].rows;
    ir::TensorId mine = x;
    if (!one) {
      const ir::TensorDesc xt = Desc(b, x);
      mine = b.View(x, Shape({hw, n, 1}), {xt.nb[0], xt.nb[1], xt.nb[1] * n, xt.nb[1] * n},
                    std::uint64_t{segments[si].first_row} * xt.nb[1]);
    }
    const bool seg_verify = verify || segments[si].origin_phase == planner::Phase::kVerify;
    if (seg_verify) {
      f.step.Save(in, "ple", b.Reshape(mine, Shape({hw, n})), static_cast<std::uint8_t>(si));
    }
    const ir::TensorId padded = b.Concat(history[si], b.Cont(b.Transpose(mine)), 0);
    const ir::TensorDesc pt = Desc(b, padded);
    const bool tag_conv_store = one && !seg_verify;
    const std::uint8_t prev_branch = b.branch();
    if (!seg_verify) {
      if (tag_conv_store) b.SetBranch(2);
      const ir::TensorId tail =
          b.View(padded, Shape({hist, hw, 1}), {pt.nb[0], pt.nb[1], pt.nb[2], pt.nb[2]},
                 (pt.ne(0) - hist) * pt.nb[0]);
      const ir::TensorId kept = b.Reshape(b.Cont(tail), Shape({hist * hw, 1}));
      b.CacheStore(f.State(si, 0), kept, f.step.StateRow());
    }
    if (tag_conv_store) b.SetBranch(1);
    ir::TensorId sum{};
    const ir::TensorDesc cw = Desc(b, parameters.Get(kConvW));
    for (std::uint64_t k = 0; k < d.conv; ++k) {
      const std::uint64_t start = hist - ((d.conv - 1 - k) * d.dil);
      const ir::TensorId shifted = b.Cont(b.Transpose(b.View(
          padded, Shape({n, hw, 1}), {pt.nb[0], pt.nb[1], pt.nb[2], pt.nb[2]}, start * pt.nb[0])));
      const ir::TensorId wk = b.Reshape(
          b.Cont(b.View(parameters.Get(kConvW), Shape({1, hw}),
                        {cw.nb[0], cw.nb[1], cw.nb[1] * hw, cw.nb[1] * hw}, k * cw.nb[0])),
          Shape({hw}));
      const ir::TensorId term = b.Mul(shifted, wk);
      sum = sum.valid() ? b.Add(sum, term) : term;
    }
    outs.push_back(sum);
    b.SetJoined();
    if (tag_conv_store) b.SetBranch(prev_branch);
  }
  ir::TensorId conv = outs.front();
  for (std::size_t si = 1; si < outs.size(); ++si) conv = b.Concat(conv, outs[si], 1);
  conv = b.Reshape(b.Cont(b.Unary(conv, ir::UnaryFn::kSilu)), Shape({d.width, d.hc, rows}));
  return FragmentOut{.stream = f.stream, .residual = b.Add(f.residual, b.Add(gated, conv))};
}

// The commit of a verify's kept rows: the history, then their saved
// convolution inputs.
std::expected<void, std::string> PleCommit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const PleDims d = PleDimsOf(in);
  const std::uint64_t hw = d.hw();
  if (hw == 0) {
    return std::unexpected("ple reference: zero hidden width");
  }
  const std::uint64_t hist = d.history();
  const auto segments = f.step.segments();
  const bool runtime_keep =
      f.step.row_invariant() && !segments.empty() && hist >= 1 && hist <= 16 && (hw % 128 == 0) &&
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
        srcs[2 + (2 * o)] = f.step.Saved(in, "ple", s, hw);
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
    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId history = b.Reshape(f.State(s, 0), Shape({hist, hw, 1}));
    const ir::TensorId rows =
        b.Reshape(f.step.Saved(in, "ple", s, hw), Shape({hw, segments[s].rows, 1}));
    const ir::TensorId padded = b.Concat(history, b.Cont(b.Transpose(rows)), 0);
    const ir::TensorDesc pt = Desc(b, padded);
    const ir::TensorId tail =
        b.View(padded, Shape({hist, hw, 1}), {pt.nb[0], pt.nb[1], pt.nb[2], pt.nb[2]},
               (pt.ne(0) - hist) * pt.nb[0]);
    const ir::TensorId kept = b.Reshape(b.Cont(tail), Shape({hist * hw, 1}));
    b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
    b.SetJoined();
  }
  return {};
}

std::expected<void, std::string> PleReference(RefIO& io) {
  const Instance& in = *io.instance;
  const PleDims d = PleDimsOf(in);
  const std::uint64_t hw = d.hw();
  if (hw == 0) {
    return std::unexpected("ple reference: zero hidden width");
  }
  const std::uint64_t hist = d.history();
  const std::uint64_t rows = io.rows();
  const std::uint64_t side = rows == 0 ? 0 : io.side.size() / rows;
  if (side == 0 || io.side.size() != side * rows || io.residual.size() != hw * rows) {
    return std::unexpected("ple reference: side input or streams");
  }
  std::array<std::vector<float>, kPleRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kNormKey, kNormQuery, kNormConv}) {
      adjusted[role] = io.weights.at(role);
      for (float& value : adjusted[role]) value += 1.0F;
    }
  }
  const auto weight = [&](std::uint16_t role) {
    return std::span<const float>(adjusted[role].empty() ? io.weights.at(role) : adjusted[role]);
  };
  const auto grouped = [&](std::vector<double> x, std::uint16_t role) {
    RmsRows(x, d.width, d.eps, {});
    for (std::size_t i = 0; i < x.size(); ++i) x[i] *= static_cast<double>(weight(role)[i % hw]);
    return x;
  };
  const std::vector<double> value = Product(weight(kValue), side, d.width, io.side);
  const std::vector<double> key = grouped(Product(weight(kKey), side, hw, io.side), kNormKey);
  const std::vector<double> query = grouped(io.residual, kNormQuery);
  std::vector<double> gated(hw * rows);
  for (std::uint64_t t = 0; t < rows; ++t) {
    for (std::uint64_t s = 0; s < d.hc; ++s) {
      double dot = 0.0;
      for (std::uint64_t i = 0; i < d.width; ++i) {
        const std::size_t at = (t * hw) + (s * d.width) + i;
        dot += key[at] * query[at];
      }
      dot /= std::sqrt(static_cast<double>(d.width));
      double sgn = 0.0;
      if (dot > 0.0) {
        sgn = 1.0;
      } else if (dot < 0.0) {
        sgn = -1.0;
      }
      const double gate =
          1.0 / (1.0 + std::exp(-(sgn * std::sqrt(std::max(std::fabs(dot), 1e-6)))));
      for (std::uint64_t i = 0; i < d.width; ++i) {
        gated[(t * hw) + (s * d.width) + i] = value[(t * d.width) + i] * gate;
      }
    }
  }
  const std::vector<double> normalized = grouped(gated, kNormConv);
  const auto conv_w = weight(kConvW);  // [conv, hw]: tap k of channel c at c · conv + k
  std::uint64_t first = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& history = io.state[si].at(0);  // [hist, hw], time fastest
    const std::uint64_t span = hist + seg.rows;
    std::vector<double> padded(span * hw);
    for (std::uint64_t c = 0; c < hw; ++c) {
      for (std::uint64_t j = 0; j < hist; ++j) padded[(c * span) + j] = history[(c * hist) + j];
      for (std::uint64_t t = 0; t < seg.rows; ++t)
        padded[(c * span) + hist + t] = normalized[((first + t) * hw) + c];
    }
    for (std::uint64_t c = 0; c < hw; ++c) {
      for (std::uint64_t j = 0; j < hist; ++j) {
        history[(c * hist) + j] = Stored(format::Encoding::kF32, padded[(c * span) + seg.rows + j]);
      }
    }
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      for (std::uint64_t c = 0; c < hw; ++c) {
        double sum = 0.0;
        for (std::uint64_t k = 0; k < d.conv; ++k) {
          const std::uint64_t start = hist - ((d.conv - 1 - k) * d.dil);
          sum += padded[(c * span) + start + t] * static_cast<double>(conv_w[(c * d.conv) + k]);
        }
        const std::size_t at = ((first + t) * hw) + c;
        io.residual[at] += gated[at] + Silu(sum);
      }
    }
    first += seg.rows;
  }
  return {};
}

// ------------------------------------------------------------- embedding.mtp

constexpr std::array kMtpParams{
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    // The tap of its target it reads (a spec read of that name).
    ParamSpec{.name = "tap", .type = ParamType::kName},
    kNormZeroCentered,
    // The single-stream form: both inputs joined, then one projection (fc).
    ParamSpec{.name = "joined",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};
enum : std::uint16_t { kTable, kNormEmbd, kFcEmbd, kNormHidden, kFcHidden, kFc };
constexpr std::array kMtpRoles{
    WeightRole{.name = "table", .import_transform = {.row_table = true}},
    WeightRole{.name = "norm_embd",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "fc_embd"},
    WeightRole{.name = "norm_hidden",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "fc_hidden"},
    WeightRole{.name = "fc"},
};

std::expected<std::vector<RoleShape>, std::string> MtpShapes(const Instance& in) {
  if (NormOffsetContradictsFold(in))
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  if (in.params.Flag("joined")) {
    return std::vector<RoleShape>{Role(kTable, {w, 0}), Role(kNormEmbd, {w}),
                                  Role(kNormHidden, {w * hc}), Role(kFc, {2 * w, w})};
  }
  if (hc < 2) return std::unexpected("an MTP drafter's input in a stage of one stream");
  return std::vector<RoleShape>{Role(kTable, {w, 0}), Role(kNormEmbd, {w}), Role(kFcEmbd, {w, w}),
                                Role(kNormHidden, {w * hc}), Role(kFcHidden, {w, w})};
}

model::StateContract MtpState(const Instance& in) {
  return {.tensors = {{.name = std::string(in.params.Name("tap")),
                       .kind = model::StateKind::kFeatures,
                       .encoding = format::Encoding::kF32,
                       .cell_bytes = in.stage.width * in.stage.streams * 4,
                       .cells = model::CellRule::kPerRow,
                       .row_carry = 1,
                       .rollback = model::Rollback::kSnapshot,
                       .target_writes = true}}};
}

std::expected<FragmentOut, std::string> MtpEmit(Fragment& f) {
  F32Parameters<kMtpRoles.size()> parameters(f);
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  const std::uint64_t rows = f.step.rows();
  const float eps = F32(in.params.Real("eps"));
  const ir::TensorId table = f.Weight(kTable);
  const ir::TensorId tokens = f.step.Tokens();
  ir::TensorId e = b.GetRows(table, tokens);
  if (in.params.Flag("joined")) {
    // llama.cpp's graph_mtp order: the feature's norm, the token's, then
    // their join and the projection. With hc >= 2 (Qwen4 GGUF MTP's
    // nextn.eh_proj [2*w, w]), each stream s joins [e; h_s] before the
    // shared projection.
    const ir::TensorId hidden = f.step.Features(w * hc);
    ir::TensorId h = b.RmsNorm(hidden, eps);
    h = b.Mul(h, parameters.Norm(kNormHidden));
    e = b.RmsNorm(e, eps);
    e = b.Mul(e, parameters.Norm(kNormEmbd));
    if (hc == 1) {
      const ir::TensorId x = b.MatMul(f.Weight(kFc), b.Concat(e, h, 0));
      f.step.PreserveOwnerProduct(x);
      return FragmentOut{.stream = x};
    }
    h = b.Reshape(h, Shape({w, hc, rows}));
    const ir::TensorId e_rep = b.Repeat(b.Reshape(e, Shape({w, 1, rows})), Shape({w, hc, rows}));
    const ir::TensorId eh = b.Reshape(b.Concat(e_rep, h, 0), Shape({2 * w, hc * rows}));
    const ir::TensorId x = b.MatMul(f.Weight(kFc), eh);
    f.step.PreserveOwnerProduct(x);
    return FragmentOut{.residual = b.Reshape(x, Shape({w, hc, rows}))};
  }
  const ir::TensorId fc_embd = f.Weight(kFcEmbd);
  e = b.RmsNorm(e, eps);
  e = b.Mul(e, parameters.Norm(kNormEmbd));
  e = b.MatMul(fc_embd, e);
  const ir::TensorId hidden = f.step.Features(w * hc);
  ir::TensorId h = b.RmsNorm(hidden, eps);
  h = b.Mul(h, parameters.Norm(kNormHidden));
  const ir::TensorId fc_hidden = f.Weight(kFcHidden);
  h = b.Reshape(h, Shape({w, hc * rows}));
  h = b.MatMul(fc_hidden, h);
  f.step.PreserveOwnerProduct(h);
  h = b.Reshape(h, Shape({w, hc, rows}));
  e = b.Reshape(e, Shape({w, 1, rows}));
  const ir::TensorId residual = b.Add(h, e);
  return FragmentOut{.residual = residual};
}

std::expected<void, std::string> MtpReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  const std::uint64_t rows = io.rows();
  const double eps = F32(in.params.Real("eps"));
  if (io.tokens.size() != rows || io.features.size() != w * hc * rows) {
    return std::unexpected("mtp embedding reference: tokens or features");
  }
  const bool joined = in.params.Flag("joined");
  std::array<std::vector<float>, kMtpRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kNormEmbd, kNormHidden}) {
      adjusted[role] = io.weights.at(role);
      for (float& value : adjusted[role]) value += 1.0F;
    }
  }
  const auto weight = [&](std::uint16_t role) {
    return std::span<const float>(adjusted[role].empty() ? io.weights.at(role) : adjusted[role]);
  };
  std::vector<double> e(w * rows);
  const std::uint64_t vocab = weight(kTable).size() / w;
  for (std::uint64_t r = 0; r < rows; ++r) {
    const auto t = static_cast<std::uint64_t>(io.tokens[r]);
    if (io.tokens[r] < 0 || t >= vocab) return std::unexpected("mtp embedding reference: a token");
    for (std::uint64_t i = 0; i < w; ++i)
      e[(r * w) + i] = static_cast<double>(weight(kTable)[(t * w) + i]);
  }
  RmsRows(e, w, eps, weight(kNormEmbd));
  if (joined) {
    std::vector<double> h = io.features;
    RmsRows(h, w * hc, eps, weight(kNormHidden));
    std::vector<double> both(2 * w * hc * rows);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t s = 0; s < hc; ++s) {
        const std::size_t dst = ((r * hc) + s) * 2 * w;
        const std::size_t hs = ((r * hc) + s) * w;
        for (std::uint64_t i = 0; i < w; ++i) {
          both[dst + i] = e[(r * w) + i];
          both[dst + w + i] = h[hs + i];
        }
      }
    }
    std::vector<double> projected = Product(weight(kFc), 2 * w, w, both);
    if (hc == 1) {
      io.stream = std::move(projected);
    } else {
      io.residual = std::move(projected);
    }
    return {};
  }
  e = Product(weight(kFcEmbd), w, w, e);
  std::vector<double> h = io.features;
  RmsRows(h, w * hc, eps, weight(kNormHidden));
  h = Product(weight(kFcHidden), w, w, h);  // each stream's row
  io.residual.assign(w * hc * rows, 0.0);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t s = 0; s < hc; ++s) {
      for (std::uint64_t i = 0; i < w; ++i) {
        const std::size_t at = (((r * hc) + s) * w) + i;
        io.residual[at] = h[at] + e[(r * w) + i];
      }
    }
  }
  return {};
}

}  // namespace

const ComponentDef& SideNgram() {
  static constexpr std::array roles{RoleSplit{.role = 0, .dim = 1}, RoleSplit{.role = 1, .dim = 1}};
  static constexpr std::array splits{SplitOption{
      .kind = SplitKind::kHeads,
      .units = [](const Instance& in) { return static_cast<std::uint32_t>(NgramHeads(in)); },
      .weights = roles}};
  static const ComponentDef def{
      .kind = "side.ngram",
      .version = 1,
      .row_local = true,
      .side_source = true,
      .side_media_rows = true,
      .params = kNgramParams,
      .roles = kNgramRoles,
      .shapes = NgramShapes,
      .splits = splits,

      .emit = NgramEmit,
      .reference = NgramReference,
      .side_rows = NgramRows,
      .side_count = NgramCount,
  };
  return def;
}

// ------------------------------------------------------------ residual.engram

constexpr std::array kEngramParams{
    ParamSpec{.name = "folded_gate", .type = ParamType::kBool, .required = false},
    ParamSpec{.name = "input", .type = ParamType::kName},
    ParamSpec{.name = "input_width",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = kInt64},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "clamp_value",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-6},
};
enum : std::uint16_t { kEngramQ = 0, kEngramK = 1, kEngramWkv = 2 };
constexpr std::array kEngramRoles{
    WeightRole{
        .name = "q_weight", .encodings = kNormEncodings, .f32_read = true, .small_parameter = true},
    WeightRole{
        .name = "k_weight", .encodings = kNormEncodings, .f32_read = true, .small_parameter = true},
    WeightRole{.name = "wkv"},
};

std::string_view EngramInput(const Instance& in) { return in.params.Name("input"); }

std::expected<std::vector<RoleShape>, std::string> EngramShapes(const Instance& in) {
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  if (w == 0 || hc == 0) return std::unexpected("engram requires positive stage width/streams");
  const std::uint64_t in_w =
      in.params.Given("input_width") ? static_cast<std::uint64_t>(in.params.Int("input_width")) : 0;
  if (in.params.Flag("folded_gate"))
    return std::vector<RoleShape>{Role(kEngramQ, {w, hc}),
                                  Role(kEngramWkv, {in_w, (1ULL + hc) * w})};
  return std::vector<RoleShape>{Role(kEngramQ, {w, hc}), Role(kEngramK, {w, hc}),
                                Role(kEngramWkv, {in_w, (1ULL + hc) * w})};
}

std::expected<FragmentOut, std::string> EngramEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  if (w == 0 || hc == 0) {
    return std::unexpected("residual.engram requires positive stage width/streams");
  }
  const ir::TensorId emb = f.Side(EngramInput(in));
  if (!emb.valid() || !f.residual.valid()) {
    return std::unexpected("residual.engram requires both residual streams and side input");
  }
  const std::uint64_t rows = f.step.rows();
  const auto eps = static_cast<float>(in.params.Real("eps"));
  const auto clamp_v = static_cast<float>(in.params.Real("clamp_value"));
  F32Parameters<kEngramRoles.size()> parameters(f);

  const ir::TensorId kv = b.MatMul(f.Weight(kEngramWkv), emb);  // [(1 + hc) * w, rows]
  const ir::TensorDesc kvd = Desc(b, kv);
  const format::Shape key_sh = Shape({w, hc, rows});
  const ir::TensorId key =
      b.View(kv, key_sh, {kvd.nb[0], kvd.nb[0] * w, kvd.nb[1], kvd.nb[1] * rows}, 0);
  const format::Shape val_sh = Shape({w, 1, rows});
  const ir::TensorId value = b.View(
      kv, val_sh, {kvd.nb[0], kvd.nb[0] * w, kvd.nb[1], kvd.nb[1] * rows}, kvd.nb[0] * hc * w);
  const ir::TensorId v3 = b.Repeat(b.Cont(value), Shape({w, hc, rows}));

  const ir::TensorId h_norm = b.RmsNorm(b.Reshape(f.residual, Shape({w, hc, rows})), eps);
  const ir::TensorId k_norm = b.RmsNorm(b.Cont(key), eps);
  const ir::TensorId qw = b.Reshape(parameters.Get(kEngramQ), Shape({w, hc, 1}));
  const ir::TensorId wt = in.params.Flag("folded_gate")
                              ? qw
                              : b.Mul(qw, b.Reshape(parameters.Get(kEngramK), Shape({w, hc, 1})));
  const ir::TensorId s =
      b.Scale(b.SumRows(b.Mul(b.Mul(h_norm, wt), k_norm)), 1.0F / std::sqrt(static_cast<float>(w)));
  // Match `copysign(sqrt(max(|s|, clamp_v)), s)` at `s == +0.0`: `kSgn(0) == 0`,
  // so `kSgn(kSgn(s) + 0.5)` maps `s >= 0 -> +1` and `s < 0 -> -1`.
  const ir::TensorId sign =
      b.Unary(b.Scale(b.Unary(s, ir::UnaryFn::kSgn), 1.0F, 0.5F), ir::UnaryFn::kSgn);
  const ir::TensorId mag = b.Unary(
      b.Clamp(b.Unary(s, ir::UnaryFn::kAbs), clamp_v, std::numeric_limits<float>::infinity()),
      ir::UnaryFn::kSqrt);
  ir::TensorId gate = b.Unary(b.Mul(sign, mag), ir::UnaryFn::kSigmoid);
  if (f.image_mask.valid()) {
    // Zero gate on image/masked rows (`image_mask == 1` -> `keep == 0`).
    const ir::TensorId keep = b.Scale(b.Reshape(f.image_mask, Shape({1, 1, rows})), -1.0F, 1.0F);
    gate = b.Mul(gate, keep);
  }
  const ir::TensorId out = b.Add(f.residual, b.Mul(v3, gate));
  return FragmentOut{.residual = out};
}

std::expected<void, std::string> EngramReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  const std::uint64_t rows = io.rows();
  if (io.residual.size() != rows * hc * w || io.side.empty() || rows == 0) {
    return std::unexpected("residual.engram reference: invalid residual or side shape");
  }
  const std::uint64_t in_w = io.side.size() / rows;
  const double eps = in.params.Real("eps");
  const double clamp_v = in.params.Real("clamp_value");
  const double inv_sqrt_w = 1.0 / std::sqrt(static_cast<double>(w));
  const auto& qw = io.weights.at(kEngramQ);
  const bool folded = in.params.Flag("folded_gate");
  const auto& wkv = io.weights.at(kEngramWkv);
  const std::uint64_t kv_rows = (1ULL + hc) * w;
  for (std::uint64_t r = 0; r < rows; ++r) {
    const bool masked = r < io.image_mask.size() && io.image_mask[r] >= 0.5;
    std::vector<double> kv(kv_rows, 0.0);
    for (std::uint64_t o = 0; o < kv_rows; ++o) {
      double acc = 0.0;
      for (std::uint64_t i = 0; i < in_w; ++i) {
        acc += static_cast<double>(wkv[(o * in_w) + i]) * io.side[(r * in_w) + i];
      }
      kv[o] = acc;
    }
    for (std::uint64_t c = 0; c < hc; ++c) {
      double gate = 0.0;
      const std::uint64_t h_base = ((r * hc) + c) * w;
      if (!masked) {
        double sq_h = 0.0;
        double sq_k = 0.0;
        double dot = 0.0;
        const std::uint64_t k_base = c * w;
        const std::uint64_t w_base = c * w;
        for (std::uint64_t i = 0; i < w; ++i) {
          const double hv = io.residual[h_base + i];
          const double k_val = kv[k_base + i];
          const double wt =
              static_cast<double>(qw[w_base + i]) *
              (folded ? 1.0 : static_cast<double>(io.weights.at(kEngramK)[w_base + i]));
          sq_h += hv * hv;
          sq_k += k_val * k_val;
          dot += hv * wt * k_val;
        }
        const double rstd = (1.0 / std::sqrt((sq_h / static_cast<double>(w)) + eps)) *
                            (1.0 / std::sqrt((sq_k / static_cast<double>(w)) + eps));
        const double s = dot * rstd * inv_sqrt_w;
        const double signed_sqrt = std::copysign(std::sqrt(std::max(std::fabs(s), clamp_v)), s);
        gate = 1.0 / (1.0 + std::exp(-signed_sqrt));
      }
      for (std::uint64_t i = 0; i < w; ++i) {
        io.residual[h_base + i] += gate * kv[(hc * w) + i];
      }
    }
  }
  return {};
}

const ComponentDef& ResidualEngram() {
  static constexpr std::array roles{RoleSplit{.role = kEngramQ, .dim = 0xFF},
                                    RoleSplit{.role = kEngramK, .dim = 0xFF},
                                    RoleSplit{.role = kEngramWkv, .dim = 0}};
  static constexpr std::array splits{SplitOption{
      .kind = SplitKind::kColumns,
      .collective = ir::Op::kAllReduce,
      .bytes_per_step = [](const SplitStep& s) -> std::uint64_t {
        return 4ULL * s.rows * s.instance->stage.width * (1ULL + s.instance->stage.streams);
      },
      .weights = roles}};
  static const ComponentDef def{
      .kind = "residual.engram",
      .version = 1,
      .side_input = EngramInput,
      .params = kEngramParams,
      .roles = kEngramRoles,
      .shapes = EngramShapes,
      .splits = splits,
      .emit = EngramEmit,
      .reference = EngramReference,
  };
  return def;
}

const ComponentDef& ResidualPle() {
  static constexpr std::array kProductRoles{std::string_view{"key"}, std::string_view{"value"}};
  static constexpr std::array kProductEncodings{format::Encoding::kQ8_0};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.block32_q8",
                    .change = ir::NumericalChange::kQ8VectorReduction,
                    .anchors = numerics::kProductAnchors,
                    .roles = kProductRoles,
                    .encodings = kProductEncodings},
      NumericalSite{.semantic = "product.block32_i16",
                    .change = ir::NumericalChange::kBlock32I16ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kProductRoles,
                    .encodings = numerics::kI16WeightEncodings},
      NumericalSite{.semantic = "product.bf16_vector_input",
                    .change = ir::NumericalChange::kBf16VectorProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kProductRoles,
                    .encodings = numerics::kAffineEncoding},
  };
  static const ComponentDef def{
      .kind = "residual.ple",
      .version = 1,
      .side_input = PleInput,
      .params = kPleParams,
      .roles = kPleRoles,
      .numerical = kNumericalSites,
      .shapes = PleShapes,
      .state = PleState,
      .max_state_tensors = 1,

      .emit = PleEmit,
      .reference = PleReference,
      .commit = PleCommit,
      .max_commit_saves = 1,
  };
  return def;
}

const ComponentDef& EmbeddingMtp() {
  static constexpr std::array kProductRoles{std::string_view{"fc_embd"},
                                            std::string_view{"fc_hidden"}, std::string_view{"fc"}};
  static constexpr std::array kMxfp8InputEncodings{
      format::Encoding::kMxfp8, format::Encoding::kNvfp4, format::Encoding::kExl3Trellis};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kProductRoles,
                    .encodings = kMxfp8InputEncodings},
  };
  static const ComponentDef def{
      .kind = "embedding.mtp",
      .version = 1,
      .row_local = true,
      .params = kMtpParams,
      .roles = kMtpRoles,
      .numerical = kNumericalSites,
      .shapes = MtpShapes,
      .state = MtpState,
      .max_state_tensors = 1,

      .emit = MtpEmit,
      .reference = MtpReference,
  };
  return def;
}

}  // namespace llmp::components::defs
