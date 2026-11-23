// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Block attention residuals and a looped stage's message gates (Inkling 2,
// transformers PR #51050 modeling_inkling2_loop.py: Inkling2LoopBlock-
// AttentionResidual, Inkling2LoopMessageAttentionResidual,
// Inkling2LoopMessageGate and the decoder layers' and text model's forward).
//
// The stage's streams (spec.h ResidualStream, `streams` of them) hold, by
// slot: the closed blocks [0, blocks) (a block closes every `block_layers`
// stored layers: at a boundary layer, the stream entering it), the partial
// block at slot `blocks` (the stream entering the current layer), and a
// looped stage's message sources at [blocks + 1, streams). The stream
// itself (Fragment::stream) carries the layer's values between them.
//
// A mix of entries e_0..e_n (closed blocks and a partial one) with a
// learned query q: each entry's unweighted RMS norm u_i (eps), the softmax
// over i of q · u_i / sqrt(width), and Σ_i p_i u_i (F32 throughout). With
// several queries (a full-attention layer's Q, K and V inputs) one mix
// each, over the same entries.
//
// residual.blocks, version 1: the stage's stream mixing (Site::kMixing):
// the embedding's rows in every slot (the slots are written before any is
// read).
//
// block.mix, version 1, at a `point` of stored layer `layer` (with n the
// blocks closed before it, ceil(layer / block_layers)):
//   - "attention", the layer's first component: a pass restarting
//     (a visit of the loop's first stored layer `loop_start`, a block
//     boundary, from its second `pass` on; `loop_end` past its last) first
//     keeps the previous pass's
//     message sources (the blocks the pass closed after its first,
//     [n_pre + 1, n_end), and the stream it left) in the message slots and
//     takes the pre-loop stream (block n_pre) as the stream; then the
//     stream is the partial block and, at a boundary, block n; the stream,
//     carry and carry2 are the `queries` mixes (1: the same mix in all
//     three; 3: Q's, K's and V's) of blocks [0, n) and the partial, or the
//     partial itself where no block precedes the layer (its first);
//   - "mlp", after the attention (the stream its output): r is the
//     attention output at a boundary (the block restarts), else the partial
//     plus it; the stream is the mix of the blocks closed through this layer
//     and r, the carry r;
//   - "add", the layer's last: the stream is the carry r plus the stream
//     (the MLP's output): the layer's output, the next layer's partial;
//   - "output" (the final norm, Site::kFinalNorm): the mix of every closed
//     block (ceil(layers / block_layers)) and the stream, RMS-normed times
//     its `norm` weight (`norm_eps`).
//
// gate.message, version 1 (a looped layer's, from its second pass): the
// message m of value `input` (stream, carry or carry2) is the mix of the
// message slots [blocks + 1, blocks + 1 + messages) by the query row
// `query_stride` · (layer - loop_start) + `query_offset` of the role
// `queries` (each loop layer's rows, shared by the passes); then d =
// down · [rms(x); rms(m)] (unweighted norms, eps; rank `rank`), F =
// tanh(forget · d), G = tanh(gain · d), and its `output` is (1 - F) · x +
// G · m.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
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

namespace llmp::components::defs {
namespace {

constexpr ParamSpec OptionalInt(std::string_view name, double most) {
  return {.name = name, .type = ParamType::kInt, .required = false, .least = 0, .most = most};
}
constexpr ParamSpec Eps(std::string_view name, bool required) {
  return {.name = name,
          .type = ParamType::kReal,
          .required = required,
          .least = 0.0,
          .most = 1.0,
          .fallback = 1e-6};
}

constexpr std::array<std::string_view, 4> kPoints{"attention", "mlp", "add", "output"};
constexpr std::array<std::string_view, 3> kValues{"stream", "carry", "carry2"};

// ------------------------------------------------------------ the shared mix

// The closed blocks before stored layer `layer` (blocks close at the
// multiples of `block_layers`, at the layer's entry).
std::uint64_t Before(std::uint64_t layer, std::uint64_t block_layers) {
  return (layer + block_layers - 1) / block_layers;
}
bool Boundary(std::uint64_t layer, std::uint64_t block_layers) { return layer % block_layers == 0; }

// Slots [first, first + count) of the streams R [width, streams, rows].
ir::TensorId Slots(ir::Builder& b, ir::TensorId r, std::uint64_t first, std::uint64_t count) {
  const ir::TensorDesc d = Desc(b, r);
  const format::Shape shape = Shape({d.ne(0), count, d.ne(2)});
  return b.View(r, shape, ViewStrides(d.nb[0], d.nb[1], d.nb[2], shape), first * d.nb[1]);
}
ir::TensorId Slot(ir::Builder& b, ir::TensorId r, std::uint64_t slot) {
  const ir::TensorDesc d = Desc(b, r);
  return b.Reshape(b.Cont(Slots(b, r, slot, 1)), Shape({d.ne(0), d.ne(2)}));
}

// The streams with some slots replaced by [width, rows] values.
ir::TensorId WriteSlots(ir::Builder& b, ir::TensorId r,
                        std::span<const std::pair<std::uint64_t, ir::TensorId>> writes) {
  const ir::TensorDesc d = Desc(b, r);
  const std::uint64_t w = d.ne(0);
  const std::uint64_t streams = d.ne(1);
  const std::uint64_t rows = d.ne(2);
  if (!writes.empty() && writes.size() <= 7 && streams <= 255 &&
      std::ranges::all_of(writes, [&](const auto& wr) { return wr.first < streams; })) {
    ir::WriteSlotsParams params{.count = static_cast<std::uint8_t>(writes.size())};
    std::array<ir::TensorId, 8> sources{};
    sources[0] = r;
    for (std::size_t k = 0; k < writes.size(); ++k) {
      params.slots.at(k) = static_cast<std::uint8_t>(writes[k].first);
      sources.at(1 + k) = writes[k].second;
    }
    return b
        .Fused(ir::FusedKind::kWriteSlots, std::span(sources).first(1 + writes.size()), params)
        .ids[0];
  }
  const auto written = [&](std::uint64_t s) -> ir::TensorId {
    ir::TensorId v{};
    for (const auto& [slot, value] : writes)
      if (slot == s) v = value;  // the last write wins
    return v;
  };
  ir::TensorId out{};
  const auto append = [&](ir::TensorId piece) {
    out = out.valid() ? b.Concat(out, piece, 1) : piece;
  };
  for (std::uint64_t s = 0; s < streams;) {
    if (const ir::TensorId v = written(s); v.valid()) {
      append(b.Reshape(v, Shape({w, 1, rows})));
      ++s;
      continue;
    }
    std::uint64_t end = s + 1;
    while (end < streams && !written(end).valid()) ++end;
    append(b.Cont(Slots(b, r, s, end - s)));
    s = end;
  }
  return out;
}

// The mixes [width, queries, rows] of entries [width, entries, rows] (and
// optional appended partial [width, rows]) by the queries [width, queries].
ir::TensorId Mix(ir::Builder& b, ir::TensorId entries, ir::TensorId queries, float eps,
                 ir::TensorId partial = {}) {
  if (partial.valid()) {
    const std::array<ir::TensorId, 3> sources{entries, queries, partial};
    return b.Fused(ir::FusedKind::kBlockMix, sources, ir::BlockMixParams{.eps = eps}).ids[0];
  }
  const std::array<ir::TensorId, 2> sources{entries, queries};
  return b.Fused(ir::FusedKind::kBlockMix, sources, ir::BlockMixParams{.eps = eps}).ids[0];
}

// One query's mix [width, rows] of a mix [width, queries, rows].
ir::TensorId MixOf(ir::Builder& b, ir::TensorId mixes, std::uint64_t query) {
  const ir::TensorDesc d = Desc(b, mixes);
  const format::Shape shape = Shape({d.ne(0), d.ne(2)});
  if (d.ne(1) == 1 && query == 0) {
    return b.Reshape(mixes, shape);
  }
  return b.Cont(b.View(mixes, shape, ViewStrides(d.nb[0], d.nb[2], d.nb[2] * d.ne(2), shape),
                       query * d.nb[1]));
}

// Mix of slots [0, n) of r and a [width, rows] partial without copying.
ir::TensorId MixWithPartial(ir::Builder& b, ir::TensorId r, std::uint64_t n, ir::TensorId partial,
                            ir::TensorId queries, float eps) {
  if (n == 0) {
    const ir::TensorDesc d = Desc(b, r);
    return Mix(b, b.Reshape(partial, Shape({d.ne(0), 1, d.ne(2)})), queries, eps);
  }
  return Mix(b, Slots(b, r, 0, n), queries, eps, partial);
}

// The reference's mix: entries [rows][entries][width] by queries
// [queries][width] into [queries][rows][width].
std::vector<std::vector<double>> MixReference(std::span<const std::vector<double>> entries,
                                              std::span<const float> queries, std::uint64_t q,
                                              std::uint64_t w, std::uint64_t rows, double eps) {
  std::vector<std::vector<double>> out(q, std::vector<double>(rows * w));
  const std::size_t n = entries.size();
  std::vector<double> u(n * w);
  std::vector<double> p(n);
  for (std::uint64_t t = 0; t < rows; ++t) {
    for (std::size_t i = 0; i < n; ++i) {
      double ss = 0.0;
      for (std::uint64_t c = 0; c < w; ++c) ss += entries[i][(t * w) + c] * entries[i][(t * w) + c];
      const double inv = 1.0 / std::sqrt((ss / static_cast<double>(w)) + eps);
      for (std::uint64_t c = 0; c < w; ++c) u[(i * w) + c] = entries[i][(t * w) + c] * inv;
    }
    for (std::uint64_t k = 0; k < q; ++k) {
      double top = -static_cast<double>(INFINITY);
      for (std::size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (std::uint64_t c = 0; c < w; ++c)
          s += static_cast<double>(queries[(k * w) + c]) * u[(i * w) + c];
        p[i] = s / std::sqrt(static_cast<double>(w));
        top = std::max(top, p[i]);
      }
      double sum = 0.0;
      for (std::size_t i = 0; i < n; ++i) sum += (p[i] = std::exp(p[i] - top));
      for (std::uint64_t c = 0; c < w; ++c) {
        double v = 0.0;
        for (std::size_t i = 0; i < n; ++i) v += p[i] * u[(i * w) + c];
        out[k][(t * w) + c] = v / sum;
      }
    }
  }
  return out;
}

// The reference's slot s of streams [rows][streams][width] as [rows][width].
std::vector<double> SlotReference(std::span<const double> r, std::uint64_t s, std::uint64_t w,
                                  std::uint64_t streams, std::uint64_t rows) {
  std::vector<double> out(rows * w);
  for (std::uint64_t t = 0; t < rows; ++t)
    for (std::uint64_t c = 0; c < w; ++c) out[(t * w) + c] = r[(((t * streams) + s) * w) + c];
  return out;
}
void WriteSlotReference(std::span<double> r, std::uint64_t s, std::span<const double> v,
                        std::uint64_t w, std::uint64_t streams, std::uint64_t rows) {
  for (std::uint64_t t = 0; t < rows; ++t)
    for (std::uint64_t c = 0; c < w; ++c) r[(((t * streams) + s) * w) + c] = v[(t * w) + c];
}

// ----------------------------------------------------------- residual.blocks

std::expected<std::vector<RoleShape>, std::string> NoShapes(const Instance& in) {
  if (in.stage.streams < 2) return std::unexpected("block residuals in a stage of one stream");
  return std::vector<RoleShape>{};
}

std::expected<FragmentOut, std::string> StreamsEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const std::uint64_t w = f.instance.stage.width;
  const std::uint64_t rows = Desc(b, f.stream).ne(1);
  return FragmentOut{.stream = f.stream,
                     .residual = b.Repeat(b.Reshape(f.stream, Shape({w, 1, rows})),
                                          Shape({w, f.instance.stage.streams, rows}))};
}

std::expected<void, std::string> StreamsReference(RefIO& io) {
  const std::uint64_t w = io.instance->stage.width;
  const std::uint64_t s = io.instance->stage.streams;
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows) return std::unexpected("residual.blocks reference: a stream");
  io.residual.assign(w * s * rows, 0.0);
  for (std::uint64_t k = 0; k < s; ++k) WriteSlotReference(io.residual, k, io.stream, w, s, rows);
  return {};
}

// ----------------------------------------------------------------- block.mix

constexpr std::array kMixParams{
    ParamSpec{.name = "point", .type = ParamType::kName, .choices = kPoints},
    ParamSpec{.name = "blocks", .type = ParamType::kInt, .least = 1, .most = 64},
    ParamSpec{.name = "block_layers", .type = ParamType::kInt, .least = 1, .most = 4096},
    OptionalInt("layer", 4095),
    OptionalInt("layers", 4096),
    ParamSpec{.name = "queries",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 3,
              .fallback = 1},
    Eps("eps", true),
    Eps("norm_eps", false),
    // The visit's pass of its stored layer (a looped stage's: 0 the first).
    OptionalInt("pass", 4095),
    OptionalInt("loop_start", 4095),
    OptionalInt("loop_end", 4096),
};
enum : std::uint16_t { kQuery, kNorm };
constexpr std::array kMixRoles{
    WeightRole{.name = "query", .encodings = kF32Only},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true},
};

struct MixDims {
  std::uint64_t width, streams, blocks, block_layers, layer, layers, queries;
  std::uint64_t loop_start, loop_end;
  std::string_view point;
  float eps, norm_eps;
  bool restart;
  // The blocks the mix reads (besides the partial).
  [[nodiscard]] std::uint64_t Read() const {
    if (point == "attention") return Before(layer, block_layers);
    if (point == "mlp")
      return Before(layer, block_layers) + (Boundary(layer, block_layers) ? 1 : 0);
    if (point == "output") return Before(layers, block_layers);
    return 0;
  }
  [[nodiscard]] bool Mixes() const { return point != "add" && Read() != 0; }
  // A restart's: the blocks before the loop and at its end, the messages.
  [[nodiscard]] std::uint64_t Pre() const { return Before(loop_start, block_layers); }
  [[nodiscard]] std::uint64_t Messages() const { return Before(loop_end, block_layers) - Pre(); }
};
MixDims MixDimsOf(const Instance& in) {
  const Params& p = in.params;
  return {.width = in.stage.width,
          .streams = in.stage.streams,
          .blocks = static_cast<std::uint64_t>(p.Int("blocks")),
          .block_layers = static_cast<std::uint64_t>(p.Int("block_layers")),
          .layer = static_cast<std::uint64_t>(p.Int("layer")),
          .layers = static_cast<std::uint64_t>(p.Int("layers")),
          .queries = static_cast<std::uint64_t>(p.Int("queries")),
          .loop_start = static_cast<std::uint64_t>(p.Int("loop_start")),
          .loop_end = static_cast<std::uint64_t>(p.Int("loop_end")),
          .point = p.Name("point"),
          .eps = F32(p.Real("eps")),
          .norm_eps = F32(p.Real("norm_eps")),
          .restart = p.Int("pass") >= 1 && p.Given("loop_start") &&
                     p.Int("layer") == p.Int("loop_start") && p.Name("point") == "attention"};
}

std::expected<std::vector<RoleShape>, std::string> MixShapes(const Instance& in) {
  const MixDims d = MixDimsOf(in);
  const bool output = d.point == "output";
  if (d.streams < d.blocks + 1)
    return std::unexpected("block.mix: fewer streams than its blocks and the partial");
  if (output != (in.site == Site::kFinalNorm) || (in.site != Site::kLayer && !output))
    return std::unexpected("block.mix: an output mix is the final norm, every other a layer's");
  if (output ? !in.params.Given("layers") : in.params.Given("layers"))
    return std::unexpected("block.mix: the stored layers' count is the output mix's");
  if (d.Read() > d.blocks) return std::unexpected("block.mix: a mix of more blocks than its slots");
  if (d.queries == 2 || ((d.point != "attention") && d.queries != 1))
    return std::unexpected("block.mix: one query, or Q's, K's and V's at the attention input");
  if (d.restart) {
    if (!in.params.Given("loop_end") || d.loop_end <= d.loop_start ||
        !Boundary(d.loop_start, d.block_layers) || d.Messages() == 0 ||
        d.blocks + 1 + d.Messages() > d.streams || Before(d.loop_end, d.block_layers) > d.blocks)
      return std::unexpected(
          "block.mix: a restart is the attention input of a loop that starts at a block "
          "boundary, its messages within the streams");
  }
  std::vector<RoleShape> out;
  if (d.Mixes()) {
    out.push_back(d.queries == 1 ? Role(kQuery, {d.width}) : Role(kQuery, {d.width, d.queries}));
  }
  if (output) out.push_back(Role(kNorm, {d.width}));
  return out;
}

std::expected<FragmentOut, std::string> MixEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const MixDims d = MixDimsOf(f.instance);
  if (!f.residual.valid()) return std::unexpected("block.mix without the stage's streams");
  if (f.narrowed) return std::unexpected("block.mix after the step narrowed its rows");
  const std::uint64_t w = d.width;
  const auto queries = [&] {
    const ir::TensorId q = f.Weight(kQuery);
    return d.queries == 1 ? b.Reshape(q, Shape({w, 1})) : q;
  };
  if (d.point == "add") {
    if (!f.carry.valid()) return std::unexpected("block.mix add without its layer's carry");
    return FragmentOut{.stream = b.Add(f.carry, f.stream)};
  }
  if (d.point == "output") {
    const ir::TensorId mix =
        MixOf(b, MixWithPartial(b, f.residual, d.Read(), f.stream, queries(), d.eps), 0);
    F32Parameters<kMixRoles.size()> parameters(f);
    return FragmentOut{.stream = b.Mul(b.RmsNorm(mix, d.norm_eps), parameters.Get(kNorm))};
  }
  if (d.point == "mlp") {
    const ir::TensorId r = Boundary(d.layer, d.block_layers)
                               ? f.stream
                               : b.Add(Slot(b, f.residual, d.blocks), f.stream);
    const ir::TensorId mix =
        MixOf(b, MixWithPartial(b, f.residual, d.Read(), r, queries(), d.eps), 0);
    return FragmentOut{.stream = mix, .carry = r};
  }
  // The attention input.
  std::vector<std::pair<std::uint64_t, ir::TensorId>> writes;
  ir::TensorId partial = f.stream;
  if (d.restart) {
    const std::uint64_t pre = d.Pre();
    const std::uint64_t messages = d.Messages();
    for (std::uint64_t i = 0; i + 1 < messages; ++i)
      writes.emplace_back(d.blocks + 1 + i, Slot(b, f.residual, pre + 1 + i));
    writes.emplace_back(d.blocks + messages, f.stream);
    partial = Slot(b, f.residual, pre);
  }
  writes.emplace_back(d.blocks, partial);
  if (Boundary(d.layer, d.block_layers))
    writes.emplace_back(Before(d.layer, d.block_layers), partial);
  const ir::TensorId residual = WriteSlots(b, f.residual, writes);
  if (!d.Mixes()) {
    return FragmentOut{
        .stream = partial, .residual = residual, .carry = partial, .carry2 = partial};
  }
  const ir::TensorId mixes = MixWithPartial(b, residual, d.Read(), partial, queries(), d.eps);
  const ir::TensorId q = MixOf(b, mixes, 0);
  return FragmentOut{.stream = q,
                     .residual = residual,
                     .carry = d.queries == 1 ? q : MixOf(b, mixes, 1),
                     .carry2 = d.queries == 1 ? q : MixOf(b, mixes, 2)};
}

std::expected<void, std::string> MixReferenceFn(RefIO& io) {
  const MixDims d = MixDimsOf(*io.instance);
  const std::uint64_t w = d.width;
  const std::uint64_t s = d.streams;
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows || io.residual.size() != w * s * rows)
    return std::unexpected("block.mix reference: a stream or streams of another shape");
  const auto mix = [&](std::uint64_t n, std::span<const double> partial) {
    std::vector<std::vector<double>> entries;
    entries.reserve(n + 1);
    for (std::uint64_t i = 0; i < n; ++i)
      entries.push_back(SlotReference(io.residual, i, w, s, rows));
    entries.emplace_back(partial.begin(), partial.end());
    return MixReference(entries, io.weights.at(kQuery), d.queries, w, rows, d.eps);
  };
  if (d.point == "add") {
    if (io.carry.size() != w * rows) return std::unexpected("block.mix reference: its carry");
    for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += io.carry[i];
    return {};
  }
  if (d.point == "output") {
    std::vector<double> out = mix(d.Read(), io.stream)[0];
    RmsRows(out, w, d.norm_eps, io.weights.at(kNorm));
    io.stream = std::move(out);
    return {};
  }
  if (d.point == "mlp") {
    std::vector<double> r = io.stream;
    if (!Boundary(d.layer, d.block_layers)) {
      const std::vector<double> partial = SlotReference(io.residual, d.blocks, w, s, rows);
      for (std::size_t i = 0; i < r.size(); ++i) r[i] += partial[i];
    }
    io.stream = mix(d.Read(), r)[0];
    io.carry = std::move(r);
    return {};
  }
  std::vector<double> partial = io.stream;
  const std::vector<double> before = io.residual;
  if (d.restart) {
    const std::uint64_t pre = d.Pre();
    const std::uint64_t messages = d.Messages();
    for (std::uint64_t i = 0; i + 1 < messages; ++i)
      WriteSlotReference(io.residual, d.blocks + 1 + i,
                         SlotReference(before, pre + 1 + i, w, s, rows), w, s, rows);
    WriteSlotReference(io.residual, d.blocks + messages, io.stream, w, s, rows);
    partial = SlotReference(before, pre, w, s, rows);
  }
  WriteSlotReference(io.residual, d.blocks, partial, w, s, rows);
  if (Boundary(d.layer, d.block_layers))
    WriteSlotReference(io.residual, Before(d.layer, d.block_layers), partial, w, s, rows);
  if (!d.Mixes()) {
    io.stream = io.carry = io.carry2 = partial;
    return {};
  }
  // The mix reads the blocks as they were (a boundary's new one is the
  // partial, which the mix reads last).
  std::vector<std::vector<double>> entries;
  entries.reserve(d.Read() + 1);
  for (std::uint64_t i = 0; i < d.Read(); ++i)
    entries.push_back(SlotReference(before, i, w, s, rows));
  entries.push_back(partial);
  auto mixes = MixReference(entries, io.weights.at(kQuery), d.queries, w, rows, d.eps);
  io.stream = mixes[0];
  io.carry = d.queries == 1 ? mixes[0] : mixes[1];
  io.carry2 = d.queries == 1 ? mixes[0] : mixes[2];
  return {};
}

// -------------------------------------------------------------- gate.message

constexpr std::array kGateParams{
    ParamSpec{.name = "input", .type = ParamType::kName, .choices = kValues},
    ParamSpec{.name = "output", .type = ParamType::kName, .choices = kValues},
    ParamSpec{.name = "blocks", .type = ParamType::kInt, .least = 1, .most = 64},
    ParamSpec{.name = "messages", .type = ParamType::kInt, .least = 1, .most = 64},
    ParamSpec{.name = "rank", .type = ParamType::kInt, .least = 1, .most = 1 << 16},
    Eps("eps", true),
    OptionalInt("layer", 4095),
    OptionalInt("loop_start", 4095),
    ParamSpec{.name = "query_stride", .type = ParamType::kInt, .least = 1, .most = 64},
    OptionalInt("query_offset", 63),
};
enum : std::uint16_t { kQueries, kDown, kForget, kGain };
constexpr std::array kGateRoles{
    WeightRole{.name = "queries", .encodings = kF32Only},
    WeightRole{.name = "down"},
    WeightRole{.name = "forget", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "gain", .encodings = kNormEncodings, .f32_read = true},
};

struct GateDims {
  std::uint64_t width, streams, blocks, messages, rank, row;
  std::string_view input, output;
  float eps;
  bool loop_layer;
};
GateDims GateDimsOf(const Instance& in) {
  const Params& p = in.params;
  const auto layer = p.Int("layer");
  const auto start = p.Int("loop_start");
  return {.width = in.stage.width,
          .streams = in.stage.streams,
          .blocks = static_cast<std::uint64_t>(p.Int("blocks")),
          .messages = static_cast<std::uint64_t>(p.Int("messages")),
          .rank = static_cast<std::uint64_t>(p.Int("rank")),
          .row = layer < start
                     ? 0
                     : static_cast<std::uint64_t>((p.Int("query_stride") * (layer - start)) +
                                                  p.Int("query_offset")),
          .input = p.Name("input"),
          .output = p.Name("output"),
          .eps = F32(p.Real("eps")),
          .loop_layer = layer >= start};
}

std::expected<std::vector<RoleShape>, std::string> GateShapes(const Instance& in) {
  const GateDims d = GateDimsOf(in);
  if (d.blocks + 1 + d.messages > d.streams)
    return std::unexpected("gate.message: message slots past the stage's streams");
  if (!d.loop_layer) return std::unexpected("gate.message: a layer before its loop's first");
  return std::vector<RoleShape>{Role(kQueries, {d.width, 0}), Role(kDown, {2 * d.width, d.rank}),
                                Role(kForget, {d.rank, d.width}), Role(kGain, {d.rank, d.width})};
}

ir::TensorId ValueOf(const Fragment& f, std::string_view name) {
  if (name == "carry") return f.carry;
  if (name == "carry2") return f.carry2;
  return f.stream;
}

std::expected<FragmentOut, std::string> GateEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const GateDims d = GateDimsOf(f.instance);
  const ir::TensorId x = ValueOf(f, d.input);
  if (!f.residual.valid() || !x.valid())
    return std::unexpected("gate.message without the stage's streams or its input");
  const std::uint64_t w = d.width;
  const ir::TensorId table = f.Weight(kQueries);
  const ir::TensorDesc td = Desc(b, table);
  if (d.row >= td.ne(1)) return std::unexpected("gate.message: a query row past its table");
  const format::Shape qs = Shape({w, 1});
  const ir::TensorId query =
      b.View(table, qs, ViewStrides(td.nb[0], td.nb[1], td.nb[1], qs), d.row * td.nb[1]);
  const ir::TensorId message =
      MixOf(b, Mix(b, Slots(b, f.residual, d.blocks + 1, d.messages), query, d.eps), 0);
  F32Parameters<kGateRoles.size()> parameters(f);
  const std::array<ir::TensorId, 2> norm_sources{x, message};
  const ir::TensorId normed =
      b.Fused(ir::FusedKind::kDualRmsNormConcat, norm_sources, ir::NormParams{.eps = d.eps}).ids[0];
  const ir::TensorId down = b.MatMul(f.Weight(kDown), normed);
  const ir::TensorId forget_raw = b.MatMul(parameters.Get(kForget), down);
  const ir::TensorId gain_raw = b.MatMul(parameters.Get(kGain), down);
  const std::array<ir::TensorId, 4> mix_sources{x, message, forget_raw, gain_raw};
  const ir::TensorId out = b.Fused(ir::FusedKind::kTanhGateMix, mix_sources).ids[0];
  FragmentOut o;
  if (d.output == "carry")
    o.carry = out;
  else if (d.output == "carry2")
    o.carry2 = out;
  else
    o.stream = out;
  return o;
}

std::expected<void, std::string> GateReference(RefIO& io) {
  const GateDims d = GateDimsOf(*io.instance);
  const std::uint64_t w = d.width;
  const std::uint64_t s = d.streams;
  const std::uint64_t rows = io.rows();
  std::vector<double>& x = [&]() -> std::vector<double>& {
    if (d.input == "carry") return io.carry;
    if (d.input == "carry2") return io.carry2;
    return io.stream;
  }();
  if (x.size() != w * rows || io.residual.size() != w * s * rows)
    return std::unexpected("gate.message reference: its input or streams of another shape");
  const std::span<const float> table = io.weights.at(kQueries);
  if ((d.row + 1) * w > table.size())
    return std::unexpected("gate.message: a query row past its table");
  std::vector<std::vector<double>> entries;
  entries.reserve(d.messages);
  for (std::uint64_t i = 0; i < d.messages; ++i)
    entries.push_back(SlotReference(io.residual, d.blocks + 1 + i, w, s, rows));
  const std::vector<double> m =
      MixReference(entries, table.subspan(d.row * w, w), 1, w, rows, d.eps)[0];
  std::vector<double> in(2 * w * rows);
  for (std::uint64_t t = 0; t < rows; ++t) {
    std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(t * w), w,
                in.begin() + static_cast<std::ptrdiff_t>(2 * t * w));
    std::copy_n(m.begin() + static_cast<std::ptrdiff_t>(t * w), w,
                in.begin() + static_cast<std::ptrdiff_t>((2 * t * w) + w));
  }
  RmsRows(in, w, d.eps, {});
  const std::vector<double> down = Product(io.weights.at(kDown), 2 * w, d.rank, in);
  const std::vector<double> forget = Product(io.weights.at(kForget), d.rank, w, down);
  const std::vector<double> gain = Product(io.weights.at(kGain), d.rank, w, down);
  std::vector<double> out(w * rows);
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = ((1.0 - std::tanh(forget[i])) * x[i]) + (std::tanh(gain[i]) * m[i]);
  std::vector<double>& target = [&]() -> std::vector<double>& {
    if (d.output == "carry") return io.carry;
    if (d.output == "carry2") return io.carry2;
    return io.stream;
  }();
  target = std::move(out);
  return {};
}

}  // namespace

const ComponentDef& ResidualBlocks() {
  static const ComponentDef def{
      .kind = "residual.blocks",
      .version = 1,
      .row_local = true,
      .mixing = true,
      .shapes = NoShapes,
      .emit = StreamsEmit,
      .reference = StreamsReference,
  };
  return def;
}

const ComponentDef& BlockMix() {
  static const ComponentDef def{
      .kind = "block.mix",
      .version = 1,
      .row_local = true,
      .params = kMixParams,
      .roles = kMixRoles,
      .shapes = MixShapes,
      .emit = MixEmit,
      .reference = MixReferenceFn,
  };
  return def;
}

const ComponentDef& GateMessage() {
  static const ComponentDef def{
      .kind = "gate.message",
      .version = 1,
      .row_local = true,
      .params = kGateParams,
      .roles = kGateRoles,
      .shapes = GateShapes,
      .emit = GateEmit,
      .reference = GateReference,
  };
  return def;
}

}  // namespace llmp::components::defs
