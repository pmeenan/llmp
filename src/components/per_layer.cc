// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Per-layer input embeddings (Gemma 4 E2B's and E4B's, Gemma 3n's form;
// llama.cpp's gemma4 build_inp_per_layer, project_per_layer_inputs and its
// per-layer block, transformers' Gemma4TextModel.get_per_layer_inputs and
// project_per_layer_inputs).
//
// side.per_layer, version 1: a side input (spec.h SideInput) of `layers`
// slices of `row` values a step row: the row's token's row of its table
// ([layers · row] values, scaled by `table_scale`), plus the embedding's
// stream projected to [layers · row] (scaled by `projection_scale`), each
// slice RMS-normed by one shared weight (`projection_norm`), the sum
// scaled by `input_scale`. Its input is the embedding's stream (the token
// rows scaled by the embedding, ComponentDef::side_reads_stream). The
// table is read by rows on demand (WeightRole::rows_on_demand,
// engine/ple_rows.h, the row the token: side_rows); a table no larger than
// its paging stays resident (engine::RowPagingPays). Its output is
// [layers · row, rows], slice l at values l · row.
//
// residual.per_layer, version 1: a layer's block that reads its slice of
// that side input (the layer's own number) after the layer's other blocks:
// the stream's product by `gate` ([width, row]), GELU (tanh form), times
// the slice, the product by `projection` ([row, width]) RMS-normed by
// `post_norm`, added to the stream. Row-local: after a narrowing it reads
// the slice's output rows.
//
// The fragments emit llama.cpp's graph order (get_rows, scale; the
// projection, scale, norm, add, scale; per layer gate, GELU, mul,
// projection, norm, add).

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

constexpr double kInt32 = 2147483647.0;

// ---------------------------------------------------------- side.per_layer

constexpr std::array kSideParams{
    // Values a layer's slice holds, and the slices (layers) a row holds.
    ParamSpec{.name = "row", .type = ParamType::kInt, .least = 1, .most = 1 << 16},
    ParamSpec{.name = "layers", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "table_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e6,
              .fallback = 1.0},
    ParamSpec{.name = "projection_scale", .type = ParamType::kReal, .least = 1e-30, .most = 1e6},
    ParamSpec{.name = "input_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e6,
              .fallback = 1.0},
    // Projection-only PLE (EmbeddingGemma 2: EmbeddingGemma2TextPLE): derived
    // from the embedding stream alone, with no token-identity lookup table and
    // no blending scale.
    ParamSpec{.name = "projection_only",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0},
    // The table row an injected encoder row (a media row: its history key a
    // media key, Llm::MediaKey) reads: the pad token's, as HF transformers'
    // Gemma4Model replaces multimodal IDs with pad_token_id before the
    // per-layer lookup (slice P4b); its stream half is the injected row's.
    // Absent: token 0 (Gemma's <pad>).
    ParamSpec{.name = "media_token",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = kInt32,
              .fallback = 0},
};
enum : std::uint16_t { kTable, kProjection, kProjectionNorm };
constexpr std::array kSideRoles{
    WeightRole{.name = "table", .rows_on_demand = true, .import_transform = {.row_table = true}},
    WeightRole{.name = "projection"},
    WeightRole{.name = "projection_norm", .encodings = kNormEncodings, .f32_read = true},
};

struct SideDims {
  std::uint64_t width = 0;
  std::uint64_t row = 0;
  std::uint64_t layers = 0;
  bool projection_only = false;
  std::uint64_t values() const { return row * layers; }
};
SideDims SideDimsOf(const Instance& in) {
  return {.width = in.stage.width,
          .row = static_cast<std::uint64_t>(in.params.Int("row")),
          .layers = static_cast<std::uint64_t>(in.params.Int("layers")),
          .projection_only = in.params.Flag("projection_only")};
}

std::expected<std::vector<RoleShape>, std::string> SideShapes(const Instance& in) {
  const SideDims d = SideDimsOf(in);
  if (in.stage.streams != 1) return std::unexpected("per-layer inputs in a stage of streams");
  std::vector<RoleShape> out;
  if (!d.projection_only) out.push_back(Role(kTable, {d.values(), 0}));
  out.push_back(Role(kProjection, {d.width, d.values()}));
  out.push_back(Role(kProjectionNorm, {d.row}));
  return out;
}

std::expected<FragmentOut, std::string> SideEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const SideDims d = SideDimsOf(in);
  const std::uint64_t rows = f.step.rows();
  if (!f.stream.valid() || Desc(b, f.stream).ne(0) != d.width || Desc(b, f.stream).ne(1) != rows) {
    return std::unexpected("per-layer inputs without the embedding's stream of its rows");
  }
  const float eps = F32(in.params.Real("eps"));
  // The stream's projection, scaled, each slice normed.
  ir::TensorId projected = b.MatMul(f.Weight(kProjection), f.stream);
  projected = b.Scale(projected, F32(in.params.Real("projection_scale")));
  projected = b.Reshape(projected, Shape({d.row, d.layers, rows}));
  projected = b.Mul(b.RmsNorm(projected, eps), NormScale(b, f.Weight(kProjectionNorm)));
  if (d.projection_only) {
    return FragmentOut{.stream = b.Reshape(projected, Shape({d.values(), rows}))};
  }
  const ir::TensorId table = f.Weight(kTable);
  if (Desc(b, table).ne(1) > static_cast<std::uint64_t>(kInt32)) {
    return std::unexpected("a per-layer table of more rows than a lookup indexes");
  }
  if (const auto media = in.params.Int("media_token");
      static_cast<std::uint64_t>(media) >= Desc(b, table).ne(1)) {
    return std::unexpected(std::format("the per-layer media token {} is no row of the table's {}",
                                       media, Desc(b, table).ne(1)));
  }
  // The token's rows, scaled.
  ir::TensorId picked = b.GetRows(table, f.step.SideRows(in.index, 1));
  picked = b.Scale(picked, F32(in.params.Real("table_scale")));
  ir::TensorId sum = b.Add(projected, b.Reshape(picked, Shape({d.row, d.layers, rows})));
  sum = b.Scale(sum, F32(in.params.Real("input_scale")));
  return FragmentOut{.stream = b.Reshape(sum, Shape({d.values(), rows}))};
}

// A row's table row is its token's; a media row's (an injected encoder
// row, keyed below -1) the media token's.
std::expected<void, std::string> SideRowsOf(const Instance& in,
                                            std::span<const std::int32_t> history,
                                            std::uint32_t position, std::span<std::int32_t> out) {
  if (in.params.Flag("projection_only")) {
    if (!out.empty()) return std::unexpected("projection-only per-layer takes no side rows");
    return {};
  }
  if (position >= history.size() || out.size() != 1 || history[position] == -1) {
    return std::unexpected("per-layer rows past the history, or of another count");
  }
  out[0] = history[position] < -1 ? static_cast<std::int32_t>(in.params.Int("media_token"))
                                  : history[position];
  return {};
}

std::uint64_t SideCount(const Instance& in) { return in.params.Flag("projection_only") ? 0 : 1; }

// io.stream: the embedding's stream in, the side input out; io.side_rows the
// table rows (the tokens).
std::expected<void, std::string> SideReference(RefIO& io) {
  const Instance& in = *io.instance;
  const SideDims d = SideDimsOf(in);
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != d.width * rows) {
    return std::unexpected("per-layer input reference: its stream");
  }
  const double eps = F32(in.params.Real("eps"));
  const double projection_scale = F32(in.params.Real("projection_scale"));
  std::vector<double> projected =
      Product(io.weights.at(kProjection), d.width, d.values(), io.stream);
  for (double& x : projected) x *= projection_scale;
  RmsRows(projected, d.row, eps, io.weights.at(kProjectionNorm));
  if (d.projection_only) {
    io.stream = std::move(projected);
    return {};
  }
  const std::span<const float> table = io.weights.at(kTable);
  if (io.side_rows.size() != rows) {
    return std::unexpected("per-layer input reference: its rows");
  }
  const double table_scale = F32(in.params.Real("table_scale"));
  const double input_scale = F32(in.params.Real("input_scale"));
  std::vector<double> out(d.values() * rows);
  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::int64_t t = io.side_rows[r];
    if (t < 0 || static_cast<std::uint64_t>(t + 1) * d.values() > table.size()) {
      return std::unexpected("per-layer input reference: a row past the table");
    }
    for (std::uint64_t i = 0; i < d.values(); ++i) {
      const auto row = static_cast<double>(table[(static_cast<std::uint64_t>(t) * d.values()) + i]);
      out[(r * d.values()) + i] =
          (projected[(r * d.values()) + i] + (row * table_scale)) * input_scale;
    }
  }
  io.stream = std::move(out);
  return {};
}

// ------------------------------------------------------- residual.per_layer

constexpr std::array<std::string_view, 1> kActivations{"gelu_tanh"};
constexpr std::array kBlockParams{
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    // The side input it reads, its slices' values and how many it holds.
    ParamSpec{.name = "input", .type = ParamType::kName},
    ParamSpec{.name = "row", .type = ParamType::kInt, .least = 1, .most = 1 << 16},
    ParamSpec{.name = "layers", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "activation", .type = ParamType::kName, .choices = kActivations},
};
enum : std::uint16_t { kGate, kBlockProjection, kPostNorm };
constexpr std::array kBlockRoles{
    WeightRole{.name = "gate"},
    WeightRole{.name = "projection"},
    WeightRole{.name = "post_norm", .encodings = kNormEncodings, .f32_read = true},
};

std::string_view BlockInput(const Instance& in) { return in.params.Name("input"); }

std::expected<std::vector<RoleShape>, std::string> BlockShapes(const Instance& in) {
  const auto row = static_cast<std::uint64_t>(in.params.Int("row"));
  if (in.stage.streams != 1) return std::unexpected("a per-layer block in a stage of streams");
  if (static_cast<std::int64_t>(in.layer) >= in.params.Int("layers")) {
    return std::unexpected("a per-layer block past its side input's slices");
  }
  return std::vector<RoleShape>{Role(kGate, {in.stage.width, row}),
                                Role(kBlockProjection, {row, in.stage.width}),
                                Role(kPostNorm, {in.stage.width})};
}

std::expected<FragmentOut, std::string> BlockEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  const auto row = static_cast<std::uint64_t>(in.params.Int("row"));
  const auto layers = static_cast<std::uint64_t>(in.params.Int("layers"));
  const ir::TensorId side = f.Side(BlockInput(in));
  const std::uint64_t rows = f.step.rows();
  if (!side.valid() || Desc(b, side).ne(0) != row * layers || Desc(b, side).ne(1) != rows) {
    return std::unexpected("a per-layer block without its side input");
  }
  // The layer's slice of every row (its output rows after a narrowing). Both
  // ggml.geglu (ggml_is_contiguous_1) and ggml.get_rows read uniform-row
  // strided views directly, avoiding a per-layer contiguous copy.
  const ir::TensorDesc sd = Desc(b, side);
  ir::TensorId slice =
      b.View(side, Shape({row, rows}), {sd.nb[0], sd.nb[1], sd.nb[1] * rows, sd.nb[1] * rows},
             in.layer * row * sd.nb[0]);
  if (f.narrowed) slice = b.GetRows(slice, f.step.OutputRows());
  const ir::TensorId x = f.stream;
  const ir::TensorId g =
      b.Glu(b.MatMul(f.Weight(kGate), x), slice, {.kind = ir::GluKind::kGeGluTanh});
  ir::TensorId p = b.MatMul(f.Weight(kBlockProjection), g);
  p = b.Mul(b.RmsNorm(p, F32(in.params.Real("eps"))), NormScale(b, f.Weight(kPostNorm)));
  return FragmentOut{.stream = b.Add(x, p)};
}

// io.stream the layer's stream; io.side its side input [layers · row, rows].
std::expected<void, std::string> BlockReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  const auto row = static_cast<std::uint64_t>(in.params.Int("row"));
  const auto layers = static_cast<std::uint64_t>(in.params.Int("layers"));
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != width * rows || io.side.size() != row * layers * rows) {
    return std::unexpected("per-layer block reference: its stream or side input");
  }
  std::vector<double> g = Product(io.weights.at(kGate), width, row, io.stream);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t i = 0; i < row; ++i) {
      double& v = g[(r * row) + i];
      v = GeluTanh(v) * io.side[(r * row * layers) + (in.layer * row) + i];
    }
  }
  std::vector<double> p = Product(io.weights.at(kBlockProjection), row, width, g);
  RmsRows(p, width, F32(in.params.Real("eps")), io.weights.at(kPostNorm));
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += p[i];
  return {};
}

}  // namespace

const ComponentDef& SidePerLayer() {
  static const ComponentDef def{
      .kind = "side.per_layer",
      .version = 1,
      .row_local = true,
      .side_source = true,
      .side_reads_stream = true,
      .side_media_rows = true,
      .params = kSideParams,
      .roles = kSideRoles,
      .shapes = SideShapes,

      .emit = SideEmit,
      .reference = SideReference,
      .side_rows = SideRowsOf,
      .side_count = SideCount,
  };
  return def;
}

const ComponentDef& ResidualPerLayer() {
  static constexpr std::array<std::string_view, 2> kTf32ProductRoles{"gate", "projection"};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.tf32",
                    .change = ir::NumericalChange::kTf32ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kTf32ProductRoles,
                    .encodings = numerics::kFloatEncodings},
  };
  static const ComponentDef def{
      .kind = "residual.per_layer",
      .version = 1,
      .row_local = true,
      .side_input = BlockInput,
      .params = kBlockParams,
      .roles = kBlockRoles,
      .numerical = kNumericalSites,
      .shapes = BlockShapes,

      .emit = BlockEmit,
      .reference = BlockReference,
  };
  return def;
}

}  // namespace llmp::components::defs
