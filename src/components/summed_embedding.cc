// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// embedding.sum, version 1 (slice P6a-2; docs/engine-components.md,
// "Speech talkers"): a step row's input as the sum of several lookups, the
// input of a multi-codebook talker (Qwen3-TTS's and Qwen3-Omni's: written
// from qwen-tts 0.1.1's Qwen3TTSTalkerForConditionalGeneration.forward and
// Qwen3TTSForConditionalGeneration.generate). A row reads
//
//   - its `table` row (a talker's first codebook and control codes),
//   - one row of each of `stack` equal tables, stacked [width, vocab,
//     stack] (the code predictor's tables of codebooks 1 .. stack), and
//   - with `projected`, its `text` table row through a two-layer MLP,
//     fc2(act(fc1 · x + fc1_bias)) + fc2_bias (the text projection),
//
// summed in that order. The ids are the step's side rows (InputKind::
// kSideRows, I32 [1 + stack + projected, rows], a row's ids together, in
// the order above), which the caller passes (engine SegmentWork::side or
// StepRequest::side_rows: the
// speech runner's frame codes and text ids); they are never derived from
// the token history, so the step's tokens are not read. A negative id adds
// nothing: a row without that term (a prompt's role rows carry text only,
// its other rows no code-predictor codes). An id past its table is the
// engine's to refuse before the step (ComponentDef::side_check, from each
// table's declared rows, which its role shape pins); the graph does not
// range-check it. Every table stays in its source encoding. The stack is
// addressed as one table of vocab · stack rows, so its encoding must be one
// whose rows are independently addressable (F32, F16, BF16, GGML blocks);
// a block-scaled multi-part encoding (NVFP4's interleaved scales) is not
// supported for it yet.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/defs.h"
#include "components/step.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

// IDs pass through F32 in the graph (the mask and the stacked offsets), exact
// below 2^24.
constexpr std::uint64_t kMaxExactId = std::uint64_t{1} << 24U;

constexpr std::array<std::string_view, 3> kSumActivations{"silu", "gelu_erf", "relu"};
constexpr std::array kSumParams{
    // Each table's rows (its vocabulary): the IDs' bounds, which the engine
    // checks before a step (side_check) and the roles' shapes pin.
    ParamSpec{.name = "table_rows", .type = ParamType::kInt, .least = 1, .most = 1 << 24},
    // Contiguous groups packed into `table` (1: one table; >1: `table` holds
    // table_groups * table_rows rows, group g at offset g * table_rows).
    ParamSpec{.name = "table_groups",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 64,
              .fallback = 1.0},
    ParamSpec{.name = "stack_rows",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 24,
              .fallback = 0.0},
    ParamSpec{.name = "text_rows",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 24,
              .fallback = 0.0},
    // The stacked tables (0: none).
    ParamSpec{.name = "stack",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 64,
              .fallback = 0.0},
    // A projected table: its width and the MLP's hidden width (0: none).
    ParamSpec{.name = "text_width",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 16,
              .fallback = 0.0},
    ParamSpec{.name = "projection_hidden",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 17,
              .fallback = 0.0},
    ParamSpec{.name = "activation",
              .type = ParamType::kName,
              .required = false,
              .choices = kSumActivations},
};
enum : std::uint16_t { kTable, kStack, kText, kFc1, kFc1Bias, kFc2, kFc2Bias };
constexpr std::array kSumRoles{
    WeightRole{.name = "table", .import_transform = {.row_table = true}},
    // A whole resident weight, not a row table: an artifact's row table is
    // one matrix, and the stack is three-dimensional (read as one table of
    // vocab · stack rows by a reshape).
    WeightRole{.name = "stack"},
    WeightRole{.name = "text", .import_transform = {.row_table = true}},
    WeightRole{.name = "fc1"},
    WeightRole{.name = "fc1_bias", .encodings = kBiasEncodings, .small_parameter = true},
    WeightRole{.name = "fc2"},
    WeightRole{.name = "fc2_bias", .encodings = kBiasEncodings, .small_parameter = true},
};

std::uint64_t TableGroups(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("table_groups"));
}
std::uint64_t Stack(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("stack"));
}
std::uint64_t TextWidth(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("text_width"));
}
std::uint64_t Hidden(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("projection_hidden"));
}
std::uint64_t Rows(const Instance& in, std::string_view name) {
  return static_cast<std::uint64_t>(in.params.Int(name));
}
bool Projected(const Instance& in) { return TextWidth(in) > 0; }
std::uint64_t IdCount(const Instance& in) {
  return TableGroups(in) + Stack(in) + (Projected(in) ? 1 : 0);
}

std::expected<std::vector<RoleShape>, std::string> SumShapes(const Instance& in) {
  if (in.site != Site::kEmbedding) return std::unexpected("embedding.sum is a stage's embedding");
  if ((TextWidth(in) == 0) != (Hidden(in) == 0)) {
    return std::unexpected("a projected table names both its width and its MLP's hidden width");
  }
  if ((Stack(in) > 0) != (Rows(in, "stack_rows") > 0) ||
      Projected(in) != (Rows(in, "text_rows") > 0)) {
    return std::unexpected("stacked and projected tables name their rows, and only they do");
  }
  if (Rows(in, "table_rows") * TableGroups(in) >= kMaxExactId) {
    return std::unexpected("embedding.sum: grouped table too long");
  }
  if (Rows(in, "stack_rows") * Stack(in) >= kMaxExactId) {
    return std::unexpected("embedding.sum: stacked tables too long");
  }
  const std::uint64_t w = in.stage.width;
  std::vector<RoleShape> roles{Role(kTable, {w, Rows(in, "table_rows") * TableGroups(in)})};
  if (Stack(in) > 0) roles.push_back(Role(kStack, {w, Rows(in, "stack_rows"), Stack(in)}));
  if (Projected(in)) {
    roles.push_back(Role(kText, {TextWidth(in), Rows(in, "text_rows")}));
    roles.push_back(Role(kFc1, {TextWidth(in), Hidden(in)}));
    roles.push_back(Role(kFc1Bias, {Hidden(in)}));
    roles.push_back(Role(kFc2, {Hidden(in), w}));
    roles.push_back(Role(kFc2Bias, {w}));
  }
  return roles;
}

ir::TensorId Activate(ir::Builder& b, ir::TensorId x, std::string_view activation) {
  if (activation == "relu") return b.Unary(x, ir::UnaryFn::kRelu);
  if (activation == "gelu_erf") return b.Unary(x, ir::UnaryFn::kGeluErf);
  return b.Unary(x, ir::UnaryFn::kSilu);
}

std::expected<FragmentOut, std::string> SumEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t rows = f.step.rows();
  const std::uint64_t n = IdCount(in);
  const std::uint64_t width = in.stage.width;
  // [n, rows] as the step holds them, then one id slot's rows contiguous.
  const ir::TensorId ids = b.Reshape(f.step.SideRows(in.index, n), Shape({n, rows}));
  const ir::TensorId by_slot = b.Cont(b.Transpose(b.Convert(ids, format::Encoding::kF32)));
  const auto slot = [&](std::uint64_t j) {
    const format::Shape s = Shape({rows});
    return b.View(by_slot, s, ViewStrides(4, rows * 4, rows * 4, s), j * rows * 4);
  };
  // A slot's rows of `table` (offset `first` rows in), a negative id's zero.
  const auto lookup = [&](ir::TensorId table, std::uint64_t j, std::uint64_t first) {
    const ir::TensorId id = slot(j);
    const ir::TensorId present =
        b.Reshape(b.Clamp(b.Scale(id, 1.0F, 1.0F), 0.0F, 1.0F), Shape({1, rows}));
    const ir::TensorId safe = b.Convert(b.Scale(b.Clamp(id, 0.0F, static_cast<float>(kMaxExactId)),
                                                1.0F, static_cast<float>(first)),
                                        format::Encoding::kI32);
    return b.Mul(b.GetRows(table, safe), present);
  };
  const ir::TensorId table = f.Weight(kTable);
  if (Desc(b, table).ne(1) >= kMaxExactId)
    return std::unexpected("embedding.sum: a table too long");
  const std::uint64_t groups = TableGroups(in);
  const std::uint64_t table_rows = Rows(in, "table_rows");
  ir::TensorId sum = lookup(table, 0, 0);
  for (std::uint64_t g = 1; g < groups; ++g) sum = b.Add(sum, lookup(table, g, g * table_rows));
  if (const std::uint64_t stack = Stack(in); stack > 0) {
    const ir::TensorId stacked = f.Weight(kStack);
    const std::uint64_t vocab = Desc(b, stacked).ne(1);
    if (vocab * stack >= kMaxExactId)
      return std::unexpected("embedding.sum: stacked tables too long");
    const ir::TensorId flat = b.Reshape(stacked, Shape({width, vocab * stack}));
    for (std::uint64_t k = 0; k < stack; ++k) sum = b.Add(sum, lookup(flat, groups + k, k * vocab));
  }
  if (Projected(in)) {
    const ir::TensorId text = f.Weight(kText);
    if (Desc(b, text).ne(1) >= kMaxExactId)
      return std::unexpected("embedding.sum: a text table too long");
    // The MLP of a negative id's zero row is not zero (its biases): mask
    // after the projection.
    const ir::TensorId id = slot(n - 1);
    const ir::TensorId present =
        b.Reshape(b.Clamp(b.Scale(id, 1.0F, 1.0F), 0.0F, 1.0F), Shape({1, rows}));
    const ir::TensorId safe =
        b.Convert(b.Clamp(id, 0.0F, static_cast<float>(kMaxExactId)), format::Encoding::kI32);
    const ir::TensorId x = b.GetRows(text, safe);
    const ir::TensorId h = Activate(b, b.Add(b.MatMul(f.Weight(kFc1), x), f.Weight(kFc1Bias)),
                                    in.params.Name("activation"));
    const ir::TensorId y = b.Add(b.MatMul(f.Weight(kFc2), h), f.Weight(kFc2Bias));
    sum = b.Add(sum, b.Mul(y, present));
  }
  return FragmentOut{.stream = sum};
}

double ActivateRef(double x, std::string_view activation) {
  if (activation == "relu") return std::max(x, 0.0);
  if (activation == "gelu_erf") return 0.5 * x * (1.0 + std::erf(x / std::numbers::sqrt2));
  return Silu(x);
}

std::expected<void, std::string> SumReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t rows = io.rows();
  const std::uint64_t n = IdCount(in);
  const std::uint64_t width = in.stage.width;
  if (io.side_rows.size() != n * rows) return std::unexpected("embedding.sum reference: ids");
  std::vector<double> out(width * rows, 0.0);
  // Adds `table`'s row `id` (scaled by nothing) into row r.
  const auto add = [&](std::span<const float> table, std::uint64_t row_width, std::int64_t id,
                       std::span<double> into) -> bool {
    if (id < 0) return true;
    const auto u = static_cast<std::uint64_t>(id);
    if ((u + 1) * row_width > table.size()) return false;
    for (std::uint64_t i = 0; i < row_width; ++i) into[i] += table[(u * row_width) + i];
    return true;
  };
  const std::uint64_t groups = TableGroups(in);
  const std::uint64_t table_rows = Rows(in, "table_rows");
  const auto& full_table = io.weights.at(kTable);
  if (full_table.size() != width * table_rows * groups) {
    return std::unexpected("embedding.sum reference: table size mismatch");
  }
  for (std::uint64_t r = 0; r < rows; ++r) {
    const std::span<double> row(out.data() + (r * width), width);
    const std::int64_t* id = io.side_rows.data() + (r * n);
    for (std::uint64_t g = 0; g < groups; ++g) {
      if (id[g] >= 0 && std::cmp_greater_equal(id[g], table_rows)) {
        return std::unexpected("embedding.sum reference: an id past its table");
      }
      const std::span<const float> slice(full_table.data() + (g * table_rows * width),
                                         table_rows * width);
      if (!add(slice, width, id[g], row)) {
        return std::unexpected("embedding.sum reference: an id past its table");
      }
    }
    const std::uint64_t stack = Stack(in);
    if (stack > 0) {
      if (width == 0) return std::unexpected("embedding.sum reference: zero width");
      const auto& w = io.weights.at(kStack);
      const std::uint64_t vocab = w.size() / (width * stack);
      for (std::uint64_t k = 0; k < stack; ++k) {
        if (std::cmp_greater_equal(id[groups + k], vocab)) {
          return std::unexpected("embedding.sum reference: an id past its stacked table");
        }
        const std::span<const float> table(w.data() + (k * vocab * width), vocab * width);
        if (!add(table, width, id[groups + k], row)) {
          return std::unexpected("embedding.sum reference: an id past its stacked table");
        }
      }
    }
    if (Projected(in) && id[n - 1] >= 0) {
      const std::uint64_t tw = TextWidth(in);
      const std::uint64_t hidden = Hidden(in);
      std::vector<double> x(tw, 0.0);
      if (!add(io.weights.at(kText), tw, id[n - 1], x)) {
        return std::unexpected("embedding.sum reference: an id past its text table");
      }
      std::vector<double> h = Product(io.weights.at(kFc1), tw, hidden, x);
      for (std::uint64_t j = 0; j < hidden; ++j) {
        h[j] = ActivateRef(h[j] + io.weights.at(kFc1Bias)[j], in.params.Name("activation"));
      }
      const std::vector<double> y = Product(io.weights.at(kFc2), hidden, width, h);
      for (std::uint64_t i = 0; i < width; ++i) row[i] += y[i] + io.weights.at(kFc2Bias)[i];
    }
  }
  io.stream = std::move(out);
  return {};
}

// The ids are the caller's alone (SegmentWork::side): a step without
// them is refused rather than read from a history that holds only the
// first codebook.
std::expected<void, std::string> SumRows(const Instance& /*in*/,
                                         std::span<const std::int32_t> /*history*/,
                                         std::uint32_t /*position*/,
                                         std::span<std::int32_t> /*out*/) {
  return std::unexpected("embedding.sum: its ids are the caller's (StepRequest::side_rows)");
}
std::uint64_t SumCount(const Instance& in) { return IdCount(in); }

// The engine's check of a step's IDs: a negative one is an absent term, any
// other below its own table's rows (an ID past a stacked table would read
// the next table's row; past the others, outside the table).
std::expected<void, std::string> SumCheck(const Instance& in, std::span<const std::int32_t> ids) {
  const std::uint64_t n = IdCount(in);
  const std::uint64_t groups = TableGroups(in);
  if (ids.size() % n != 0) return std::unexpected("embedding.sum: ids of another count");
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const std::uint64_t j = i % n;
    std::uint64_t bound = Rows(in, "stack_rows");
    if (j < groups) {
      bound = Rows(in, "table_rows");
    } else if (Projected(in) && j == n - 1) {
      bound = Rows(in, "text_rows");
    }
    if (ids[i] >= 0 && std::cmp_greater_equal(ids[i], bound)) {
      return std::unexpected("embedding.sum: an id past its table");
    }
  }
  return {};
}

}  // namespace

const ComponentDef& EmbeddingSum() {
  static const ComponentDef def{
      .kind = "embedding.sum",
      .version = 1,
      .row_local = true,
      .side_caller = true,
      .params = kSumParams,
      .roles = kSumRoles,
      .shapes = SumShapes,

      .emit = SumEmit,
      .reference = SumReference,
      .side_rows = SumRows,
      .side_count = SumCount,
      .side_check = SumCheck,
  };
  return def;
}

}  // namespace llmp::components::defs
