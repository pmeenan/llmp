// SPDX-FileCopyrightText: 2026 Alibaba Cloud
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A joint schema decision head's components (docs/engine-components.md,
// "Decision heads"): stateless typed-stage components over rows in the
// token layout, F32 [width, rows] (a spatial value {width, rows, 1, 1}),
// that a decision mapping composes into the head of a decision pipeline
// (spec/mappings/clef.cc: Clef's JointSchemaHead). The generic pieces
// (norm.layer, linear.rows, pool.matrix, lookup.rows, lookup.add) know
// nothing of decisions; the decision ones take the head's per-request
// layout as data, never as graph constants:
//
//   pooled  [hidden, Q + O + 1]  each question's span mean, each option's
//                                span mean, then the last row (a pooling
//                                matrix product of the normalized rows)
//   lexical [hidden, O]          each option's mean output-head row
//   memory  [width, T]           the projected rows
//   options [width, O]           option queries, routed by evidence blocks
//   fields  [width, Q]           one per question, through decoder blocks
//   logits  [1, O]               every option's logit, question by question
//
// Per-request data arrive as the stage's I32 and F32 ports: the pooling
// matrices, the option tokens, each option's question, each question's
// type and the masks of padded rows (a geometry larger than the request:
// masked keys and pooling columns of zero leave real rows exact). Every
// weight keeps its source encoding (D-108): products read it through
// their decoders, the small norm, bias and scalar roles are widened in
// transient graph storage only.

#include "components/decision_head.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/spatial.h"
#include "components/spatial_stream.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

using Shape4 = SpatialShape;

constexpr std::uint64_t kMaxWidth = 65536;

std::unexpected<std::string> Refuse(std::string_view what) {
  return std::unexpected(std::string(what));
}

constexpr ParamSpec Int(std::string_view name, double least = 1, double most = kMaxWidth) {
  return {.name = name, .type = ParamType::kInt, .least = least, .most = most};
}
constexpr ParamSpec OptionalFlag(std::string_view name, bool fallback) {
  return {.name = name,
          .type = ParamType::kBool,
          .required = false,
          .least = 0,
          .most = 1,
          .fallback = fallback ? 1.0 : 0.0};
}
constexpr ParamSpec Eps() {
  return {.name = "eps",
          .type = ParamType::kReal,
          .required = false,
          .least = 1e-30,
          .most = 1.0,
          .fallback = 1e-5};
}

std::uint64_t P(const Instance& in, std::string_view name) {
  return static_cast<std::uint64_t>(in.params.Int(name));
}
bool Rows(Shape4 s) { return s.channels == 1 && s.images == 1 && SpatialElements(s).has_value(); }
// A scalar role: rank 0 (a [] tensor), one value.
RoleShape Scalar(std::uint16_t role) {
  return RoleShape{.role = role, .ne = {1, 1, 1, 1}, .rank = 0};
}

// Transient F32 of a small role (norm scales, biases, scalars).
ir::TensorId Wide(ir::Builder& b, ir::TensorId weight) { return NormScale(b, weight); }
ir::TensorId Affine(ir::Builder& b, ir::TensorId x, ir::TensorId scale, ir::TensorId bias,
                    float eps) {
  const auto w = Wide(b, scale);
  const auto bi = bias.valid() ? Wide(b, bias) : ir::TensorId{};
  const auto scaled = b.Mul(b.LayerNorm(x, eps), w);
  return bi.valid() ? b.Add(scaled, bi) : scaled;
}
ir::TensorId Linear(ir::Builder& b, ir::TensorId x, ir::TensorId weight,
                    ir::TensorId bias = ir::TensorId{}) {
  const auto y = b.MatMul(weight, x);
  return bias.valid() ? b.Add(y, Wide(b, bias)) : y;
}
// Columns [first, first + count) of a contiguous F32 [rows, columns] value.
ir::TensorId Columns(ir::Builder& b, ir::TensorId x, std::uint64_t rows, std::uint64_t first,
                     std::uint64_t count) {
  const auto shape = ir::ShapeOf({rows, count});
  return b.View(x, shape, ir::NaturalStrides(ir::Dense(format::Encoding::kF32, shape)),
                first * rows * sizeof(float));
}
// x^T · m: x F32 [d, n], m F32 [n, k] -> [d, k] (a pooling or gathering
// matrix's columns over x's columns).
ir::TensorId Pooled(ir::Builder& b, ir::TensorId x, ir::TensorId m) {
  return b.MatMul(b.Cont(b.Transpose(x)), m);
}
std::expected<Shape4, std::string> NoTwo(const Instance& /*in*/, Shape4 /*x*/,
                                         std::optional<Shape4> /*aux*/) {
  return Refuse("this component reads three operands");
}

// ---------------------------------------------------- double references

using Vec = std::vector<double>;
// The values of role `role` as the reference was given them: in role order
// without an instance's reference, else in its bindings' order.
std::expected<std::span<const float>, std::string> RoleValues(const SpatialRefIO& io,
                                                              std::uint16_t role) {
  const auto& def = *io.instance.def;
  if (io.instance.ref == nullptr) {
    if (role >= io.weights.size()) return Refuse("decision reference: a role is missing");
    return io.weights[role];
  }
  for (std::size_t i = 0; i < io.instance.ref->weights.size() && i < io.weights.size(); ++i)
    if (io.instance.ref->weights[i].role == def.roles[role].name) return io.weights[i];
  return Refuse("decision reference: a role is missing");
}
Vec LayerRowsRef(std::span<const double> x, std::uint64_t d, std::span<const float> scale,
                 std::span<const float> bias, double eps) {
  Vec out(x.size());
  for (std::size_t n = 0; n < x.size() / d; ++n) {
    double mean = 0;
    double var = 0;
    for (std::uint64_t i = 0; i < d; ++i) mean += x[(n * d) + i];
    mean /= static_cast<double>(d);
    for (std::uint64_t i = 0; i < d; ++i) var += (x[(n * d) + i] - mean) * (x[(n * d) + i] - mean);
    var /= static_cast<double>(d);
    const double inv = 1.0 / std::sqrt(var + eps);
    for (std::uint64_t i = 0; i < d; ++i)
      out[(n * d) + i] = ((x[(n * d) + i] - mean) * inv * scale[i]) + bias[i];
  }
  return out;
}
// W ne {in, out} (row o: in values) times x [in, n] -> [out, n], plus bias.
Vec LinearRef(std::span<const double> x, std::uint64_t in, std::uint64_t out,
              std::span<const float> w, std::span<const float> bias = {}) {
  const std::size_t n = x.size() / in;
  Vec y(out * n);
  for (std::size_t c = 0; c < n; ++c)
    for (std::uint64_t o = 0; o < out; ++o) {
      double acc = bias.empty() ? 0.0 : bias[o];
      for (std::uint64_t i = 0; i < in; ++i) acc += w[(o * in) + i] * x[(c * in) + i];
      y[(c * out) + o] = acc;
    }
  return y;
}
double Gelu(double x) { return 0.5 * x * (1.0 + std::erf(x / std::numbers::sqrt2)); }
// Multi-head attention of queries [w, nq] over keys/values [w, nk] (already
// projected), keys masked by `mask` (additive, nk; empty: none).
Vec AttendRef(std::span<const double> q, std::span<const double> k, std::span<const double> v,
              std::uint64_t w, std::uint64_t heads, std::span<const double> mask) {
  const std::size_t nq = q.size() / w;
  const std::size_t nk = k.size() / w;
  const std::uint64_t dim = w / heads;
  const double scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
  Vec out(w * nq);
  Vec score(nk);
  for (std::uint64_t h = 0; h < heads; ++h)
    for (std::size_t i = 0; i < nq; ++i) {
      double best = -static_cast<double>(INFINITY);
      for (std::size_t j = 0; j < nk; ++j) {
        double dot = 0;
        for (std::uint64_t c = 0; c < dim; ++c)
          dot += q[(i * w) + (h * dim) + c] * k[(j * w) + (h * dim) + c];
        score[j] = (dot * scale) + (mask.empty() ? 0.0 : mask[j]);
        best = std::max(best, score[j]);
      }
      double sum = 0;
      for (std::size_t j = 0; j < nk; ++j) sum += score[j] = std::exp(score[j] - best);
      for (std::uint64_t c = 0; c < dim; ++c) {
        double acc = 0;
        for (std::size_t j = 0; j < nk; ++j) acc += score[j] * v[(j * w) + (h * dim) + c];
        out[(i * w) + (h * dim) + c] = acc / sum;
      }
    }
  return out;
}
Vec L2Columns(std::span<const double> x, std::uint64_t d, double eps) {
  Vec out(x.begin(), x.end());
  for (std::size_t n = 0; n < x.size() / d; ++n) {
    double sq = 0;
    for (std::uint64_t i = 0; i < d; ++i) sq += x[(n * d) + i] * x[(n * d) + i];
    const double inv = 1.0 / std::max(std::sqrt(sq), eps);
    for (std::uint64_t i = 0; i < d; ++i) out[(n * d) + i] *= inv;
  }
  return out;
}
std::expected<std::vector<std::int64_t>, std::string> Ids(std::span<const double> ids,
                                                          std::uint64_t bound) {
  std::vector<std::int64_t> out;
  for (const double v : ids) {
    if (v < 0 || v >= static_cast<double>(bound) || v != std::floor(v))
      return Refuse("decision reference: an index lies outside its table");
    out.push_back(static_cast<std::int64_t>(v));
  }
  return out;
}
Vec Gather(std::span<const double> x, std::uint64_t d, std::span<const std::int64_t> ids) {
  Vec out;
  out.reserve(d * ids.size());
  for (const auto id : ids) {
    const auto row = static_cast<std::uint64_t>(id);
    out.insert(out.end(), x.begin() + static_cast<std::ptrdiff_t>(row * d),
               x.begin() + static_cast<std::ptrdiff_t>((row + 1) * d));
  }
  return out;
}

// ------------------------------------------------------------ norm.layer

// The one LayerNorm with a learned scale and bias (shared since slice P3a:
// the decision head's rows and the vision towers' planes). Its input is
// rows [width, n] (the default), channel-layout rows {1, n, width, 1}
// (from_channels, giving rows), or a spatial value WHCN with `width`
// channels (planes, giving the same layout back: normalized over each
// pixel's channels).
constexpr std::array kNormParams{Int("width"), Eps(), OptionalFlag("from_channels", false),
                                 OptionalFlag("planes", false)};
constexpr std::array kNormRoles{WeightRole{.name = "bias", .encodings = kNormEncodings},
                                WeightRole{.name = "weight", .encodings = kNormEncodings}};
// Whether the instance binds a bias (a LayerNorm without one: Gemma 4's
// audio subsampling, nn.LayerNorm(bias=False), slice P4; one built without
// a reference, or binding no weights yet, keeps both roles).
bool NormHasBias(const Instance& in) {
  return !in.ref || in.ref->weights.empty() ||
         std::ranges::any_of(in.ref->weights,
                             [](const auto& binding) { return binding.role == "bias"; });
}
std::expected<std::vector<RoleShape>, std::string> NormShapes(const Instance& in) {
  if (!NormHasBias(in)) return std::vector{Role(1, {P(in, "width")})};
  return std::vector{Role(0, {P(in, "width")}), Role(1, {P(in, "width")})};
}
std::expected<Shape4, std::string> NormShape(const Instance& in, Shape4 x,
                                             std::optional<Shape4> aux) {
  const auto w = P(in, "width");
  if (aux) return Refuse("norm.layer takes one operand");
  if (in.params.Flag("planes")) {
    if (in.params.Flag("from_channels") || x.channels != w || !SpatialElements(x))
      return Refuse("norm.layer's planes have its width of channels");
    return x;
  }
  if (in.params.Flag("from_channels")) {
    if (x.width != 1 || x.channels != w || x.images != 1 || !SpatialElements(x))
      return Refuse("norm.layer reads channel-layout rows of its width");
    return Shape4{w, x.height, 1, 1};
  }
  if (!Rows(x) || x.width != w) return Refuse("norm.layer reads rows of its width");
  return x;
}
std::expected<SpatialValue, std::string> NormEmit(SpatialFragment& f) {
  auto out = NormShape(f.instance, f.shape,
                       f.auxiliary ? std::optional(f.auxiliary->shape) : std::nullopt);
  if (!out || f.weights.size() != 2 || !f.weights[1].valid() ||
      f.weights[0].valid() != NormHasBias(f.instance))
    return Refuse("norm.layer operands differ");
  ir::TensorId x = f.input;
  if (f.instance.params.Flag("planes")) {
    // Each pixel's channels as a row, normalized, then the planes again.
    const auto s4 = f.shape;
    const auto rows =
        f.builder.Reshape(f.builder.Cont(f.builder.Permute(x, {1, 2, 0, 3})),
                          ir::ShapeOf({s4.channels, s4.width * s4.height * s4.images}));
    const auto y =
        Affine(f.builder, rows, f.weights[1], f.weights[0], F32(f.instance.params.Real("eps")));
    return SpatialValue{
        f.builder.Cont(f.builder.Permute(
            f.builder.Reshape(y, ir::ShapeOf({s4.channels, s4.width, s4.height, s4.images})),
            {2, 0, 1, 3})),
        *out};
  }
  if (f.instance.params.Flag("from_channels"))
    x = f.builder.Cont(
        f.builder.Transpose(f.builder.Reshape(x, ir::ShapeOf({f.shape.height, f.shape.channels}))));
  return SpatialValue{
      Affine(f.builder, x, f.weights[1], f.weights[0], F32(f.instance.params.Real("eps"))), *out};
}
std::expected<void, std::string> NormReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto scale = RoleValues(io, 1);
  const auto w = P(io.instance, "width");
  const std::vector<float> zeros(NormHasBias(io.instance) ? 0 : w, 0.0F);
  auto bias = NormHasBias(io.instance) ? RoleValues(io, 0)
                                       : std::expected<std::span<const float>, std::string>(zeros);
  if (!out || !scale || !bias) return Refuse("norm.layer reference operands differ");
  if (io.instance.params.Flag("planes")) {
    const auto rows = ToChannelRows(io.input, io.shape);
    io.output = FromChannelRows(
        LayerRowsRef(rows, w, *scale, *bias, F32(io.instance.params.Real("eps"))), io.shape);
    return {};
  }
  Vec x(io.input.begin(), io.input.end());
  if (io.instance.params.Flag("from_channels")) {
    // {1, T, w, 1}: x[t + T c] -> [w, T].
    const auto t = io.shape.height;
    for (std::uint64_t r = 0; r < t; ++r)
      for (std::uint64_t c = 0; c < w; ++c) x[(r * w) + c] = io.input[r + (t * c)];
  }
  io.output = LayerRowsRef(x, w, *scale, *bias, F32(io.instance.params.Real("eps")));
  return {};
}
const SpatialOps kNormOps{// Planes: a permute, copy and reshape either side of the affine norm
                          // (its two possible widenings).
                          .infer_shape = NormShape,
                          .emit = NormEmit,
                          .reference = NormReference,
                          .max_nodes = 12};

// ----------------------------------------------------------- linear.rows

constexpr std::array kLinearParams{Int("in"), Int("out"), OptionalFlag("bias", false)};
constexpr std::array kLinearRoles{WeightRole{.name = "bias", .encodings = kNormEncodings},
                                  WeightRole{.name = "weight"}};
std::expected<std::vector<RoleShape>, std::string> LinearShapes(const Instance& in) {
  std::vector out{Role(1, {P(in, "in"), P(in, "out")})};
  if (in.params.Flag("bias")) out.push_back(Role(0, {P(in, "out")}));
  return out;
}
std::expected<Shape4, std::string> LinearShape(const Instance& in, Shape4 x,
                                               std::optional<Shape4> aux) {
  if (aux || !Rows(x) || x.width != P(in, "in")) return Refuse("linear.rows reads rows of its in");
  return Shape4{P(in, "out"), x.height, 1, 1};
}
std::expected<SpatialValue, std::string> LinearEmit(SpatialFragment& f) {
  auto out = LinearShape(f.instance, f.shape, std::nullopt);
  if (!out || f.auxiliary || f.weights.size() != 2) return Refuse("linear.rows operands differ");
  return SpatialValue{Linear(f.builder, f.input, f.weights[1],
                             f.instance.params.Flag("bias") ? f.weights[0] : ir::TensorId{}),
                      *out};
}
std::expected<void, std::string> LinearReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto w = RoleValues(io, 1);
  if (!out || !w) return Refuse("linear.rows reference operands differ");
  std::span<const float> bias;
  if (io.instance.params.Flag("bias")) {
    auto b = RoleValues(io, 0);
    if (!b) return std::unexpected(b.error());
    bias = *b;
  }
  io.output = LinearRef(io.input, P(io.instance, "in"), P(io.instance, "out"), *w, bias);
  return {};
}
const SpatialOps kLinear{
    .infer_shape = LinearShape, .emit = LinearEmit, .reference = LinearReference, .max_nodes = 4};

// ----------------------------------------------------------- pool.matrix

std::expected<std::vector<RoleShape>, std::string> NoRoles(const Instance& /*in*/) {
  return std::vector<RoleShape>{};
}
std::expected<Shape4, std::string> PoolShape(const Instance& /*in*/, Shape4 x,
                                             std::optional<Shape4> m) {
  if (!Rows(x) || !m || !Rows(*m) || m->width != x.height)
    return Refuse("pool.matrix pools rows [d, n] by a matrix [n, k]");
  return Shape4{x.width, m->height, 1, 1};
}
std::expected<SpatialValue, std::string> PoolEmit(SpatialFragment& f) {
  if (!f.auxiliary) return Refuse("pool.matrix needs its matrix");
  auto out = PoolShape(f.instance, f.shape, f.auxiliary->shape);
  if (!out) return std::unexpected(out.error());
  return SpatialValue{Pooled(f.builder, f.input, f.auxiliary->tensor), *out};
}
std::expected<void, std::string> PoolReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  if (!out) return std::unexpected(out.error());
  if (!io.auxiliary_shape) return Refuse("pool.matrix needs its matrix");
  const auto d = io.shape.width;
  const auto n = io.shape.height;
  const auto k = io.auxiliary_shape->height;
  io.output.assign(d * k, 0.0);
  for (std::uint64_t c = 0; c < k; ++c)
    for (std::uint64_t r = 0; r < n; ++r) {
      const double m = io.auxiliary[(c * n) + r];
      if (m == 0.0) continue;
      for (std::uint64_t i = 0; i < d; ++i) io.output[(c * d) + i] += m * io.input[(r * d) + i];
    }
  return {};
}
const SpatialOps kPool{
    .infer_shape = PoolShape, .emit = PoolEmit, .reference = PoolReference, .max_nodes = 3};

// ----------------------------------------------------------- lookup.rows

constexpr std::array kLookupParams{Int("width")};
constexpr std::array kLookupRowParams{Int("width"), OptionalFlag("planes", false),
                                      ParamSpec{.name = "rows",
                                                .type = ParamType::kInt,
                                                .required = false,
                                                .least = 0,
                                                .most = 2147483647,
                                                .fallback = 0}};
constexpr std::array kLookupRoles{WeightRole{.name = "table"}};
constexpr std::array kBorrowableRoles{WeightRole{.name = "table", .borrowable = true}};
std::expected<std::vector<RoleShape>, std::string> LookupShapes(const Instance& in) {
  return std::vector{Role(0, {P(in, "width"), 0})};
}
std::expected<Shape4, std::string> LookupShape(const Instance& in, Shape4 ids,
                                               std::optional<Shape4> aux) {
  const bool planes = in.params.Flag("planes");
  if (aux || (planes ? ids.width : ids.height) != 1 || ids.channels != 1 || ids.images != 1 ||
      !SpatialElements(ids))
    return Refuse("lookup.rows reads a vector of I32 row IDs");
  if (planes) {
    if (!P(in, "rows")) return Refuse("a planar lookup requires the table row count");
    return Shape4{1, ids.height, P(in, "width"), 1};
  }
  return Shape4{P(in, "width"), ids.width, 1, 1};
}
std::expected<SpatialValue, std::string> LookupEmit(SpatialFragment& f) {
  auto out = LookupShape(f.instance, f.shape, std::nullopt);
  if (!out || f.auxiliary || f.weights.size() != 1) return Refuse("lookup.rows operands differ");
  auto ids = f.input;
  if (f.instance.params.Flag("planes")) ids = f.builder.Reshape(ids, ir::ShapeOf({out->height}));
  auto rows = f.builder.GetRows(f.weights[0], ids);
  if (f.instance.params.Flag("planes"))
    rows =
        f.builder.Cont(f.builder.Transpose(rows), ir::ShapeOf({1, out->height, out->channels, 1}));
  return SpatialValue{rows, *out};
}
std::expected<void, std::string> LookupReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto table = RoleValues(io, 0);
  const auto w = P(io.instance, "width");
  if (!out || !table || table->size() % w != 0) return Refuse("lookup.rows reference differs");
  auto ids = Ids(io.input, table->size() / w);
  if (!ids) return std::unexpected(ids.error());
  Vec t(table->begin(), table->end());
  io.output = Gather(t, w, *ids);
  if (io.instance.params.Flag("planes")) io.output = FromChannelRows(io.output, *out);
  return {};
}
const SpatialOps kLookup{.infer_shape = LookupShape,
                         .emit = LookupEmit,
                         .reference = LookupReference,
                         .max_nodes = 5,
                         .input_encoding = format::Encoding::kI32};

// ------------------------------------------------------------ lookup.add

std::expected<Shape4, std::string> LookupAddShape(const Instance& in, Shape4 x,
                                                  std::optional<Shape4> ids) {
  if (!Rows(x) || x.width != P(in, "width") || !ids || *ids != Shape4{x.height, 1, 1, 1})
    return Refuse("lookup.add adds each row's table row: rows [w, n] and I32 IDs [n]");
  return x;
}
std::expected<SpatialValue, std::string> LookupAddEmit(SpatialFragment& f) {
  if (!f.auxiliary || f.weights.size() != 1) return Refuse("lookup.add operands differ");
  auto out = LookupAddShape(f.instance, f.shape, f.auxiliary->shape);
  if (!out) return std::unexpected(out.error());
  const auto rows = f.builder.GetRows(f.weights[0], f.auxiliary->tensor);
  return SpatialValue{f.builder.Add(f.input, Wide(f.builder, rows)), *out};
}
std::expected<void, std::string> LookupAddReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto table = RoleValues(io, 0);
  const auto w = P(io.instance, "width");
  if (!out || !table || table->size() % w != 0) return Refuse("lookup.add reference differs");
  auto ids = Ids(io.auxiliary, table->size() / w);
  if (!ids) return std::unexpected(ids.error());
  Vec t(table->begin(), table->end());
  const auto rows = Gather(t, w, *ids);
  io.output.assign(io.input.begin(), io.input.end());
  for (std::size_t i = 0; i < rows.size(); ++i) io.output[i] += rows[i];
  return {};
}
const SpatialOps kLookupAdd{.infer_shape = LookupAddShape,
                            .emit = LookupAddEmit,
                            .reference = LookupAddReference,
                            .max_nodes = 4,
                            .auxiliary_encoding = format::Encoding::kI32};

// ------------------------------------------------ decision.option_query

// pooled [hidden, Q + O + 1], lexical [hidden, O], each option's question
// (I32 [O]) -> each option's query [width, O]: its span mean's context
// projection, its tokens' lexical projection and its question's mean's
// option-question projection.
constexpr std::array kQueryParams{Int("hidden"), Int("width")};
constexpr std::array kQueryRoles{WeightRole{.name = "context"}, WeightRole{.name = "lexical"},
                                 WeightRole{.name = "question"}};
std::expected<std::vector<RoleShape>, std::string> QueryShapes(const Instance& in) {
  const auto h = P(in, "hidden");
  const auto w = P(in, "width");
  return std::vector{Role(0, {h, w}), Role(1, {h, w}), Role(2, {h, w})};
}
// The questions of a pooled value of `columns` beside `options` options.
std::optional<std::uint64_t> QuestionsOf(std::uint64_t columns, std::uint64_t options) {
  if (columns < options + 2) return std::nullopt;
  return columns - options - 1;
}
std::expected<Shape4, std::string> QueryShape(const Instance& in, Shape4 pooled,
                                              std::optional<Shape4> lexical,
                                              std::optional<Shape4> question) {
  const auto h = P(in, "hidden");
  if (!Rows(pooled) || pooled.width != h || !lexical || !Rows(*lexical) || lexical->width != h ||
      !QuestionsOf(pooled.height, lexical->height) || !question ||
      *question != Shape4{lexical->height, 1, 1, 1})
    return Refuse("decision.option_query reads pooled, lexical and option-question geometry");
  return Shape4{P(in, "width"), lexical->height, 1, 1};
}
std::expected<SpatialValue, std::string> QueryEmit(SpatialFragment& f) {
  if (!f.auxiliary || !f.carry || f.weights.size() != 3)
    return Refuse("decision.option_query operands differ");
  auto out = QueryShape(f.instance, f.shape, f.auxiliary->shape, f.carry->shape);
  if (!out) return std::unexpected(out.error());
  auto& b = f.builder;
  const auto h = P(f.instance, "hidden");
  const auto o = f.auxiliary->shape.height;
  const auto q_opt = QuestionsOf(f.shape.height, o);
  if (!q_opt) return Refuse("decision.option_query questions differ");
  const auto q = *q_opt;
  const auto questions = Linear(b, b.Cont(Columns(b, f.input, h, 0, q)), f.weights[2]);
  const auto context = Linear(b, b.Cont(Columns(b, f.input, h, q, o)), f.weights[0]);
  const auto lexical = Linear(b, f.auxiliary->tensor, f.weights[1]);
  return SpatialValue{b.Add(b.Add(context, lexical), b.GetRows(questions, f.carry->tensor)), *out};
}
std::expected<void, std::string> QueryReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto ctx = RoleValues(io, 0);
  auto lex = RoleValues(io, 1);
  auto qw = RoleValues(io, 2);
  if (!out || !io.auxiliary_shape || !ctx || !lex || !qw) {
    return Refuse("decision.option_query reference differs");
  }
  const auto h = P(io.instance, "hidden");
  const auto w = P(io.instance, "width");
  const auto o = io.auxiliary_shape->height;
  const auto q_opt = QuestionsOf(io.shape.height, o);
  if (!q_opt) return Refuse("decision.option_query questions differ");
  const auto q = *q_opt;
  auto ids = Ids(io.carry, q);
  if (!ids) return std::unexpected(ids.error());
  const auto in = std::span(io.input);
  const auto questions = LinearRef(in.subspan(0, h * q), h, w, *qw);
  const auto context = LinearRef(in.subspan(h * q, h * o), h, w, *ctx);
  const auto lexical = LinearRef(io.auxiliary, h, w, *lex);
  const auto gathered = Gather(questions, w, *ids);
  io.output.resize(w * o);
  for (std::size_t i = 0; i < io.output.size(); ++i)
    io.output[i] = context[i] + lexical[i] + gathered[i];
  return {};
}
const SpatialOps kQuery{.infer_shape = NoTwo,
                        .emit = QueryEmit,
                        .reference = QueryReference,
                        .max_nodes = 12,
                        .needs_carry = true,
                        .infer_three = QueryShape,
                        .carry_encoding = format::Encoding::kI32};
// ------------------------------------- attention of the decision blocks

// The roles of one attention: packed (an in_proj [3w, w] and its bias,
// PyTorch's MultiheadAttention) or one projection each (llama.cpp's
// conversion splits them).
enum AttentionRole : std::uint16_t {
  kQkv = 0,
  kQkvBias,
  kQ,
  kQBias,
  kK,
  kKBias,
  kV,
  kVBias,
  kOut,
  kOutBias,
  kAttentionRoles
};
void AttentionShapes(const Instance& in, std::uint16_t base, std::vector<RoleShape>& out) {
  const auto w = P(in, "width");
  if (in.params.Flag("packed")) {
    out.push_back(Role(base + kQkv, {w, 3 * w}));
    out.push_back(Role(base + kQkvBias, {3 * w}));
  } else {
    for (const auto r : {kQ, kK, kV}) out.push_back(Role(base + r, {w, w}));
    for (const auto r : {kQBias, kKBias, kVBias}) out.push_back(Role(base + r, {w}));
  }
  out.push_back(Role(base + kOut, {w, w}));
  out.push_back(Role(base + kOutBias, {w}));
}
// Rows [first, first + rows) of a [width, ...] matrix's ne1 (a packed
// projection's part).
ir::TensorId MatrixRows(ir::Builder& b, ir::TensorId m, std::uint64_t first, std::uint64_t rows) {
  const auto& desc = b.tensor(m);
  const auto shape = ir::ShapeOf({desc.ne(0), rows});
  auto strides = ir::NaturalStrides(desc.format);
  return b.View(m, shape, {strides[0], strides[1], strides[1] * rows, strides[1] * rows},
                first * strides[1]);
}
ir::TensorId VectorPart(ir::Builder& b, ir::TensorId v, std::uint64_t first, std::uint64_t n) {
  const auto wide = Wide(b, v);
  const auto shape = ir::ShapeOf({n});
  return b.View(wide, shape, ir::NaturalStrides(ir::Dense(format::Encoding::kF32, shape)),
                first * sizeof(float));
}
// MultiheadAttention of normalized queries [w, nq] over keys/values
// [w, nk], keys masked by `key_mask` (F32 [nk], 0 or -inf; invalid: none).
ir::TensorId Attend(SpatialFragment& f, std::uint16_t base, ir::TensorId query, std::uint64_t nq,
                    ir::TensorId keys, std::uint64_t nk, ir::TensorId key_mask) {
  auto& b = f.builder;
  const auto w = P(f.instance, "width");
  const auto heads = P(f.instance, "heads");
  const auto dim = w / heads;
  const auto weight = [&](std::uint16_t r) { return f.weights[base + r]; };
  ir::TensorId wq;
  ir::TensorId wk;
  ir::TensorId wv;
  ir::TensorId bq;
  ir::TensorId bk;
  ir::TensorId bv;
  if (f.instance.params.Flag("packed")) {
    wq = MatrixRows(b, weight(kQkv), 0, w);
    wk = MatrixRows(b, weight(kQkv), w, w);
    wv = MatrixRows(b, weight(kQkv), 2 * w, w);
    bq = VectorPart(b, weight(kQkvBias), 0, w);
    bk = VectorPart(b, weight(kQkvBias), w, w);
    bv = VectorPart(b, weight(kQkvBias), 2 * w, w);
  } else {
    wq = weight(kQ), wk = weight(kK), wv = weight(kV);
    bq = Wide(b, weight(kQBias)), bk = Wide(b, weight(kKBias)), bv = Wide(b, weight(kVBias));
  }
  const auto heads_of = [&](ir::TensorId x, std::uint64_t n) {
    return b.Cont(b.Permute(b.Reshape(x, ir::ShapeOf({dim, heads, n, 1})), {0, 2, 1, 3}));
  };
  const auto q = heads_of(b.Add(b.MatMul(wq, query), bq), nq);
  const auto k = heads_of(b.Add(b.MatMul(wk, keys), bk), nk);
  const auto v = heads_of(b.Add(b.MatMul(wv, keys), bv), nk);
  const auto mask = key_mask.valid()
                        ? b.Repeat(b.Reshape(key_mask, ir::ShapeOf({nk, 1})), ir::ShapeOf({nk, nq}))
                        : ir::TensorId{};
  const ir::AttnParams params{.scale =
                                  static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)))};
  const auto attended = b.Reshape(b.Attention(q, k, v, mask, {}, params), ir::ShapeOf({w, nq}));
  return Linear(b, attended, weight(kOut), weight(kOutBias));
}
std::expected<Vec, std::string> AttendReference(const SpatialRefIO& io, std::uint16_t base,
                                                std::span<const double> query,
                                                std::span<const double> keys,
                                                std::span<const double> mask) {
  const auto w = P(io.instance, "width");
  const auto heads = P(io.instance, "heads");
  Vec q;
  Vec k;
  Vec v;
  if (io.instance.params.Flag("packed")) {
    auto m = RoleValues(io, base + kQkv);
    auto bias = RoleValues(io, base + kQkvBias);
    if (!m || !bias) return Refuse("decision attention reference roles differ");
    q = LinearRef(query, w, w, m->subspan(0, w * w), bias->subspan(0, w));
    k = LinearRef(keys, w, w, m->subspan(w * w, w * w), bias->subspan(w, w));
    v = LinearRef(keys, w, w, m->subspan(2 * w * w, w * w), bias->subspan(2 * w, w));
  } else {
    auto mq = RoleValues(io, base + kQ);
    auto mk = RoleValues(io, base + kK);
    auto mv = RoleValues(io, base + kV);
    auto bq = RoleValues(io, base + kQBias);
    auto bk = RoleValues(io, base + kKBias);
    auto bv = RoleValues(io, base + kVBias);
    if (!mq || !mk || !mv || !bq || !bk || !bv)
      return Refuse("decision attention reference roles differ");
    q = LinearRef(query, w, w, *mq, *bq);
    k = LinearRef(keys, w, w, *mk, *bk);
    v = LinearRef(keys, w, w, *mv, *bv);
  }
  auto mo = RoleValues(io, base + kOut);
  auto bo = RoleValues(io, base + kOutBias);
  if (!mo || !bo) return Refuse("decision attention reference roles differ");
  return LinearRef(AttendRef(q, k, v, w, heads, mask), w, w, *mo, *bo);
}
bool HeadsDivide(const Instance& in) { return P(in, "width") % P(in, "heads") == 0; }

// ------------------------------------------------ decision.cross_block

// x [w, n] attends to memory [w, T] (keys masked by F32 [T]): PyTorch's
// EvidenceRoutingLayer (memory_norm: the memory normalized first) or a
// norm-first TransformerDecoderLayer's cross attention and feed-forward
// (no memory norm): x + attn(norm(x), mem), then + ffn(norm(x)).
constexpr std::array kCrossParams{Int("width"),
                                  Int("heads"),
                                  Int("feedforward"),
                                  Eps(),
                                  OptionalFlag("memory_norm", false),
                                  OptionalFlag("packed", true)};
enum CrossRole : std::uint16_t {
  kCrossAttention = 0,  // kAttentionRoles of them
  kQueryNorm = kAttentionRoles,
  kQueryNormBias = kAttentionRoles + 1,
  kMemoryNorm = kAttentionRoles + 2,
  kMemoryNormBias = kAttentionRoles + 3,
  kFfnNorm = kAttentionRoles + 4,
  kFfnNormBias = kAttentionRoles + 5,
  kUp = kAttentionRoles + 6,
  kUpBias = kAttentionRoles + 7,
  kDown = kAttentionRoles + 8,
  kDownBias = kAttentionRoles + 9,
  kCrossRoles = kAttentionRoles + 10
};
constexpr std::array<WeightRole, kCrossRoles> kCrossRoleTable{
    WeightRole{.name = "qkv"},
    WeightRole{.name = "qkv_bias", .encodings = kNormEncodings},
    WeightRole{.name = "q"},
    WeightRole{.name = "q_bias", .encodings = kNormEncodings},
    WeightRole{.name = "k"},
    WeightRole{.name = "k_bias", .encodings = kNormEncodings},
    WeightRole{.name = "v"},
    WeightRole{.name = "v_bias", .encodings = kNormEncodings},
    WeightRole{.name = "output"},
    WeightRole{.name = "output_bias", .encodings = kNormEncodings},
    WeightRole{.name = "query_norm", .encodings = kNormEncodings},
    WeightRole{.name = "query_norm_bias", .encodings = kNormEncodings},
    WeightRole{.name = "memory_norm", .encodings = kNormEncodings},
    WeightRole{.name = "memory_norm_bias", .encodings = kNormEncodings},
    WeightRole{.name = "ffn_norm", .encodings = kNormEncodings},
    WeightRole{.name = "ffn_norm_bias", .encodings = kNormEncodings},
    WeightRole{.name = "up"},
    WeightRole{.name = "up_bias", .encodings = kNormEncodings},
    WeightRole{.name = "down"},
    WeightRole{.name = "down_bias", .encodings = kNormEncodings},
};
std::expected<std::vector<RoleShape>, std::string> CrossShapes(const Instance& in) {
  if (!HeadsDivide(in)) return Refuse("decision.cross_block heads do not divide its width");
  const auto w = P(in, "width");
  const auto ff = P(in, "feedforward");
  std::vector<RoleShape> out;
  AttentionShapes(in, kCrossAttention, out);
  for (const auto r : {kQueryNorm, kQueryNormBias, kFfnNorm, kFfnNormBias, kDownBias})
    out.push_back(Role(r, {w}));
  if (in.params.Flag("memory_norm")) {
    out.push_back(Role(kMemoryNorm, {w}));
    out.push_back(Role(kMemoryNormBias, {w}));
  }
  out.push_back(Role(kUp, {w, ff}));
  out.push_back(Role(kUpBias, {ff}));
  out.push_back(Role(kDown, {ff, w}));
  return out;
}
std::expected<Shape4, std::string> CrossShape(const Instance& in, Shape4 x,
                                              std::optional<Shape4> memory,
                                              std::optional<Shape4> mask) {
  const auto w = P(in, "width");
  if (!Rows(x) || x.width != w || !memory || !Rows(*memory) || memory->width != w || !mask ||
      *mask != Shape4{memory->height, 1, 1, 1})
    return Refuse("decision.cross_block reads rows, memory [w, T] and its key mask [T]");
  return x;
}
ir::TensorId FeedForward(SpatialFragment& f, ir::TensorId x, std::uint16_t norm, std::uint16_t up,
                         std::uint16_t down) {
  auto& b = f.builder;
  const float eps = F32(f.instance.params.Real("eps"));
  const auto h = Affine(b, x, f.weights[norm], f.weights[norm + 1], eps);
  const auto hidden =
      b.Unary(Linear(b, h, f.weights[up], f.weights[up + 1]), ir::UnaryFn::kGeluErf);
  return b.Add(x, Linear(b, hidden, f.weights[down], f.weights[down + 1]));
}
std::expected<SpatialValue, std::string> CrossEmit(SpatialFragment& f) {
  if (!f.auxiliary || !f.carry || f.weights.size() != kCrossRoles)
    return Refuse("decision.cross_block operands differ");
  auto out = CrossShape(f.instance, f.shape, f.auxiliary->shape, f.carry->shape);
  if (!out) return std::unexpected(out.error());
  auto& b = f.builder;
  const float eps = F32(f.instance.params.Real("eps"));
  const auto n = f.shape.height;
  const auto t = f.auxiliary->shape.height;
  const auto query = Affine(b, f.input, f.weights[kQueryNorm], f.weights[kQueryNormBias], eps);
  const auto memory =
      f.instance.params.Flag("memory_norm")
          ? Affine(b, f.auxiliary->tensor, f.weights[kMemoryNorm], f.weights[kMemoryNormBias], eps)
          : f.auxiliary->tensor;
  const auto attended = Attend(f, kCrossAttention, query, n, memory, t, f.carry->tensor);
  const auto x = b.Add(f.input, attended);
  return SpatialValue{FeedForward(f, x, kFfnNorm, kUp, kDown), *out};
}
std::expected<Vec, std::string> FeedForwardReference(const SpatialRefIO& io, Vec x,
                                                     std::uint16_t norm, std::uint16_t up,
                                                     std::uint16_t down) {
  const auto w = P(io.instance, "width");
  const auto ff = P(io.instance, "feedforward");
  auto g = RoleValues(io, norm);
  auto gb = RoleValues(io, norm + 1);
  auto mu = RoleValues(io, up);
  auto bu = RoleValues(io, up + 1);
  auto md = RoleValues(io, down);
  auto bd = RoleValues(io, down + 1);
  if (!g || !gb || !mu || !bu || !md || !bd) return Refuse("decision feed-forward roles differ");
  auto h =
      LinearRef(LayerRowsRef(x, w, *g, *gb, F32(io.instance.params.Real("eps"))), w, ff, *mu, *bu);
  for (auto& v : h) v = Gelu(v);
  const auto y = LinearRef(h, ff, w, *md, *bd);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] += y[i];
  return x;
}
std::expected<void, std::string> CrossReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  if (!out) return std::unexpected(out.error());
  const auto w = P(io.instance, "width");
  const double eps = F32(io.instance.params.Real("eps"));
  auto g = RoleValues(io, kQueryNorm);
  auto gb = RoleValues(io, kQueryNormBias);
  if (!g || !gb) return Refuse("decision.cross_block reference roles differ");
  const auto query = LayerRowsRef(io.input, w, *g, *gb, eps);
  Vec memory(io.auxiliary.begin(), io.auxiliary.end());
  if (io.instance.params.Flag("memory_norm")) {
    auto m = RoleValues(io, kMemoryNorm);
    auto mb = RoleValues(io, kMemoryNormBias);
    if (!m || !mb) return Refuse("decision.cross_block reference roles differ");
    memory = LayerRowsRef(memory, w, *m, *mb, eps);
  }
  auto attended = AttendReference(io, kCrossAttention, query, memory, io.carry);
  if (!attended) return std::unexpected(attended.error());
  Vec x(io.input.begin(), io.input.end());
  for (std::size_t i = 0; i < x.size(); ++i) x[i] += (*attended)[i];
  auto y = FeedForwardReference(io, std::move(x), kFfnNorm, kUp, kDown);
  if (!y) return std::unexpected(y.error());
  io.output = std::move(*y);
  return {};
}
const SpatialOps kCross{.infer_shape = NoTwo,
                        .emit = CrossEmit,
                        .reference = CrossReference,
                        .max_nodes = 64,
                        .needs_carry = true,
                        .infer_three = CrossShape};

// ------------------------------------------------- decision.self_block

// x [w, n] + self-attention of norm(x) over itself, keys masked by F32 [n]
// (a norm-first TransformerDecoderLayer's first block).
constexpr std::array kSelfParams{Int("width"), Int("heads"), Eps(), OptionalFlag("packed", true)};
enum SelfRole : std::uint16_t {
  kSelfAttention = 0,
  kNorm = kAttentionRoles,
  kNormBias = kAttentionRoles + 1,
  kSelfRoles = kAttentionRoles + 2
};
constexpr std::array<WeightRole, kSelfRoles> kSelfRoleTable{
    WeightRole{.name = "qkv"},
    WeightRole{.name = "qkv_bias", .encodings = kNormEncodings},
    WeightRole{.name = "q"},
    WeightRole{.name = "q_bias", .encodings = kNormEncodings},
    WeightRole{.name = "k"},
    WeightRole{.name = "k_bias", .encodings = kNormEncodings},
    WeightRole{.name = "v"},
    WeightRole{.name = "v_bias", .encodings = kNormEncodings},
    WeightRole{.name = "output"},
    WeightRole{.name = "output_bias", .encodings = kNormEncodings},
    WeightRole{.name = "norm", .encodings = kNormEncodings},
    WeightRole{.name = "norm_bias", .encodings = kNormEncodings},
};
std::expected<std::vector<RoleShape>, std::string> SelfShapes(const Instance& in) {
  if (!HeadsDivide(in)) return Refuse("decision.self_block heads do not divide its width");
  std::vector<RoleShape> out;
  AttentionShapes(in, kSelfAttention, out);
  out.push_back(Role(kNorm, {P(in, "width")}));
  out.push_back(Role(kNormBias, {P(in, "width")}));
  return out;
}
std::expected<Shape4, std::string> SelfShape(const Instance& in, Shape4 x,
                                             std::optional<Shape4> aux,
                                             std::optional<Shape4> mask) {
  if (aux || !Rows(x) || x.width != P(in, "width") || !mask || *mask != Shape4{x.height, 1, 1, 1})
    return Refuse("decision.self_block reads rows [w, n] and their key mask [n]");
  return x;
}
std::expected<SpatialValue, std::string> SelfEmit(SpatialFragment& f) {
  if (f.auxiliary || !f.carry || f.weights.size() != kSelfRoles)
    return Refuse("decision.self_block operands differ");
  auto out = SelfShape(f.instance, f.shape, std::nullopt, f.carry->shape);
  if (!out) return std::unexpected(out.error());
  auto& b = f.builder;
  const auto n = f.shape.height;
  const auto x = Affine(b, f.input, f.weights[kNorm], f.weights[kNormBias],
                        F32(f.instance.params.Real("eps")));
  return SpatialValue{b.Add(f.input, Attend(f, kSelfAttention, x, n, x, n, f.carry->tensor)), *out};
}
std::expected<void, std::string> SelfReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto g = RoleValues(io, kNorm);
  auto gb = RoleValues(io, kNormBias);
  if (!out || !g || !gb) return Refuse("decision.self_block reference differs");
  const auto x =
      LayerRowsRef(io.input, P(io.instance, "width"), *g, *gb, F32(io.instance.params.Real("eps")));
  auto attended = AttendReference(io, kSelfAttention, x, x, io.carry);
  if (!attended) return std::unexpected(attended.error());
  io.output.assign(io.input.begin(), io.input.end());
  for (std::size_t i = 0; i < io.output.size(); ++i) io.output[i] += (*attended)[i];
  return {};
}
const SpatialOps kSelf{.infer_shape = NoTwo,
                       .emit = SelfEmit,
                       .reference = SelfReference,
                       .max_nodes = 40,
                       .needs_carry = true,
                       .infer_three = SelfShape};

// ---------------------------------------------------- decision.summary

// routed options [w, O], pooled [hidden, Q + O + 1] and each field's
// options (an additive F32 mask [O, Q]) -> the fields before the decoder
// [w, Q]: each question's projected mean, the normalized softmax-weighted
// summary of its options (scored by that projection over sqrt(w)) and the
// last row's global projection.
constexpr std::array kSummaryParams{Int("hidden"), Int("width"), Eps()};
constexpr std::array kSummaryRoles{
    WeightRole{.name = "global"}, WeightRole{.name = "norm", .encodings = kNormEncodings},
    WeightRole{.name = "norm_bias", .encodings = kNormEncodings}, WeightRole{.name = "question"}};
std::expected<std::vector<RoleShape>, std::string> SummaryShapes(const Instance& in) {
  const auto h = P(in, "hidden");
  const auto w = P(in, "width");
  return std::vector{Role(0, {h, w}), Role(1, {w}), Role(2, {w}), Role(3, {h, w})};
}
std::expected<Shape4, std::string> SummaryShape(const Instance& in, Shape4 routed,
                                                std::optional<Shape4> pooled,
                                                std::optional<Shape4> mask) {
  if (!Rows(routed) || routed.width != P(in, "width") || !pooled || !Rows(*pooled) ||
      pooled->width != P(in, "hidden") || !mask || !Rows(*mask) || mask->width != routed.height ||
      QuestionsOf(pooled->height, routed.height) != mask->height)
    return Refuse("decision.summary reads options, pooled rows and the field-option mask");
  return Shape4{routed.width, mask->height, 1, 1};
}
std::expected<SpatialValue, std::string> SummaryEmit(SpatialFragment& f) {
  if (!f.auxiliary || !f.carry || f.weights.size() != 4)
    return Refuse("decision.summary operands differ");
  auto out = SummaryShape(f.instance, f.shape, f.auxiliary->shape, f.carry->shape);
  if (!out) return std::unexpected(out.error());
  auto& b = f.builder;
  const auto h = P(f.instance, "hidden");
  const auto w = P(f.instance, "width");
  const auto o = f.shape.height;
  const auto q = f.carry->shape.height;
  const auto base = Linear(b, b.Cont(Columns(b, f.auxiliary->tensor, h, 0, q)), f.weights[3]);
  // scores[o, q] = option o · field q, softmax over each field's options.
  const auto scores = b.MatMul(f.input, base);
  const auto weights =
      b.SoftMax(scores, f.carry->tensor, {},
                {.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(w)))});
  const auto summary = Pooled(b, f.input, weights);
  const auto normalized =
      Affine(b, summary, f.weights[1], f.weights[2], F32(f.instance.params.Real("eps")));
  const auto global = Linear(b, b.Cont(Columns(b, f.auxiliary->tensor, h, q + o, 1)), f.weights[0]);
  return SpatialValue{b.Add(b.Add(base, normalized), global), *out};
}
std::expected<void, std::string> SummaryReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto gw = RoleValues(io, 0);
  auto g = RoleValues(io, 1);
  auto gb = RoleValues(io, 2);
  auto qw = RoleValues(io, 3);
  if (!out || !io.carry_shape || !gw || !g || !gb || !qw) {
    return Refuse("decision.summary reference differs");
  }
  const auto h = P(io.instance, "hidden");
  const auto w = P(io.instance, "width");
  const auto o = io.shape.height;
  const auto q = io.carry_shape->height;
  const auto pooled = std::span(io.auxiliary);
  const auto base = LinearRef(pooled.subspan(0, h * q), h, w, *qw);
  const auto global = LinearRef(pooled.subspan(h * (q + o), h), h, w, *gw);
  const double scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(w)));
  Vec summary(w * q, 0.0);
  Vec weight(o);
  for (std::uint64_t field = 0; field < q; ++field) {
    double best = -static_cast<double>(INFINITY);
    for (std::uint64_t opt = 0; opt < o; ++opt) {
      double dot = 0;
      for (std::uint64_t i = 0; i < w; ++i) dot += io.input[(opt * w) + i] * base[(field * w) + i];
      weight[opt] = (dot * scale) + io.carry[(field * o) + opt];
      best = std::max(best, weight[opt]);
    }
    double sum = 0;
    for (auto& v : weight) sum += v = std::exp(v - best);
    for (std::uint64_t opt = 0; opt < o; ++opt)
      for (std::uint64_t i = 0; i < w; ++i)
        summary[(field * w) + i] += weight[opt] / sum * io.input[(opt * w) + i];
  }
  const auto normalized = LayerRowsRef(summary, w, *g, *gb, F32(io.instance.params.Real("eps")));
  io.output.resize(w * q);
  for (std::uint64_t field = 0; field < q; ++field)
    for (std::uint64_t i = 0; i < w; ++i)
      io.output[(field * w) + i] = base[(field * w) + i] + normalized[(field * w) + i] + global[i];
  return {};
}
const SpatialOps kSummary{.infer_shape = NoTwo,
                          .emit = SummaryEmit,
                          .reference = SummaryReference,
                          .max_nodes = 24,
                          .needs_carry = true,
                          .infer_three = SummaryShape};

constexpr double kMaxLogScale = 4.605170185988092;  // ln 100 (upstream's clamp)
// A head scalar: upstream's raw parameter ([], transformed here), or
// llama.cpp's folded one (element `index` of its decision.scales, the
// transform already applied by its converter).
constexpr ParamSpec kFolded = OptionalFlag("folded", false);
constexpr ParamSpec kIndex{.name = "index",
                           .type = ParamType::kInt,
                           .required = false,
                           .least = 0,
                           .most = 2,
                           .fallback = 0};
RoleShape ScalarRole(const Instance& in, std::uint16_t role) {
  return in.params.Flag("folded") ? Role(role, {3}) : Scalar(role);
}
ir::TensorId Element(ir::Builder& b, ir::TensorId v, std::uint64_t index) {
  return VectorPart(b, v, index, 1);
}
ir::TensorId LogitScale(SpatialFragment& f, ir::TensorId scale) {
  auto& b = f.builder;
  if (f.instance.params.Flag("folded"))
    return Element(b, scale, static_cast<std::uint64_t>(f.instance.params.Int("index")));
  return b.Unary(b.Clamp(Wide(b, scale), -3.0e38F, static_cast<float>(kMaxLogScale)),
                 ir::UnaryFn::kExp);
}
double ScalarRef(const SpatialRefIO& io, std::span<const float> v, bool gate) {
  if (io.instance.params.Flag("folded"))
    return v[static_cast<std::size_t>(io.instance.params.Int("index"))];
  return gate ? 1.0 / (1.0 + std::exp(-static_cast<double>(v[0])))
              : std::exp(std::min<double>(v[0], kMaxLogScale));
}

// ------------------------------------------------------ decision.prior

// lexical [hidden, O], pooled [hidden, Q + O + 1], each option's question
// (I32 [O]) -> [1, O]: exp(min(scale, ln 100)) times the cosine of each
// option's mean output-head row with its question's mean plus the last row.
constexpr std::array kPriorParams{Int("hidden"), kFolded, kIndex};
constexpr std::array kPriorRoles{WeightRole{.name = "scale", .encodings = kNormEncodings}};
std::expected<std::vector<RoleShape>, std::string> PriorShapes(const Instance& in) {
  return std::vector{ScalarRole(in, 0)};
}
std::expected<Shape4, std::string> PriorShape(const Instance& in, Shape4 lexical,
                                              std::optional<Shape4> pooled,
                                              std::optional<Shape4> question) {
  const auto h = P(in, "hidden");
  if (!Rows(lexical) || lexical.width != h || !pooled || !Rows(*pooled) || pooled->width != h ||
      !QuestionsOf(pooled->height, lexical.height) || !question ||
      *question != Shape4{lexical.height, 1, 1, 1})
    return Refuse("decision.prior reads lexical rows, pooled rows and each option's question");
  return Shape4{1, lexical.height, 1, 1};
}
std::expected<SpatialValue, std::string> PriorEmit(SpatialFragment& f) {
  if (!f.auxiliary || !f.carry || f.weights.size() != 1) return Refuse("decision.prior operands");
  auto out = PriorShape(f.instance, f.shape, f.auxiliary->shape, f.carry->shape);
  if (!out) return std::unexpected(out.error());
  auto& b = f.builder;
  const auto h = P(f.instance, "hidden");
  const auto o = f.shape.height;
  const auto q_opt = QuestionsOf(f.auxiliary->shape.height, o);
  if (!q_opt) return Refuse("decision.prior questions differ");
  const auto q = *q_opt;
  const auto questions = Columns(b, f.auxiliary->tensor, h, 0, q);
  const auto global = Columns(b, f.auxiliary->tensor, h, q + o, 1);
  const auto anchors = b.L2Norm(b.Add(b.Cont(questions), b.Cont(global)), 1e-12F);
  const auto anchor = b.GetRows(anchors, f.carry->tensor);
  const auto lexical = b.L2Norm(f.input, 1e-12F);
  const auto dots = b.SumRows(b.Mul(lexical, anchor));
  return SpatialValue{b.Mul(dots, LogitScale(f, f.weights[0])), *out};
}
std::expected<void, std::string> PriorReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto scale = RoleValues(io, 0);
  if (!out || !io.auxiliary_shape || !scale || scale->empty()) {
    return Refuse("decision.prior reference differs");
  }
  const auto h = P(io.instance, "hidden");
  const auto o = io.shape.height;
  const auto q_opt = QuestionsOf(io.auxiliary_shape->height, o);
  if (!q_opt) return Refuse("decision.prior questions differ");
  const auto q = *q_opt;
  auto ids = Ids(io.carry, q);
  if (!ids) return std::unexpected(ids.error());
  Vec anchors(h * q);
  for (std::uint64_t field = 0; field < q; ++field)
    for (std::uint64_t i = 0; i < h; ++i)
      anchors[(field * h) + i] = io.auxiliary[(field * h) + i] + io.auxiliary[((q + o) * h) + i];
  anchors = L2Columns(anchors, h, 1e-12);
  const auto lexical = L2Columns(io.input, h, 1e-12);
  const double factor = ScalarRef(io, *scale, false);
  io.output.resize(o);
  for (std::uint64_t opt = 0; opt < o; ++opt) {
    double dot = 0;
    for (std::uint64_t i = 0; i < h; ++i)
      dot += lexical[(opt * h) + i] * anchors[(static_cast<std::uint64_t>((*ids)[opt]) * h) + i];
    io.output[opt] = factor * dot;
  }
  return {};
}
const SpatialOps kPrior{.infer_shape = NoTwo,
                        .emit = PriorEmit,
                        .reference = PriorReference,
                        .max_nodes = 16,
                        .needs_carry = true,
                        .infer_three = PriorShape,
                        .carry_encoding = format::Encoding::kI32};

// ------------------------------------------------------ decision.score

// fields [w, Q], routed options [w, O], each option's question (I32 [O])
// -> [1, O]: exp(min(scale, ln 100)) times the cosine of each normalized
// option with its normalized field, plus the residual scorer over
// [field, option, field·option, |field − option|].
constexpr std::array kScoreParams{Int("width"), Eps(), kFolded, kIndex};
constexpr std::array kScoreRoles{
    WeightRole{.name = "field_norm", .encodings = kNormEncodings},
    WeightRole{.name = "field_norm_bias", .encodings = kNormEncodings},
    WeightRole{.name = "option_norm", .encodings = kNormEncodings},
    WeightRole{.name = "option_norm_bias", .encodings = kNormEncodings},
    WeightRole{.name = "scale", .encodings = kNormEncodings},
    WeightRole{.name = "scorer"},
    WeightRole{.name = "scorer_bias", .encodings = kNormEncodings},
    WeightRole{.name = "scorer_out"},
    WeightRole{.name = "scorer_out_bias", .encodings = kNormEncodings}};
std::expected<std::vector<RoleShape>, std::string> ScoreShapes(const Instance& in) {
  const auto w = P(in, "width");
  return std::vector{Role(0, {w}), Role(1, {w}),      Role(2, {w}),
                     Role(3, {w}), ScalarRole(in, 4), Role(5, {4 * w, w}),
                     Role(6, {w}), Role(7, {w, 1}),   Role(8, {1})};
}
std::expected<Shape4, std::string> ScoreShape(const Instance& in, Shape4 fields,
                                              std::optional<Shape4> routed,
                                              std::optional<Shape4> question) {
  const auto w = P(in, "width");
  if (!Rows(fields) || fields.width != w || !routed || !Rows(*routed) || routed->width != w ||
      !question || *question != Shape4{routed->height, 1, 1, 1})
    return Refuse("decision.score reads fields, options and each option's question");
  return Shape4{1, routed->height, 1, 1};
}
std::expected<SpatialValue, std::string> ScoreEmit(SpatialFragment& f) {
  if (!f.auxiliary || !f.carry || f.weights.size() != 9) return Refuse("decision.score operands");
  auto out = ScoreShape(f.instance, f.shape, f.auxiliary->shape, f.carry->shape);
  if (!out) return std::unexpected(out.error());
  auto& b = f.builder;
  const float eps = F32(f.instance.params.Real("eps"));
  const auto fields = Affine(b, f.input, f.weights[0], f.weights[1], eps);
  const auto field = b.GetRows(fields, f.carry->tensor);
  const auto option = Affine(b, f.auxiliary->tensor, f.weights[2], f.weights[3], eps);
  const auto cosine = b.SumRows(b.Mul(b.L2Norm(field, 1e-8F), b.L2Norm(option, 1e-8F)));
  const auto features = b.Concat(
      b.Concat(field, option, 0),
      b.Concat(b.Mul(field, option), b.Unary(b.Sub(field, option), ir::UnaryFn::kAbs), 0), 0);
  const auto hidden =
      b.Unary(Linear(b, features, f.weights[5], f.weights[6]), ir::UnaryFn::kGeluErf);
  const auto residual = Linear(b, hidden, f.weights[7], f.weights[8]);
  return SpatialValue{b.Add(b.Mul(cosine, LogitScale(f, f.weights[4])), residual), *out};
}
std::expected<void, std::string> ScoreReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  std::array<std::span<const float>, 9> r{};
  for (std::size_t i = 0; i < r.size(); ++i) {
    auto v = RoleValues(io, static_cast<std::uint16_t>(i));
    if (!v) return std::unexpected(v.error());
    r[i] = *v;
  }
  if (!out || !io.auxiliary_shape || r[4].empty()) {
    return Refuse("decision.score reference differs");
  }
  const auto w = P(io.instance, "width");
  const double eps = F32(io.instance.params.Real("eps"));
  const auto o = io.auxiliary_shape->height;
  auto ids = Ids(io.carry, io.shape.height);
  if (!ids) return std::unexpected(ids.error());
  const auto field = Gather(LayerRowsRef(io.input, w, r[0], r[1], eps), w, *ids);
  const auto option = LayerRowsRef(io.auxiliary, w, r[2], r[3], eps);
  const auto fn = L2Columns(field, w, 1e-8);
  const auto on = L2Columns(option, w, 1e-8);
  Vec features(4 * w * o);
  for (std::uint64_t c = 0; c < o; ++c)
    for (std::uint64_t i = 0; i < w; ++i) {
      const double a = field[(c * w) + i];
      const double b2 = option[(c * w) + i];
      features[(c * 4 * w) + i] = a;
      features[(c * 4 * w) + w + i] = b2;
      features[(c * 4 * w) + (2 * w) + i] = a * b2;
      features[(c * 4 * w) + (3 * w) + i] = std::abs(a - b2);
    }
  auto hidden = LinearRef(features, 4 * w, w, r[5], r[6]);
  for (auto& v : hidden) v = Gelu(v);
  const auto residual = LinearRef(hidden, w, 1, r[7], r[8]);
  const double factor = ScalarRef(io, r[4], false);
  io.output.resize(o);
  for (std::uint64_t c = 0; c < o; ++c) {
    double cosine = 0;
    for (std::uint64_t i = 0; i < w; ++i) cosine += fn[(c * w) + i] * on[(c * w) + i];
    io.output[c] = (factor * cosine) + residual[c];
  }
  return {};
}
const SpatialOps kScore{.infer_shape = NoTwo,
                        .emit = ScoreEmit,
                        .reference = ScoreReference,
                        .max_nodes = 40,
                        .needs_carry = true,
                        .infer_three = ScoreShape,
                        .carry_encoding = format::Encoding::kI32};

// ----------------------------------------------------- decision.logits

// joint [1, O] and prior [1, O] -> prior + sigmoid(gate) · joint.
constexpr std::array kLogitRoles{WeightRole{.name = "gate", .encodings = kNormEncodings}};
constexpr std::array kLogitParams{kFolded, kIndex};
std::expected<std::vector<RoleShape>, std::string> LogitShapes(const Instance& in) {
  return std::vector{ScalarRole(in, 0)};
}
std::expected<Shape4, std::string> LogitShape(const Instance& /*in*/, Shape4 joint,
                                              std::optional<Shape4> prior) {
  if (!Rows(joint) || joint.width != 1 || !prior || *prior != joint)
    return Refuse("decision.logits reads joint and prior logits [1, O]");
  return joint;
}
std::expected<SpatialValue, std::string> LogitEmit(SpatialFragment& f) {
  if (!f.auxiliary || f.weights.size() != 1) return Refuse("decision.logits operands differ");
  auto out = LogitShape(f.instance, f.shape, f.auxiliary->shape);
  if (!out) return std::unexpected(out.error());
  auto& b = f.builder;
  const auto gate =
      f.instance.params.Flag("folded")
          ? Element(b, f.weights[0], static_cast<std::uint64_t>(f.instance.params.Int("index")))
          : b.Unary(Wide(b, f.weights[0]), ir::UnaryFn::kSigmoid);
  return SpatialValue{b.Add(f.auxiliary->tensor, b.Mul(f.input, gate)), *out};
}
std::expected<void, std::string> LogitReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  auto gate = RoleValues(io, 0);
  if (!out || !gate || gate->empty()) return Refuse("decision.logits reference differs");
  const double g = ScalarRef(io, *gate, true);
  io.output.resize(io.input.size());
  for (std::size_t i = 0; i < io.input.size(); ++i)
    io.output[i] = io.auxiliary[i] + (g * io.input[i]);
  return {};
}
const SpatialOps kLogits{
    .infer_shape = LogitShape, .emit = LogitEmit, .reference = LogitReference, .max_nodes = 6};

}  // namespace

const ComponentDef& NormLayer() {
  static const ComponentDef d{.kind = "norm.layer",
                              .params = kNormParams,
                              .roles = kNormRoles,
                              .shapes = NormShapes,
                              .spatial = &kNormOps};
  return d;
}
const ComponentDef& LinearRows() {
  static const ComponentDef d{.kind = "linear.rows",
                              .params = kLinearParams,
                              .roles = kLinearRoles,
                              .shapes = LinearShapes,
                              .spatial = &kLinear};
  return d;
}
const ComponentDef& PoolMatrix() {
  static const ComponentDef d{.kind = "pool.matrix", .shapes = NoRoles, .spatial = &kPool};
  return d;
}
const ComponentDef& LookupRows() {
  static const ComponentDef d{
      .kind = "lookup.rows",
      .params = kLookupRowParams,
      .roles = kBorrowableRoles,
      .shapes = [](const Instance& in) -> std::expected<std::vector<RoleShape>, std::string> {
        return std::vector{Role(0, {P(in, "width"), P(in, "rows")})};
      },
      .spatial = &kLookup};
  return d;
}
const ComponentDef& LookupAdd() {
  static const ComponentDef d{.kind = "lookup.add",
                              .params = kLookupParams,
                              .roles = kLookupRoles,
                              .shapes = LookupShapes,
                              .spatial = &kLookupAdd};
  return d;
}
const ComponentDef& DecisionOptionQuery() {
  static const ComponentDef d{.kind = "decision.option_query",
                              .params = kQueryParams,
                              .roles = kQueryRoles,
                              .shapes = QueryShapes,
                              .spatial = &kQuery};
  return d;
}
const ComponentDef& DecisionCrossBlock() {
  static const ComponentDef d{.kind = "decision.cross_block",
                              .params = kCrossParams,
                              .roles = kCrossRoleTable,
                              .shapes = CrossShapes,
                              .spatial = &kCross};
  return d;
}
const ComponentDef& DecisionSelfBlock() {
  static const ComponentDef d{.kind = "decision.self_block",
                              .params = kSelfParams,
                              .roles = kSelfRoleTable,
                              .shapes = SelfShapes,
                              .spatial = &kSelf};
  return d;
}
const ComponentDef& DecisionSummary() {
  static const ComponentDef d{.kind = "decision.summary",
                              .params = kSummaryParams,
                              .roles = kSummaryRoles,
                              .shapes = SummaryShapes,
                              .spatial = &kSummary};
  return d;
}
const ComponentDef& DecisionPrior() {
  static const ComponentDef d{.kind = "decision.prior",
                              .params = kPriorParams,
                              .roles = kPriorRoles,
                              .shapes = PriorShapes,
                              .spatial = &kPrior};
  return d;
}
const ComponentDef& DecisionScore() {
  static const ComponentDef d{.kind = "decision.score",
                              .params = kScoreParams,
                              .roles = kScoreRoles,
                              .shapes = ScoreShapes,
                              .spatial = &kScore};
  return d;
}
const ComponentDef& DecisionLogits() {
  static const ComponentDef d{.kind = "decision.logits",
                              .params = kLogitParams,
                              .roles = kLogitRoles,
                              .shapes = LogitShapes,
                              .spatial = &kLogits};
  return d;
}

}  // namespace llmp::components::defs

namespace llmp::components {
namespace {
using spec::DecisionPort;
SpatialShape PortShape(DecisionPort port, const DecisionGeometry& g) {
  const std::uint64_t t = g.rows;
  const std::uint64_t q = g.questions;
  const std::uint64_t o = g.options;
  const std::uint64_t l = g.tokens;
  switch (port) {
    case DecisionPort::kPool:
      return {t, q + o + 1, 1, 1};
    case DecisionPort::kLexicalIds:
      return {l, 1, 1, 1};
    case DecisionPort::kLexicalPool:
      return {l, o, 1, 1};
    case DecisionPort::kOptionField:
      return {o, 1, 1, 1};
    case DecisionPort::kFieldType:
      return {q, 1, 1, 1};
    case DecisionPort::kRowMask:
      return {t, 1, 1, 1};
    case DecisionPort::kFieldMask:
      return {q, 1, 1, 1};
    case DecisionPort::kSummaryMask:
      return {o, q, 1, 1};
    case DecisionPort::kCount:
      break;
  }
  return {};
}
format::Encoding PortEncoding(DecisionPort port) {
  return port == DecisionPort::kLexicalIds || port == DecisionPort::kOptionField ||
                 port == DecisionPort::kFieldType
             ? format::Encoding::kI32
             : format::Encoding::kF32;
}
template <class T>
std::vector<std::byte> Bytes(const std::vector<T>& values) {
  std::vector<std::byte> out(values.size() * sizeof(T));
  if (!out.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}
}  // namespace

std::expected<DecisionGeometry, std::string> DecisionNeeds(
    std::uint32_t prompt_rows, std::span<const DecisionQuestion> questions) {
  DecisionGeometry need{.rows = prompt_rows};
  const auto within = [&](std::pair<std::uint32_t, std::uint32_t> span) {
    return span.first < span.second && span.second <= prompt_rows;
  };
  if (prompt_rows == 0 || questions.empty())
    return std::unexpected("a decision record needs rows and questions");
  std::uint64_t options = 0;
  std::uint64_t tokens = 0;
  for (const auto& q : questions) {
    if (q.type > 2 || !within(q.span) || q.options.empty())
      return std::unexpected("a decision question's type, span or options are invalid");
    for (const auto& span : q.options) {
      if (!within(span)) return std::unexpected("a decision option's span is invalid");
      options += 1;
      tokens += span.second - span.first;
    }
  }
  if (questions.size() > UINT32_MAX || options > UINT32_MAX || tokens > UINT32_MAX)
    return std::unexpected("a decision record's counts exceed their range");
  need.questions = static_cast<std::uint32_t>(questions.size());
  need.options = static_cast<std::uint32_t>(options);
  need.tokens = static_cast<std::uint32_t>(tokens);
  return need;
}

std::vector<SpatialInput> DecisionPortShapes(const DecisionGeometry& geometry, std::uint8_t owner) {
  std::vector<SpatialInput> out;
  for (std::uint16_t p = 0; p < static_cast<std::uint16_t>(DecisionPort::kCount); ++p) {
    const auto port = static_cast<DecisionPort>(p);
    out.push_back({.owner = owner,
                   .slot = p,
                   .shape = PortShape(port, geometry),
                   .encoding = PortEncoding(port)});
  }
  return out;
}

std::expected<std::uint64_t, std::string> DecisionInputBytes(const DecisionGeometry& g) {
  const std::uint64_t t = g.rows;
  const std::uint64_t q = g.questions;
  const std::uint64_t o = g.options;
  const std::uint64_t l = g.tokens;
  std::uint64_t s = 0;
  if (__builtin_add_overflow(q, o, &s) || __builtin_add_overflow(s, std::uint64_t{1}, &s))
    return std::unexpected("decision pool geometry overflows");
  std::uint64_t total = 0;
  const auto add_mul = [&](std::uint64_t a, std::uint64_t b, std::uint64_t elem) -> bool {
    std::uint64_t prod = 0;
    std::uint64_t bytes = 0;
    if (__builtin_mul_overflow(a, b, &prod) || __builtin_mul_overflow(prod, elem, &bytes) ||
        __builtin_add_overflow(total, bytes, &total))
      return false;
    return true;
  };
  if (!add_mul(t, s, sizeof(float)) || !add_mul(l, o, sizeof(float)) ||
      !add_mul(t, 1, sizeof(float)) || !add_mul(q, 1, sizeof(float)) ||
      !add_mul(o, q, sizeof(float)) || !add_mul(l, 1, sizeof(std::int32_t)) ||
      !add_mul(o, 1, sizeof(std::int32_t)) || !add_mul(q, 1, sizeof(std::int32_t)))
    return std::unexpected("decision pool byte size overflows");
  return total;
}

std::expected<DecisionInputs, std::string> MakeDecisionInputs(
    std::span<const std::int32_t> prompt, std::span<const DecisionQuestion> questions,
    const DecisionGeometry& g, std::uint8_t owner) {
  auto need = DecisionNeeds(static_cast<std::uint32_t>(prompt.size()), questions);
  if (!need) return std::unexpected(need.error());
  if (prompt.size() > UINT32_MAX || !g.Holds(*need))
    return std::unexpected("a decision geometry smaller than its record");
  if (auto bytes = DecisionInputBytes(g); !bytes) return std::unexpected(bytes.error());
  const std::uint64_t t = g.rows;
  const std::uint64_t q = g.questions;
  const std::uint64_t o = g.options;
  const std::uint64_t l = g.tokens;
  const std::uint64_t s = q + o + 1;
  constexpr float kHidden = -std::numeric_limits<float>::infinity();
  std::vector<float> pool(t * s, 0.0F);
  std::vector<float> lexical_pool(l * o, 0.0F);
  std::vector<float> row_mask(t, kHidden);
  std::vector<float> field_mask(q, kHidden);
  std::vector<float> summary(o * q, kHidden);
  std::vector<std::int32_t> ids(l, 0);
  std::vector<std::int32_t> option_field(o, 0);
  std::vector<std::int32_t> types(q, 0);
  const auto mean = [&](std::uint64_t column, std::pair<std::uint32_t, std::uint32_t> span) {
    const float weight = 1.0F / static_cast<float>(span.second - span.first);
    for (auto r = span.first; r < span.second; ++r) pool[(column * t) + r] = weight;
  };
  std::uint64_t option = 0;
  std::uint64_t token = 0;
  for (std::uint64_t field = 0; field < questions.size(); ++field) {
    const auto& question = questions[field];
    mean(field, question.span);
    types[field] = question.type;
    field_mask[field] = 0.0F;
    for (const auto& span : question.options) {
      mean(q + option, span);
      option_field[option] = static_cast<std::int32_t>(field);
      summary[(field * o) + option] = 0.0F;
      const float weight = 1.0F / static_cast<float>(span.second - span.first);
      for (auto r = span.first; r < span.second; ++r, ++token) {
        ids[token] = prompt[r];
        lexical_pool[(option * l) + token] = weight;
      }
      ++option;
    }
  }
  // A padding field reads the first option (any finite summary; nothing of
  // the record reads it).
  for (std::uint64_t field = questions.size(); field < q; ++field) summary[field * o] = 0.0F;
  pool[((s - 1) * t) + (prompt.size() - 1)] = 1.0F;
  for (std::uint64_t r = 0; r < prompt.size(); ++r) row_mask[r] = 0.0F;
  DecisionInputs out;
  out.ports = DecisionPortShapes(g, owner);
  out.bytes = {Bytes(pool),  Bytes(ids),      Bytes(lexical_pool), Bytes(option_field),
               Bytes(types), Bytes(row_mask), Bytes(field_mask),   Bytes(summary)};
  return out;
}

}  // namespace llmp::components
