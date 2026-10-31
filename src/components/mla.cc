// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// attention.mla, version 1: Multi-Latent Attention (DeepSeek-V2/V3,
// Mistral Small 4, GLM-4.7-Flash, GLM-5.3-Flash, Kimi Linear). Supports
// both low-rank query projection (q_lora_rank > 0: q_a -> q_a_norm -> q_b)
// and direct query projection (q_lora_rank == 0: q), joint latent KV and
// decoupled RoPE key projection (kv_a -> kv_a_norm -> kv_b), optional
// NoPE MLA (qk_rope_dim == 0), and standard k/v KV cache storage.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/check.h"
#include "components/attention_core.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/rotation_reference.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

constexpr std::array<std::string_view, 3> kPlacements{"none", "pre", "sandwich"};
constexpr std::array<std::string_view, 2> kRopeStyles{"norm", "neox"};
constexpr std::array<std::string_view, 2> kKvEncodings{"f16", "q8_0"};
constexpr std::array<std::string_view, 2> kRollbacks{"truncate", "snapshot"};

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
    ParamSpec{.name = "q_lora_rank",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0.0},
    ParamSpec{.name = "kv_lora_rank", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "qk_nope_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "qk_rope_dim",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 0.0},
    ParamSpec{.name = "v_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "rope_base",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e12,
              .fallback = 10000.0},
    ParamSpec{.name = "rope_style",
              .type = ParamType::kName,
              .required = false,
              .choices = kRopeStyles},
    ParamSpec{.name = "kv_encoding",
              .type = ParamType::kName,
              .required = false,
              .choices = kKvEncodings},
    ParamSpec{
        .name = "rollback", .type = ParamType::kName, .required = false, .choices = kRollbacks},
    Flag("replayable"),
};

enum : std::uint16_t {
  kQ,
  kQa,
  kQaNorm,
  kQb,
  kKvA,
  kKvANorm,
  kKvB,
  kOutput,
  kNorm,
  kPostNorm,
};

constexpr std::array kRoles{
    WeightRole{.name = "q"},
    WeightRole{.name = "q_a"},
    WeightRole{.name = "q_a_norm", .encodings = kNormEncodings, .derived = kZeroCenteredNorm},
    WeightRole{.name = "q_b"},
    WeightRole{.name = "kv_a"},
    WeightRole{.name = "kv_a_norm", .encodings = kNormEncodings, .derived = kZeroCenteredNorm},
    WeightRole{.name = "kv_b"},
    WeightRole{.name = "output"},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .derived = kZeroCenteredNorm},
    WeightRole{.name = "post_norm", .encodings = kNormEncodings, .derived = kZeroCenteredNorm},
};

struct Dims {
  std::uint64_t width = 0;
  std::uint64_t heads = 0;
  std::uint64_t q_lora_rank = 0;
  std::uint64_t kv_lora_rank = 0;
  std::uint64_t qk_nope_dim = 0;
  std::uint64_t qk_rope_dim = 0;
  std::uint64_t v_dim = 0;
  float eps = 1e-6F;
  float rope_base = 10000.0F;
  std::string_view placement;
  std::string_view rope_style;
  std::string_view kv_encoding;
  std::string_view rollback;
  bool replayable = false;
  std::uint64_t qk_dim() const { return qk_nope_dim + qk_rope_dim; }
};

Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  return {
      .width = in.stage.width,
      .heads = static_cast<std::uint64_t>(p.Int("heads")),
      .q_lora_rank = static_cast<std::uint64_t>(p.Int("q_lora_rank")),
      .kv_lora_rank = static_cast<std::uint64_t>(p.Int("kv_lora_rank")),
      .qk_nope_dim = static_cast<std::uint64_t>(p.Int("qk_nope_dim")),
      .qk_rope_dim = static_cast<std::uint64_t>(p.Int("qk_rope_dim")),
      .v_dim = static_cast<std::uint64_t>(p.Int("v_dim")),
      .eps = F32(p.Real("eps")),
      .rope_base = F32(p.Real("rope_base")),
      .placement = p.Name("placement"),
      .rope_style = p.Name("rope_style"),
      .kv_encoding = p.Name("kv_encoding"),
      .rollback = p.Name("rollback"),
      .replayable = p.Flag("replayable"),
  };
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  const Dims d = DimsOf(in);
  if (d.qk_rope_dim % 2 != 0) return std::unexpected("qk_rope_dim must be even");
  if (NormOffsetContradictsFold(in)) {
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  }
  if (d.eps <= 0.0F) {
    return std::unexpected("attention.mla requires eps > 0");
  }
  const std::uint64_t w = d.width;
  const std::uint64_t qk_dim = d.qk_dim();
  std::vector<RoleShape> out;
  if (d.placement == "pre" || d.placement == "sandwich") {
    out.push_back(Role(kNorm, {w}));
  }
  if (d.q_lora_rank == 0) {
    out.push_back(Role(kQ, {w, d.heads * qk_dim}));
  } else {
    out.push_back(Role(kQa, {w, d.q_lora_rank}));
    out.push_back(Role(kQaNorm, {d.q_lora_rank}));
    out.push_back(Role(kQb, {d.q_lora_rank, d.heads * qk_dim}));
  }
  out.push_back(Role(kKvA, {w, d.kv_lora_rank + d.qk_rope_dim}));
  out.push_back(Role(kKvANorm, {d.kv_lora_rank}));
  out.push_back(Role(kKvB, {d.kv_lora_rank, d.heads * (d.qk_nope_dim + d.v_dim)}));
  out.push_back(Role(kOutput, {d.heads * d.v_dim, w}));
  if (d.placement == "sandwich") {
    out.push_back(Role(kPostNorm, {w}));
  }
  return out;
}

model::StateContract State(const Instance& in) {
  const Dims d = DimsOf(in);
  const auto enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;
  const auto rollback =
      d.rollback == "snapshot" ? model::Rollback::kSnapshot : model::Rollback::kTruncate;
  const auto k_cells = model::CellBytes(enc, d.heads * d.qk_dim());
  const auto v_cells = model::CellBytes(enc, d.heads * d.v_dim);
  base::Check(k_cells.has_value() && v_cells.has_value(), "validated mla cell geometry");
  return {
      .tensors = {
          model::StateTensorContract{
              .name = "k",
              .kind = model::StateKind::kKv,
              .encoding = enc,
              .cell_bytes = *k_cells,
              .cells = model::CellRule::kPerPosition,
              .rollback = rollback,
              .replayable = d.replayable,
          },
          model::StateTensorContract{
              .name = "v",
              .kind = model::StateKind::kKv,
              .encoding = enc,
              .cell_bytes = *v_cells,
              .cells = model::CellRule::kPerPosition,
              .rollback = rollback,
              .replayable = d.replayable,
          },
      },
  };
}

std::vector<MaskUse> Masks(const Instance& /*in*/) {
  return {{.tensor = 0, .window = 0}};
}

CellKey CellsOf(const Fragment& f, std::size_t tensor) {
  return {.capacity = f.b.tensor(f.State(0, tensor)).ne(1), .ring = false, .frozen = false};
}

constexpr std::array<SplitOption, 0> kSplits{};

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const Dims d = DimsOf(in);
  F32Parameters<kRoles.size()> parameters(f);
  const auto w = [&](std::uint16_t role) {
    if (role == kNorm || role == kPostNorm || role == kQaNorm || role == kKvANorm) {
      return parameters.Norm(role);
    }
    return f.Weight(role);
  };
  const std::uint64_t rows = f.step.rows();
  const ir::TensorId x = f.stream;

  const ir::TensorId in_stream = (d.placement == "pre" || d.placement == "sandwich")
                                     ? b.Mul(b.RmsNorm(x, d.eps), parameters.Norm(kNorm))
                                     : x;
  const std::uint64_t qk_dim = d.qk_dim();

  // 1. Query projection
  ir::TensorId q{};
  if (f.stream_needed) {
    ir::TensorId q_raw{};
    if (d.q_lora_rank > 0) {
      const ir::TensorId q_lat =
          b.Mul(b.RmsNorm(b.MatMul(w(kQa), in_stream), d.eps), parameters.Norm(kQaNorm));
      q_raw = b.MatMul(w(kQb), q_lat);
    } else {
      q_raw = b.MatMul(w(kQ), in_stream);
    }

    if (d.qk_rope_dim > 0) {
      const std::uint64_t el = 4;
      const std::uint64_t stride_head = qk_dim * el;
      const std::uint64_t stride_row = d.heads * qk_dim * el;
      const std::uint64_t stride_batch = stride_row * rows;
      const format::Shape shape_nope = Shape({d.qk_nope_dim, d.heads, rows, 1});
      const format::Shape shape_rope = Shape({d.qk_rope_dim, d.heads, rows, 1});
      const ir::TensorId q_nope =
          b.Cont(b.View(q_raw, shape_nope, {el, stride_head, stride_row, stride_batch}, 0));
      const ir::TensorId q_rope = b.Cont(b.View(
          q_raw, shape_rope, {el, stride_head, stride_row, stride_batch}, d.qk_nope_dim * el));
      const ir::RopeParams rope_params{
          .mode = d.rope_style == "neox" ? ir::RopeMode::kNeox : ir::RopeMode::kNormal,
          .dims = static_cast<std::uint32_t>(d.qk_rope_dim),
          .base = d.rope_base,
          .scale = 1.0F,
          .attn_factor = 1.0F,
      };
      const ir::TensorId q_rot = b.Rope(q_rope, f.step.Positions(), {}, rope_params);
      q = b.Concat(q_nope, q_rot, 0);
    } else {
      q = b.Reshape(q_raw, Shape({qk_dim, d.heads, rows, 1}));
    }
  }

  // 2. Key/Value projection
  const ir::TensorId kva = b.MatMul(w(kKvA), in_stream);
  const std::uint64_t el = 4;
  const std::uint64_t kva_stride = (d.kv_lora_rank + d.qk_rope_dim) * el;
  const ir::TensorId c_kv = b.Cont(b.View(kva, Shape({d.kv_lora_rank, rows}), {el, kva_stride}, 0));
  const ir::TensorId c_norm = b.Mul(b.RmsNorm(c_kv, d.eps), parameters.Norm(kKvANorm));
  const ir::TensorId kv_b = b.MatMul(w(kKvB), c_norm);

  const std::uint64_t kv_head_dim = d.qk_nope_dim + d.v_dim;
  const std::uint64_t stride_kv_head = kv_head_dim * el;
  const std::uint64_t stride_kv_row = d.heads * kv_head_dim * el;
  const std::uint64_t stride_kv_batch = stride_kv_row * rows;
  const ir::TensorId k_nope =
      b.Cont(b.View(kv_b, Shape({d.qk_nope_dim, d.heads, rows, 1}),
                    {el, stride_kv_head, stride_kv_row, stride_kv_batch}, 0));
  const ir::TensorId v =
      b.Cont(b.View(kv_b, Shape({d.v_dim, d.heads, rows, 1}),
                    {el, stride_kv_head, stride_kv_row, stride_kv_batch}, d.qk_nope_dim * el));

  ir::TensorId k{};
  if (d.qk_rope_dim > 0) {
    const ir::TensorId k_r =
        b.Cont(b.View(kva, Shape({d.qk_rope_dim, 1, rows, 1}),
                      {el, d.qk_rope_dim * el, kva_stride, kva_stride * rows}, d.kv_lora_rank * el));
    const ir::RopeParams rope_params{
        .mode = d.rope_style == "neox" ? ir::RopeMode::kNeox : ir::RopeMode::kNormal,
        .dims = static_cast<std::uint32_t>(d.qk_rope_dim),
        .base = d.rope_base,
        .scale = 1.0F,
        .attn_factor = 1.0F,
    };
    const ir::TensorId k_r_rot = b.Rope(k_r, f.step.Positions(), {}, rope_params);
    const ir::TensorId k_r_rep = b.Repeat(k_r_rot, Shape({d.qk_rope_dim, d.heads, rows, 1}));
    k = b.Concat(k_nope, k_r_rep, 0);
  } else {
    k = k_nope;
  }

  // 3. KV Cache Store and Attention per segment
  const std::uint64_t k_width = qk_dim * d.heads;
  const std::uint64_t v_width = d.v_dim * d.heads;
  const ir::TensorId k_rows = b.Reshape(k, Shape({k_width, rows}));
  const ir::TensorId v_rows = b.Reshape(v, Shape({v_width, rows}));
  const CellKey cells = CellsOf(f, 0);
  const auto kv_enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;

  std::vector<ir::TensorId> outputs;
  for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
    const SegmentRows& seg = f.step.segments()[s];
    const auto slice = [&](ir::TensorId t, std::uint64_t width) {
      const auto nb = b.tensor(t).nb;
      const format::Shape shape = Shape({width, seg.rows});
      return b.View(t, shape, ViewStrides(nb[0], nb[1], 0, shape),
                    std::uint64_t{seg.first_row} * nb[1]);
    };
    const ir::TensorId store = f.step.StoreCells(s, cells);
    EmitKvCacheStore(b, f.State(s, 0), slice(k_rows, k_width), store, kv_enc);
    EmitKvCacheStore(b, f.State(s, 1), slice(v_rows, v_width), store, kv_enc);
    if (!f.stream_needed) continue;

    const float scale = 1.0F / std::sqrt(static_cast<float>(qk_dim));
    const ir::AttnParams attn_params{.scale = scale, .accumulate = ir::Accumulate::kF32};
    const std::uint64_t read = f.step.ReadCells(s, cells);
    auto mask = f.step.Mask(s, cells, 0);
    if (!mask) return std::unexpected(mask.error());

    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId queries = EmitSegmentQueries(b, q, qk_dim, d.heads, seg, false, true);
    const ir::TensorId keys = EmitKvCacheView(b, f.State(s, 0), qk_dim, d.heads, read);
    const ir::TensorId values = EmitKvCacheView(b, f.State(s, 1), d.v_dim, d.heads, read);
    outputs.push_back(EmitSegmentAttention(b, queries, keys, values, *mask, {}, attn_params,
                                           d.v_dim, d.heads, seg.rows));
    b.SetJoined();
  }

  // 4. Output projection
  if (!f.stream_needed) return FragmentOut{.stream = x};
  ir::TensorId out = JoinSegmentOutputs(b, outputs);
  ir::TensorId projected = b.MatMul(w(kOutput), out);
  if (d.placement == "sandwich") {
    projected = b.Mul(b.RmsNorm(projected, d.eps), parameters.Norm(kPostNorm));
  }
  if (d.placement == "pre" || d.placement == "sandwich") {
    projected = b.Add(projected, x);
  }
  return FragmentOut{.stream = projected};
}

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const Dims d = DimsOf(in);
  const std::uint64_t w = d.width;
  const std::uint64_t qk_dim = d.qk_dim();
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows || io.state.size() != io.segments.size()) {
    return std::unexpected("mla reference: stream or state shape mismatch");
  }

  std::array<std::vector<float>, kRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kNorm, kPostNorm, kQaNorm, kKvANorm}) {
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
    RmsRows(in_stream, w, d.eps, weight(kNorm));
  }

  // 1. Query
  std::vector<double> q_raw;
  if (d.q_lora_rank > 0) {
    std::vector<double> q_lat = Product(weight(kQa), w, d.q_lora_rank, in_stream);
    RmsRows(q_lat, d.q_lora_rank, d.eps, weight(kQaNorm));
    q_raw = Product(weight(kQb), d.q_lora_rank, d.heads * qk_dim, q_lat);
  } else {
    q_raw = Product(weight(kQ), w, d.heads * qk_dim, in_stream);
  }

  // 2. Key/Value
  const std::vector<double> kva =
      Product(weight(kKvA), w, d.kv_lora_rank + d.qk_rope_dim, in_stream);
  std::vector<double> c_kv(d.kv_lora_rank * rows);
  std::vector<double> k_r_all(d.qk_rope_dim * rows);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t i = 0; i < d.kv_lora_rank; ++i) {
      c_kv[r * d.kv_lora_rank + i] = kva[r * (d.kv_lora_rank + d.qk_rope_dim) + i];
    }
    for (std::uint64_t i = 0; i < d.qk_rope_dim; ++i) {
      k_r_all[r * d.qk_rope_dim + i] =
          kva[r * (d.kv_lora_rank + d.qk_rope_dim) + d.kv_lora_rank + i];
    }
  }
  RmsRows(c_kv, d.kv_lora_rank, d.eps, weight(kKvANorm));
  const std::vector<double> kv_b =
      Product(weight(kKvB), d.kv_lora_rank, d.heads * (d.qk_nope_dim + d.v_dim), c_kv);

  const ir::RopeParams rope_params{
      .mode = d.rope_style == "neox" ? ir::RopeMode::kNeox : ir::RopeMode::kNormal,
      .dims = static_cast<std::uint32_t>(d.qk_rope_dim),
      .base = d.rope_base,
      .scale = 1.0F,
      .attn_factor = 1.0F,
  };

  std::vector<double> q(rows * d.heads * qk_dim);
  std::vector<double> k(rows * d.heads * qk_dim);
  std::vector<double> v(rows * d.heads * d.v_dim);

  std::uint64_t cur_row = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const std::int64_t pos = static_cast<std::int64_t>(seg.past + t);

      std::vector<double> k_r_token(d.qk_rope_dim);
      if (d.qk_rope_dim > 0) {
        std::copy_n(&k_r_all[r * d.qk_rope_dim], d.qk_rope_dim, k_r_token.begin());
        RotateHeads(std::span(k_r_token), 1, d.qk_rope_dim, rope_params, pos);
      }

      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const double* q_src = &q_raw[r * d.heads * qk_dim + h * qk_dim];
        double* q_dst = &q[r * d.heads * qk_dim + h * qk_dim];
        std::copy_n(q_src, d.qk_nope_dim, q_dst);
        if (d.qk_rope_dim > 0) {
          std::vector<double> q_rope_token(d.qk_rope_dim);
          std::copy_n(q_src + d.qk_nope_dim, d.qk_rope_dim, q_rope_token.begin());
          RotateHeads(std::span(q_rope_token), 1, d.qk_rope_dim, rope_params, pos);
          std::copy_n(q_rope_token.begin(), d.qk_rope_dim, q_dst + d.qk_nope_dim);
        }

        const std::uint64_t kv_dim = d.qk_nope_dim + d.v_dim;
        const double* kv_src = &kv_b[r * d.heads * kv_dim + h * kv_dim];
        double* k_dst = &k[r * d.heads * qk_dim + h * qk_dim];
        double* v_dst = &v[r * d.heads * d.v_dim + h * d.v_dim];
        std::copy_n(kv_src, d.qk_nope_dim, k_dst);
        if (d.qk_rope_dim > 0) {
          std::copy_n(k_r_token.begin(), d.qk_rope_dim, k_dst + d.qk_nope_dim);
        }
        std::copy_n(kv_src + d.qk_nope_dim, d.v_dim, v_dst);
      }
    }
    cur_row += seg.rows;
  }

  const auto kv_enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;
  std::vector<double> attended(rows * d.heads * d.v_dim, 0.0);
  cur_row = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& k_cache = io.state[si].at(0);
    auto& v_cache = io.state[si].at(1);
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const std::uint64_t cell = seg.past + t;
      auto sk = StoreKvCacheRow(k_cache, cell, k, r, d.heads, qk_dim, kv_enc, io.store_row);
      if (!sk) return std::unexpected(sk.error());
      auto sv = StoreKvCacheRow(v_cache, cell, v, r, d.heads, d.v_dim, kv_enc, io.store_row);
      if (!sv) return std::unexpected(sv.error());
    }

    const double score_scale = 1.0 / std::sqrt(static_cast<double>(qk_dim));
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const std::uint64_t read_cells = seg.past + t + 1;
      std::vector<std::uint8_t> visible(read_cells, 1);
      std::span<const double> q_row(q.data() + r * d.heads * qk_dim, d.heads * qk_dim);
      std::span<double> out_row(attended.data() + r * d.heads * d.v_dim, d.heads * d.v_dim);
      AttendCacheRow(q_row, k_cache, v_cache, read_cells, visible, d.heads, d.heads, qk_dim,
                     d.v_dim, 1.0, score_scale, 0.0, {}, out_row);
    }
    cur_row += seg.rows;
  }

  std::vector<double> projected = Product(weight(kOutput), d.heads * d.v_dim, w, attended);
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

const ComponentDef& AttentionMla() {
  static const ComponentDef def{
      .kind = "attention.mla",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 2,
      .splits = kSplits,
      .masks = Masks,
      .emit = Emit,
      .reference = Reference,
  };
  return def;
}

}  // namespace llmp::components::defs
