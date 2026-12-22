// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// attention.dsa, version 1: DeepSeek / Mistral 5 Sparse Attention over
// uncompressed MQA/GQA (e.g. NemoChonk: 16Q / 1KV, head_dim = 256, NoPE,
// causal, scale = 1 / sqrt(head_dim), top_k = 2048) with a separable
// lightning indexer (`sharing` in {"full", "shared", "off"}) and per-stage
// `kv_encoding` in {"fp8_ds", "bf16", "f16"}:
//
//   - Trunk DSA: `kv_encoding = "fp8_ds"` (528 B/tok for D=256: 256 B K_e4m3 +
//     256 B V_e4m3 + 4 x F32 UE8M0 upward power-of-two scales, 1 per 128 elems),
//     `fp8_indexer = true` (132 B/tok for idim=128: 128 B K^I_e4m3 + 4 B scale).
//   - MTP DSA:   `kv_encoding = "bf16"` / `"f16"` (separate K and V state
//     tensors, 1024 B/tok total for D=256), `fp8_indexer = true`.
//
// Indexer math (`sharing == "full"`):
//   - Full AFFINE LayerNorm (mean subtraction + bias, eps = 1e-6, NOT RMSNorm!):
//       Q^I = idx_q_b @ LayerNorm(x, idx_q_norm_w, idx_q_norm_b, indexer_eps)
//       K^I = LayerNorm(idx_k @ x, idx_k_norm_w, idx_k_norm_b, indexer_eps)
//       w   = idx_w @ x
//   - UE8M0 upward power-of-two quantization (when `fp8_indexer == true`):
//       s = 2^ceil(log2(max(amax, 1e-10) / 448.0))
//       q = fp8_e4m3fn_rtne(clamp(v / s, -448, 448))
//   - Causal score:
//       score[t, c] = sum_h ((w[t, h] * sq[t, h]) / sqrt(idim * ih))
//                     * max(0, (Q^I · K^I) * sk[c])
//   - When read_cells <= top_k: exact dense causal attention (still writing K^I
//     state for future tokens past top_k).
//   - When read_cells > top_k: deterministic top-K selection (ties to lower
//     cell index, returned in ascending cell order).
//
// State rollback uses `Rollback::kTruncate` (append-only KV and indexer
// caches), which safely supports unaligned 132 B/tok FP8 indexer cells.
// `DsaEmit()` implements the full stateful, owner-isolated cached path
// (including sparse top-K selection and state writes even when
// `!f.stream_needed`) for uncompressed `bf16`/`f16` KV + `fp8_indexer=false`.
// `sharing="shared"` (both Emit and Reference) and UE8M0 `fp8_ds` /
// `fp8_indexer=true` graph emission refuse honestly until their respective
// side-channel and fused IR ops land in D3.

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

#include "components/attention_core.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

using format::Encoding;

constexpr std::array<std::string_view, 3> kDsaKvEncodings{"fp8_ds", "bf16", "f16"};
constexpr std::array<std::string_view, 3> kDsaSharingModes{"full", "shared", "off"};
constexpr std::uint64_t kDsaKvScaleBlock = 128;

// UE8M0 upward power-of-two scale: 2^ceil(log2(max(amax, 1e-10) / 448.0)).
double Ue8m0CeilingScaleD(double amax) {
  const double a = std::max(amax, 1e-10);
  const int exp = static_cast<int>(std::ceil(std::log2(a / 448.0)));
  return std::ldexp(1.0, exp);
}

// Quantizes one block of `n` values using UE8M0 ceiling scale and returns
// the dequantized codes alongside the exact F32 power-of-two scale.
double QuantizeUe8m0E4m3Block(std::span<const double> src, std::span<double> dst_codes) {
  double amax = 0.0;
  for (double v : src) amax = std::max(amax, std::fabs(v));
  const double scale = Ue8m0CeilingScaleD(amax);
  const double inv = 1.0 / scale;
  for (std::size_t i = 0; i < src.size(); ++i) {
    dst_codes[i] = RoundF8E4M3(std::clamp(src[i] * inv, -448.0, 448.0));
  }
  return scale;
}

// Full affine LayerNorm over rows of `n` values:
//   (x - mean) / sqrt(var + eps) * gamma + beta.
void AffineLayerRows(std::span<double> x, std::size_t n, double eps, std::span<const float> gamma,
                     std::span<const float> beta) {
  for (std::size_t r = 0; r + n <= x.size(); r += n) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) sum += x[r + i];
    const double mean = sum / static_cast<double>(n);
    double sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double d = x[r + i] - mean;
      sq += d * d;
    }
    const double inv = 1.0 / std::sqrt((sq / static_cast<double>(n)) + eps);
    for (std::size_t i = 0; i < n; ++i) {
      double y = (x[r + i] - mean) * inv;
      if (!gamma.empty()) y *= static_cast<double>(gamma[i]);
      if (!beta.empty()) y += static_cast<double>(beta[i]);
      x[r + i] = y;
    }
  }
}

constexpr std::array kDsaParams{
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-5},
    ParamSpec{.name = "indexer_eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-6},
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "kv_heads",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1024,
              .fallback = 1},
    ParamSpec{.name = "head_dim", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "indexer_heads",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 4},
    ParamSpec{.name = "index_dim",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 4096,
              .fallback = 128},
    ParamSpec{.name = "top_k",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1 << 24,
              .fallback = 2048},
    ParamSpec{.name = "kv_encoding",
              .type = ParamType::kName,
              .required = false,
              .choices = kDsaKvEncodings},
    ParamSpec{.name = "fp8_indexer",
              .type = ParamType::kBool,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1.0},
    ParamSpec{.name = "sharing",
              .type = ParamType::kName,
              .required = false,
              .choices = kDsaSharingModes},
};

enum : std::uint16_t {
  kQ,
  kK,
  kV,
  kOutput,
  kIdxQNormW,
  kIdxQNormB,
  kIdxQB,
  kIdxK,
  kIdxKNormW,
  kIdxKNormB,
  kIdxW,
};

constexpr std::array kDsaRoles{
    WeightRole{.name = "q"},
    WeightRole{.name = "k"},
    WeightRole{.name = "v"},
    WeightRole{.name = "output"},
    // Archived NemoChonk indexer LayerNorm weights are BF16; admit kNormEncodings with f32_read.
    WeightRole{.name = "idx_q_norm_w", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "idx_q_norm_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "idx_q_b"},
    WeightRole{.name = "idx_k"},
    WeightRole{.name = "idx_k_norm_w", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "idx_k_norm_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "idx_w"},
};

struct DsaDims {
  std::uint64_t width, heads, kv_heads, d, ih, idim, top_k;
  float eps, indexer_eps;
  std::string_view kv_encoding, sharing;
  bool fp8_indexer;

  bool is_fp8_kv() const { return kv_encoding == "fp8_ds"; }
  bool has_indexer() const { return sharing == "full"; }
  Encoding uncompressed_kv_enc() const {
    return kv_encoding == "bf16" ? Encoding::kBF16 : Encoding::kF16;
  }
  std::uint64_t fp8_kv_cell_bytes() const {
    const std::uint64_t scale_blocks = (2 * d) / kDsaKvScaleBlock;
    return (2 * d) + (4 * scale_blocks);
  }
  std::uint64_t idx_cell_bytes() const { return fp8_indexer ? (idim + 4) : (idim * 2); }
  std::uint16_t idx_state_slot() const { return is_fp8_kv() ? 1U : 2U; }
};

DsaDims DsaDimsOf(const Instance& in) {
  const Params& p = in.params;
  const std::string_view kv_enc =
      p.Given("kv_encoding") ? p.Name("kv_encoding") : std::string_view("fp8_ds");
  const std::string_view sharing =
      p.Given("sharing") ? p.Name("sharing") : std::string_view("full");
  return {.width = in.stage.width,
          .heads = static_cast<std::uint64_t>(p.Int("heads")),
          .kv_heads = static_cast<std::uint64_t>(p.Int("kv_heads")),
          .d = static_cast<std::uint64_t>(p.Int("head_dim")),
          .ih = static_cast<std::uint64_t>(p.Int("indexer_heads")),
          .idim = static_cast<std::uint64_t>(p.Int("index_dim")),
          .top_k = static_cast<std::uint64_t>(p.Int("top_k")),
          .eps = F32(p.Real("eps")),
          .indexer_eps = F32(p.Real("indexer_eps")),
          .kv_encoding = kv_enc,
          .sharing = sharing,
          .fp8_indexer = p.Flag("fp8_indexer")};
}

std::expected<std::vector<RoleShape>, std::string> DsaShapes(const Instance& in) {
  const DsaDims d = DsaDimsOf(in);
  if (d.heads % d.kv_heads != 0) {
    return std::unexpected("attention.dsa heads must be a multiple of kv_heads");
  }
  if (d.is_fp8_kv() && (d.d % kDsaKvScaleBlock != 0)) {
    return std::unexpected("attention.dsa fp8_ds kv_encoding requires head_dim % 128 == 0");
  }
  if (d.has_indexer() && (d.ih == 0 || d.idim == 0 || d.indexer_eps <= 0.0F)) {
    return std::unexpected("attention.dsa indexer requires heads, dim, and indexer_eps > 0");
  }
  if (d.has_indexer() && d.fp8_indexer && (d.idim % kDsaKvScaleBlock != 0)) {
    return std::unexpected("attention.dsa fp8_indexer requires index_dim % 128 == 0");
  }
  std::vector<RoleShape> out{
      Role(kQ, {d.width, d.heads * d.d}), Role(kK, {d.width, d.kv_heads * d.d}),
      Role(kV, {d.width, d.kv_heads * d.d}), Role(kOutput, {d.heads * d.d, d.width})};
  if (d.has_indexer()) {
    out.push_back(Role(kIdxQNormW, {d.width}));
    out.push_back(Role(kIdxQNormB, {d.width}));
    out.push_back(Role(kIdxQB, {d.width, d.ih * d.idim}));
    out.push_back(Role(kIdxK, {d.width, d.idim}));
    out.push_back(Role(kIdxKNormW, {d.idim}));
    out.push_back(Role(kIdxKNormB, {d.idim}));
    out.push_back(Role(kIdxW, {d.width, d.ih}));
  }
  return out;
}

model::StateContract DsaState(const Instance& in) {
  const DsaDims d = DsaDimsOf(in);
  model::StateContract c;
  if (d.is_fp8_kv()) {
    c.tensors.push_back({.name = "kv",
                         .kind = model::StateKind::kKv,
                         .encoding = Encoding::kF8E4M3,
                         .cell_bytes = d.kv_heads * d.fp8_kv_cell_bytes(),
                         .rollback = model::Rollback::kTruncate});
  } else {
    const Encoding enc = d.uncompressed_kv_enc();
    const std::uint64_t half_bytes = d.kv_heads * d.d * 2;
    c.tensors.push_back({.name = "k",
                         .kind = model::StateKind::kKv,
                         .encoding = enc,
                         .cell_bytes = half_bytes,
                         .rollback = model::Rollback::kTruncate});
    c.tensors.push_back({.name = "v",
                         .kind = model::StateKind::kKv,
                         .encoding = enc,
                         .cell_bytes = half_bytes,
                         .rollback = model::Rollback::kTruncate});
  }
  if (d.has_indexer()) {
    // Rollback::kTruncate safely handles the 132 B/tok FP8 indexer cell
    // (state_contract.cc requires cell_bytes % 16 == 0 only for kSnapshot).
    c.tensors.push_back({.name = "index_k",
                         .kind = model::StateKind::kIndex,
                         .encoding = d.fp8_indexer ? Encoding::kF8E4M3 : Encoding::kF16,
                         .cell_bytes = d.idx_cell_bytes(),
                         .rollback = model::Rollback::kTruncate});
  }
  return c;
}

std::vector<MaskUse> DsaMasks(const Instance& in) {
  const DsaDims d = DsaDimsOf(in);
  return {{.tensor = 0,
           .window = 0,
           .selection_bytes = static_cast<std::uint8_t>(d.has_indexer() ? 4 : 0),
           .selection_above = static_cast<std::uint32_t>(d.has_indexer() ? d.top_k : 0)}};
}

std::expected<FragmentOut, std::string> DsaEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const DsaDims d = DsaDimsOf(f.instance);
  if (d.sharing == "shared") {
    return std::unexpected(
        "attention.dsa sharing=shared requires producer top-k index side-channel");
  }
  if (d.is_fp8_kv() || (d.has_indexer() && d.fp8_indexer)) {
    return std::unexpected(
        "attention.dsa UE8M0 fp8_ds/fp8_indexer IR emission is not wired yet; "
        "use dsa_ops.cu or uncompressed bf16/f16 with fp8_indexer=false");
  }

  const std::uint64_t rows = f.step.rows();
  const auto segments = f.step.segments();
  const Encoding kv_enc = d.uncompressed_kv_enc();
  const ir::TensorId x = f.stream;
  F32Parameters<kDsaRoles.size()> params(f);

  // Project K, V (and indexer K when enabled) over all joined rows first.
  const ir::TensorId k_all = b.MatMul(f.Weight(kK), x);
  const ir::TensorId v_all = b.MatMul(f.Weight(kV), x);
  ir::TensorId idx_k_all{};
  if (d.has_indexer()) {
    const ir::TensorId k_raw = b.MatMul(f.Weight(kIdxK), x);
    idx_k_all = b.Add(b.Mul(b.LayerNorm(k_raw, d.indexer_eps), params.Get(kIdxKNormW)),
                      params.Get(kIdxKNormB));
  }

  // Always write each owner's K, V, and index_k cache rows — even when
  // `!f.stream_needed`, so state stays synchronized across steps.
  const auto row_slice = [&](ir::TensorId t, const SegmentRows& seg) {
    if (segments.size() == 1) return t;
    const ir::TensorDesc td = Desc(b, t);
    const format::Shape shape = Shape({td.ne(0), seg.rows});
    return b.View(t, shape, ViewStrides(td.nb[0], td.nb[1], 0, shape),
                  std::uint64_t{seg.first_row} * td.nb[1]);
  };
  for (std::size_t s = 0; s < segments.size(); ++s) {
    const SegmentRows& seg = segments[s];
    b.SetOwner(static_cast<std::uint8_t>(s));
    const CellKey k_key{.capacity = Desc(b, f.State(s, 0)).ne(1)};
    const ir::TensorId cells = f.step.StoreCells(s, k_key);
    EmitKvCacheStore(b, f.State(s, 0), row_slice(k_all, seg), cells, kv_enc);
    EmitKvCacheStore(b, f.State(s, 1), row_slice(v_all, seg), cells, kv_enc);
    if (d.has_indexer()) {
      const CellKey i_key{.capacity = Desc(b, f.State(s, 2)).ne(1)};
      const ir::TensorId icells = f.step.StoreCells(s, i_key);
      EmitKvCacheStore(b, f.State(s, 2), row_slice(idx_k_all, seg), icells, Encoding::kF16);
    }
    b.SetJoined();
  }

  if (!f.stream_needed) return FragmentOut{.stream = x};

  // Query projections (plus indexer Q/weights when enabled).
  const ir::TensorId q_all = b.Reshape(b.MatMul(f.Weight(kQ), x), Shape({d.d, d.heads, rows}));
  ir::TensorId idx_q_all{};
  ir::TensorId idx_w_all{};
  if (d.has_indexer()) {
    const ir::TensorId x_ln =
        b.Add(b.Mul(b.LayerNorm(x, d.indexer_eps), params.Get(kIdxQNormW)), params.Get(kIdxQNormB));
    idx_q_all = b.Reshape(b.MatMul(f.Weight(kIdxQB), x_ln), Shape({d.idim, d.ih, rows}));
    idx_w_all =
        b.Scale(b.MatMul(f.Weight(kIdxW), x), 1.0F / std::sqrt(static_cast<float>(d.idim * d.ih)));
  }

  const float scale = 1.0F / std::sqrt(static_cast<float>(d.d));
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<ir::TensorId> outputs;
  outputs.reserve(segments.size());

  for (std::size_t s = 0; s < segments.size(); ++s) {
    const SegmentRows& seg = segments[s];
    b.SetOwner(static_cast<std::uint8_t>(s));
    const CellKey kv_key{.capacity = Desc(b, f.State(s, 0)).ne(1)};
    const std::uint64_t read = f.step.ReadCells(s, kv_key);
    const ir::TensorId keys = EmitKvCacheView(b, f.State(s, 0), d.d, d.kv_heads, read);
    const ir::TensorId values = EmitKvCacheView(b, f.State(s, 1), d.d, d.kv_heads, read);
    auto mask_res = f.step.Mask(s, kv_key, 0);
    if (!mask_res) return std::unexpected(mask_res.error());
    ir::TensorId attn_mask = *mask_res;

    // Trim mask rows to exact `seg.rows` if padded by MaskBuild.
    const ir::TensorDesc md0 = Desc(b, attn_mask);
    if (md0.ne(1) != seg.rows) {
      const format::Shape ms = Shape({md0.ne(0), seg.rows});
      attn_mask = b.View(attn_mask, ms, ViewStrides(md0.nb[0], md0.nb[1], 0, ms), 0);
    }

    if (d.has_indexer() && read > d.top_k) {
      const std::uint64_t top = std::min(read, d.top_k);
      const ir::TensorDesc qd = Desc(b, idx_q_all);
      const format::Shape q_shape = Shape({d.idim, d.ih, seg.rows, 1});
      const ir::TensorId iq =
          b.View(idx_q_all, q_shape, {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * seg.rows},
                 std::uint64_t{seg.first_row} * qd.nb[2]);
      const ir::TensorId ik = EmitKvCacheView(b, f.State(s, 2), d.idim, 1, read);
      const ir::TensorDesc ikd = Desc(b, ik);
      const ir::TensorId ik_view =
          b.View(ik, Shape({d.idim, 1, read, 1}), {ikd.nb[0], ikd.nb[2], ikd.nb[2], ikd.nb[3]}, 0);
      const ir::TensorDesc wd = Desc(b, idx_w_all);
      const format::Shape w_shape = Shape({d.ih, seg.rows, 1, 1});
      const ir::TensorId iw =
          b.View(idx_w_all, w_shape, ViewStrides(wd.nb[0], wd.nb[1], 0, w_shape),
                 std::uint64_t{seg.first_row} * wd.nb[1]);
      const ir::TensorId score = b.IndexScore(iq, ik_view, iw, attn_mask);
      const ir::TensorId best = b.Cont(b.TopK(score, static_cast<std::uint32_t>(top)));
      const ir::TensorDesc bd = Desc(b, best);
      const ir::TensorId best3 =
          b.View(best, Shape({top, seg.rows, 1, 1}), {bd.nb[0], bd.nb[1], bd.nb[2], bd.nb[3]}, 0);
      const ir::TensorId zeros = b.Fill(Shape({1, top, seg.rows, 1}), 0.0F, Encoding::kF16);
      const ir::TensorId all = b.Fill(Shape({read, seg.rows}), neg_inf, Encoding::kF16);
      const ir::TensorDesc ad = Desc(b, all);
      const ir::TensorId all4 =
          b.View(all, Shape({1, read, seg.rows, 1}), {ad.nb[0], ad.nb[0], ad.nb[1], ad.nb[2]}, 0);
      const ir::TensorId masked = b.CacheStore(all4, zeros, best3);
      const ir::TensorDesc smd = Desc(b, masked);
      const ir::TensorId sel_rows = b.View(masked, Shape({read, seg.rows, 1, 1}),
                                           {smd.nb[0], smd.nb[2], smd.nb[3], smd.nb[3]}, 0);
      attn_mask = b.Add(sel_rows, attn_mask);
    }

    const ir::TensorId queries = EmitSegmentQueries(b, q_all, d.d, d.heads, seg,
                                                    /*elide_single=*/false, /*rank4_view=*/true);
    const ir::TensorId attn = b.Attention(queries, keys, values, attn_mask, {}, {.scale = scale});
    outputs.push_back(b.Reshape(attn, Shape({d.heads * d.d, seg.rows})));
    b.SetJoined();
  }

  const ir::TensorId joined = JoinSegmentOutputs(b, outputs);
  return FragmentOut{.stream = b.MatMul(f.Weight(kOutput), joined)};
}

std::expected<void, std::string> DsaReference(RefIO& io) {
  const Instance& in = *io.instance;
  const DsaDims d = DsaDimsOf(in);
  if (d.sharing == "shared") {
    return std::unexpected(
        "attention.dsa sharing=shared requires producer top-k index side-channel");
  }
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != d.width * rows) {
    return std::unexpected("attention.dsa reference: stream shape mismatch");
  }
  const std::vector<double> q = Product(io.weights.at(kQ), d.width, d.heads * d.d, io.stream);
  const std::vector<double> k_raw =
      Product(io.weights.at(kK), d.width, d.kv_heads * d.d, io.stream);
  const std::vector<double> v_raw =
      Product(io.weights.at(kV), d.width, d.kv_heads * d.d, io.stream);

  // Quantize K/V according to per-stage `kv_encoding`.
  std::vector<double> k = k_raw;
  std::vector<double> v = v_raw;
  if (d.is_fp8_kv()) {
    for (std::uint64_t t = 0; t < rows; ++t) {
      for (std::uint64_t kh = 0; kh < d.kv_heads; ++kh) {
        const std::size_t base = ((t * d.kv_heads) + kh) * d.d;
        for (std::uint64_t off = 0; off < d.d; off += kDsaKvScaleBlock) {
          std::vector<double> qk(kDsaKvScaleBlock);
          std::vector<double> qv(kDsaKvScaleBlock);
          const double sk =
              QuantizeUe8m0E4m3Block(std::span(k_raw).subspan(base + off, kDsaKvScaleBlock), qk);
          const double sv =
              QuantizeUe8m0E4m3Block(std::span(v_raw).subspan(base + off, kDsaKvScaleBlock), qv);
          for (std::uint64_t i = 0; i < kDsaKvScaleBlock; ++i) {
            k[base + off + i] = qk[i] * sk;
            v[base + off + i] = qv[i] * sv;
          }
        }
      }
    }
  } else {
    const Encoding enc = d.uncompressed_kv_enc();
    for (double& val : k) val = Stored(enc, val);
    for (double& val : v) val = Stored(enc, val);
  }

  // Optional lightning indexer with full affine LayerNorm & optional UE8M0 FP8.
  std::vector<double> idx_q;
  std::vector<double> idx_k;
  std::vector<double> idx_w;
  std::vector<double> idx_sq;
  std::vector<double> idx_sk;
  if (d.has_indexer()) {
    std::vector<double> x_ln = io.stream;
    AffineLayerRows(x_ln, d.width, d.indexer_eps, io.weights.at(kIdxQNormW),
                    io.weights.at(kIdxQNormB));
    idx_q = Product(io.weights.at(kIdxQB), d.width, d.ih * d.idim, x_ln);
    idx_k = Product(io.weights.at(kIdxK), d.width, d.idim, io.stream);
    AffineLayerRows(idx_k, d.idim, d.indexer_eps, io.weights.at(kIdxKNormW),
                    io.weights.at(kIdxKNormB));
    idx_w = Product(io.weights.at(kIdxW), d.width, d.ih, io.stream);
    idx_sq.assign(rows * d.ih, 1.0);
    idx_sk.assign(rows, 1.0);
    if (d.fp8_indexer) {
      for (std::uint64_t t = 0; t < rows; ++t) {
        for (std::uint64_t h = 0; h < d.ih; ++h) {
          const std::size_t at = ((t * d.ih) + h) * d.idim;
          std::vector<double> qc(d.idim);
          idx_sq[(t * d.ih) + h] = QuantizeUe8m0E4m3Block(std::span(idx_q).subspan(at, d.idim), qc);
          std::ranges::copy(qc, idx_q.begin() + static_cast<std::ptrdiff_t>(at));
        }
        const std::size_t kat = t * d.idim;
        std::vector<double> kc(d.idim);
        idx_sk[t] = QuantizeUe8m0E4m3Block(std::span(idx_k).subspan(kat, d.idim), kc);
        std::ranges::copy(kc, idx_k.begin() + static_cast<std::ptrdiff_t>(kat));
      }
    } else {
      for (double& val : idx_k) val = Stored(Encoding::kF16, val);
    }
  }

  const bool has_state = !io.state.empty();
  const double attn_scale = 1.0 / std::sqrt(static_cast<double>(d.d));
  const double idx_scale =
      d.has_indexer() ? (1.0 / std::sqrt(static_cast<double>(d.idim * d.ih))) : 0.0;
  std::vector<double> attn_out(rows * d.heads * d.d, 0.0);
  const std::uint64_t kv_width = d.kv_heads * d.d;
  std::uint64_t seg_start = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    // Write this segment's rows into KV / index_k state when stateful.
    if (has_state && !d.is_fp8_kv()) {
      auto& k_cache = io.state[si].at(0);
      auto& v_cache = io.state[si].at(1);
      for (std::uint64_t lt = 0; lt < seg.rows; ++lt) {
        const std::uint64_t cell = seg.past + lt;
        const std::uint64_t t = seg_start + lt;
        if (((cell + 1) * kv_width) <= k_cache.size()) {
          for (std::uint64_t i = 0; i < kv_width; ++i) {
            k_cache[(cell * kv_width) + i] = k[(t * kv_width) + i];
            v_cache[(cell * kv_width) + i] = v[(t * kv_width) + i];
          }
        }
        if (d.has_indexer() && !d.fp8_indexer) {
          auto& i_cache = io.state[si].at(2);
          if (((cell + 1) * d.idim) <= i_cache.size()) {
            for (std::uint64_t i = 0; i < d.idim; ++i) {
              i_cache[(cell * d.idim) + i] = idx_k[(t * d.idim) + i];
            }
          }
        }
      }
    }

    const std::uint64_t read = seg.past + seg.rows;
    if ((d.is_fp8_kv() || d.fp8_indexer) && seg.past > 0) {
      return std::unexpected(
          "attention.dsa reference with fp8_ds/fp8_indexer does not support past > 0 yet");
    }
    for (std::uint64_t lt = 0; lt < seg.rows; ++lt) {
      const std::uint64_t t = seg_start + lt;
      const std::uint64_t visible = seg.past + lt + 1;
      const auto k_at = [&](std::uint64_t cell) -> const double* {
        if (has_state && !d.is_fp8_kv()) return &io.state[si].at(0)[cell * kv_width];
        return &k[(seg_start + cell) * kv_width];
      };
      const auto v_at = [&](std::uint64_t cell) -> const double* {
        if (has_state && !d.is_fp8_kv()) return &io.state[si].at(1)[cell * kv_width];
        return &v[(seg_start + cell) * kv_width];
      };
      const bool use_idx_state = has_state && !d.is_fp8_kv() && !d.fp8_indexer;
      const auto ik_at = [&](std::uint64_t cell) -> const double* {
        if (use_idx_state) return &io.state[si].at(2)[cell * d.idim];
        return &idx_k[(seg_start + cell) * d.idim];
      };

      std::vector<std::uint64_t> selected;
      if (d.has_indexer() && read > d.top_k && visible > d.top_k) {
        std::vector<std::pair<double, std::uint64_t>> scored;
        scored.reserve(visible);
        for (std::uint64_t c = 0; c < visible; ++c) {
          const double* kp = ik_at(c);
          const double sk = use_idx_state ? 1.0 : idx_sk[seg_start + c];
          double score = 0.0;
          for (std::uint64_t h = 0; h < d.ih; ++h) {
            double dot = 0.0;
            for (std::uint64_t i = 0; i < d.idim; ++i) {
              dot += idx_q[(((t * d.ih) + h) * d.idim) + i] * kp[i];
            }
            score += (idx_w[(t * d.ih) + h] * idx_sq[(t * d.ih) + h] * idx_scale) *
                     std::max(0.0, dot * sk);
          }
          scored.emplace_back(score, c);
        }
        std::ranges::stable_sort(scored, [](const auto& a, const auto& b) {
          if (a.first != b.first) return a.first > b.first;
          return a.second < b.second;
        });
        selected.reserve(d.top_k);
        for (std::uint64_t i = 0; i < d.top_k; ++i) selected.push_back(scored[i].second);
        std::ranges::sort(selected);
      } else {
        selected.resize(visible);
        for (std::uint64_t c = 0; c < visible; ++c) selected[c] = c;
      }

      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const std::uint64_t kh = h / (d.heads / d.kv_heads);
        std::vector<double> logits(selected.size());
        double max_logit = -std::numeric_limits<double>::infinity();
        for (std::size_t idx = 0; idx < selected.size(); ++idx) {
          const double* kp = k_at(selected[idx]) + (kh * d.d);
          double dot = 0.0;
          for (std::uint64_t i = 0; i < d.d; ++i) {
            dot += q[(((t * d.heads) + h) * d.d) + i] * kp[i];
          }
          logits[idx] = dot * attn_scale;
          max_logit = std::max(max_logit, logits[idx]);
        }
        double denom = 0.0;
        for (double& l : logits) {
          l = std::exp(l - max_logit);
          denom += l;
        }
        for (std::uint64_t i = 0; i < d.d; ++i) {
          double acc = 0.0;
          for (std::size_t idx = 0; idx < selected.size(); ++idx) {
            const double* vp = v_at(selected[idx]) + (kh * d.d);
            acc += (logits[idx] / denom) * vp[i];
          }
          attn_out[(((t * d.heads) + h) * d.d) + i] = acc;
        }
      }
    }
    seg_start += seg.rows;
  }

  io.stream = Product(io.weights.at(kOutput), d.heads * d.d, d.width, attn_out);
  return {};
}

}  // namespace

const ComponentDef& AttentionDsa() {
  static const ComponentDef def{
      .kind = "attention.dsa",
      .version = 1,
      .params = kDsaParams,
      .roles = kDsaRoles,
      .shapes = DsaShapes,
      .state = DsaState,
      .max_state_tensors = 3,
      .masks = DsaMasks,
      .emit = DsaEmit,
      .reference = DsaReference,
  };
  return def;
}

}  // namespace llmp::components::defs
