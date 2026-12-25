// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

#include "ir/decompose.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "format/encoding.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/infer.h"
#include "ir/op.h"
#include "ir/op_traits.h"
#include "ir/verify.h"

namespace llmp::ir {
namespace {

using format::Shape;

Shape S(std::uint64_t a, std::uint64_t b = 1, std::uint64_t c = 1, std::uint64_t d = 1) {
  return ShapeOf({a, b, c, d});
}

using Nb = std::array<std::uint64_t, format::kMaxDims>;

template <typename P>
P Get(const ParamBytes& bytes) {
  P p{};
  std::memcpy(&p, bytes.data(), sizeof(P));
  return p;
}

// The context a decomposition runs in: the builder and the sources.
class D {
 public:
  D(Builder& b, std::span<const TensorId> src) : b_(b), src_(src) {}
  Builder& b() { return b_; }
  std::size_t count() const { return src_.size(); }
  TensorId s(std::size_t i) const { return i < src_.size() ? src_[i] : TensorId{}; }
  // A copy: the builder's tensors move as it grows.
  TensorDesc t(TensorId id) const { return b_.tensor(id); }
  // Reshape only packed values. Fused inference's stand-ins carry a
  // strided view's strides (infer.cc StandIn) and expansion receives the
  // real sources, so both see what the node reads.
  TensorId Packed(TensorId id) {
    if (!b_.ok()) return {};
    return IsContiguous(t(id)) ? id : b_.Cont(id);
  }
  bool need(std::size_t required, std::size_t total) {
    if (!b_.ok()) {
      return false;
    }
    if (src_.size() < required || src_.size() > total) {
      b_.Refuse(GraphError::kArity,
                std::format("takes {} to {} sources, not {}", required, total, src_.size()));
      return false;
    }
    for (std::size_t i = 0; i < required; ++i) {
      if (!src_[i].valid()) {
        b_.Refuse(GraphError::kArity, std::format("source {} is required", i));
        return false;
      }
    }
    return true;
  }
  bool check(bool ok, GraphError e, const std::string& what) {
    if (!ok && b_.ok()) {
      b_.Refuse(e, what);
    }
    return ok && b_.ok();
  }
  // A 2-D [n, m] view of `x` with strides nb0 and nbm at `offset` bytes.
  TensorId View2(TensorId x, std::uint64_t n, std::uint64_t m, std::uint64_t nb0, std::uint64_t nbm,
                 std::uint64_t offset) {
    return b_.View(x, S(n, m), Nb{nb0, nbm, nbm * m, nbm * m}, offset);
  }

 private:
  Builder& b_;
  std::span<const TensorId> src_;
};

// scale[ids] as [1, U, T]: each slot's value of a per-expert vector.
TensorId ScaleRows(D& d, TensorId scale, TensorId ids) {
  Builder& b = d.b();
  if (!b.ok()) {
    return {};
  }
  const TensorDesc& sc = d.t(scale);
  const TensorDesc& id = d.t(ids);
  const std::uint64_t e = sc.ne(0);
  const std::uint64_t u = id.ne(0);
  const std::uint64_t t = id.ne(1);
  const TensorId table =
      b.View(scale, S(1, e), Nb{sc.nb[0], sc.nb[0], sc.nb[0] * e, sc.nb[0] * e}, 0);
  const TensorId flat = b.Reshape(b.Cont(ids), S(u * t));
  const TensorId rows = b.GetRows(table, flat);  // [1, U · T]
  return b.Reshape(rows, S(1, u, t));
}

// One stream (or slot) of a [w, n, t] tensor as [w, t].
TensorId Slice(D& d, TensorId x, std::uint64_t i) {
  const TensorDesc& xt = d.t(x);
  return d.b().View(x, S(xt.ne(0), xt.ne(2)),
                    Nb{xt.nb[0], xt.nb[2], xt.nb[2] * xt.ne(2), xt.nb[2] * xt.ne(2)}, i * xt.nb[1]);
}

// Element `at` (a byte offset) of a vector, as [1].
TensorId Element(D& d, TensorId v, std::uint64_t index) {
  const TensorDesc& vt = d.t(v);
  const std::uint64_t e = vt.nb[0];
  return d.b().View(v, S(1), Nb{e, e, e, e}, index * e);
}

// Elements [first, first + n) of a vector, as [n].
TensorId Range(D& d, TensorId v, std::uint64_t first, std::uint64_t n) {
  const TensorDesc& vt = d.t(v);
  const std::uint64_t e = vt.nb[0];
  return d.b().View(v, S(n), Nb{e, e * n, e * n, e * n}, first * e);
}

// ---------------------------------------------------------------- composites

Outputs One(TensorId id) {
  Outputs o;
  o.ids[0] = id;
  o.n = id.valid() ? 1 : 0;
  return o;
}

Outputs HcPre(D& d, const HcParams& p) {
  if (!d.need(2, 2)) {
    return {};
  }
  Builder& b = d.b();
  TensorId x = d.s(0);
  TensorId acc{};
  if (p.fold == HcFold::kWeights) {
    const TensorDesc& w = d.t(d.s(1));
    for (std::uint64_t h = 0; h < p.streams && b.ok(); ++h) {
      const TensorId xh = Slice(d, x, h);
      const TensorId wh = d.View2(d.s(1), 1, w.ne(1), w.nb[0], w.nb[1], h * w.nb[0]);
      const TensorId term = b.Mul(xh, wh);
      acc = acc.valid() ? b.Add(acc, term) : term;
    }
    if (p.scale != 1.0f) {
      acc = b.Scale(acc, p.scale);
    }
    return One(acc);
  }
  const TensorId m = b.Mul(x, b.Unary(d.s(1), UnaryFn::kSigmoid));
  for (std::uint64_t h = 0; h < p.streams && b.ok(); ++h) {
    const TensorId term = Slice(d, m, h);
    acc = acc.valid() ? b.Add(acc, term) : b.Cont(term);
  }
  return One(b.Scale(acc, p.scale));
}

Outputs HcPost(D& d, const HcParams& p) {
  if (!d.need(3, 4)) {
    return {};
  }
  Builder& b = d.b();
  const TensorId y = d.s(0);
  const TensorId x = d.s(1);
  const TensorId post = d.s(2);
  const TensorId comb = d.s(3);
  const std::uint64_t hc = p.streams;
  const std::uint64_t w = d.t(y).ne(0);
  const std::uint64_t t = d.t(y).ne(1);
  TensorId out{};
  for (std::uint64_t dst = 0; dst < hc && b.ok(); ++dst) {
    const TensorDesc& pt = d.t(post);
    TensorId acc = b.Mul(y, d.View2(post, 1, t, pt.nb[0], pt.nb[1], dst * pt.nb[0]));
    if (comb.valid()) {
      const TensorDesc& ct = d.t(comb);
      for (std::uint64_t s = 0; s < hc && b.ok(); ++s) {
        const TensorId c =
            d.View2(comb, 1, t, ct.nb[0], ct.nb[2], (dst * ct.nb[0]) + (s * ct.nb[1]));
        acc = b.Add(acc, b.Mul(Slice(d, x, s), c));
      }
    } else {
      acc = b.Add(acc, Slice(d, x, dst));
    }
    const TensorId stream = b.Reshape(acc, S(w, 1, t));
    out = out.valid() ? b.Concat(out, stream, 1) : stream;
  }
  return One(hc == 1 ? b.Cont(out) : out);
}

Outputs HcMix(D& d, const HcParams& p) {
  if (!d.need(3, 3)) {
    return {};
  }
  Builder& b = d.b();
  const TensorId mixes = d.s(0);
  const TensorId scale = d.s(1);
  const TensorId base = d.s(2);
  const std::uint64_t hc = p.streams;
  const TensorDesc& mt = d.t(mixes);
  const std::uint64_t t = mt.ne(1);
  if (p.mix == HcMixKind::kSigmoid) {
    const std::uint64_t off = p.mix_offset;
    const std::uint64_t sc_idx = p.scale_index;
    const auto weights = [&](std::uint64_t at, std::uint64_t which) {
      TensorId v = d.View2(mixes, hc, t, mt.nb[0], mt.nb[1], at * mt.nb[0]);
      v = b.Add(b.Mul(v, Element(d, scale, which)), Range(d, base, at, hc));
      return b.Unary(v, UnaryFn::kSigmoid);
    };
    const TensorId pre = b.Scale(weights(off, sc_idx), 1.0f, p.eps);
    const TensorId post = b.Scale(weights(off + hc, sc_idx + 1), 2.0f, 0.0f);
    const TensorId pre_rows = b.Reshape(pre, S(hc, 1, t));
    const TensorId post_rows = b.Reshape(post, S(hc, 1, t));
    return One(b.Concat(pre_rows, post_rows, 1));
  }
  // Sinkhorn: [dst, src, t] from the hc² mixes at mix_offset (or 2·hc when packed).
  const std::uint64_t e = mt.nb[0];
  std::uint64_t off = p.mix_offset;
  if (off == 0) {
    off = (mt.ne(0) == hc * hc) ? 0 : 2 * hc;
  }
  std::uint64_t sc_idx = p.scale_index;
  if (sc_idx == 0) {
    sc_idx = (d.t(scale).ne(0) == 1) ? 0 : 2;
  }
  TensorId m = b.View(mixes, S(hc, hc, t), Nb{e, e * hc, mt.nb[1], mt.nb[1] * t}, off * e);
  m = b.Mul(m, Element(d, scale, sc_idx));
  const TensorDesc& bt = d.t(base);
  m = b.Add(m, b.View(base, S(hc, hc),
                      Nb{bt.nb[0], bt.nb[0] * hc, bt.nb[0] * hc * hc, bt.nb[0] * hc * hc},
                      off * bt.nb[0]));
  m = b.SoftMax(m, {}, {}, SoftMaxParams{});
  m = b.Scale(m, 1.0f, p.eps);
  const auto cols = [&] {
    TensorId s = b.SumRows(b.Cont(b.Permute(m, {1, 0, 2, 3})));  // [1, dst, t]
    s = b.Reshape(b.Scale(s, 1.0f, p.eps), S(hc, 1, t));
    m = b.Div(m, s);
  };
  const auto rows = [&] {
    m = b.Div(m, b.Scale(b.SumRows(m), 1.0f, p.eps));  // [1, src, t]
  };
  cols();
  for (std::uint32_t i = 1; i < p.iterations && b.ok(); ++i) {
    rows();
    cols();
  }
  return One(m);
}

Outputs IndexScore(D& d) {
  if (!d.need(3, 4)) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& q = d.t(d.s(0));
  const TensorDesc& k = d.t(d.s(1));
  const TensorDesc& w = d.t(d.s(2));
  const std::uint64_t c = k.ne(2);
  const TensorId kv =
      b.View(d.s(1), S(k.ne(0), c, 1, k.ne(3)), Nb{k.nb[0], k.nb[2], k.nb[2] * c, k.nb[3]}, 0);
  TensorId r = b.Unary(b.MatMul(kv, d.s(0)), UnaryFn::kRelu);  // [C, H, T, S]
  const TensorId ww =
      b.View(d.s(2), S(1, w.ne(0), w.ne(1), w.ne(3)), Nb{w.nb[0], w.nb[0], w.nb[1], w.nb[3]}, 0);
  r = b.Mul(r, ww);
  TensorId sum = b.SumRows(b.Cont(b.Permute(r, {1, 0, 2, 3})));  // [1, C, T, S]
  sum = b.Reshape(sum, S(c, q.ne(2), 1, q.ne(3)));
  if (d.s(3).valid()) {
    // The score is F32. Widening a half mask is exact and makes the
    // primitive add's types explicit for backends with homogeneous adds.
    const TensorId mask = d.t(d.s(3)).format.encoding == format::Encoding::kF32
                              ? d.s(3)
                              : b.Convert(d.Packed(d.s(3)), format::Encoding::kF32);
    sum = b.Add(sum, mask);
  }
  return One(sum);
}

Outputs RoundedIndexScore(D& d, const RoundedIndexScoreParams& p) {
  if (!d.need(4, 4) ||
      !d.check(p.query == QueryRounding::kF16 && p.reserved == std::array<std::uint8_t, 3>{},
               GraphError::kParams, "F16 query rounding with zero reserved bytes"))
    return {};
  Builder& b = d.b();
  const TensorDesc q = d.t(d.s(0));
  const TensorId key_values = d.Packed(d.s(1));
  const TensorId head_weights = d.Packed(d.s(2));
  const TensorDesc k = d.t(key_values);
  const TensorDesc w = d.t(head_weights);
  // The primitive float product takes F32 activations. Widening the rounded
  // half query is exact; both conversion roots are ordinary funded values.
  const TensorId half = b.Convert(d.Packed(d.s(0)), format::Encoding::kF16);
  const TensorId query = b.Convert(half, format::Encoding::kF32);
  const std::uint64_t cells = k.ne(2);
  const TensorId keys =
      b.View(key_values, S(k.ne(0), cells), Nb{k.nb[0], k.nb[2], k.nb[2] * cells, k.nb[3]}, 0);
  TensorId dots = b.MatMul(keys, query, {.accumulate = Accumulate::kF32});
  dots = b.Unary(dots, UnaryFn::kRelu);
  const TensorId weights =
      b.View(head_weights, S(1, w.ne(0), w.ne(1)), Nb{w.nb[0], w.nb[0], w.nb[1], w.nb[3]}, 0);
  const TensorId weighted = b.Mul(dots, weights);
  const TensorId sum = b.SumRows(b.Cont(b.Permute(weighted, {1, 0, 2, 3})));
  return One(
      b.PrefixOverwrite(b.Reshape(sum, S(cells, q.ne(2))), d.s(3), {.fill_bits = 0xff800000U}));
}

Outputs VisibleTopK(D& d, const TopKParams& p) {
  if (!d.need(2, 2)) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& x = d.t(d.s(0));
  const std::uint64_t c = x.ne(0);
  const std::uint64_t t = x.ne(1);
  const std::uint64_t keep = std::min<std::uint64_t>(p.k, c);
  // Overwrite invisible tail columns (>= visible_len) with quiet NaN so every
  // visible score (finite, -inf, or NaN at a lower column index) ranks ahead
  // of every invisible column under stable descending TopK.
  const TensorId prefixed = b.PrefixOverwrite(d.s(0), d.s(1), {.fill_bits = 0x7fc00000U});
  const TensorId top_ids = b.TopK(prefixed, static_cast<std::uint32_t>(keep));
  const TensorId top_f32 = b.Convert(top_ids, format::Encoding::kF32);
  const TensorId order = b.Argsort(top_f32, false);
  const TensorId sorted =
      b.Reshape(b.GetRows(b.Reshape(top_f32, S(1, keep, t)), order), S(keep, t));
  TensorId masked = b.PrefixOverwrite(sorted, d.s(1), {.fill_bits = 0xbf800000U});
  if (p.k > keep) {
    masked = b.Concat(masked, b.Fill(S(p.k - keep, t), -1.0f), 0);
  }
  return One(b.Convert(masked, format::Encoding::kI32));
}

Outputs SelectedMask(D& d, const SelectedMaskParams& p) {
  if (!d.need(2, 2)) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& raw = d.t(d.s(0));
  const TensorDesc& ids = d.t(d.s(1));
  const std::uint64_t window = raw.ne(0);
  const std::uint64_t t = raw.ne(1);
  const std::uint64_t k = ids.ne(0);
  const std::uint64_t cells = p.cells;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  TensorId raw_part = d.s(0);
  if (window < p.raw_cells) {
    const TensorId pad = b.Fill(S(p.raw_cells - window, t), neg_inf, format::Encoding::kF16);
    raw_part = b.Concat(raw_part, pad, 0);
  }
  const TensorId iota_i32 = b.Argsort(b.Fill(S(cells), 0.0f), false);
  const TensorId iota_f32 = b.Reshape(b.Convert(iota_i32, format::Encoding::kF32), S(cells, 1, 1));
  const TensorId grid = b.Repeat(iota_f32, S(cells, k, t));
  const TensorId ids_f32 = b.Reshape(b.Convert(d.s(1), format::Encoding::kF32), S(1, k, t));
  const TensorId diff = b.Sub(grid, ids_f32);
  const TensorId match = b.Scale(b.Unary(b.Unary(diff, UnaryFn::kAbs), UnaryFn::kSgn), -1.0f, 1.0f);
  const TensorId hits = b.Reshape(b.SumRows(b.Cont(b.Permute(match, {1, 0, 2, 3}))), S(cells, t));
  const TensorId cond = b.Convert(hits, format::Encoding::kI32);
  const TensorId zero_f16 = b.Fill(S(cells, t), 0.0f, format::Encoding::kF16);
  const TensorId ninf_f16 = b.Fill(S(cells, t), neg_inf, format::Encoding::kF16);
  const TensorId comp_part = b.Select(cond, zero_f16, ninf_f16);
  return One(b.Concat(raw_part, comp_part, 0));
}

Outputs Pool(D& d, const PoolParams& p) {
  if (!d.need(1, 2)) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& x = d.t(d.s(0));
  const std::uint64_t c = x.ne(0);
  const std::uint64_t r = p.ratio;
  const std::uint64_t n = x.ne(1) / r;
  const std::uint64_t a2 = x.ne(2);
  // Runs of matrix i3 as [R, C, N, A2]: a run's rows innermost.
  const auto runs = [&](TensorId v, std::uint64_t i3) {
    const TensorDesc& vt = d.t(v);
    const TensorId view = b.View(v, S(vt.ne(0), r, n, vt.ne(2)),
                                 Nb{vt.nb[0], vt.nb[1], vt.nb[1] * r, vt.nb[2]}, i3 * vt.nb[3]);
    return b.Cont(b.Permute(view, {1, 0, 2, 3}));
  };
  // Each of the A3 matrices pooled on its own (a view has four dims), then
  // joined along dim 3.
  TensorId out{};
  for (std::uint64_t i3 = 0; i3 < x.ne(3) && b.ok(); ++i3) {
    TensorId vals = runs(d.s(0), i3);
    if (p.kind == PoolKind::kSoftmax) {
      // IR softmax gives zero for an all-masked row. GGML CUDA's
      // softmax gives NaN there; its fminf/fmaxf clamp maps that to zero
      // while preserving every finite probability. The reference already
      // has zero probabilities and the clamp is its identity.
      const TensorId probabilities = b.SoftMax(runs(d.s(1), i3), {}, {}, SoftMaxParams{});
      vals = b.Mul(vals, b.Clamp(probabilities, 0.0F, 1.0F));
    }
    TensorId sum = b.Reshape(b.SumRows(vals), S(c, n, a2));
    if (p.kind == PoolKind::kMean) {
      sum = b.Scale(sum, 1.0f / static_cast<float>(r));
    }
    out = out.valid() ? b.Concat(out, sum, 3) : sum;
  }
  return One(b.tensor(out).is_view() ? b.Cont(out) : out);
}

Outputs Route(D& d, const RouteParams& p) {
  if (!d.need(1, 4)) {
    return {};
  }
  Builder& b = d.b();
  const TensorId logits = d.s(0);
  const std::uint64_t e = p.experts;
  const std::uint64_t u = p.used;
  const std::uint64_t t = d.t(logits).ne(1);
  TensorId probs{};
  switch (p.kind) {
    case RouteKind::kSoftmaxTopK:
      probs = b.SoftMax(logits, {}, {}, SoftMaxParams{});
      break;
    case RouteKind::kSigmoidTopK:
      probs = b.Unary(logits, UnaryFn::kSigmoid);
      break;
    case RouteKind::kSqrtSoftplusBias:
    case RouteKind::kHash:
      probs = b.Unary(b.Unary(logits, UnaryFn::kSoftplus), UnaryFn::kSqrt);
      break;
  }
  // llama.cpp's build_moe_ffn order: the probabilities' rows, the
  // selection, the selected rows.
  const TensorId rows = b.Reshape(probs, S(1, e, t));
  TensorId ids{};
  if (p.kind == RouteKind::kHash) {
    // [U, T]: the table read by the tokens, or without them each row's ids
    // looked up already (a token-hash side input's), aliased as they are
    // (a view of a strided side input is refused: SameViewSource).
    ids = d.s(3).valid() ? b.GetRows(d.s(2), d.s(3)) : d.s(2);
  } else {
    const TensorId selection = d.s(1).valid() ? b.Add(probs, d.s(1)) : probs;
    const TensorId order = b.Argsort(selection, true);
    const TensorDesc& ot = d.t(order);
    // The top U of each row's order, a view at the sort's row pitch (which
    // routed reads take back at that pitch). The fused node records packed
    // ids, so an expansion refuses a later view of them (SameViewSource)
    // rather than read the sort's other elements.
    ids = u == e ? order
                 : b.View(order, S(u, t), Nb{ot.nb[0], ot.nb[1], ot.nb[1] * t, ot.nb[1] * t}, 0);
  }
  TensorId w = b.Reshape(b.GetRows(rows, ids), S(u, t));
  if (p.normalize) {
    const TensorId sum = b.Clamp(b.SumRows(w), 0x1p-14f, std::numeric_limits<float>::infinity());
    w = b.Div(w, sum);
  }
  if (p.scale != 1.0f) {
    w = b.Scale(w, p.scale);
  }
  Outputs o;
  o.ids[0] = ids;
  o.ids[1] = w;
  o.n = 2;
  return o;
}

// llama.cpp's build_moe_ffn reduce: x times each slot's scale (a per-expert
// scale's rows gathered, or one gathered already), times its weight, then
// the slots' views (all of them first) added in slot order onto the first.
TensorId Reduce(D& d, TensorId x, TensorId w, TensorId ids, TensorId scale) {
  Builder& b = d.b();
  const TensorDesc& xt = d.t(x);
  if (scale.valid()) {
    const TensorDesc& st = d.t(scale);
    const bool gathered =
        st.ne(0) == 1 && st.ne(1) == xt.ne(1) && st.ne(2) == xt.ne(2) && st.ne(3) == 1;
    x = b.Mul(x, gathered ? scale : ScaleRows(d, scale, ids));
  }
  const TensorDesc& wt = d.t(w);
  const TensorId w3 =
      b.View(w, S(1, wt.ne(0), wt.ne(1)), Nb{wt.nb[0], wt.nb[0], wt.nb[1], wt.nb[1] * wt.ne(1)}, 0);
  const TensorId xw = b.Mul(x, w3);  // [n, U, T]
  const std::uint64_t u = wt.ne(0);
  std::vector<TensorId> slots;
  for (std::uint64_t i = 0; i < u && b.ok(); ++i) slots.push_back(Slice(d, xw, i));
  if (!b.ok()) return {};
  // One slot: its view made a tensor of its own.
  TensorId acc = u == 1 ? b.Cont(slots.front()) : slots.front();
  for (std::uint64_t i = 1; i < u && b.ok(); ++i) {
    acc = b.Add(acc, slots[i]);
  }
  return acc;
}

Outputs ExpertReduce(D& d) {
  if (!d.need(2, 4)) {
    return {};
  }
  return One(Reduce(d, d.s(0), d.s(1), d.s(2), d.s(3)));
}

Outputs SsmConv(D& d) {
  if (!d.need(2, 2)) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& sx = d.t(d.s(0));
  const TensorDesc& c = d.t(d.s(1));
  const std::uint64_t k = c.ne(0);
  const std::uint64_t t = sx.ne(0) - k + 1;
  TensorId acc{};
  for (std::uint64_t j = 0; j < k && b.ok(); ++j) {
    const TensorId xj = b.View(d.s(0), S(t, sx.ne(1), sx.ne(2)), sx.nb, j * sx.nb[0]);
    const TensorId cj = d.View2(d.s(1), 1, c.ne(1), c.nb[0], c.nb[1], j * c.nb[0]);
    const TensorId term = b.Mul(xj, cj);
    acc = acc.valid() ? b.Add(acc, term) : term;
  }
  return One(b.Cont(b.Permute(acc, {1, 0, 2, 3})));
}

Outputs GatedDeltaNet(D& d) {
  if (!d.need(6, 6)) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& q = d.t(d.s(0));
  const TensorDesc& v = d.t(d.s(2));
  const std::uint64_t sk = q.ne(0);
  const std::uint64_t hk = q.ne(1);
  const std::uint64_t bq = q.ne(3);
  const std::uint64_t sv = v.ne(0);
  const std::uint64_t h = v.ne(1);
  const std::uint64_t t = v.ne(2);
  const std::uint64_t seqs = v.ne(3);
  // A token's [n, 1, heads, seqs] slice of a [n, heads, tokens, seqs] tensor.
  const auto token = [&](TensorId x, std::uint64_t i) {
    const TensorDesc& xt = d.t(x);
    return b.View(x, S(xt.ne(0), 1, xt.ne(1), xt.ne(3)), Nb{xt.nb[0], xt.nb[1], xt.nb[1], xt.nb[3]},
                  i * xt.nb[2]);
  };
  // Spread q or k across all tokens at once: head h reads h % Hk and sequence
  // s reads s / (B / Bq), producing [Sk, H, T, B].
  const auto spread_all = [&](TensorId x) {
    TensorId y = x;
    if (hk != h) {
      y = b.Repeat(y, S(sk, h, t, bq));
    }
    if (bq != seqs) {
      y = b.Reshape(d.Packed(y), S(sk * h * t, 1, bq));
      y = b.Reshape(b.Repeat(y, S(sk * h * t, seqs / bq, bq)), S(sk, h, t, seqs));
    }
    return y;
  };
  const TensorId q_all = spread_all(d.s(0));
  const TensorId k_all = spread_all(d.s(1));
  const TensorId kb_all = b.Mul(k_all, d.s(4));
  const TensorId decay_all = b.Unary(d.s(3), UnaryFn::kExp);
  const TensorDesc& kbt = d.t(kb_all);
  TensorId state = d.s(5);
  const float scale = 1.0f / std::sqrt(static_cast<float>(sk));
  std::vector<TensorId> outs;
  outs.reserve(static_cast<std::size_t>(t));
  for (std::uint64_t i = 0; i < t && b.ok(); ++i) {
    const TensorId qt = token(q_all, i);
    const TensorId kt = token(k_all, i);
    const TensorId decay = token(decay_all, i);  // [1 or Sk, 1, H, B]
    state = b.Mul(state, decay);
    const TensorId kv = b.MatMul(state, kt);  // [Sv, 1, H, B]
    const TensorId diff = b.Sub(token(d.s(2), i), kv);
    const TensorId kbt_rows = b.View(kb_all, S(1, sk, h, seqs),
                                     Nb{kbt.nb[0], kbt.nb[0], kbt.nb[1], kbt.nb[3]}, i * kbt.nb[2]);
    const TensorId outer = b.MatMul(kbt_rows, b.Reshape(diff, S(1, sv, h, seqs)));
    state = b.Add(state, outer);          // [Sk, Sv, H, B]
    outs.push_back(b.MatMul(state, qt));  // [Sv, 1, H, B]
  }
  while (outs.size() > 1 && b.ok()) {
    std::vector<TensorId> next;
    next.reserve((outs.size() + 1) / 2);
    for (std::size_t i = 0; i < outs.size() && b.ok(); i += 2) {
      next.push_back(i + 1 < outs.size() ? b.Concat(outs[i], outs[i + 1], 1) : outs[i]);
    }
    outs = std::move(next);
  }
  const TensorId joined = outs.empty() ? TensorId{} : outs.front();  // [Sv, T, H, B]
  Outputs o;
  o.ids[0] = b.Scale(b.Cont(b.Permute(joined, {0, 2, 1, 3})), scale);
  o.ids[1] = state;
  o.n = 2;
  return o;
}

// ------------------------------------------------------------ media (I1)

// The encoding a padded, convolved or concatenated value keeps: its own
// where a result may be recorded so, else F32 (one conversion first).
TensorId Values(D& d, TensorId x) {
  const format::Encoding e = d.t(x).format.encoding;
  return ResultEncoding(e) ? x : d.b().Convert(x, format::Encoding::kF32);
}

// x with `count` values of `axis` from index `first`, one wide each, in
// that order (first, first + step, ...), concatenated: a reflection's side.
TensorId Reflected(D& d, TensorId x, std::size_t axis, std::int64_t first, std::int64_t step,
                   std::uint32_t count) {
  Builder& b = d.b();
  TensorId side{};
  for (std::uint32_t i = 0; i < count && b.ok(); ++i) {
    const TensorDesc xt = d.t(x);
    format::Shape shape = xt.shape();
    shape.ne.at(axis) = 1;
    const auto at = static_cast<std::uint64_t>(first + (step * static_cast<std::int64_t>(i)));
    const TensorId one = b.Cont(b.View(x, shape, xt.nb, at * xt.nb.at(axis)));
    side = side.valid() ? b.Concat(side, one, static_cast<std::uint8_t>(axis)) : one;
  }
  return side;
}

// kPad: each padded axis in turn, as concatenations of fills (kConstant)
// or of one-wide views (kReflect) on both sides.
Outputs Pad(D& d, const PadParams& p) {
  if (!d.need(1, 1)) return {};
  Builder& b = d.b();
  TensorId cur = Values(d, d.s(0));
  // kReflect views slices of `cur` as activation tensors; materialize a stage
  // port (`kState`/`kInput`) into scratch once so the views stay in kScratch.
  if (p.mode == PadMode::kReflect && d.t(cur).role != Role::kActivation) {
    cur = b.Scale(cur, 1.0f);
  }
  for (std::size_t axis = 0; axis < 4 && b.ok(); ++axis) {
    const std::uint32_t lo = p.lo.at(axis);
    const std::uint32_t hi = p.hi.at(axis);
    if (lo == 0 && hi == 0) continue;
    const TensorDesc ct = d.t(cur);
    const auto dim = static_cast<std::uint8_t>(axis);
    const auto n = static_cast<std::int64_t>(ct.ne(axis));
    TensorId left{};
    TensorId right{};
    if (p.mode == PadMode::kConstant) {
      format::Shape shape = ct.shape();
      if (lo > 0) {
        shape.ne.at(axis) = lo;
        left = b.Fill(shape, p.value, ct.format.encoding);
      }
      if (hi > 0) {
        shape.ne.at(axis) = hi;
        right = b.Fill(shape, p.value, ct.format.encoding);
      }
    } else {
      if (lo > 0) left = Reflected(d, cur, axis, lo, -1, lo);      // x[lo], ..., x[1]
      if (hi > 0) right = Reflected(d, cur, axis, n - 2, -1, hi);  // x[n - 2], ...
    }
    if (left.valid()) cur = b.Concat(left, IsContiguous(d.t(cur)) ? cur : b.Cont(cur), dim);
    if (right.valid()) cur = b.Concat(IsContiguous(d.t(cur)) ? cur : b.Cont(cur), right, dim);
  }
  return One(cur);
}

// x [T, IC, N] as [IC / g, T, g, N], packed: each group's input channels
// a row of a time step, the groups a matrix each.
TensorId GroupRows(D& d, TensorId x, std::uint32_t groups) {
  Builder& b = d.b();
  const TensorDesc xt = d.t(x);
  const std::uint64_t t = xt.ne(0);
  const std::uint64_t ic = xt.ne(1);
  const std::uint64_t n = xt.ne(2);
  const TensorId rows = b.Cont(b.Transpose(x));  // [IC, T, N]
  if (groups == 1) return b.Reshape(rows, S(ic, t, 1, n));
  return b.Cont(b.Permute(b.Reshape(rows, S(ic / groups, groups, t, n)), {0, 2, 1, 3}));
}

// A [K, C, OC / g · g or IC] kernel's taps as [C, M, g, K] (packed), where
// `channel_first` says its second axis is the group's channels C and its
// third the M · g others (kConv1d's [K, IC/g, OC]: C = IC/g, M = OC/g), or
// the reverse (kConvTranspose1d's [K, OC/g, IC]: C = IC/g from the third).
TensorId Taps(D& d, TensorId w, std::uint32_t groups, bool channel_first) {
  Builder& b = d.b();
  const TensorId packed = d.Packed(w);
  const TensorDesc wt = d.t(packed);
  const std::uint64_t k = wt.ne(0);
  if (channel_first) {
    // [K, C, M, g] -> [C, M, g, K].
    const TensorId r = b.Reshape(packed, S(k, wt.ne(1), wt.ne(2) / groups, groups));
    return b.Cont(b.Permute(r, {3, 0, 1, 2}));
  }
  // [K, M, C, g] -> [C, M, g, K].
  const TensorId r = b.Reshape(packed, S(k, wt.ne(1), wt.ne(2) / groups, groups));
  return b.Cont(b.Permute(r, {3, 1, 0, 2}));
}

// Tap k of Taps' [C, M, g, K]: [C, M, g, 1].
TensorId Tap(D& d, TensorId taps, std::uint64_t k) {
  const TensorDesc tt = d.t(taps);
  return d.b().View(taps, S(tt.ne(0), tt.ne(1), tt.ne(2)), tt.nb, k * tt.nb[3]);
}

// Products' [M, T, g, N] as [T, M · g, N], packed.
TensorId TimeRows(D& d, TensorId y) {
  Builder& b = d.b();
  const TensorDesc yt = d.t(y);
  const TensorId t = b.Cont(b.Permute(y, {1, 0, 2, 3}));  // [T, M, g, N]
  return b.Reshape(t, S(yt.ne(1), yt.ne(0) * yt.ne(2), yt.ne(3)));
}

// One tap's product of `rows` [IC/g, T, g, N] and `tap` [IC/g, OC/g, g, 1]
// as [T, OC, N], packed. One sequence (N = 1) takes the transposed product,
// rows times tap, whose [T, OC/g, g] result is already time-first (no
// copy, and a single-output-channel tap is the vector, not the matrix);
// several take tap times rows, then the rows' permute.
TensorId TapProduct(D& d, TensorId tap, TensorId rows) {
  Builder& b = d.b();
  const ProductParams f32{.accumulate = Accumulate::kF32};
  const TensorDesc rt = d.t(rows);
  if (rt.ne(3) == 1 && d.t(tap).format.encoding == format::Encoding::kF32) {
    const TensorId y = b.MatMul(rows, tap, f32);  // [T, OC/g, g, 1]
    if (!b.ok()) return {};
    const TensorDesc yt = d.t(y);
    return b.Reshape(y, S(yt.ne(0), yt.ne(1) * yt.ne(2), 1));
  }
  return TimeRows(d, b.MatMul(tap, rows, f32));
}

TensorId WithBias(D& d, TensorId y, TensorId bias) {
  if (!bias.valid()) return y;
  Builder& b = d.b();
  const TensorId packed = d.Packed(bias);
  const TensorId f32 = d.t(packed).format.encoding == format::Encoding::kF32
                           ? packed
                           : b.Convert(packed, format::Encoding::kF32);
  return b.Add(y, b.Reshape(f32, S(1, d.t(f32).ne(0))));
}

// kConv1d: the zero-padded input's time rows, one product per tap over
// rows stride apart (from tap k's k · dilation), summed in tap order.
Outputs Conv1d(D& d, const Conv1dParams& p) {
  if (!d.need(2, 3)) return {};
  Builder& b = d.b();
  const TensorDesc wt = d.t(d.s(0));
  const TensorDesc xt = d.t(d.s(1));
  if (!d.check(p.stride > 0 && p.dilation > 0 && p.groups > 0 && wt.ne(0) > 0 &&
                   xt.ne(1) % p.groups == 0 && wt.ne(2) % p.groups == 0 &&
                   wt.ne(1) * p.groups == xt.ne(1),
               GraphError::kShape, "a 1-D convolution's kernel, groups and input"))
    return {};
  const std::uint64_t k = wt.ne(0);
  const std::uint64_t span = (std::uint64_t{p.dilation} * (k - 1)) + 1;
  const std::uint64_t padded = xt.ne(0) + (2ULL * p.padding);
  if (!d.check(padded >= span, GraphError::kShape, "the kernel is wider than the padded input"))
    return {};
  const std::uint64_t out_t = ((padded - span) / p.stride) + 1;
  TensorId x = d.s(1);
  if (p.padding > 0) {
    PadParams pad{};
    pad.lo[0] = pad.hi[0] = p.padding;
    x = b.Pad(x, pad);
  }
  const TensorId rows = GroupRows(d, x, p.groups);        // [IC/g, Tp, g, N]
  const TensorId taps = Taps(d, d.s(0), p.groups, true);  // [IC/g, OC/g, g, K]
  if (!b.ok()) return {};
  const TensorDesc rt = d.t(rows);
  TensorId acc{};
  for (std::uint64_t j = 0; j < k && b.ok(); ++j) {
    const TensorId xj = b.Cont(b.View(rows, S(rt.ne(0), out_t, rt.ne(2), rt.ne(3)),
                                      Nb{rt.nb[0], rt.nb[1] * p.stride, rt.nb[2], rt.nb[3]},
                                      j * p.dilation * rt.nb[1]));
    const TensorId term = TapProduct(d, Tap(d, taps, j), xj);
    acc = acc.valid() ? b.Add(acc, term) : term;  // [T', OC, N]
  }
  return One(WithBias(d, acc, d.s(2)));
}

// kConvTranspose1d: each tap's product over the input's time rows, its
// rows spread `stride` apart (zeros between) and shifted by k · dilation
// into one length, summed in tap order; then the padding cropped.
Outputs ConvTranspose1d(D& d, const ConvTranspose1dParams& p) {
  if (!d.need(2, 3)) return {};
  Builder& b = d.b();
  const TensorDesc wt = d.t(d.s(0));
  const TensorDesc xt = d.t(d.s(1));
  if (!d.check(p.stride > 0 && p.dilation > 0 && p.groups > 0 && wt.ne(0) > 0 && xt.ne(0) > 0 &&
                   wt.ne(2) == xt.ne(1) && xt.ne(1) % p.groups == 0,
               GraphError::kShape, "a transposed 1-D convolution's kernel, groups and input"))
    return {};
  const std::uint64_t k = wt.ne(0);
  const std::uint64_t t = xt.ne(0);
  const std::uint64_t oc = wt.ne(1) * p.groups;
  const std::uint64_t n = xt.ne(2);
  const std::uint64_t full =
      ((t - 1) * p.stride) + (std::uint64_t{p.dilation} * (k - 1)) + p.output_padding + 1;
  if (!d.check(full > 2ULL * p.padding, GraphError::kShape, "the padding crops the whole output"))
    return {};
  const std::uint64_t out_t = full - (2ULL * p.padding);
  const std::uint64_t length =
      std::max((t * p.stride) + (std::uint64_t{p.dilation} * (k - 1)), p.padding + out_t);
  const TensorId rows = GroupRows(d, d.s(1), p.groups);    // [IC/g, T, g, N]
  const TensorId taps = Taps(d, d.s(0), p.groups, false);  // [IC/g, OC/g, g, K]
  TensorId acc{};
  for (std::uint64_t j = 0; j < k && b.ok(); ++j) {
    TensorId y = TapProduct(d, Tap(d, taps, j), rows);  // [T, OC, N]
    if (p.stride > 1) {  // [T, OC, N] -> [s · T, OC, N], row t at t · s
      const TensorId flat = b.Reshape(y, S(1, t, oc * n));
      const TensorId zeros = b.Fill(S(p.stride - 1, t, oc * n), 0.0f);
      y = b.Reshape(b.Concat(flat, zeros, 0), S(p.stride * t, oc, n));
    }
    PadParams shift{};
    shift.lo[0] = static_cast<std::uint32_t>(j * p.dilation);
    shift.hi[0] = static_cast<std::uint32_t>(length - (j * p.dilation) - (p.stride * t));
    const TensorId placed = b.Pad(y, shift);  // [length, OC, N]
    acc = acc.valid() ? b.Add(acc, placed) : placed;
  }
  if (!b.ok()) return {};
  const TensorDesc at = d.t(acc);
  const TensorId cropped =
      b.Cont(b.View(acc, S(out_t, oc, n), at.nb, std::uint64_t{p.padding} * at.nb[0]));
  return One(WithBias(d, cropped, d.s(2)));
}

// fused.lstm: the recurrence step by step (op_traits.inc), each step's h
// concatenated at its own t.
Outputs Lstm(D& d, const LstmParams& p) {
  if (!d.need(2, 4)) return {};
  Builder& b = d.b();
  const TensorDesc xt = d.t(d.s(0));
  const TensorDesc wt = d.t(d.s(1));
  const std::uint64_t h = p.hidden;
  const std::uint64_t steps = xt.ne(1);
  const std::uint64_t batch = xt.ne(2);
  if (!d.check(h > 0 && xt.ne(0) == 4 * h && xt.ne(3) == 1 && steps > 0 &&
                   wt.shape().ne == S(h, 4 * h).ne,
               GraphError::kShape, "an LSTM's [4H, T, B] gates and [H, 4H] recurrence"))
    return {};
  for (std::size_t i = 2; i < 4; ++i) {
    if (d.s(i).valid() && !d.check(d.t(d.s(i)).shape().ne == S(h, batch).ne, GraphError::kShape,
                                   "an LSTM's [H, B] initial state"))
      return {};
  }
  const TensorId xp = Values(d, d.s(0));
  TensorId hs = d.s(2).valid() ? d.Packed(d.s(2)) : TensorId{};
  TensorId cs = d.s(3).valid() ? d.Packed(d.s(3)) : TensorId{};
  TensorId seq{};
  for (std::uint64_t i = 0; i < steps && b.ok(); ++i) {
    const std::uint64_t t = p.reverse ? steps - 1 - i : i;
    const TensorDesc pt = d.t(xp);
    TensorId z =
        b.Cont(b.View(xp, S(4 * h, batch),
                      Nb{pt.nb[0], pt.nb[2], pt.nb[2] * batch, pt.nb[2] * batch}, t * pt.nb[1]));
    if (hs.valid()) {
      z = b.Add(b.MatMul(d.s(1), hs, ProductParams{.accumulate = Accumulate::kF32}), z);
    }
    const TensorDesc zt = d.t(z);
    const auto gate = [&](std::uint64_t g, UnaryFn fn) {
      const TensorId v =
          b.View(z, S(h, batch), Nb{zt.nb[0], zt.nb[1], zt.nb[1] * batch, zt.nb[1] * batch},
                 g * h * zt.nb[0]);
      return b.Unary(b.Cont(v), fn);
    };
    const TensorId in = gate(0, UnaryFn::kSigmoid);
    const TensorId forget = gate(1, UnaryFn::kSigmoid);
    const TensorId cell = gate(2, UnaryFn::kTanh);
    const TensorId out = gate(3, UnaryFn::kSigmoid);
    const TensorId fresh = b.Mul(in, cell);
    cs = cs.valid() ? b.Add(b.Mul(forget, cs), fresh) : fresh;
    hs = b.Mul(out, b.Unary(cs, UnaryFn::kTanh));
    const TensorId piece = b.Reshape(hs, S(h, 1, batch));
    if (!seq.valid()) {
      seq = piece;
    } else {
      seq = p.reverse ? b.Concat(piece, seq, 1) : b.Concat(seq, piece, 1);
    }
  }
  return One(seq);
}

Outputs DecomposeLstm(D& d, const ParamBytes& params) { return Lstm(d, Get<LstmParams>(params)); }

Outputs DecomposeInstanceNormAffine(D& d, const ParamBytes& params) {
  if (!d.need(2, 2)) return {};
  const auto p = Get<InstanceNormAffineParams>(params);
  Builder& b = d.b();
  const TensorId x = d.Packed(d.s(0));
  const TensorId gb = d.Packed(d.s(1));
  const TensorDesc& xd = d.t(x);
  const TensorDesc& gbd = d.t(gb);
  const std::uint64_t t = xd.ne(0);
  const std::uint64_t c = xd.ne(2);
  if (!d.check(xd.ne(1) == 1 && t > 0 && c > 0 && gbd.ne(0) == 2 * c && gbd.ne(1) == 1 &&
                   gbd.ne(2) == 1 && gbd.ne(3) == 1,
               GraphError::kShape, "instance_norm_affine expects x [T, 1, C, N] and gb [2C, 1]")) {
    return {};
  }
  const float inv_t = 1.0f / static_cast<float>(t);
  const TensorId mean = b.Scale(b.SumRows(x), inv_t);
  const TensorId diff = b.Sub(x, mean);
  const TensorId var = b.Scale(b.SumRows(b.Mul(diff, diff)), inv_t);
  const TensorId sd = b.Unary(b.Scale(var, 1.0f, p.eps), UnaryFn::kSqrt);
  const TensorId normed = b.Div(diff, sd);
  const Nb st{4, 4 * c, 4 * c, 4 * c};
  const TensorId gamma = b.Reshape(b.Cont(b.View(gb, S(c), st, 0)), S(1, 1, c, 1));
  const TensorId beta = b.Reshape(b.Cont(b.View(gb, S(c), st, 4 * c)), S(1, 1, c, 1));
  const TensorId scale = p.gamma_bias == 0.0f ? gamma : b.Scale(gamma, 1.0f, p.gamma_bias);
  return One(b.Add(b.Mul(normed, scale), beta));
}

Outputs DecomposeSnakeAlpha(D& d, const ParamBytes& /*params*/) {
  if (!d.need(2, 2)) return {};
  Builder& b = d.b();
  const TensorId x = d.Packed(d.s(0));
  const TensorId alpha = d.Packed(d.s(1));
  const TensorDesc& xd = d.t(x);
  const TensorDesc& ad = d.t(alpha);
  if (!d.check(ad.ne(0) == 1 && ad.ne(1) == 1 && ad.ne(2) == xd.ne(2) && ad.ne(3) == 1,
               GraphError::kShape, "snake_alpha expects x [W, H, C, N] and alpha [1, 1, C, 1]")) {
    return {};
  }
  const TensorId sine = b.Unary(b.Mul(x, alpha), UnaryFn::kSin);
  return One(b.Add(x, b.Div(b.Mul(sine, sine), alpha)));
}

Outputs DecomposeSnakeBeta(D& d, const ParamBytes& /*params*/) {
  if (!d.need(3, 3)) return {};
  Builder& b = d.b();
  const TensorId x = d.Packed(d.s(0));
  const TensorId alpha = d.Packed(d.s(1));
  const TensorId beta = d.Packed(d.s(2));
  const TensorDesc& xd = d.t(x);
  const TensorDesc& ad = d.t(alpha);
  const TensorDesc& bd = d.t(beta);
  if (!d.check(ad.ne(0) == 1 && ad.ne(1) == 1 && ad.ne(2) == xd.ne(2) && ad.ne(3) == 1 &&
                   bd.ne(0) == 1 && bd.ne(1) == 1 && bd.ne(2) == xd.ne(2) && bd.ne(3) == 1,
               GraphError::kShape,
               "snake_beta expects x [W, H, C, N], alpha [1, 1, C, 1], and beta [1, 1, C, 1]")) {
    return {};
  }
  constexpr float kSnakeFloor = 1.0e-9F;
  const TensorId exp_a = b.Unary(alpha, UnaryFn::kExp);
  const TensorId exp_b = b.Unary(beta, UnaryFn::kExp);
  const TensorId inv =
      b.Div(b.Fill(ShapeOf({1, 1, xd.ne(2), 1}), 1.0F), b.Scale(exp_b, 1.0F, kSnakeFloor));
  const TensorId sine = b.Unary(b.Mul(x, exp_a), UnaryFn::kSin);
  return One(b.Add(x, b.Mul(b.Mul(sine, sine), inv)));
}

Outputs DecomposeWeightNorm(D& d, const ParamBytes& /*params*/) {
  if (!d.need(2, 2)) return {};
  Builder& b = d.b();
  const TensorId v = d.Packed(d.s(0));
  const TensorId g = d.Packed(d.s(1));
  const TensorDesc& vd = d.t(v);
  const TensorDesc& gd = d.t(g);
  if (!d.check(vd.ne(0) > 0 && vd.ne(1) > 0 && vd.ne(2) == 1 && vd.ne(3) == 1 && gd.ne(0) == 1 &&
                   gd.ne(1) == vd.ne(1) && gd.ne(2) == 1 && gd.ne(3) == 1,
               GraphError::kShape, "weight_norm expects v [inner, outer] and g [1, outer]")) {
    return {};
  }
  const TensorId norm = b.Unary(b.SumRows(b.Mul(v, v)), UnaryFn::kSqrt);
  const TensorId scale = b.Div(g, norm);
  return One(b.Mul(v, scale));
}

Outputs DecomposeBlockMix(D& d, const ParamBytes& params) {
  if (!d.need(2, 3)) {
    return {};
  }
  const auto p = Get<BlockMixParams>(params);
  Builder& b = d.b();
  const TensorId entries = d.s(0);
  const TensorId queries = d.s(1);
  const TensorDesc& ed = d.t(entries);
  const TensorDesc& qd = d.t(queries);
  const std::uint64_t w = ed.ne(0);
  const std::uint64_t n = ed.ne(1);
  const std::uint64_t rows = ed.ne(2);
  const std::uint64_t q = qd.ne(1);
  if (!d.check(ed.ne(3) == 1 && qd.ne(0) == w && qd.ne(2) == 1 && qd.ne(3) == 1 && w > 0 && n > 0 &&
                   rows > 0 && q > 0,
               GraphError::kShape, "block_mix expects entries [W, N, R] and queries [W, Q]")) {
    return {};
  }
  TensorId all = d.Packed(entries);
  std::uint64_t total_n = n;
  if (d.count() == 3 && d.s(2).valid()) {
    const TensorDesc& pd = d.t(d.s(2));
    if (!d.check(pd.ne(0) == w && pd.ne(1) == rows && pd.ne(2) == 1 && pd.ne(3) == 1,
                 GraphError::kShape, "block_mix partial expects [W, R]")) {
      return {};
    }
    const TensorId last = b.Reshape(d.Packed(d.s(2)), S(w, 1, rows));
    all = b.Concat(all, last, 1);
    total_n = n + 1;
  }
  const TensorId u = b.RmsNorm(all, p.eps);
  const TensorId flat = b.Reshape(u, S(w, total_n * rows));
  const TensorId qf = qd.format.encoding == format::Encoding::kF32
                          ? queries
                          : b.Convert(queries, format::Encoding::kF32);
  const TensorId scores =
      q == 1 ? b.Reshape(b.MatMul(flat, qf), S(total_n, 1, rows))
             : b.Cont(b.Permute(b.Reshape(b.MatMul(queries, flat), S(q, total_n, rows)),
                                {1, 0, 2, 3}));
  const TensorId probs =
      b.SoftMax(scores, {}, {}, SoftMaxParams{.scale = 1.0f / std::sqrt(static_cast<float>(w))});
  return One(b.MatMul(b.Cont(b.Transpose(u)), probs));
}

Outputs DecomposeWriteSlots(D& d, const ParamBytes& params) {
  if (!d.need(2, 8)) {
    return {};
  }
  const auto p = Get<WriteSlotsParams>(params);
  if (!d.check(p.count >= 1 && p.count <= p.slots.size() &&
                   d.count() == static_cast<std::size_t>(p.count) + 1,
               GraphError::kParams, "write_slots expects 1 + count operands")) {
    return {};
  }
  Builder& b = d.b();
  const TensorId r = d.s(0);
  const TensorDesc& rd = d.t(r);
  const std::uint64_t w = rd.ne(0);
  const std::uint64_t streams = rd.ne(1);
  const std::uint64_t rows = rd.ne(2);
  if (!d.check(rd.ne(3) == 1 && w > 0 && streams > 0 && rows > 0 &&
                   rd.format.encoding == format::Encoding::kF32,
               GraphError::kShape, "write_slots expects F32 streams [W, S, R]")) {
    return {};
  }
  for (std::uint8_t k = 0; k < p.count; ++k) {
    const TensorDesc& vd = d.t(d.s(1 + k));
    if (!d.check(p.slots.at(k) < streams && vd.ne(0) == w && vd.ne(1) == rows && vd.ne(2) == 1 &&
                     vd.ne(3) == 1 && vd.format.encoding == format::Encoding::kF32,
                 GraphError::kShape, "write_slots value must be F32 [W, R] at a valid slot")) {
      return {};
    }
  }
  const auto written = [&](std::uint64_t s) -> TensorId {
    TensorId v{};
    for (std::uint8_t k = 0; k < p.count; ++k) {
      if (p.slots.at(k) == s) v = d.s(1 + k);
    }
    return v;
  };
  TensorId out{};
  const auto append = [&](TensorId piece) { out = out.valid() ? b.Concat(out, piece, 1) : piece; };
  for (std::uint64_t s = 0; s < streams;) {
    if (const TensorId v = written(s); v.valid()) {
      append(b.Reshape(d.Packed(v), S(w, 1, rows)));
      ++s;
      continue;
    }
    std::uint64_t end = s + 1;
    while (end < streams && !written(end).valid()) ++end;
    const format::Shape shape = S(w, end - s, rows);
    const std::array<std::uint64_t, 4> nb{rd.nb[0], rd.nb[1], rd.nb[2], rd.nb[2] * rows};
    append(b.Cont(b.View(r, shape, nb, s * rd.nb[1])));
    s = end;
  }
  return One(out);
}

Outputs DecomposeDynamicConv(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) return {};
  const auto p = Get<DynamicConvParams>(params);
  if (!d.check(p.side <= 1 && p.taps > 0 && p.group > 0 && p.seg_rows > 0, GraphError::kParams,
               "dynamic_conv requires side <= 1 and positive taps, group, seg_rows")) {
    return {};
  }
  const TensorDesc vd = d.t(d.s(0));
  const TensorDesc dd = d.t(d.s(1));
  const TensorDesc bd = d.t(d.s(2));
  const std::uint64_t width = vd.ne(0);
  const std::uint64_t rows = vd.ne(1);
  if (!d.check(vd.format.encoding == format::Encoding::kF32 &&
                   dd.format.encoding == format::Encoding::kF32 &&
                   bd.format.encoding == format::Encoding::kF32 && vd.ne(2) == 1 && vd.ne(3) == 1 &&
                   dd.ne(2) == 1 && dd.ne(3) == 1 && bd.ne(3) == 1 && width > 0 &&
                   width % p.group == 0 && rows > 0 && rows % p.seg_rows == 0 &&
                   dd.ne(0) == 2 * std::uint64_t{p.taps} * (width / p.group) && dd.ne(1) == rows &&
                   bd.ne(0) == width && bd.ne(1) == p.taps && bd.ne(2) == 2,
               GraphError::kShape, "dynamic_conv operand shape mismatch")) {
    return {};
  }
  const std::uint64_t groups = width / p.group;
  const std::uint64_t segs = rows / p.seg_rows;
  const TensorId v = d.Packed(d.s(0));
  const TensorId coefs = d.Packed(d.s(1));
  const TensorId base = d.Packed(d.s(2));
  if (!b.ok()) return {};
  const TensorDesc vp = d.t(v);
  const TensorDesc dp = d.t(coefs);
  const TensorDesc bp = d.t(base);
  TensorId out{};
  for (std::uint32_t t = 0; t < p.taps; ++t) {
    const std::uint64_t at = (std::uint64_t{p.side} * p.taps) + t;
    const auto coef_shape = S(groups, rows);
    TensorId coef =
        b.Cont(b.View(coefs, coef_shape, Nb{dp.nb[0], dp.nb[1], dp.nb[1] * rows, dp.nb[1] * rows},
                      at * groups * 4));
    coef = b.Repeat(b.Reshape(coef, S(1, groups, rows)), S(p.group, groups, rows));
    coef = b.Reshape(coef, S(width, rows));
    const auto row = S(width);
    const TensorId kernel =
        b.View(base, row, Nb{bp.nb[0], width * 4, width * 4, width * 4}, at * width * 4);
    TensorId values = v;
    if (t != 0) {
      TensorId joined{};
      for (std::uint64_t s = 0; s < segs; ++s) {
        TensorId one{};
        if (p.seg_rows <= t) {
          one = b.Fill(S(width, p.seg_rows), 0.0F);
        } else {
          const auto kept = S(width, p.seg_rows - t);
          one = b.Cont(b.View(
              v, kept,
              Nb{vp.nb[0], vp.nb[1], vp.nb[1] * (p.seg_rows - t), vp.nb[1] * (p.seg_rows - t)},
              s * p.seg_rows * vp.nb[1]));
          PadParams pad{};
          pad.lo[1] = t;
          one = b.Pad(one, pad);
        }
        joined = joined.valid() ? b.Concat(joined, one, 1) : one;
      }
      values = joined;
    }
    const TensorId term = b.Mul(b.Add(coef, kernel), values);
    out = out.valid() ? b.Add(out, term) : term;
  }
  return One(out);
}

Outputs DecomposeShortConv(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, kMaxSources)) {
    return {};
  }
  const auto p = Get<ShortConvParams>(params);
  const std::size_t owners = d.count() >= 5 ? d.count() - 5 : 0;
  if (!d.check(d.count() >= 5 && p.owners == owners && owners >= 1 &&
                   owners <= kShortConvOwnersMax && std::isfinite(p.scale) && p.residual <= 1,
               GraphError::kParams, "short_conv requires 1..6 owners and finite scale")) {
    return {};
  }
  const TensorDesc xt = d.t(d.s(0));
  const TensorDesc wt = d.t(d.s(1));
  const std::uint64_t width = xt.ne(0);
  const std::uint64_t total = xt.ne(1);
  const std::uint64_t kernel = wt.ne(0);
  if (!d.check(xt.format.encoding == format::Encoding::kF32 &&
                   wt.format.encoding == format::Encoding::kF32 && xt.ne(2) == 1 && xt.ne(3) == 1 &&
                   wt.ne(2) == 1 && wt.ne(3) == 1 && kernel >= 2 && wt.ne(1) == width &&
                   total % owners == 0,
               GraphError::kShape,
               "short_conv expects F32 [C, O*n] input and [K, C] taps with K >= 2")) {
    return {};
  }
  const std::uint64_t hist = kernel - 1;
  const std::uint64_t n = total / owners;
  const bool dynamic = p.dynamic_heads > 0;
  if (!d.check(dynamic == d.s(3).valid(), GraphError::kArity,
               "short_conv coefficients operand must match dynamic_heads")) {
    return {};
  }
  if (dynamic) {
    const TensorDesc ct = d.t(d.s(3));
    if (!d.check(ct.format.encoding == format::Encoding::kF32 && ct.ne(0) == kernel &&
                     ct.ne(1) == p.dynamic_heads && ct.ne(2) == total && ct.ne(3) == 1 &&
                     width % p.dynamic_heads == 0,
                 GraphError::kShape,
                 "short_conv coefficients must be F32 [K, H, T] with C % H == 0")) {
      return {};
    }
  }
  const bool has_addend = d.s(4).valid();
  if (has_addend) {
    const TensorDesc at = d.t(d.s(4));
    if (!d.check(at.format.encoding == format::Encoding::kF32 && at.ne(0) == width &&
                     at.ne(1) == total && at.ne(2) == 1 && at.ne(3) == 1,
                 GraphError::kShape, "short_conv addend must be F32 [C, O*n]")) {
      return {};
    }
  }
  const TensorId x_packed = d.Packed(d.s(0));
  const TensorId x3 = b.Reshape(x_packed, S(width, total, 1));
  const TensorId coeffs_packed = dynamic ? d.Packed(d.s(3)) : TensorId{};
  if (!b.ok()) {
    return {};
  }
  const TensorDesc x3d = d.t(x3);
  const TensorDesc cd = dynamic ? d.t(coeffs_packed) : TensorDesc{};
  std::vector<TensorId> histories(owners);
  for (std::size_t o = 0; o < owners; ++o) {
    const TensorDesc hd = d.t(d.s(5 + o));
    if (!d.check(hd.format.encoding == format::Encoding::kF32 &&
                     hd.ne(0) * hd.ne(1) * hd.ne(2) * hd.ne(3) == hist * width,
                 GraphError::kShape, "short_conv history must be F32 of (K-1)*C elements")) {
      return {};
    }
    histories[o] = b.Reshape(d.Packed(d.s(5 + o)), S(hist, width, 1));
  }
  TensorId joined{};
  for (std::size_t o = 0; o < owners; ++o) {
    const TensorId mine =
        owners == 1
            ? x3
            : b.View(x3, S(width, n, 1), Nb{x3d.nb[0], x3d.nb[1], x3d.nb[1] * n, x3d.nb[1] * n},
                     o * n * x3d.nb[1]);
    const TensorId input = b.Concat(histories[o], b.Cont(b.Transpose(mine)), 0);
    if (!b.ok()) return {};
    const TensorDesc it = d.t(input);
    const TensorId tail =
        b.View(input, S(hist, width, 1), Nb{it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
               (it.ne(0) - hist) * it.nb[0]);
    b.CacheStore(d.s(5 + o), b.Reshape(b.Cont(tail), S(hist * width, 1)), d.s(2));
    TensorId y = b.SsmConv(input, d.s(1));
    if (dynamic) {
      const std::uint64_t dim = width / p.dynamic_heads;
      const TensorId by_time = b.Cont(b.Transpose(input));
      if (!b.ok()) return {};
      const TensorDesc bt = d.t(by_time);
      const TensorId mine_c =
          owners == 1 ? coeffs_packed
                      : b.View(coeffs_packed, S(kernel, p.dynamic_heads, n),
                               Nb{cd.nb[0], cd.nb[1], cd.nb[2], cd.nb[2] * n}, o * n * cd.nb[2]);
      const TensorDesc mcd = d.t(mine_c);
      TensorId acc = b.Reshape(y, S(dim, p.dynamic_heads, n));
      for (std::uint64_t lag = 0; lag < kernel; ++lag) {
        const TensorId lagged =
            b.View(by_time, S(dim, p.dynamic_heads, n),
                   Nb{bt.nb[0], dim * bt.nb[0], bt.nb[1], bt.nb[1] * n}, (hist - lag) * bt.nb[1]);
        const TensorId tap =
            b.Cont(b.View(mine_c, S(1, p.dynamic_heads, n),
                          Nb{mcd.nb[0], mcd.nb[1], mcd.nb[2], mcd.nb[2] * n}, lag * mcd.nb[0]));
        acc = b.Add(acc, b.Mul(b.Cont(lagged), tap));
      }
      y = b.Reshape(acc, S(width, n, 1));
    }
    if (p.residual != 0) y = b.Add(y, mine);
    if (p.scale != 1.0f) y = b.Scale(y, p.scale);
    joined = joined.valid() ? b.Concat(joined, y, 1) : y;
  }
  TensorId out = b.Reshape(joined, S(width, total));
  if (has_addend) out = b.Add(out, d.s(4));
  return One(out);
}

Outputs DecomposeGatedShortConv(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(4, kMaxSources)) {
    return {};
  }
  const auto p = Get<GatedShortConvParams>(params);
  const std::size_t owners = d.count() >= 3 ? d.count() - 3 : 0;
  if (!d.check(d.count() >= 3 && p.owners == owners && owners >= 1 &&
                   owners <= kGatedShortConvOwnersMax && p.save_bx <= 1,
               GraphError::kParams,
               "gated_short_conv requires 1..6 owners and save_bx in {0, 1}")) {
    return {};
  }
  const TensorDesc bcxt = d.t(d.s(0));
  const TensorDesc wt = d.t(d.s(1));
  const std::uint64_t width3 = bcxt.ne(0);
  const std::uint64_t total = bcxt.ne(1);
  const std::uint64_t kernel = wt.ne(0);
  const std::uint64_t width = wt.ne(1);
  if (!d.check(bcxt.format.encoding == format::Encoding::kF32 &&
                   wt.format.encoding == format::Encoding::kF32 && bcxt.ne(2) == 1 &&
                   bcxt.ne(3) == 1 && wt.ne(2) == 1 && wt.ne(3) == 1 && kernel >= 2 &&
                   width3 == 3 * width && total % owners == 0,
               GraphError::kShape,
               "gated_short_conv expects F32 [3*C, O*n] bcx and [K, C] taps with K >= 2")) {
    return {};
  }
  const std::uint64_t hist = kernel - 1;
  const std::uint64_t n = total / owners;
  const TensorId bcx_packed = d.Packed(d.s(0));
  if (!b.ok()) return {};
  const TensorDesc bd = d.t(bcx_packed);
  const Nb slice_nb{bd.nb[0], bd.nb[1], bd.nb[2], bd.nb[3]};
  const TensorId b_gate = b.Cont(b.View(bcx_packed, S(width, total), slice_nb, 0));
  const TensorId c_gate = b.Cont(b.View(bcx_packed, S(width, total), slice_nb, width * bd.nb[0]));
  const TensorId x_in = b.Cont(b.View(bcx_packed, S(width, total), slice_nb, 2 * width * bd.nb[0]));
  const TensorId bx = b.Mul(b_gate, x_in);
  const TensorId bx3 = b.Reshape(bx, S(width, total, 1));
  const TensorId c3 = b.Reshape(c_gate, S(width, total, 1));
  if (!b.ok()) return {};
  const TensorDesc bx3d = d.t(bx3);
  const TensorDesc c3d = d.t(c3);
  std::vector<TensorId> histories(owners);
  for (std::size_t o = 0; o < owners; ++o) {
    const TensorDesc hd = d.t(d.s(3 + o));
    if (!d.check(hd.format.encoding == format::Encoding::kF32 &&
                     hd.ne(0) * hd.ne(1) * hd.ne(2) * hd.ne(3) == hist * width,
                 GraphError::kShape, "gated_short_conv history must be F32 of (K-1)*C elements")) {
      return {};
    }
    histories[o] = b.Reshape(d.Packed(d.s(3 + o)), S(hist, width, 1));
  }
  TensorId joined{};
  for (std::size_t o = 0; o < owners; ++o) {
    const TensorId mine_bx =
        owners == 1 ? bx3
                    : b.View(bx3, S(width, n, 1),
                             Nb{bx3d.nb[0], bx3d.nb[1], bx3d.nb[1] * n, bx3d.nb[1] * n},
                             o * n * bx3d.nb[1]);
    const TensorId mine_c =
        owners == 1
            ? c3
            : b.View(c3, S(width, n, 1), Nb{c3d.nb[0], c3d.nb[1], c3d.nb[1] * n, c3d.nb[1] * n},
                     o * n * c3d.nb[1]);
    const TensorId input = b.Concat(histories[o], b.Cont(b.Transpose(mine_bx)), 0);
    if (!b.ok()) return {};
    if (p.save_bx == 0) {
      const TensorDesc it = d.t(input);
      const TensorId tail =
          b.View(input, S(hist, width, 1), Nb{it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                 (it.ne(0) - hist) * it.nb[0]);
      b.CacheStore(d.s(3 + o), b.Reshape(b.Cont(tail), S(hist * width, 1)), d.s(2));
    }
    const TensorId conv_out = b.SsmConv(input, d.s(1));
    const TensorId y = b.Mul(mine_c, conv_out);
    joined = joined.valid() ? b.Concat(joined, y, 1) : y;
  }
  const TensorId y_out = b.Reshape(joined, S(width, total));
  if (p.save_bx != 0) {
    Outputs o;
    o.ids[0] = y_out;
    o.ids[1] = bx;
    o.n = (y_out.valid() && bx.valid()) ? 2 : 0;
    return o;
  }
  return One(y_out);
}

Outputs DecomposeDualRmsNormConcat(D& d, const ParamBytes& params) {
  if (!d.need(2, 2)) {
    return {};
  }
  const auto p = Get<NormParams>(params);
  Builder& b = d.b();
  const TensorId a = d.s(0);
  const TensorId b_in = d.s(1);
  const TensorDesc& ad = d.t(a);
  const TensorDesc& bd = d.t(b_in);
  if (!d.check(ad.ne(0) > 0 && ad.ne(1) > 0 && ad.ne(2) == 1 && ad.ne(3) == 1 &&
                   ad.ne(0) == bd.ne(0) && ad.ne(1) == bd.ne(1) && bd.ne(2) == 1 && bd.ne(3) == 1 &&
                   ad.format.encoding == format::Encoding::kF32 &&
                   bd.format.encoding == format::Encoding::kF32,
               GraphError::kShape, "dual_rms_norm_concat expects two F32 [W, R] tensors")) {
    return {};
  }
  return One(b.Concat(b.RmsNorm(a, p.eps), b.RmsNorm(b_in, p.eps), 0));
}

Outputs DecomposeTanhGateMix(D& d, const ParamBytes& /*params*/) {
  if (!d.need(4, 4)) {
    return {};
  }
  Builder& b = d.b();
  const TensorId x = d.s(0);
  const TensorId m = d.s(1);
  const TensorId f = d.s(2);
  const TensorId g = d.s(3);
  const TensorDesc& xd = d.t(x);
  for (std::size_t i = 0; i < 4; ++i) {
    const TensorDesc& sd = d.t(d.s(i));
    if (!d.check(sd.format.encoding == format::Encoding::kF32 && sd.ne(0) == xd.ne(0) &&
                     sd.ne(1) == xd.ne(1) && sd.ne(2) == xd.ne(2) && sd.ne(3) == xd.ne(3),
                 GraphError::kShape, "tanh_gate_mix expects four matching F32 tensors")) {
      return {};
    }
  }
  const TensorId forget = b.Unary(f, UnaryFn::kTanh);
  const TensorId gain = b.Unary(g, UnaryFn::kTanh);
  return One(b.Add(b.Sub(x, b.Mul(forget, x)), b.Mul(gain, m)));
}

Outputs DecomposeDualGateProjTanhMix(D& d, const ParamBytes& /*params*/) {
  if (!d.need(5, 5)) {
    return {};
  }
  Builder& b = d.b();
  const TensorId x = d.s(0);
  const TensorId m = d.s(1);
  const TensorId down = d.s(2);
  const TensorId forget_w = d.s(3);
  const TensorId gain_w = d.s(4);
  const TensorDesc& xd = d.t(x);
  const TensorDesc& md = d.t(m);
  const TensorDesc& dd = d.t(down);
  const TensorDesc& fd = d.t(forget_w);
  const TensorDesc& gd = d.t(gain_w);
  const auto is_weight_enc = [](format::Encoding e) {
    return e == format::Encoding::kBF16 || e == format::Encoding::kF16 ||
           e == format::Encoding::kF32;
  };
  if (!d.check(xd.format.encoding == format::Encoding::kF32 &&
                   md.format.encoding == format::Encoding::kF32 &&
                   dd.format.encoding == format::Encoding::kF32 &&
                   is_weight_enc(fd.format.encoding) && gd.format.encoding == fd.format.encoding &&
                   xd.ne(0) > 0 && xd.ne(1) > 0 && xd.ne(2) == 1 && xd.ne(3) == 1 &&
                   md.ne(0) == xd.ne(0) && md.ne(1) == xd.ne(1) && md.ne(2) == 1 && md.ne(3) == 1 &&
                   dd.ne(0) > 0 && dd.ne(1) == xd.ne(1) && dd.ne(2) == 1 && dd.ne(3) == 1 &&
                   fd.ne(0) == dd.ne(0) && fd.ne(1) == xd.ne(0) && fd.ne(2) == 1 && fd.ne(3) == 1 &&
                   gd.ne(0) == dd.ne(0) && gd.ne(1) == xd.ne(0) && gd.ne(2) == 1 && gd.ne(3) == 1,
               GraphError::kShape,
               "dual_gate_proj_tanh_mix expects F32 x/m [W, R], down [K, R], and matching "
               "F32/BF16/F16 forget/gain [K, W]")) {
    return {};
  }
  const TensorId forget_raw = b.MatMul(forget_w, down);
  const TensorId gain_raw = b.MatMul(gain_w, down);
  const TensorId forget = b.Unary(forget_raw, UnaryFn::kTanh);
  const TensorId gain = b.Unary(gain_raw, UnaryFn::kTanh);
  return One(b.Add(b.Sub(x, b.Mul(forget, x)), b.Mul(gain, m)));
}

Outputs DecomposeRelu2(D& d, const ParamBytes& /*params*/) {
  if (!d.need(1, 1)) {
    return {};
  }
  Builder& b = d.b();
  const TensorId x = d.s(0);
  const TensorDesc& xd = d.t(x);
  if (!d.check(xd.format.encoding == format::Encoding::kF32 && xd.ne(0) > 0, GraphError::kShape,
               "relu2 expects an F32 tensor")) {
    return {};
  }
  const TensorId r = b.Unary(x, UnaryFn::kRelu);
  return One(b.Mul(r, r));
}

Outputs DecomposeMatMulRelu2(D& d, const ParamBytes& /*params*/) {
  if (!d.need(2, 2)) {
    return {};
  }
  Builder& b = d.b();
  const TensorId u = b.MatMul(d.s(0), d.s(1));
  const TensorId r = b.Unary(u, UnaryFn::kRelu);
  return One(b.Mul(r, r));
}

Outputs DecomposeClampedRelu2(D& d, const ParamBytes& params) {
  if (!d.need(1, 1)) {
    return {};
  }
  const auto p = Get<ClampedRelu2Params>(params);
  if (!d.check(std::isfinite(p.clamp_scale) && p.clamp_scale >= 0.0f, GraphError::kParams,
               "clamped_relu2 requires finite clamp_scale >= 0")) {
    return {};
  }
  Builder& b = d.b();
  TensorId u = d.s(0);
  const TensorDesc& ud = d.t(u);
  if (!d.check(ud.format.encoding == format::Encoding::kF32 && ud.ne(0) > 0, GraphError::kShape,
               "clamped_relu2 expects an F32 tensor")) {
    return {};
  }
  if (p.clamp_scale > 0.0f) {
    u = b.Scale(u, 1.0f / p.clamp_scale);
    u = b.Unary(u, UnaryFn::kTanh);
    u = b.Scale(u, p.clamp_scale);
    u = b.Convert(b.Convert(u, format::Encoding::kBF16), format::Encoding::kF32);
  }
  const TensorId r = b.Unary(u, UnaryFn::kRelu);
  return One(b.Mul(r, r));
}

Outputs DecomposeWideReadNorm(D& d, const ParamBytes& params) {
  const auto p = Get<WideReadNormParams>(params);
  const bool dual = p.dual != 0;
  const std::size_t arity = dual ? 5U : 3U;
  if (!d.need(arity, arity)) {
    return {};
  }
  if (!d.check(std::isfinite(p.eps) && p.eps > 0.0f, GraphError::kParams,
               "wide_read_norm requires finite eps > 0")) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& rd = d.t(d.s(0));
  const std::uint64_t w = rd.ne(0);
  const std::uint64_t hc = rd.ne(1);
  const std::uint64_t rows = rd.ne(2);
  const auto vec_f32 = [&](TensorId id, std::uint64_t n) {
    const TensorDesc& td = d.t(id);
    return td.format.encoding == format::Encoding::kF32 && td.ne(0) == n && td.ne(1) == 1 &&
           td.ne(2) == 1 && td.ne(3) == 1;
  };
  if (!d.check(rd.format.encoding == format::Encoding::kF32 && w > 0 && hc >= 2 && rows > 0 &&
                   rd.ne(3) == 1 && vec_f32(d.s(1), hc) && vec_f32(d.s(2), w) &&
                   (!dual || (vec_f32(d.s(3), hc) && vec_f32(d.s(4), w))),
               GraphError::kShape, "wide_read_norm expects F32 [W, S>=2, R], [S], [W]")) {
    return {};
  }
  const TensorId x = d.Packed(d.s(0));
  if (!b.ok()) return {};
  const TensorDesc xd = d.t(x);
  const format::Shape one = S(w, rows);
  const auto emit_one = [&](TensorId logits_in, TensorId norm_in) -> TensorId {
    const TensorId logits = d.Packed(logits_in);
    const TensorId norm_w = d.Packed(norm_in);
    const TensorId alpha_raw = b.Unary(logits, UnaryFn::kSigmoid);
    const TensorId alpha =
        b.Convert(b.Convert(alpha_raw, format::Encoding::kBF16), format::Encoding::kF32);
    if (!b.ok()) return {};
    const TensorDesc ad = d.t(alpha);
    const format::Shape scalar = S(1);
    const auto stream_view = [&](std::uint64_t s) {
      return b.View(x, one, Nb{xd.nb[0], xd.nb[2], xd.nb[2] * rows, xd.nb[2] * rows}, s * xd.nb[1]);
    };
    const auto alpha_s = [&](std::uint64_t s) {
      return b.View(alpha, scalar, Nb{ad.nb[0], ad.nb[0], ad.nb[0], ad.nb[0]}, s * ad.nb[0]);
    };
    TensorId sum = b.Mul(b.Cont(stream_view(0)), alpha_s(0));
    for (std::uint64_t s = 1; s < hc; ++s) {
      sum = b.Add(sum, b.Mul(b.Cont(stream_view(s)), alpha_s(s)));
    }
    const TensorId mixed =
        b.Convert(b.Convert(sum, format::Encoding::kBF16), format::Encoding::kF32);
    return b.Mul(b.RmsNorm(mixed, p.eps), norm_w);
  };
  const TensorId main_out = emit_one(d.s(1), d.s(2));
  if (!dual || !b.ok()) return One(main_out);
  const TensorId sc_out = emit_one(d.s(3), d.s(4));
  if (!b.ok()) return {};
  return Outputs{.ids = {main_out, sc_out}, .n = 2};
}

Outputs DecomposeWideWrite(D& d, const ParamBytes& params) {
  if (!d.need(4, 4)) {
    return {};
  }
  const auto p = Get<WideWriteParams>(params);
  if (!d.check(std::isfinite(p.max_forget) && p.max_forget >= 0.0f && p.max_forget <= 1.0f,
               GraphError::kParams, "wide_write requires finite max_forget in [0, 1]")) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& rd = d.t(d.s(0));
  const TensorDesc& ud = d.t(d.s(1));
  const std::uint64_t w = rd.ne(0);
  const std::uint64_t hc = rd.ne(1);
  const std::uint64_t rows = rd.ne(2);
  const auto vec_f32 = [&](TensorId id, std::uint64_t n) {
    const TensorDesc& td = d.t(id);
    return td.format.encoding == format::Encoding::kF32 && td.ne(0) == n && td.ne(1) == 1 &&
           td.ne(2) == 1 && td.ne(3) == 1;
  };
  if (!d.check(rd.format.encoding == format::Encoding::kF32 && w > 0 && hc >= 2 && rows > 0 &&
                   rd.ne(3) == 1 && ud.format.encoding == format::Encoding::kF32 &&
                   ud.shape().ne == S(w, rows).ne && vec_f32(d.s(2), hc) && vec_f32(d.s(3), hc),
               GraphError::kShape, "wide_write expects F32 [W, S>=2, R], [W, R], [S], [S]")) {
    return {};
  }
  const TensorId res = d.Packed(d.s(0));
  const TensorId blk = d.Packed(d.s(1));
  const TensorId wl = d.Packed(d.s(2));
  const TensorId rl = d.Packed(d.s(3));
  const TensorId write_w = b.Reshape(b.Scale(b.Unary(wl, UnaryFn::kSigmoid), 2.0f), S(1, hc, 1));
  const TensorId ret_w = b.Reshape(
      b.Scale(b.Unary(b.Unary(rl, UnaryFn::kNeg), UnaryFn::kSigmoid), -p.max_forget, 1.0f),
      S(1, hc, 1));
  const TensorId u = b.Repeat(b.Reshape(blk, S(w, 1, rows)), S(w, hc, rows));
  const TensorId sum = b.Add(b.Mul(res, ret_w), b.Mul(u, write_w));
  return One(b.Convert(b.Convert(sum, format::Encoding::kBF16), format::Encoding::kF32));
}

Outputs DecomposeL2Clip(D& d, const ParamBytes& params) {
  if (!d.need(1, 1)) {
    return {};
  }
  const auto p = Get<L2ClipParams>(params);
  Builder& b = d.b();
  const TensorId x = d.s(0);
  const TensorDesc& xd = d.t(x);
  if (!d.check(xd.format.encoding == format::Encoding::kF32 && xd.ne(0) > 0, GraphError::kShape,
               "l2_clip expects an F32 tensor")) {
    return {};
  }
  const TensorId norm = b.Unary(b.SumRows(b.Mul(x, x)), UnaryFn::kSqrt);
  const TensorId over = b.Clamp(b.Scale(norm, 1.0F / p.threshold, p.eps / p.threshold), 1.0F,
                                std::numeric_limits<float>::max());
  return One(b.Div(x, over));
}

Outputs DecomposeBiasedAttention(D& d, const ParamBytes& params) {
  if (!d.need(4, 9)) {
    return {};
  }
  const auto p = Get<BiasedAttnParams>(params);
  Builder& b = d.b();
  const TensorId queries = d.s(0);
  const TensorId keys = d.s(1);
  const TensorId values = d.s(2);
  const TensorId mask = d.s(3);
  const TensorId rel_table = d.s(4);
  const TensorId q_pos = d.s(5);
  const TensorId cell_pos = d.s(6);
  const TensorId row_sinks = d.s(7);
  const TensorId rel_proj = d.s(8);

  const bool has_rel = rel_table.valid();
  const bool has_rel_proj = rel_proj.valid();
  if (!d.check(q_pos.valid() == has_rel && cell_pos.valid() == has_rel, GraphError::kArity,
               "biased_attention requires rel_table, q_pos and cell_pos together")) {
    return {};
  }
  if (!d.check(!has_rel_proj || has_rel, GraphError::kArity,
               "biased_attention rel_proj requires rel_states, q_pos and cell_pos")) {
    return {};
  }
  const bool has_sinks = row_sinks.valid();
  if (!d.check(has_rel || has_sinks, GraphError::kArity,
               "biased_attention requires relative bias or row_sinks")) {
    return {};
  }

  const TensorDesc& qd = d.t(queries);
  const TensorDesc& kd = d.t(keys);
  const TensorDesc& vd = d.t(values);
  const TensorDesc& md = d.t(mask);
  const std::uint64_t dim = qd.ne(0);
  const std::uint64_t rows = qd.ne(1);
  const std::uint64_t heads = qd.ne(2);
  const std::uint64_t cells = kd.ne(1);
  const std::uint64_t kv_heads = kd.ne(2);
  const std::uint64_t vdim = vd.ne(0);
  if (!d.check(
          qd.format.encoding == format::Encoding::kF32 && qd.ne(3) == 1 && dim > 0 && rows > 0 &&
              heads > 0 && kd.ne(0) == dim && cells > 0 && kv_heads > 0 && kd.ne(3) == 1 &&
              heads % kv_heads == 0 && vdim > 0 && vd.ne(1) == cells && vd.ne(2) == kv_heads &&
              vd.ne(3) == 1 &&
              (md.format.encoding == format::Encoding::kF16 ||
               md.format.encoding == format::Encoding::kF32) &&
              md.ne(0) == cells && md.ne(1) >= rows && md.ne(2) == 1 && md.ne(3) == 1,
          GraphError::kShape,
          "biased_attention expects q [D, R, H], k [D, C, Hk], v [Dv, C, Hk], mask [C, >= R]")) {
    return {};
  }
  if (has_rel) {
    const TensorDesc& td = d.t(rel_table);
    const TensorDesc& qpd = d.t(q_pos);
    const TensorDesc& cpd = d.t(cell_pos);
    if (!d.check(td.format.encoding == format::Encoding::kF32 && td.ne(0) > 0 &&
                     td.ne(1) == heads && td.ne(2) == rows && td.ne(3) == 1 &&
                     qpd.format.encoding == format::Encoding::kI32 && qpd.ne(0) == rows &&
                     qpd.ne(1) == 1 && qpd.ne(2) == 1 && qpd.ne(3) == 1 &&
                     cpd.format.encoding == format::Encoding::kI32 && cpd.ne(0) == cells &&
                     cpd.ne(1) == 1 && cpd.ne(2) == 1 && cpd.ne(3) == 1,
                 GraphError::kShape,
                 "biased_attention rel inputs must be table/states F32 [E|Dr, H, R], q_pos I32 "
                 "[R], cell_pos I32 [C]")) {
      return {};
    }
    if (has_rel_proj) {
      const TensorDesc& rpd = d.t(rel_proj);
      if (!d.check(rpd.format.encoding == format::Encoding::kF32 && rpd.ne(0) == td.ne(0) &&
                       rpd.ne(1) > 0 && rpd.ne(2) == 1 && rpd.ne(3) == 1,
                   GraphError::kShape, "biased_attention rel_proj must be F32 [Dr, E]")) {
        return {};
      }
    }
  }
  if (has_sinks) {
    const TensorDesc& sd = d.t(row_sinks);
    if (!d.check(sd.format.encoding == format::Encoding::kF32 && sd.ne(0) == heads &&
                     sd.ne(1) == rows && sd.ne(2) == 1 && sd.ne(3) == 1,
                 GraphError::kShape, "biased_attention row_sinks must be F32 [H, R]")) {
      return {};
    }
  }

  TensorId logits = b.MatMul(keys, queries, {.accumulate = Accumulate::kF32});
  if (p.scale != 1.0f) logits = b.Scale(logits, p.scale);
  const format::Shape mask_shape = S(cells, rows);
  TensorId rows_mask =
      md.ne(1) == rows
          ? mask
          : b.View(mask, mask_shape, Nb{md.nb[0], md.nb[1], md.nb[1] * rows, md.nb[1] * rows}, 0);
  if (md.format.encoding != format::Encoding::kF32) {
    rows_mask = b.Convert(rows_mask, format::Encoding::kF32);
  }
  TensorId table = rel_table;
  if (has_rel_proj) {
    const TensorDesc& rpd = d.t(rel_proj);
    const TensorId flat = b.Reshape(rel_table, S(rpd.ne(0), heads * rows));
    table = b.Reshape(b.MatMul(rel_proj, flat), S(rpd.ne(1), heads, rows));
  }
  const TensorId bias = has_rel ? b.RelativeBias(table, q_pos, cell_pos) : TensorId{};
  logits = b.Add(logits, bias.valid() ? b.Add(bias, rows_mask) : rows_mask);
  TensorId probabilities{};
  if (has_sinks) {
    const TensorId column = b.Reshape(b.Cont(b.Transpose(row_sinks)), S(1, rows, heads));
    const TensorId joined = b.Concat(logits, column, 0);
    const TensorId all = b.SoftMax(joined, {}, {}, {.scale = 1.0f});
    const TensorDesc& ad = d.t(all);
    const format::Shape shape = S(cells, rows, heads);
    probabilities =
        b.Cont(b.View(all, shape, Nb{ad.nb[0], ad.nb[1], ad.nb[2], ad.nb[2] * heads}, 0));
  } else {
    probabilities = b.SoftMax(logits, {}, {}, {.scale = 1.0f});
  }
  const TensorId transposed = b.Cont(b.Transpose(values));
  const TensorId product = b.MatMul(transposed, probabilities);
  return One(b.Cont(b.Permute(product, {0, 2, 1, 3})));
}

Outputs DecomposeOwnerBiasedAttention(D& d, const ParamBytes& params) {
  if (!d.need(1, kMaxSources)) {
    return {};
  }
  const auto p = Get<OwnerBiasedAttnParams>(params);
  if (!d.check(p.owners >= 2 && p.owners <= kOwnerBiasedAttnMax && std::isfinite(p.scale) &&
                   p.scale > 0.0f,
               GraphError::kParams,
               "owner_biased_attention requires 2..4 owners and finite positive scale")) {
    return {};
  }
  Builder& b = d.b();
  const TensorId q = d.s(0);
  const TensorId rel_arg = d.s(1);
  const TensorId q_pos = d.s(2);
  const TensorId row_sinks = d.s(3);
  const TensorId rel_proj = d.s(4);

  const bool has_rel = rel_arg.valid();
  const bool has_sinks = row_sinks.valid();
  const bool has_rel_proj = rel_proj.valid();
  const std::size_t expected_sources = 5 + (has_rel ? 4 : 3) * static_cast<std::size_t>(p.owners);
  if (!d.check(q.valid() && q_pos.valid() == has_rel && (!has_rel_proj || has_rel) &&
                   (has_rel || has_sinks) && d.count() == expected_sources,
               GraphError::kArity, "owner_biased_attention source count mismatch")) {
    return {};
  }
  const TensorDesc& qd = d.t(q);
  const std::uint64_t dim = qd.ne(0);
  const std::uint64_t heads = qd.ne(1);
  const std::uint64_t total_rows = qd.ne(2);
  if (!d.check(qd.format.encoding == format::Encoding::kF32 && qd.ne(3) == 1 && dim > 0 &&
                   heads > 0 && total_rows > 0 && total_rows % p.owners == 0,
               GraphError::kShape,
               "owner_biased_attention expects q F32 [D, H, O*R] divisible by owners")) {
    return {};
  }
  const std::uint64_t seg_rows = total_rows / p.owners;
  if (!d.check(d.s(5).valid() && d.s(5 + p.owners).valid(), GraphError::kArity,
               "owner_biased_attention requires valid k0 and v0")) {
    return {};
  }
  const std::uint64_t vdim = d.t(d.s(5 + p.owners)).ne(0);
  const std::uint64_t kv_heads = d.t(d.s(5)).ne(2);
  if (has_rel) {
    const TensorDesc& rd = d.t(rel_arg);
    const TensorDesc& qpd = d.t(q_pos);
    if (!d.check(rd.format.encoding == format::Encoding::kF32 && rd.ne(0) > 0 &&
                     rd.ne(1) == heads && rd.ne(2) == total_rows && rd.ne(3) == 1 &&
                     qpd.format.encoding == format::Encoding::kI32 && qpd.ne(0) == total_rows &&
                     qpd.ne(1) == 1 && qpd.ne(2) == 1 && qpd.ne(3) == 1,
                 GraphError::kShape, "owner_biased_attention rel_arg/q_pos shape mismatch")) {
      return {};
    }
  }
  if (has_sinks) {
    const TensorDesc& sd = d.t(row_sinks);
    if (!d.check(sd.format.encoding == format::Encoding::kF32 && sd.ne(0) == heads &&
                     sd.ne(1) == total_rows && sd.ne(2) == 1 && sd.ne(3) == 1,
                 GraphError::kShape, "owner_biased_attention row_sinks shape mismatch")) {
      return {};
    }
  }

  TensorId joined{};
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    const TensorId k_o = d.s(5 + o);
    const TensorId v_o = d.s(5 + p.owners + o);
    const TensorId mask_o = d.s(5 + 2 * p.owners + o);
    const TensorId cpos_o = has_rel ? d.s(5 + 3 * p.owners + o) : TensorId{};
    if (!d.check(k_o.valid() && v_o.valid() && mask_o.valid() && (!has_rel || cpos_o.valid()) &&
                     d.t(k_o).ne(2) == kv_heads && d.t(v_o).ne(0) == vdim,
                 GraphError::kShape, "owner_biased_attention per-owner operand mismatch")) {
      return {};
    }
    const TensorId q_view =
        b.View(q, S(dim, heads, seg_rows), Nb{qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * seg_rows},
               std::uint64_t{o} * seg_rows * qd.nb[2]);
    const TensorId q_o = b.Permute(q_view, {0, 2, 1, 3});
    TensorId rel_o{};
    TensorId qpos_o{};
    if (has_rel) {
      const TensorDesc& rd = d.t(rel_arg);
      rel_o = b.View(rel_arg, S(rd.ne(0), heads, seg_rows),
                     Nb{rd.nb[0], rd.nb[1], rd.nb[2], rd.nb[2] * seg_rows},
                     std::uint64_t{o} * seg_rows * rd.nb[2]);
      const TensorDesc& qpd = d.t(q_pos);
      qpos_o =
          b.View(q_pos, S(seg_rows),
                 Nb{qpd.nb[0], qpd.nb[0] * seg_rows, qpd.nb[0] * seg_rows, qpd.nb[0] * seg_rows},
                 std::uint64_t{o} * seg_rows * qpd.nb[0]);
    }
    TensorId sinks_o{};
    if (has_sinks) {
      const TensorDesc& sd = d.t(row_sinks);
      sinks_o = b.View(row_sinks, S(heads, seg_rows),
                       Nb{sd.nb[0], sd.nb[1], sd.nb[1] * seg_rows, sd.nb[1] * seg_rows},
                       std::uint64_t{o} * seg_rows * sd.nb[1]);
    }
    const std::array<TensorId, 9> srcs{q_o,    k_o,    v_o,     mask_o,  rel_o,
                                       qpos_o, cpos_o, sinks_o, rel_proj};
    const std::size_t nsrc = has_rel_proj ? 9 : 8;
    const TensorId att = b.Fused(FusedKind::kBiasedAttention, std::span(srcs).first(nsrc),
                                 BiasedAttnParams{.scale = p.scale})[0];
    const TensorId flat = b.Reshape(att, S(vdim * heads, seg_rows));
    joined = joined.valid() ? b.Concat(joined, flat, 1) : flat;
  }
  return One(joined);
}

Outputs DecomposeSsmScan(D& d, const ParamBytes& params) {
  if (!d.need(6, 6)) {
    return {};
  }
  const auto p = Get<SsmScanParams>(params);
  Builder& b = d.b();
  const TensorDesc& q = d.t(d.s(0));
  const TensorDesc& v = d.t(d.s(2));
  const std::uint64_t sk = q.ne(0);
  const std::uint64_t hk = q.ne(1);
  const std::uint64_t bq = q.ne(3);
  const std::uint64_t sv = v.ne(0);
  const std::uint64_t h = v.ne(1);
  const std::uint64_t t = v.ne(2);
  const std::uint64_t seqs = v.ne(3);
  // A token's [n, 1, heads, seqs] slice of a [n, heads, tokens, seqs] tensor.
  const auto token = [&](TensorId x, std::uint64_t i) {
    const TensorDesc& xt = d.t(x);
    return b.View(x, S(xt.ne(0), 1, xt.ne(1), xt.ne(3)), Nb{xt.nb[0], xt.nb[1], xt.nb[1], xt.nb[3]},
                  i * xt.nb[2]);
  };
  // Spread q or k across all tokens at once: head h reads contiguous group
  // h / (H / Hk) and sequence s reads s / (B / Bq), producing [Sk, H, T, B].
  const auto spread_all = [&](TensorId x) {
    TensorId y = x;
    if (hk != h) {
      y = b.Reshape(d.Packed(y), S(sk, 1, hk, t * bq));
      y = b.Reshape(b.Repeat(y, S(sk, h / hk, hk, t * bq)), S(sk, h, t, bq));
    }
    if (bq != seqs) {
      y = b.Reshape(d.Packed(y), S(sk * h * t, 1, bq));
      y = b.Reshape(b.Repeat(y, S(sk * h * t, seqs / bq, bq)), S(sk, h, t, seqs));
    }
    return y;
  };
  const TensorId q_all = spread_all(d.s(0));
  const TensorId k_all = spread_all(d.s(1));
  const TensorId kb_all = b.Mul(k_all, d.s(4));
  const TensorId gate_all = p.mul_a ? b.Mul(d.s(4), d.s(3)) : d.s(3);
  const TensorId decay_all = b.Unary(gate_all, UnaryFn::kExp);
  const TensorDesc& kbt = d.t(kb_all);
  TensorId state = d.s(5);
  std::vector<TensorId> outs;
  outs.reserve(static_cast<std::size_t>(t));
  for (std::uint64_t i = 0; i < t && b.ok(); ++i) {
    const TensorId qt = token(q_all, i);
    const TensorId decay = token(decay_all, i);  // [1 or Sk, 1, H, B]
    state = b.Mul(state, decay);
    const TensorId vt = token(d.s(2), i);
    const TensorId kbt_rows = b.View(kb_all, S(1, sk, h, seqs),
                                     Nb{kbt.nb[0], kbt.nb[0], kbt.nb[1], kbt.nb[3]}, i * kbt.nb[2]);
    const TensorId outer = b.MatMul(kbt_rows, b.Reshape(vt, S(1, sv, h, seqs)));
    state = b.Add(state, outer);          // [Sk, Sv, H, B]
    outs.push_back(b.MatMul(state, qt));  // [Sv, 1, H, B]
  }
  while (outs.size() > 1 && b.ok()) {
    std::vector<TensorId> next;
    next.reserve((outs.size() + 1) / 2);
    for (std::size_t i = 0; i < outs.size() && b.ok(); i += 2) {
      next.push_back(i + 1 < outs.size() ? b.Concat(outs[i], outs[i + 1], 1) : outs[i]);
    }
    outs = std::move(next);
  }
  const TensorId joined = outs.empty() ? TensorId{} : outs.front();  // [Sv, T, H, B]
  Outputs o;
  o.ids[0] = b.Cont(b.Permute(joined, {0, 2, 1, 3}));
  o.ids[1] = state;
  o.n = 2;
  return o;
}

Outputs Many(std::initializer_list<TensorId> ids) {
  Outputs o;
  for (const TensorId id : ids) {
    o.ids.at(o.n++) = id;
  }
  return o;
}

Outputs DecomposeSsmDt(D& d, const ParamBytes& params) {
  if (!d.need(2, 2)) {
    return {};
  }
  const auto p = Get<SsmDtParams>(params);
  const TensorDesc& raw = d.t(d.s(0));
  const TensorDesc& bias = d.t(d.s(1));
  if (!d.check(raw.format.encoding == format::Encoding::kF32 &&
                   bias.format.encoding == format::Encoding::kF32 && raw.ne(0) > 0 &&
                   raw.ne(1) > 0 && raw.ne(2) == 1 && raw.ne(3) == 1 &&
                   bias.shape().ne == S(raw.ne(0)).ne,
               GraphError::kShape, "F32 [H, T, 1] dt_raw and [H] dt_bias")) {
    return {};
  }
  Builder& b = d.b();
  TensorId dt = b.Unary(b.Add(d.s(0), d.s(1)), UnaryFn::kSoftplus);
  if (p.has_clamp) {
    dt = b.Clamp(dt, p.dt_min, p.dt_max);
  }
  return One(dt);
}

Outputs DecomposeSsmGateNorm(D& d, const ParamBytes& params) {
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<SsmGateNormParams>(params);
  const TensorDesc& yd = d.t(d.s(0));
  const TensorDesc& zd = d.t(d.s(1));
  const TensorDesc& wd = d.t(d.s(2));
  const std::uint64_t dim = yd.ne(0);
  const std::uint64_t rows = yd.ne(1);
  if (!d.check(p.groups != 0 && dim != 0 && dim % p.groups == 0 && yd.ne(2) == 1 && yd.ne(3) == 1 &&
                   zd.shape().ne == yd.shape().ne && wd.shape().ne == S(dim).ne &&
                   yd.format.encoding == format::Encoding::kF32 &&
                   zd.format.encoding == format::Encoding::kF32 &&
                   wd.format.encoding == format::Encoding::kF32,
               GraphError::kShape, "F32 [D, T] y, z and [D] norm weight with groups dividing D")) {
    return {};
  }
  Builder& b = d.b();
  const TensorId gate_z = b.Unary(d.Packed(d.s(1)), UnaryFn::kSilu);
  const TensorId gated = b.Mul(d.s(0), gate_z);
  TensorId normed{};
  if (p.groups > 1) {
    const TensorId g3 = b.Reshape(gated, S(dim / p.groups, p.groups, rows));
    normed = b.Reshape(b.RmsNorm(g3, p.eps), S(dim, rows));
  } else {
    normed = b.RmsNorm(gated, p.eps);
  }
  return One(b.Mul(normed, d.s(2)));
}

Outputs DecomposeSsmChunk(D& d, const ParamBytes& params) {
  const auto p = Get<SsmChunkParams>(params);
  const std::size_t expected = p.fused_dt ? 9 : (p.has_bias ? 8 : 7);
  if (!d.need(7, expected)) {
    return {};
  }
  const TensorDesc& xd = d.t(d.s(0));
  const TensorDesc& hd = d.t(d.s(1));
  const TensorDesc& wd = d.t(d.s(2));
  const TensorDesc& gd = d.t(d.s(3));
  const TensorDesc& dtd = d.t(d.s(4));
  const TensorDesc& sd = d.t(d.s(5));
  const TensorDesc& dd = d.t(d.s(6));
  const std::uint64_t d_inner = std::uint64_t{p.heads} * p.head_dim;
  const std::uint64_t conv_ch = d_inner + (std::uint64_t{2} * p.groups * p.state_size);
  const std::uint64_t hist = p.conv - 1;
  const std::uint64_t rows = xd.ne(1);
  const bool dt_shapes_ok = p.fused_dt
                                ? (gd.ne(0) == p.heads && gd.ne(1) == rows && gd.ne(2) == 1 &&
                                   gd.ne(3) == 1 && dtd.shape().ne == S(p.heads).ne &&
                                   d.s(8).valid() && d.t(d.s(8)).shape().ne == S(p.heads).ne)
                                : (gd.shape().ne == S(1, p.heads, rows, 1).ne &&
                                   dtd.shape().ne == S(1, p.heads, rows, 1).ne);
  if (!d.check(xd.ne(0) == conv_ch && rows != 0 && xd.ne(2) == 1 && xd.ne(3) == 1 &&
                   hd.ne(0) * hd.ne(1) * hd.ne(2) * hd.ne(3) == hist * conv_ch &&
                   wd.shape().ne == S(p.conv, conv_ch).ne && dt_shapes_ok &&
                   sd.shape().ne == S(p.state_size, p.head_dim, p.heads, 1).ne &&
                   dd.shape().ne == S(p.heads).ne && (d.s(7).valid() == p.has_bias) &&
                   (!p.has_bias || d.t(d.s(7)).shape().ne == S(conv_ch).ne),
               GraphError::kShape, "valid Mamba2 chunk shapes")) {
    return {};
  }
  Builder& b = d.b();
  const TensorId xbc3 = b.Reshape(d.Packed(d.s(0)), S(conv_ch, rows, 1));
  const TensorId cols = b.Cont(b.Transpose(xbc3));
  const TensorId history = b.Reshape(d.Packed(d.s(1)), S(hist, conv_ch, 1));
  const TensorId inp = b.Concat(history, cols, 0);
  TensorId conv_raw = b.SsmConv(inp, d.s(2));
  if (p.has_bias) {
    conv_raw = b.Add(conv_raw, b.Reshape(d.s(7), S(conv_ch, 1, 1)));
  }
  const TensorId conv = b.Unary(conv_raw, UnaryFn::kSilu);
  constexpr std::uint64_t el = 4;
  const TensorId x_ssm = b.View(conv, S(p.head_dim, p.heads, rows, 1),
                                Nb{el, p.head_dim * el, conv_ch * el, conv_ch * rows * el}, 0);
  const TensorId b_ssm =
      b.View(conv, S(p.state_size, p.groups, rows, 1),
             Nb{el, p.state_size * el, conv_ch * el, conv_ch * rows * el}, d_inner * el);
  const TensorId c_ssm = b.View(conv, S(p.state_size, p.groups, rows, 1),
                                Nb{el, p.state_size * el, conv_ch * el, conv_ch * rows * el},
                                (d_inner + (std::uint64_t{p.groups} * p.state_size)) * el);
  TensorId gate_t = d.s(3);
  TensorId dt_t = d.s(4);
  if (p.fused_dt) {
    TensorId dt = b.Unary(b.Add(d.s(3), d.s(4)), UnaryFn::kSoftplus);
    if (p.has_dt_clamp) {
      dt = b.Clamp(dt, p.dt_min, p.dt_max);
    }
    dt_t = b.Reshape(dt, S(1, p.heads, rows, 1));
    gate_t = b.Mul(dt_t, b.Reshape(d.s(8), S(1, p.heads, 1, 1)));
  }
  TensorId state_in = d.s(5);
  if (sd.format.encoding == format::Encoding::kF16 ||
      sd.format.encoding == format::Encoding::kQ16_0) {
    state_in = b.Convert(state_in, format::Encoding::kF32);
  }
  const Outputs ran =
      b.Fused(FusedKind::kSsmScan,
              std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), gate_t, dt_t, state_in},
              SsmScanParams{});
  if (!b.ok()) {
    return {};
  }
  const TensorId d_head = b.Reshape(d.s(6), S(1, p.heads, 1, 1));
  const TensorId with_skip = b.Add(ran[0], b.Mul(x_ssm, d_head));
  return Many({with_skip, ran[1]});
}

Outputs DecomposeSsmOwnersConv(D& d, const ParamBytes& params) {
  const auto p = Get<SsmOwnersConvParams>(params);
  if (!d.need(3, 4 + std::size_t{p.owners})) {
    return {};
  }
  const TensorDesc& xd = d.t(d.s(0));
  const TensorDesc& wd = d.t(d.s(1));
  const std::uint64_t ch = xd.ne(0);
  const std::uint64_t tot = xd.ne(1);
  const std::uint64_t conv = wd.ne(0);
  const std::uint64_t hist = conv - 1;
  bool histories_valid = true;
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    histories_valid = histories_valid && d.s(4 + o).valid();
  }
  if (!d.check(ch != 0 && tot != 0 && p.owners != 0 && tot % p.owners == 0 && xd.ne(2) == 1 &&
                   xd.ne(3) == 1 && conv >= 2 && wd.shape().ne == S(conv, ch).ne &&
                   histories_valid && d.s(3).valid() == p.has_bias &&
                   (!p.has_bias || d.t(d.s(3)).shape().ne == S(ch).ne),
               GraphError::kShape, "valid Mamba2 owners conv shapes")) {
    return {};
  }
  const std::uint64_t n = tot / p.owners;
  Builder& b = d.b();
  const TensorId x_packed = d.Packed(d.s(0));
  const TensorDesc& xpd = d.t(x_packed);
  TensorId joined{};
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    const TensorId x_o =
        p.owners == 1
            ? b.Reshape(x_packed, S(ch, n, 1))
            : b.View(x_packed, S(ch, n, 1), Nb{xpd.nb[0], xpd.nb[1], xpd.nb[1] * n, xpd.nb[1] * n},
                     o * n * xpd.nb[1]);
    const TensorId hist_state = d.s(4 + o);
    const TensorId h3 = b.Reshape(hist_state, S(hist, ch, 1));
    const TensorId inp = b.Concat(h3, b.Cont(b.Transpose(x_o)), 0);
    const TensorDesc& it = d.t(inp);
    const TensorId tail = b.View(inp, S(hist, ch, 1), Nb{it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                                 (it.ne(0) - hist) * it.nb[0]);
    b.CacheStore(hist_state, b.Reshape(b.Cont(tail), S(hist * ch, 1)), d.s(2));
    TensorId raw = b.SsmConv(inp, d.s(1));
    if (p.has_bias) {
      raw = b.Add(raw, b.Reshape(d.s(3), S(ch, 1, 1)));
    }
    const TensorId act = b.Reshape(b.Unary(raw, UnaryFn::kSilu), S(ch, n));
    if (!b.ok()) {
      return {};
    }
    joined = joined.valid() ? b.Concat(joined, act, 1) : act;
  }
  return One(joined);
}

Outputs DecomposeSsmOwnersScan(D& d, const ParamBytes& params) {
  const auto p = Get<SsmOwnersScanParams>(params);
  if (!d.need(5, 6 + std::size_t{p.owners})) {
    return {};
  }
  const TensorDesc& cd = d.t(d.s(0));
  const std::uint64_t d_inner = std::uint64_t{p.heads} * p.head_dim;
  const std::uint64_t conv_ch = d_inner + (std::uint64_t{2} * p.groups * p.state_size);
  const std::uint64_t tot = cd.ne(1);
  bool states_valid = true;
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    states_valid = states_valid && d.s(6 + o).valid();
  }
  const bool dt_shapes_ok =
      p.fused_dt
          ? (d.t(d.s(1)).ne(0) == p.heads && d.t(d.s(1)).ne(1) == tot && d.t(d.s(1)).ne(2) == 1 &&
             d.t(d.s(1)).ne(3) == 1 && d.t(d.s(2)).shape().ne == S(p.heads).ne && d.s(5).valid() &&
             d.t(d.s(5)).shape().ne == S(p.heads).ne)
          : (!d.s(5).valid() && d.t(d.s(1)).shape().ne == S(1, p.heads, tot, 1).ne &&
             d.t(d.s(2)).shape().ne == S(1, p.heads, tot, 1).ne);
  if (!d.check(cd.ne(0) == conv_ch && tot != 0 && p.owners != 0 && tot % p.owners == 0 &&
                   cd.ne(2) == 1 && cd.ne(3) == 1 && dt_shapes_ok &&
                   d.t(d.s(3)).shape().ne == S(p.heads).ne && states_valid,
               GraphError::kShape, "valid Mamba2 owners scan shapes")) {
    return {};
  }
  const std::uint64_t n = tot / p.owners;
  constexpr std::uint64_t el = 4;
  Builder& b = d.b();
  const TensorId conv = d.Packed(d.s(0));
  const TensorId d_head = b.Reshape(d.s(3), S(1, p.heads, 1, 1));
  TensorId gate_root = d.s(1);
  TensorId dt_root = d.s(2);
  if (p.fused_dt) {
    TensorId dt = b.Unary(b.Add(d.s(1), d.s(2)), UnaryFn::kSoftplus);
    if (p.has_dt_clamp) {
      dt = b.Clamp(dt, p.dt_min, p.dt_max);
    }
    dt_root = b.Reshape(dt, S(1, p.heads, tot, 1));
    gate_root = b.Mul(dt_root, b.Reshape(d.s(5), S(1, p.heads, 1, 1)));
  }
  const auto slice_gate = [&](TensorId t, std::uint32_t o) {
    if (p.owners == 1) return t;
    const TensorDesc& td = d.t(t);
    return b.View(t, S(1, p.heads, n, 1), Nb{td.nb[0], td.nb[1], td.nb[2], td.nb[2] * n},
                  o * n * td.nb[2]);
  };
  TensorId joined{};
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    const std::uint64_t base = o * n * conv_ch * el;
    const TensorId x_ssm = b.View(conv, S(p.head_dim, p.heads, n, 1),
                                  Nb{el, p.head_dim * el, conv_ch * el, conv_ch * n * el}, base);
    const TensorId b_ssm =
        b.View(conv, S(p.state_size, p.groups, n, 1),
               Nb{el, p.state_size * el, conv_ch * el, conv_ch * n * el}, base + (d_inner * el));
    const TensorId c_ssm =
        b.View(conv, S(p.state_size, p.groups, n, 1),
               Nb{el, p.state_size * el, conv_ch * el, conv_ch * n * el},
               base + ((d_inner + (std::uint64_t{p.groups} * p.state_size)) * el));
    const TensorId state_leaf = d.s(6 + o);
    TensorId state = b.Reshape(state_leaf, S(p.state_size, p.head_dim, p.heads, 1));
    if (d.t(state_leaf).format.encoding == format::Encoding::kF16 ||
        d.t(state_leaf).format.encoding == format::Encoding::kQ16_0) {
      state = b.Convert(state, format::Encoding::kF32);
    }
    const Outputs ran = b.Fused(FusedKind::kSsmScan,
                                std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm),
                                           slice_gate(gate_root, o), slice_gate(dt_root, o), state},
                                SsmScanParams{});
    if (!b.ok()) {
      return {};
    }
    b.CacheStore(state_leaf,
                 b.Reshape(ran[1], S(std::uint64_t{p.state_size} * p.head_dim * p.heads, 1)),
                 d.s(4));
    const TensorId with_skip = b.Add(ran[0], b.Mul(x_ssm, d_head));
    joined = joined.valid() ? b.Concat(joined, with_skip, 2) : with_skip;
  }
  return One(joined);
}

// ---------------------------------------------------------------- fused kinds

Outputs DupUpAdd(D& d, const DupUpParams& p) {
  if (!d.need(2, 2)) {
    return {};
  }
  Builder& b = d.b();
  const TensorDesc& x = d.t(d.s(0));
  const TensorDesc& sc = d.t(d.s(1));
  const std::uint64_t w = sc.ne(0);
  const std::uint64_t h = sc.ne(1);
  const std::uint64_t ci = sc.ne(2);
  const std::uint64_t co = x.ne(2);
  const std::uint64_t ft = p.factor_t;
  const std::uint64_t virt = co * ft * 4;
  if (!d.check(
          ft >= 1 && sc.ne(3) == 1 && virt % ci == 0 && x.ne(0) == 2 * w && x.ne(1) == 2 * h,
          GraphError::kShape,
          std::format("dup-up of [{}, {}, {}] into {} channels at {} frames", w, h, ci, co, ft))) {
    return {};
  }
  const std::uint64_t repeats = virt / ci;
  const std::uint64_t px = w * h;
  // Each input channel repeated: virtual channel j = c · repeats + r.
  const TensorId rep =
      b.Repeat(b.Reshape(b.Cont(d.s(1)), S(px, 1, ci)), S(px, repeats, ci));  // [P, rep, Ci]
  // j = (d + 2b) + 4 · (f + ft · o): the last frame's [P, 4, Co].
  const std::uint64_t e = d.t(rep).nb[0];
  const TensorId frame =
      b.Cont(b.View(rep, S(px, 4, co), Nb{e, e * px, e * px * 4 * ft, e * px * 4 * ft * co},
                    (ft - 1) * 4 * px * e));
  // [W, H, d, (b, o)] to [d, W, H, (b, o)]; then [(d, x), y, b, o] to
  // [(d, x), b, y, o], which is [2W, 2H, Co].
  const TensorId dx =
      b.Cont(b.Permute(b.Reshape(frame, S(w, h, 2, 2 * co)), {1, 2, 0, 3}));  // [2, W, H, 2Co]
  const TensorId out =
      b.Cont(b.Permute(b.Reshape(dx, S(2 * w, h, 2, co)), {0, 2, 1, 3}));  // [2W, 2, H, Co]
  return One(b.Add(d.s(0), b.Reshape(out, S(2 * w, 2 * h, co))));
}

// Qwen3.8's hyper-connection combine (hc.combine's order): x + out · 2 ·
// sigmoid(logits / hc) on each stream.
TensorId HcCombineOf(D& d, TensorId x, TensorId out, TensorId logits, std::uint64_t hc) {
  Builder& b = d.b();
  if (!b.ok()) return {};
  const TensorDesc xt = d.t(x);
  const std::uint64_t w = xt.ne(0);
  const std::uint64_t t = xt.ne(2);
  if (!d.check(hc != 0 && xt.shape().ne == S(w, hc, t).ne && d.t(out).shape().ne == S(w, t).ne &&
                   d.t(logits).shape().ne == S(hc, t).ne,
               GraphError::kShape, "one block output and logit per stream and row"))
    return {};
  const TensorId block = b.Repeat(b.Reshape(d.Packed(out), S(w, 1, t)), S(w, hc, t));
  TensorId weights = b.Unary(b.Scale(logits, 1.0f / static_cast<float>(hc)), UnaryFn::kSigmoid);
  weights = b.Reshape(b.Scale(weights, 2.0f), S(1, hc, t));
  return b.Add(x, b.Mul(block, weights));
}

// Each stream's RMS norm, the streams as one row times the weight: [W ·
// hc, T].
TensorId HcNormOf(D& d, TensorId x, TensorId norm, float eps) {
  Builder& b = d.b();
  if (!b.ok()) return {};
  const TensorDesc xt = d.t(x);
  return b.Mul(b.Reshape(b.RmsNorm(x, eps), S(xt.ne(0) * xt.ne(1), xt.ne(2))), norm);
}

// (1 / hc) Σ_k xn_k · sigmoid(gate_k), xn and gate [W · hc, T].
TensorId HcFoldOf(D& d, TensorId xn, TensorId gate, std::uint64_t hc) {
  Builder& b = d.b();
  if (!b.ok()) return {};
  const TensorDesc xt = d.t(xn);
  if (!d.check(hc != 0 && xt.ne(0) % hc == 0 && xt.ne(2) == 1 && xt.ne(3) == 1 &&
                   d.t(gate).shape().ne == xt.shape().ne,
               GraphError::kShape, "a gate per value of whole streams"))
    return {};
  const std::uint64_t w = xt.ne(0) / hc;
  const std::uint64_t t = xt.ne(1);
  const TensorId xn_streams = b.Reshape(d.Packed(xn), S(w, hc, t));
  const TensorId gate_streams = b.Reshape(d.Packed(gate), S(w, hc, t));
  return b.HcPre(xn_streams, gate_streams,
                 HcParams{.fold = HcFold::kGated,
                          .streams = static_cast<std::uint32_t>(hc),
                          .scale = 1.0f / static_cast<float>(hc)});
}

// A [C, T] tensor's rows transposed into packed columns [T, C, 1], in F32.
TensorId Columns(D& d, TensorId rows) {
  Builder& b = d.b();
  const TensorDesc rt = d.t(rows);
  TensorId r = rows;
  if (rt.format.encoding != format::Encoding::kF32) {
    r = b.Convert(r, format::Encoding::kF32);
  }
  return b.Cont(b.Transpose(b.Reshape(d.Packed(r), S(rt.ne(0), rt.ne(1), 1))));
}

Outputs DecomposeRmsNormMul(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, 2)) {
    return {};
  }
  const auto p = Get<NormParams>(params);
  return One(b.Mul(b.RmsNorm(d.s(0), p.eps), d.s(1)));
}

Outputs DecomposeRmsNormMulRope(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, 4)) {
    return {};
  }
  const auto p = Get<NormRopeParams>(params);
  if (d.count() == 2) {
    return One(b.Rope(b.RmsNorm(d.s(0), p.eps), d.s(1), {}, p.rope));
  }
  if (!d.need(3, 4)) {
    return {};
  }
  return One(b.Rope(b.Mul(b.RmsNorm(d.s(0), p.eps), d.s(1)), d.s(2), d.s(3), p.rope));
}

Outputs DecomposeRmsNormMulAdd(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<NormParams>(params);
  return One(b.Add(b.Mul(b.RmsNorm(d.s(0), p.eps), d.s(1)), d.s(2)));
}

Outputs DecomposeRopeStore(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(4, 5)) {
    return {};
  }
  const auto p = Get<RopeParams>(params);
  const TensorId r = b.Rope(d.s(0), d.s(1), d.s(4), p);
  if (!b.ok()) {
    return {};
  }
  const TensorDesc& rt = d.t(r);
  const TensorId rows = b.Reshape(r, S(rt.ne(0) * rt.ne(1), rt.ne(2), rt.ne(3)));
  return One(b.CacheStore(d.s(2), rows, d.s(3)));
}

Outputs DecomposeNormGate(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<NormGateParams>(params);
  if (p.gate != NormGateFn::kSigmoid && p.gate != NormGateFn::kSilu) {
    b.Refuse(GraphError::kParams, "unknown norm output gate");
    return {};
  }
  const TensorId n = b.Mul(b.RmsNorm(d.s(0), p.eps), d.s(1));
  return One(
      b.Mul(n, b.Unary(d.s(2), p.gate == NormGateFn::kSilu ? UnaryFn::kSilu : UnaryFn::kSigmoid)));
}

Outputs DecomposeDupUpAdd(D& d, const ParamBytes& params) {
  return DupUpAdd(d, Get<DupUpParams>(params));
}

Outputs DecomposeRelativeWindowAttention(D& d, const ParamBytes& params) {
  if (!d.need(4, 4)) {
    return {};
  }
  const auto p = Get<RelativeWindowAttnParams>(params);
  Builder& b = d.b();
  const TensorDesc& qd = d.t(d.s(0));
  const TensorDesc& kd = d.t(d.s(1));
  const TensorDesc& vd = d.t(d.s(2));
  const TensorDesc& rd = d.t(d.s(3));
  const std::uint64_t dim = qd.ne(0);
  const std::uint64_t t = qd.ne(1);
  const std::uint64_t heads = qd.ne(2);
  const std::uint64_t r = rd.ne(1);
  if (!d.check(p.window >= 1 && r > p.window && qd.ne(3) == 1 && kd.shape() == qd.shape() &&
                   vd.shape() == qd.shape() && rd.ne(0) == dim && rd.ne(2) == heads &&
                   rd.ne(3) == 1 && qd.format.encoding == format::Encoding::kF32 &&
                   kd.format.encoding == format::Encoding::kF32 &&
                   vd.format.encoding == format::Encoding::kF32 &&
                   rd.format.encoding == format::Encoding::kF32,
               GraphError::kShape,
               "relative_window_attn requires F32 Q/K/V [D, T, H] and rel [D, R > window, H]")) {
    return {};
  }
  const TensorId content = b.MatMul(d.s(1), d.s(0));
  const TensorId terms = b.MatMul(d.s(3), d.s(0));
  PadParams pad{};
  pad.hi = {static_cast<std::uint32_t>(t), 0, 0, 0};
  const TensorId padded = b.Pad(terms, pad);
  const std::uint64_t row = r + t;
  const TensorId shifted =
      b.Cont(b.View(padded, S(t, t, heads), {4, (row - 1) * 4, row * t * 4, row * t * heads * 4},
                    static_cast<std::uint64_t>(p.window) * 4));
  TensorId scores = b.Add(content, shifted);
  if (p.softcap > 0.0f) {
    scores = b.Scale(b.Unary(b.Scale(scores, 1.0f / p.softcap), UnaryFn::kTanh), p.softcap);
  }
  const std::uint64_t seen = std::min<std::uint64_t>(p.window, t);
  constexpr float kHidden = -1.0e30f;
  TensorId u = b.Fill(S(seen), 0.0f);
  if (t > seen) u = b.Concat(b.Fill(S(t - seen), kHidden), u, 0);
  u = b.Concat(u, b.Fill(S(t), kHidden), 0);
  const TensorId rows_u = b.Repeat(b.Reshape(u, S(2 * t, 1)), S(2 * t, t));
  const TensorId mask = b.Cont(
      b.View(rows_u, S(t, t), {4, ((2 * t) - 1) * 4, 2 * t * t * 4, 2 * t * t * 4}, (t - 1) * 4));
  const TensorId probs = b.SoftMax(scores, mask, {}, {});
  const TensorId v_t = b.Cont(b.Permute(d.s(2), {1, 0, 2, 3}));
  return One(b.MatMul(v_t, probs));
}

Outputs DecomposeSpatialChannelNorm(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, 2)) {
    return {};
  }
  const auto p = Get<SpatialNormParams>(params);
  const TensorDesc& x = d.t(d.s(0));
  const TensorDesc& gamma = d.t(d.s(1));
  if (!d.check(gamma.shape().ne == ShapeOf({x.ne(2)}).ne, GraphError::kShape,
               "a [W, H, C, N] input and a [C] gamma")) {
    return {};
  }
  const TensorId rows = b.Cont(b.Permute(d.s(0), {1, 2, 0, 3}));
  TensorId out = b.Mul(b.Scale(b.L2Norm(rows, p.eps), p.scale), d.s(1));
  if (p.silu) {
    out = b.Unary(out, UnaryFn::kSilu);
  }
  return One(b.Cont(b.Permute(out, {2, 0, 1, 3})));
}

Outputs DecomposeGroupNorm(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<GroupNormParams>(params);
  const TensorDesc& x = d.t(d.s(0));
  const TensorDesc& w = d.t(d.s(1));
  const TensorDesc& bias = d.t(d.s(2));
  const std::uint64_t c = x.ne(2);
  const std::uint64_t g = p.groups;
  if (!d.check(g > 0 && c > 0 && (c % g) == 0 && w.shape().ne == ShapeOf({c}).ne &&
                   bias.shape().ne == ShapeOf({c}).ne,
               GraphError::kShape,
               "a [W, H, C, N] input with C divisible by groups and [C] affine")) {
    return {};
  }
  const std::uint64_t cpg = c / g;
  const std::uint64_t group_elems = x.ne(0) * x.ne(1) * cpg;
  const TensorId x_cont = b.Cont(d.s(0));
  const TensorId grouped = b.Reshape(x_cont, ShapeOf({group_elems, g, x.ne(3), 1}));
  const TensorId normed = b.LayerNorm(grouped, p.eps);
  TensorId y = b.Reshape(normed, ShapeOf({x.ne(0), x.ne(1), c, x.ne(3)}));
  const TensorId w_r = b.Reshape(d.s(1), ShapeOf({1, 1, c, 1}));
  const TensorId b_r = b.Reshape(d.s(2), ShapeOf({1, 1, c, 1}));
  y = b.Add(b.Mul(y, w_r), b_r);
  if (p.silu) {
    y = b.Unary(y, UnaryFn::kSilu);
  }
  return One(y);
}

Outputs DecomposeRmsNormMulRopeSections(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  const auto p = Get<RopeSectionsParams>(params);
  if (!d.need(2 + std::size_t{p.sections}, 2 + std::size_t{p.sections})) {
    return {};
  }
  const TensorDesc& x = d.t(d.s(0));
  std::uint64_t dims = 0;
  bool tail_zero = true;
  for (std::size_t i = 0; i < p.dims.size(); ++i) {
    if (i < p.sections) {
      dims += p.dims.at(i);
    } else if (p.dims.at(i) != 0) {
      tail_zero = false;
    }
  }
  if (!d.check(p.sections >= 1 && p.sections <= 3 && tail_zero &&
                   (p.mode == RopeMode::kNormal || p.mode == RopeMode::kNeox) && dims == x.ne(0) &&
                   d.t(d.s(1)).shape().ne == ShapeOf({x.ne(0)}).ne,
               GraphError::kParams, "one to three sections covering the head and a [D] weight")) {
    return {};
  }
  TensorId w = d.s(1);
  if (d.t(w).format.encoding != format::Encoding::kF32) {
    w = b.Convert(w, format::Encoding::kF32);
  }
  TensorId out = b.Mul(b.RmsNorm(d.s(0), p.eps), w);
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < p.sections; ++i) {
    out = b.Rope(out, d.s(2 + i), {},
                 {.mode = p.mode, .dims = p.dims.at(i), .offset = offset, .base = p.base});
    offset += p.dims.at(i);
  }
  return One(out);
}

Outputs DecomposeGatedResidualModulateSplit(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(4, 6) || !d.check(d.count() == 4 || d.count() == 6, GraphError::kArity,
                                "takes 4 (unsplit) or 6 (split) sources")) {
    return {};
  }
  const std::array f32{format::Encoding::kF32};
  if (d.count() == 4) {
    const std::array gated{d.s(0), d.s(1), d.s(2)};
    const TensorId x = b.FusedBytes(FusedKind::kGatedResidualSplit, gated, params, f32)[0];
    const std::array modulated{x, d.s(3)};
    return Many({x, b.FusedBytes(FusedKind::kLayerNormModulateSplit, modulated, params, f32)[0]});
  }
  const std::array gated{d.s(0), d.s(1), d.s(2), d.s(3)};
  const TensorId x = b.FusedBytes(FusedKind::kGatedResidualSplit, gated, params, f32)[0];
  const std::array modulated{x, d.s(4), d.s(5)};
  return Many({x, b.FusedBytes(FusedKind::kLayerNormModulateSplit, modulated, params, f32)[0]});
}

template <bool gated>
Outputs DecomposeSplitModulate(D& d, const ParamBytes& params) {
  Builder& b = d.b();

  if (!d.need(gated ? 3 : 2, gated ? 4 : 3)) return {};
  const auto p = Get<SplitModulateParams>(params);
  if (!d.check(std::isfinite(p.eps) && p.eps >= 0.0f, GraphError::kParams,
               "eps must be finite and not negative")) {
    return {};
  }
  const auto f32 = [&](TensorId t) {
    return d.t(t).format.encoding == format::Encoding::kF32 ? t
                                                            : b.Convert(t, format::Encoding::kF32);
  };
  TensorId side{};
  if (d.count() == (gated ? 3u : 2u)) {
    if (!d.check(p.split == 0, GraphError::kParams, "unsplit form requires split == 0")) {
      return {};
    }
    side = f32(d.s(gated ? 2 : 1));
  } else {
    // Rows [C, R] or several images' [C, R, N]: each image's rows split
    // alike (an image batch's conditioning, repeated over its images).
    const TensorDesc& x = d.t(d.s(0));
    const std::uint64_t cols = x.ne(0);
    const std::uint64_t rows = x.ne(1);
    const std::uint64_t images = x.ne(2);
    const TensorId a = d.s(gated ? 2 : 1);
    const TensorId bv = d.s(gated ? 3 : 2);
    if (!d.check(x.shape().rank <= 3 && p.split <= rows &&
                     d.t(a).shape().ne == ShapeOf({cols}).ne &&
                     d.t(bv).shape().ne == ShapeOf({cols}).ne &&
                     (!gated || d.t(d.s(1)).shape().ne == x.shape().ne),
                 GraphError::kShape, "rows [C, R, N] and two [C] vectors split within R"))
      return {};
    const auto rows_of = [&](TensorId v, std::uint64_t n) {
      return b.Repeat(b.Reshape(d.Packed(v), ShapeOf({cols, 1})), ShapeOf({cols, n}));
    };
    if (p.split == 0) {
      side = rows_of(bv, rows);
    } else if (p.split == rows) {
      side = rows_of(a, rows);
    } else {
      side = b.Concat(rows_of(a, p.split), rows_of(bv, rows - p.split), 1);
    }
    if (images > 1) side = b.Repeat(side, ShapeOf({cols, rows, images}));
  }
  if (gated) {
    return One(b.Add(f32(d.s(0)), b.Mul(f32(d.s(1)), b.Unary(side, UnaryFn::kTanh))));
  }
  return One(b.Mul(b.LayerNorm(d.s(0), p.eps), b.Scale(side, 1.0F, 1.0F)));
}

Outputs DecomposeAttentionMaskPack(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(1, 1)) return {};
  const auto p = Get<MaskPackParams>(params);
  // A plane each image's: [C, R, 1, N], each padded alike.
  const TensorDesc& m = d.t(d.s(0));
  const std::uint64_t cols = m.ne(0);
  const std::uint64_t rows = m.ne(1);
  const std::uint64_t planes = m.ne(3);
  if (!d.check(m.ne(2) == 1 && p.cells >= cols && p.rows >= rows, GraphError::kShape,
               "a mask [C, R, 1, N] padded to at least its extents"))
    return {};
  const auto fill = [&](std::uint64_t c, std::uint64_t r) {
    return planes == 1 ? ShapeOf({c, r}) : ShapeOf({c, r, 1, planes});
  };
  TensorId out = b.Convert(d.s(0), format::Encoding::kF16);
  const float inf = -std::numeric_limits<float>::infinity();
  if (p.cells > cols)
    out = b.Concat(out, b.Fill(fill(p.cells - cols, rows), inf, format::Encoding::kF16), 0);
  if (p.rows > rows)
    out = b.Concat(out, b.Fill(fill(p.cells, p.rows - rows), inf, format::Encoding::kF16), 1);
  return One(out);
}

Outputs DecomposeRopeTable(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  const auto p = Get<RopeSectionsParams>(params);
  if (!d.need(std::size_t{p.sections}, std::size_t{p.sections})) return {};
  std::uint64_t dims = 0;
  bool tail_zero = true;
  for (std::size_t i = 0; i < p.dims.size(); ++i) {
    if (i < p.sections) {
      dims += p.dims.at(i);
    } else if (p.dims.at(i) != 0) {
      tail_zero = false;
    }
  }
  const std::uint64_t rows = d.t(d.s(0)).ne(0);
  if (!d.check(p.eps == 0.0f && p.sections >= 1 && p.sections <= 3 && tail_zero &&
                   p.mode == RopeMode::kNormal && dims != 0 && dims % 2 == 0,
               GraphError::kParams, "one to three normal sections of an even head"))
    return {};
  const TensorId pairs = b.Concat(b.Fill(ShapeOf({1, dims / 2, rows}), 1.0F),
                                  b.Fill(ShapeOf({1, dims / 2, rows}), 0.0F), 0);
  TensorId out = b.Reshape(b.Cont(pairs), ShapeOf({dims, 1, rows}));
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < p.sections; ++i) {
    out =
        b.Rope(out, d.s(i), {},
               {.mode = RopeMode::kNormal, .dims = p.dims.at(i), .offset = offset, .base = p.base});
    offset += p.dims.at(i);
  }
  return One(b.Reshape(out, ShapeOf({2, dims / 2, rows})));
}

Outputs DecomposeQkAttention(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(6, 6)) return {};
  const auto p = Get<QkAttentionParams>(params);
  // Several images: the mask's planes (N), the rows [N · R] image after
  // image, each image's queries over its own keys and mask plane.
  const TensorDesc& q = d.t(d.s(0));
  const TensorDesc& k = d.t(d.s(2));
  const TensorDesc& table = d.t(d.s(5));
  const TensorDesc& planes = d.t(d.s(4));
  const std::uint64_t dim = 2 * table.ne(1);
  const std::uint64_t total = q.ne(1);
  const std::uint64_t images = planes.ne(3);
  const std::uint64_t rows = images != 0 ? total / images : 0;
  if (!d.check(dim != 0 && q.ne(0) % dim == 0 && k.ne(0) % dim == 0 && k.ne(1) == total &&
                   d.t(d.s(3)).shape().ne == k.shape().ne && table.ne(0) == 2 &&
                   table.ne(2) == total && (q.ne(0) / dim) % (k.ne(0) / dim) == 0 && images != 0 &&
                   total % images == 0 && planes.ne(2) == 1 && planes.ne(0) >= rows &&
                   planes.ne(1) >= rows,
               GraphError::kShape, "q, k, v heads of the table's width over each image's rows"))
    return {};
  const std::uint64_t heads = q.ne(0) / dim;
  const std::uint64_t kv_heads = k.ne(0) / dim;
  // [dim, heads, N · R] to the attention's [dim, R, heads, N].
  const auto per_image = [&](TensorId t, std::uint64_t h) {
    if (images == 1) return b.Permute(t, {0, 2, 1, 3});
    return b.Permute(b.Reshape(t, ShapeOf({dim, h, rows, images})), {0, 2, 1, 3});
  };
  TensorId w = d.s(1);
  if (d.t(w).format.encoding != format::Encoding::kF32) w = b.Convert(w, format::Encoding::kF32);
  TensorId qh =
      b.Mul(b.RmsNorm(b.Reshape(d.Packed(d.s(0)), ShapeOf({dim, heads, total})), p.eps), w);
  qh = b.Rope(qh, d.s(5), {},
              {.mode = RopeMode::kNormal, .table = true, .dims = static_cast<std::uint32_t>(dim)});
  const TensorId qa = b.Cont(per_image(qh, heads));
  const TensorId ka =
      b.Cont(per_image(b.Reshape(d.Packed(d.s(2)), ShapeOf({dim, kv_heads, total})), kv_heads));
  const TensorId va =
      per_image(b.Reshape(d.Packed(d.s(3)), ShapeOf({dim, kv_heads, total})), kv_heads);
  const TensorId masks = d.Packed(d.s(4));
  const TensorDesc packed = d.t(masks);
  const std::uint64_t unit = UnitBytes(packed.format);
  const std::uint64_t plane = unit * packed.ne(0) * packed.ne(1);
  const TensorId mask = images == 1 ? b.View(masks, ShapeOf({rows, rows}),
                                             {unit, unit * packed.ne(0), unit * packed.ne(0) * rows,
                                              unit * packed.ne(0) * rows},
                                             0)
                                    : b.View(masks, ShapeOf({rows, rows, 1, images}),
                                             {unit, unit * packed.ne(0), plane, plane}, 0);
  const TensorId out = b.Attention(qa, ka, va, mask, {}, {.scale = p.scale});
  return One(b.Reshape(out, ShapeOf({dim * heads, total})));
}

Outputs DecomposeMatMulGlu(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  auto p = Get<GluParams>(params);
  const ProductParams mp{.arithmetic = p.arithmetic};
  p.arithmetic = ProductArithmetic::kImplementation;
  const TensorId gate = b.MatMul(d.s(0), d.s(2), mp);
  const TensorId up = b.MatMul(d.s(1), d.s(2), mp);
  return One(b.Glu(gate, up, p));
}

Outputs DecomposeMatMulAdd(D& d, const ParamBytes& /*params*/) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  return One(b.Add(b.MatMul(d.s(0), d.s(1)), d.s(2)));
}

Outputs DecomposeGluMatMul(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 4)) {
    return {};
  }
  const auto p = Get<GluParams>(params);
  if (!d.check(!p.swapped, GraphError::kShape, "glu_mul_mat's GLU reads two sources")) return {};
  TensorId gated;
  if (p.kind == GluKind::kSigmoidMul) {
    if (!d.check(p.limit == 0.0f, GraphError::kParams, "sigmoid_mul takes no clamp limit"))
      return {};
    TensorId gate = d.s(1);
    const TensorDesc& gd = d.t(gate);
    const TensorDesc& ud = d.t(d.s(2));
    if (gd.shape().ne != ud.shape().ne && gd.ne(3) == 1 && ud.ne(2) == 1 && ud.ne(3) == 1 &&
        gd.ne(0) * gd.ne(1) == ud.ne(0) && gd.ne(2) == ud.ne(1)) {
      gate = b.Cont(gate, ud.shape());
    }
    gated = b.Mul(d.s(2), b.Unary(gate, UnaryFn::kSigmoid));
  } else {
    gated = b.Glu(d.s(1), d.s(2), p);
  }
  const TensorId y = b.MatMul(d.s(0), gated);
  return One(d.s(3).valid() ? b.Add(y, d.s(3)) : y);
}

Outputs DecomposeAddId(D& d, const ParamBytes& /*params*/) {
  Builder& b = d.b();
  if (!d.need(3, 3)) return {};
  const TensorDesc& a = d.t(d.s(0));
  const TensorDesc& bias = d.t(d.s(1));
  const TensorDesc& ids = d.t(d.s(2));
  if (!d.check(a.ne(0) == bias.ne(0) && bias.ne(2) == 1 && bias.ne(3) == 1 &&
                   ids.ne(0) == a.ne(1) && ids.ne(1) == a.ne(2) && ids.ne(2) == 1 &&
                   ids.ne(3) == 1 && a.ne(3) == 1 && ids.format.encoding == format::Encoding::kI32,
               GraphError::kShape, "add_id takes a [n, U, T], b [n, E] and I32 ids [U, T]"))
    return {};
  const std::uint64_t n = a.ne(0);
  const std::uint64_t used = a.ne(1);
  const std::uint64_t rows = a.ne(2);
  const TensorId flat_ids = b.Reshape(b.Cont(d.s(2)), ShapeOf({used * rows}));
  const TensorId gathered = b.GetRows(d.s(1), flat_ids);
  return One(b.Add(d.s(0), b.Reshape(gathered, ShapeOf({n, used, rows}))));
}

Outputs DecomposeGroupedMatMul(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, 2)) return {};
  const auto& w = d.t(d.s(0));
  const auto& x = d.t(d.s(1));
  if (!d.check(w.ne(0) == x.ne(0) && w.ne(2) == x.ne(1) && w.ne(3) == 1 && x.ne(3) == 1,
               GraphError::kShape, "grouped product requires [K,N,G] and [K,G,T]"))
    return {};
  const auto product =
      b.MatMul(d.s(0), b.Permute(d.s(1), {0, 2, 1, 3}), Get<ProductParams>(params));
  return One(b.Cont(b.Permute(product, {0, 2, 1, 3})));
}

Outputs DecomposeInverseRopeGroupedMatMul(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) return {};
  const auto p = Get<RopeParams>(params);
  const TensorDesc w = d.t(d.s(0));
  const TensorDesc x = d.t(d.s(1));
  const std::uint64_t per = w.ne(0);
  const std::uint64_t total_features = x.ne(0) * x.ne(1);
  const bool stacked = w.shape().rank == 3;
  const std::uint64_t groups = per > 0 ? total_features / per : 0;
  if (!d.check(per > 0 && groups > 0 && total_features % per == 0 && x.ne(3) == 1 && w.ne(3) == 1 &&
                   (stacked ? w.ne(2) == groups : w.ne(2) == 1 && w.ne(1) % groups == 0),
               GraphError::kShape,
               "a weight of groups of the rows' features, each `per` wide, as many groups "
               "as the weight holds"))
    return {};
  const std::uint64_t o_rank = stacked ? w.ne(1) : w.ne(1) / groups;
  const std::uint64_t rows = x.ne(2);
  TensorId rotated = b.Rope(d.s(1), d.s(2), {}, p);
  TensorId out = b.Permute(b.Reshape(rotated, S(per, groups, rows)), {0, 2, 1, 3});
  const bool direct_reshape =
      IsContiguous(w) ||
      (!w.is_view() && w.view_offset == 0 &&
       (RowAddressable(w.format) || Fp8BlockRegroupable(w.format, S(per, o_rank, groups))));
  TensorId g = stacked
                   ? d.s(0)
                   : b.Reshape(direct_reshape ? d.s(0) : d.Packed(d.s(0)), S(per, o_rank, groups));
  TensorId low = b.Permute(b.MatMul(g, out), {0, 2, 1, 3});
  return One(b.Cont(low, S(o_rank * groups, rows)));
}

Outputs DecomposePreparedProducts(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, kMaxOutputs + 1)) {
    return {};
  }
  const ProductParams p = Get<ProductParams>(params);
  const std::size_t products = d.count() - 1;
  const TensorId x = d.s(products);
  Outputs o;
  for (std::size_t i = 0; i < products; ++i) {
    if (!d.check(d.s(i).valid() && x.valid(), GraphError::kArity,
                 "every product's weight, and the input")) {
      return {};
    }
    o.ids.at(i) = b.MatMul(d.s(i), x, p);
  }
  o.n = static_cast<std::uint8_t>(products);
  return o;
}

Outputs DecomposeMoeGlu(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(5, 5)) {
    return {};
  }
  const auto p = Get<GluParams>(params);
  if (p.kind == GluKind::kRelu2) {
    const TensorId up = b.Mul(d.s(1), ScaleRows(d, d.s(4), d.s(2)));
    const TensorId r = b.Unary(up, UnaryFn::kRelu);
    return One(b.Mul(r, r));
  }
  const TensorId gate = b.Mul(d.s(0), ScaleRows(d, d.s(3), d.s(2)));
  const TensorId up = b.Mul(d.s(1), ScaleRows(d, d.s(4), d.s(2)));
  return One(b.Glu(gate, up, p));
}

Outputs DecomposeMoeCombine(D& d, const ParamBytes& /*params*/) {
  Builder& b = d.b();
  if (!d.need(4, 6)) {
    return {};
  }
  if (d.s(4).valid() && !d.check(d.t(d.s(4)).ne(0) == 1 && d.t(d.s(4)).ne(1) == d.t(d.s(3)).ne(1),
                                 GraphError::kShape, "the shared expert's gate is [1, T]")) {
    return {};
  }
  const TensorId routed = b.ExpertReduce(d.s(0), d.s(2), d.s(1), d.s(5));
  const TensorId shared =
      d.s(4).valid() ? b.Mul(d.s(3), b.Unary(d.s(4), UnaryFn::kSigmoid)) : d.s(3);
  return One(b.Add(routed, shared));
}

Outputs DecomposeMoeRouter(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<RouteParams>(params);
  const Outputs routed = b.Route(d.s(0), {}, {}, {}, p);
  return Many({routed[0], routed[1], b.SumRows(b.Mul(d.s(1), d.s(2)))});
}

Outputs DecomposeMoeExperts(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(5, 10)) {
    return {};
  }
  const auto p = Get<MoeExpertsParams>(params);
  const TensorDesc xt = d.t(d.s(2));
  const TensorDesc it = d.t(d.s(3));
  const std::uint64_t f = p.hidden;
  const std::uint64_t u = it.ne(0);
  const std::uint64_t t = xt.ne(1);
  TensorId x = b.Reshape(d.Packed(d.s(2)), S(xt.ne(0), 1, t));
  TensorId weights = d.s(4);
  if (p.scale_input) {
    // components/moe.cc EmitExperts' scale_expert_input: each slot's input
    // times its weight, the slots summed unweighted.
    x = b.Mul(b.Repeat(x, S(xt.ne(0), u, t)), b.Reshape(d.Packed(d.s(4)), S(1, u, t)));
    weights = b.Fill(S(u, t), 1.0F);
  }
  TensorId act{};
  if (p.ungated_relu2) {
    TensorId up = b.MatMulId(d.s(0), x, d.s(3));
    if (!b.ok() || !d.check(d.t(up).ne(0) == f, GraphError::kShape,
                            "an ungated up product of the hidden width")) {
      return {};
    }
    if (d.s(8).valid()) {
      up = b.Mul(up, ScaleRows(d, d.s(8), d.s(3)));
    }
    const TensorId r = b.Unary(up, UnaryFn::kRelu);
    act = b.Mul(r, r);
  } else {
    const TensorId pair = b.MatMulId(d.s(0), x, d.s(3));
    if (!b.ok() || !d.check(d.t(pair).ne(0) == 2 * f, GraphError::kShape,
                            "a stacked gate and up of twice the hidden width")) {
      return {};
    }
    const TensorDesc pt = d.t(pair);
    const Nb nb{pt.nb[0], pt.nb[1], pt.nb[2], pt.nb[2] * t};
    TensorId gate = b.View(pair, S(f, u, t), nb, 0);
    TensorId up = b.View(pair, S(f, u, t), nb, f * pt.nb[0]);
    if (d.s(7).valid()) {
      gate = b.Mul(gate, ScaleRows(d, d.s(7), d.s(3)));
    }
    if (d.s(8).valid()) {
      up = b.Mul(up, ScaleRows(d, d.s(8), d.s(3)));
    }
    act = b.Glu(gate, up, p.glu);
  }
  const TensorId down = b.MatMulId(d.s(1), act, d.s(3));
  const TensorId routed = b.ExpertReduce(down, weights, d.s(3), d.s(9));
  if (!d.s(5).valid()) {
    if (!d.check(!d.s(6).valid(), GraphError::kShape,
                 "a shared expert gate requires a shared expert")) {
      return {};
    }
    return One(routed);
  }
  // An ungated shared expert (no gate logit) adds as it is.
  const TensorId shared =
      d.s(6).valid() ? b.Mul(d.s(5), b.Unary(d.s(6), UnaryFn::kSigmoid)) : d.s(5);
  return One(b.Add(routed, shared));
}

Outputs DecomposeMatMulIdGlu(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(4, 6)) {
    return {};
  }
  auto p = Get<MoeExpertsParams>(params);
  const ProductParams mp{.arithmetic = p.glu.arithmetic};
  p.glu.arithmetic = ProductArithmetic::kImplementation;
  const TensorDesc xt = d.t(d.s(2));
  const TensorId x = b.Reshape(d.Packed(d.s(2)), S(xt.ne(0), 1, xt.ne(1)));
  if (p.glu.kind == GluKind::kRelu2) {
    TensorId up = b.MatMulId(d.s(1), x, d.s(3), mp);
    if (d.s(4).valid()) {
      TensorId sc = d.s(4);
      const TensorDesc& st = d.t(sc);
      if (st.ne(0) == 1 && st.ne(1) > 1 && st.ne(2) == 1 && st.ne(3) == 1) {
        sc = b.Reshape(d.Packed(sc), S(st.ne(1)));
      }
      up = b.Mul(up, ScaleRows(d, sc, d.s(3)));
    }
    if (d.s(5).valid()) {
      const std::array<TensorId, 3> bs{up, d.s(5), d.s(3)};
      up = b.Fused(FusedKind::kAddId, bs)[0];
    }
    const TensorId r = b.Unary(up, UnaryFn::kRelu);
    return One(b.Mul(r, r));
  }
  if (p.stacked_gate_up || p.expert_scales) {
    if (!d.check(p.glu.kind == GluKind::kSwiGlu || p.glu.kind == GluKind::kSwiGluClamp,
                 GraphError::kParams, "stacked or scaled SwiGLU") ||
        !d.check(d.s(4).valid() == p.expert_scales && d.s(5).valid() == p.expert_scales,
                 GraphError::kParams, "both expert scales required"))
      return {};
    TensorId gate = b.MatMulId(d.s(0), x, d.s(3), mp);
    TensorId up{};
    if (p.stacked_gate_up) {
      const auto f = std::uint64_t{p.hidden};
      if (!b.ok() ||
          !d.check(d.t(gate).ne(0) == 2 * f, GraphError::kShape, "one stacked gate and up weight"))
        return {};
      const auto pair = d.t(gate);
      const auto shape = S(f, pair.ne(1), pair.ne(2));
      up = b.View(gate, shape, pair.nb, f * pair.nb[0]);
      gate = b.View(gate, shape, pair.nb, 0);
    } else {
      up = b.MatMulId(d.s(1), x, d.s(3), mp);
    }
    if (p.expert_scales) {
      const auto scale = [&](TensorId sc) {
        return ScaleRows(d, b.Reshape(d.Packed(sc), S(d.t(d.s(0)).ne(2))), d.s(3));
      };
      gate = b.Mul(gate, scale(d.s(4)));
      up = b.Mul(up, scale(d.s(5)));
    }
    return One(b.Glu(gate, up, p.glu));
  }
  TensorId gate = b.MatMulId(d.s(0), x, d.s(3), mp);
  if (d.s(4).valid()) {
    const std::array<TensorId, 3> bs{gate, d.s(4), d.s(3)};
    gate = b.Fused(FusedKind::kAddId, bs)[0];
  }
  TensorId up = b.MatMulId(d.s(1), x, d.s(3), mp);
  if (d.s(5).valid()) {
    const std::array<TensorId, 3> bs{up, d.s(5), d.s(3)};
    up = b.Fused(FusedKind::kAddId, bs)[0];
  }
  return One(b.Glu(gate, up, p.glu));
}

Outputs DecomposeMatMulIdAdd(D& d, const ParamBytes& /*params*/) {
  Builder& b = d.b();
  if (!d.need(4, 4)) {
    return {};
  }
  const TensorId prod = b.MatMulId(d.s(0), d.s(1), d.s(2));
  const std::array<TensorId, 3> bs{prod, d.s(3), d.s(2)};
  return One(b.Fused(FusedKind::kAddId, bs)[0]);
}

Outputs DecomposeMatMulIdCombine(D& d, const ParamBytes& /*params*/) {
  Builder& b = d.b();
  if (!d.need(4, 6)) {
    return {};
  }
  if (d.s(5).valid() &&
      !d.check(d.s(4).valid() && d.t(d.s(5)).ne(0) == 1 && d.t(d.s(5)).ne(1) == d.t(d.s(4)).ne(1),
               GraphError::kShape, "the shared expert's gate is [1, T]")) {
    return {};
  }
  const TensorId down = b.MatMulId(d.s(0), d.s(1), d.s(2));
  const TensorId routed = b.ExpertReduce(down, d.s(3), d.s(2), TensorId{});
  if (!d.s(4).valid()) {
    return One(routed);
  }
  const TensorId shared =
      d.s(5).valid() ? b.Mul(d.s(4), b.Unary(d.s(5), UnaryFn::kSigmoid)) : d.s(4);
  return One(b.Add(routed, shared));
}

Outputs DecomposeRoutedExperts(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(6, 11)) {
    return {};
  }
  const auto p = Get<MoeExpertsParams>(params);
  const TensorDesc xt = d.t(d.s(3));
  const TensorDesc gt = d.t(d.s(0));
  const std::uint64_t width = xt.ne(0);
  const std::uint64_t rows = xt.ne(1);
  const std::uint64_t stored_width = gt.ne(0);
  const std::uint64_t stored_hidden = gt.ne(1);
  if (!d.check(width > 0 && width <= stored_width && p.hidden > 0 && p.hidden <= stored_hidden,
               GraphError::kShape, "routed_experts logical width/hidden within weight shape")) {
    return {};
  }
  const auto pad_dim0 = [&](TensorId t, std::uint64_t target) -> TensorId {
    const std::uint64_t cur = d.t(t).ne(0);
    if (cur == target) return t;
    PadParams pad{};
    pad.hi[0] = static_cast<std::uint32_t>(target - cur);
    return b.Pad(t, pad);
  };
  const auto slice_dim0 = [&](TensorId t, std::uint64_t target) -> TensorId {
    const TensorDesc td = d.t(t);
    if (td.ne(0) == target) return t;
    const Shape sh = S(target, td.ne(1), td.ne(2), td.ne(3));
    const Nb nb{td.nb[0], td.nb[1], td.nb[2], td.nb[2] * td.ne(2)};
    return b.Cont(b.View(t, sh, nb, 0));
  };
  const auto add_bias = [&](TensorId t, TensorId bias) -> TensorId {
    if (!bias.valid()) return t;
    if (d.t(bias).format.encoding != d.t(t).format.encoding) {
      bias = b.Convert(bias, d.t(t).format.encoding);
    }
    const std::array<TensorId, 3> sources{t, bias, d.s(4)};
    return b.Fused(FusedKind::kAddId, sources)[0];
  };
  const TensorId x = pad_dim0(b.Reshape(d.Packed(d.s(3)), S(width, 1, rows)), stored_width);
  ProductParams mm_params{};
  mm_params.arithmetic = p.glu.arithmetic;
  GluParams glu_params = p.glu;
  glu_params.arithmetic = ProductArithmetic::kImplementation;
  TensorId gate = slice_dim0(b.MatMulId(d.s(0), x, d.s(4), mm_params), p.hidden);
  TensorId up = slice_dim0(b.MatMulId(d.s(1), x, d.s(4), mm_params), p.hidden);
  gate = add_bias(gate, d.s(7));
  up = add_bias(up, d.s(8));
  const TensorId act = pad_dim0(b.Glu(gate, up, glu_params), stored_hidden);
  TensorId down = slice_dim0(b.MatMulId(d.s(2), act, d.s(4), mm_params), width);
  down = add_bias(down, d.s(9));
  if (!b.ok() || !d.check(d.t(gate).ne(0) == p.hidden, GraphError::kShape,
                          "gate and up of the hidden width")) {
    return {};
  }
  const TensorId scale = d.s(6).valid() ? ScaleRows(d, d.s(6), d.s(4)) : TensorId{};
  TensorId out = b.ExpertReduce(down, d.s(5), d.s(4), scale);
  if (const TensorId y_init = d.s(10); y_init.valid()) {
    const TensorDesc yid = d.t(y_init);
    if (!d.check(yid.format.encoding == format::Encoding::kF32 &&
                     yid.format.layout == format::Layout::kDense &&
                     yid.shape().ne == S(width, rows).ne,
                 GraphError::kShape, "routed_experts y_init must be F32 [width, rows]")) {
      return {};
    }
    out = b.Add(out, y_init);
  }
  return One(out);
}

Outputs DecomposeOwnerAttention(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  const auto p = Get<OwnerAttnParams>(params);
  const std::uint64_t n = p.owners;
  const std::uint64_t cohort = p.cohort == 0 ? n : p.cohort;
  const std::uint64_t sinks = p.attn.sinks ? 1 : 0;
  if (!d.check(n >= 1 && n <= 4, GraphError::kParams, "one to four owners") ||
      !d.check(cohort <= kMaxOwnerCohort && std::uint64_t{p.offset} + n <= cohort,
               GraphError::kParams, "a group within its cohort") ||
      !d.need(2 + (2 * n) + sinks, 2 + (2 * n) + sinks)) {
    return {};
  }
  // Every owner's attention reads the layer's one sinks vector.
  const TensorId sink = sinks != 0 ? d.s(2 + (2 * n)) : TensorId{};
  const TensorDesc& q = d.t(d.s(0));
  const TensorDesc& mask = d.t(d.s(1));
  if (!d.check(q.ne(3) == n && mask.ne(3) == n && mask.ne(2) == 1, GraphError::kShape,
               "one query and mask matrix an owner, on dim 3")) {
    return {};
  }
  const std::uint64_t r = q.ne(1);
  TensorId out{};
  for (std::uint64_t o = 0; o < n && b.ok(); ++o) {
    const TensorId k = d.s(2 + o);
    const TensorId v = d.s(2 + n + o);
    const std::uint64_t cells = d.t(k).ne(1);
    if (!d.check(cells <= mask.ne(0) && r <= mask.ne(1), GraphError::kShape,
                 "each owner's mask covers its cells and rows")) {
      return {};
    }
    const TensorId qo = b.View(d.s(0), S(q.ne(0), r, q.ne(2), 1), q.nb, o * q.nb[3]);
    const TensorId mo = b.View(d.s(1), S(cells, r, 1, 1), mask.nb, o * mask.nb[3]);
    const TensorId a = b.Attention(qo, k, v, mo, sink, p.attn);
    out = out.valid() ? b.Concat(out, a, 3) : a;
  }
  return One(out);
}

Outputs DecomposeStateBankAttention(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 5)) return {};
  const auto p = Get<AttnParams>(params);
  const TensorId joined = b.Concat(d.s(1), d.s(2), 2);
  const TensorId keys = b.Permute(joined, {0, 2, 1, 3});
  const TensorId values = b.Permute(joined, {0, 2, 1, 3});
  return One(b.Attention(d.s(0), keys, values, d.s(3), d.s(4), p));
}

Outputs DecomposeRoundedIndexMask(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(5, 5)) return {};
  const auto p = Get<RoundedIndexMaskParams>(params);
  if (!d.check(p.cells == d.t(d.s(1)).ne(2), GraphError::kShape,
               "the selected mask and rounded score have the same compressed cells"))
    return {};
  const auto scores = b.RoundedIndexScore(d.s(0), d.s(1), d.s(2), d.s(3));
  const auto selected = b.VisibleTopK(scores, d.s(3), p.top);
  return One(b.SelectedMask(d.s(4), selected, {.raw_cells = p.raw_cells, .cells = p.cells}));
}

Outputs DecomposeSoftmaxPoolCompress(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(5, 5)) return {};
  const auto p = Get<CompressorParams>(params);
  const TensorDesc sk = d.t(d.s(0));
  const TensorDesc ss = d.t(d.s(1));
  const TensorDesc kv = d.t(d.s(2));
  const TensorDesc sc = d.t(d.s(3));
  const TensorDesc ids = d.t(d.s(4));
  const auto matrix = [](const TensorDesc& t) {
    return t.format.encoding == format::Encoding::kF32 && t.ne(2) == 1 && t.ne(3) == 1;
  };
  if (!d.check(p.ratio > 0 && p.ratio <= std::numeric_limits<std::uint32_t>::max() / 2,
               GraphError::kParams, "a bounded positive compressor ratio") ||
      !d.check(matrix(sk) && matrix(ss) && matrix(kv) && matrix(sc), GraphError::kShape,
               "compressor values and scores are F32 matrices") ||
      !d.check(sk.shape().ne == ss.shape().ne && kv.shape().ne == sc.shape().ne &&
                   sk.ne(0) == kv.ne(0) && (!p.overlap || sk.ne(0) % 2 == 0),
               GraphError::kShape, "matching compressor channels, states and current rows") ||
      !d.check(ids.format.encoding == format::Encoding::kI32 && ids.ne(1) == 1 && ids.ne(2) == 1 &&
                   ids.ne(3) == 1,
               GraphError::kShape, "compressor read indices are an I32 vector")) {
    return {};
  }
  const std::uint64_t halves = p.overlap ? 2 : 1;
  const std::uint64_t per_block = halves * p.ratio;
  if (!d.check(ids.ne(0) % per_block == 0, GraphError::kShape,
               "one complete compressor index run per block"))
    return {};
  const std::uint64_t blocks = ids.ne(0) / per_block;
  const std::uint64_t dim = sk.ne(0) / halves;
  const std::uint64_t reads = std::uint64_t{p.ratio} * blocks;
  const auto rows = [&](std::size_t state, std::size_t current, bool scores) {
    TensorId source = b.Concat(d.s(state), d.s(current), 1);
    if (!b.ok()) return TensorId{};
    if (p.overlap) {
      const TensorDesc sd = d.t(source);
      const TensorId zero =
          b.Fill(ShapeOf({sd.ne(0), 1}), scores ? -std::numeric_limits<float>::infinity() : 0.0F,
                 format::Encoding::kF32);
      source = b.Concat(source, zero, 1);
    }
    const TensorId picked = b.GetRows(source, d.s(4));
    if (!b.ok()) return TensorId{};
    if (!p.overlap) return b.Reshape(picked, ShapeOf({dim, p.ratio, blocks}));
    const TensorDesc pd = d.t(picked);
    const auto half = [&](std::uint64_t offset) {
      const TensorId v = d.View2(picked, dim, reads, pd.nb[0], pd.nb[1], offset);
      return b.Reshape(b.Cont(v), ShapeOf({dim, p.ratio, blocks}));
    };
    const TensorId previous = half(0);
    const TensorId current_half = half((reads * pd.nb[1]) + (dim * pd.nb[0]));
    return b.Concat(previous, current_half, 1);
  };
  const TensorId values = rows(0, 2, false);
  const TensorId scores = rows(1, 3, true);
  return One(b.Pool(values, scores,
                    {.ratio = static_cast<std::uint32_t>(per_block), .kind = PoolKind::kSoftmax}));
}

Outputs DecomposeHeadGate(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, 2)) {
    return {};
  }
  const auto p = Get<HeadGateParams>(params);
  const TensorDesc at = d.t(d.s(0));
  const TensorDesc qt = d.t(d.s(1));
  const std::uint64_t dh = p.head;
  if (!d.check(dh != 0 && at.ne(0) % dh == 0 && qt.ne(0) == 2 * at.ne(0) && qt.ne(1) == at.ne(1),
               GraphError::kShape, "a gate of each head of the attention")) {
    return {};
  }
  const std::uint64_t heads = at.ne(0) / dh;
  const std::uint64_t t = at.ne(1);
  const std::uint64_t e = qt.nb[0];
  const TensorId gate =
      b.Cont(b.View(d.s(1), S(dh, heads, t), Nb{e, 2 * dh * e, qt.nb[1], qt.nb[1] * t}, dh * e),
             S(dh * heads, t));
  return One(b.Mul(d.s(0), b.Unary(gate, UnaryFn::kSigmoid)));
}

Outputs DecomposeMeanPoolNormRopeStore(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(5, 6)) {
    return {};
  }
  const auto p = Get<BlockPoolParams>(params);
  const TensorDesc raw = d.t(d.s(0));
  const TensorDesc bp = d.t(d.s(3));
  const std::uint64_t dim = raw.ne(0);
  const std::uint64_t blocks = bp.ne(0) / 4;
  if (!d.check(p.ratio != 0 && raw.ne(1) == blocks * p.ratio && d.t(d.s(4)).ne(0) == blocks,
               GraphError::kShape, "every block of the raw rows, a position and a cell each")) {
    return {};
  }
  TensorId keys = b.Pool(d.s(0), {}, PoolParams{.ratio = p.ratio, .kind = PoolKind::kMean});
  keys = b.Mul(b.RmsNorm(keys, p.eps), d.s(2));
  keys = b.Rope(b.Reshape(keys, S(dim, 1, blocks)), d.s(3), {}, p.rope);
  keys = b.Reshape(b.Convert(keys, format::Encoding::kBF16), S(dim, blocks));
  return One(b.CacheStore(d.s(1), keys, d.s(4)));
}

Outputs DecomposeBlockSparseAttention(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(8, 9)) {
    return {};
  }
  const auto p = Get<BlockSparseAttnParams>(params);
  const TensorDesc q = d.t(d.s(0));
  const TensorDesc k = d.t(d.s(1));
  const TensorDesc qi = d.t(d.s(3));
  const TensorDesc bl = d.t(d.s(4));
  const std::uint64_t t = q.ne(2);
  const std::uint64_t cells = k.ne(1);
  const std::uint64_t blocks = bl.ne(1);
  if (!d.check(p.ratio != 0 && cells == blocks * p.ratio && p.width != 0 && p.width <= cells &&
                   qi.ne(2) == t,
               GraphError::kShape, "a selection over every block of the attended cells")) {
    return {};
  }
  const TensorId keys = b.Reshape(d.Packed(d.s(4)), S(bl.ne(0), 1, blocks, 1));
  const TensorId bias = b.Scale(b.Clamp(d.s(6), -1e9f, 0.0f), -1.0f);
  const TensorId ones = b.Fill(S(qi.ne(1), t, 1, 1), 1.0f);
  const TensorId queries = b.Convert(d.s(3), format::Encoding::kBF16);
  TensorId score = b.IndexScore(queries, keys, ones, b.Reshape(bias, S(blocks, t, 1, 1)));
  score = b.Repeat(b.Reshape(score, S(1, blocks, t)), S(p.ratio, blocks, t));
  score = b.Add(b.Reshape(score, S(cells, t)), d.s(5));
  const TensorId kept = b.TopK(score, p.width);
  TensorId selected = b.Fill(S(1, cells, t, 1), -std::numeric_limits<float>::infinity());
  const TensorId zeros = b.Fill(S(1, p.width, t, 1), 0.0f);
  selected = b.CacheStore(selected, zeros, kept);
  const TensorDesc mt = d.t(d.s(7));
  selected = b.Reshape(selected, S(cells, t));
  const TensorId mask = b.Add(
      selected, b.View(d.s(7), S(cells, t), Nb{mt.nb[0], mt.nb[1], mt.nb[1] * t, mt.nb[1] * t}, 0));
  const TensorId a = b.Attention(b.Permute(d.s(0), {0, 2, 1, 3}), d.s(1), d.s(2), mask, {}, p.attn);
  return One(b.Reshape(a, S(q.ne(0) * q.ne(1), t)));
}

Outputs DecomposeHcNorm(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, 2)) {
    return {};
  }
  const auto p = Get<NormParams>(params);
  const TensorDesc& x = d.t(d.s(0));
  const TensorId n = b.Reshape(b.RmsNorm(d.s(0), p.eps), S(x.ne(0) * x.ne(1), x.ne(2)));
  return One(b.Mul(n, d.s(1)));
}

Outputs DecomposeHcNormPost(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 4)) {
    return {};
  }
  const auto p = Get<HcNormPostParams>(params);
  const TensorId post = b.HcPost(d.s(0), d.s(1), d.s(2), d.s(3), HcParams{.streams = p.streams});
  if (!b.ok()) {
    return {};
  }
  const TensorDesc& pt = d.t(post);
  return Many({post, b.RmsNorm(b.Reshape(post, S(pt.ne(0) * pt.ne(1), pt.ne(2))), p.eps)});
}

Outputs DecomposeSinkhornHcPreBody(D& d, TensorId x, TensorId fn, TensorId scale, TensorId base,
                                   TensorId norm, const SinkhornPreParams& p,
                                   TensorId previous = {}) {
  Builder& b = d.b();
  const TensorDesc xd = d.t(x);
  const std::uint64_t width = xd.ne(0);
  const std::uint64_t hc = p.streams;
  const std::uint64_t tokens = xd.ne(2);
  const TensorId flat = b.Reshape(d.Packed(x), S(width * hc, tokens));
  const TensorId mixes = b.MatMul(fn, b.RmsNorm(flat, p.eps));
  if (!b.ok()) return {};
  const TensorDesc md = d.t(mixes);
  const auto run = [&](std::uint64_t first) {
    return d.View2(mixes, hc, tokens, md.nb[0], md.nb[1], first * md.nb[0]);
  };
  TensorId post = b.Mul(run(hc), Element(d, scale, 1));
  post = b.Scale(b.Unary(b.Add(post, Range(d, base, hc, hc)), UnaryFn::kSigmoid), 2.0F);
  const TensorId comb = b.HcMix(mixes, scale, base,
                                {.mix = HcMixKind::kSinkhorn,
                                 .streams = p.streams,
                                 .iterations = p.iterations,
                                 .eps = p.hc_eps});
  TensorId pre = b.Mul(run(0), Element(d, scale, 0));
  pre = b.Scale(b.Unary(b.Add(pre, Range(d, base, 0, hc)), UnaryFn::kSigmoid), 1.0F, p.hc_eps);
  const TensorId folded = b.HcPre(x, previous.valid() ? previous : pre,
                                  {.fold = HcFold::kWeights, .streams = p.streams});
  const TensorId result = b.Mul(b.RmsNorm(folded, p.eps), norm);
  return previous.valid() ? Many({result, post, comb, pre}) : Many({result, post, comb});
}

bool ValidSinkhornPreParams(D& d, const SinkhornPreParams& p, std::uint64_t width,
                            std::uint64_t tokens) {
  const std::uint64_t hc = p.streams;
  constexpr std::uint64_t max = INT64_MAX / sizeof(float);
  return d.check(hc > 0 && p.iterations > 0 && !p.reserved[0] && !p.reserved[1] && !p.reserved[2] &&
                     hc <= max / (hc + 2) && width > 0 && tokens > 0 && width <= max / hc &&
                     width * hc <= max / tokens,
                 GraphError::kParams, "positive Sinkhorn parameters with representable storage");
}

bool HasF32Shape(D& d, TensorId id, const Shape& wanted) {
  const TensorDesc td = d.t(id);
  return td.shape().ne == wanted.ne && td.format.encoding == format::Encoding::kF32;
}

Outputs DecomposeSinkhornHcPre(D& d, const ParamBytes& params) {
  if (!d.need(5, 6)) return {};
  const auto p = Get<SinkhornPreParams>(params);
  const TensorId x = d.s(0);
  const TensorDesc xd = d.t(x);
  const std::uint64_t width = xd.ne(0);
  const std::uint64_t hc = p.streams;
  const std::uint64_t tokens = xd.ne(2);
  if (!ValidSinkhornPreParams(d, p, width, tokens) ||
      !d.check(HasF32Shape(d, x, S(width, hc, tokens)) && HasF32Shape(d, d.s(2), S(3)) &&
                   HasF32Shape(d, d.s(3), S((2 + hc) * hc)) && HasF32Shape(d, d.s(4), S(width)) &&
                   d.t(d.s(1)).shape().ne == S(width * hc, (2 + hc) * hc).ne,
               GraphError::kShape, "Sinkhorn streams, mixing weights, scales, bases and norm"))
    return {};
  if (d.count() == 6) {
    if (!d.check(!p.dual_normed && d.s(5).valid() && HasF32Shape(d, d.s(5), S(hc, tokens)),
                 GraphError::kShape, "shifted Sinkhorn needs previous pre weights"))
      return {};
    return DecomposeSinkhornHcPreBody(d, x, d.s(1), d.s(2), d.s(3), d.s(4), p, d.s(5));
  }
  const Outputs body = DecomposeSinkhornHcPreBody(d, x, d.s(1), d.s(2), d.s(3), d.s(4), p);
  if (!d.b().ok() || body.n != 3 || !p.dual_normed) return body;
  const TensorId normed_f16 = d.b().Convert(body.ids[0], format::Encoding::kF16);
  return Many({body.ids[0], body.ids[1], body.ids[2], normed_f16});
}

Outputs DecomposeSinkhornHcPostPre(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(8, 9)) return {};
  const auto p = Get<SinkhornPreParams>(params);
  const TensorId y = d.s(0);
  const TensorId x = d.s(1);
  const TensorDesc xd = d.t(x);
  const std::uint64_t width = xd.ne(0);
  const std::uint64_t hc = p.streams;
  const std::uint64_t tokens = xd.ne(2);
  const TensorDesc yd = d.t(y);
  const bool y_ok =
      yd.shape().ne == S(width, tokens).ne && (yd.format.encoding == format::Encoding::kF32 ||
                                               yd.format.encoding == format::Encoding::kF16);
  const TensorId y_add = d.s(8);
  bool y_add_ok = true;
  if (y_add.valid()) {
    const TensorDesc yad = d.t(y_add);
    y_add_ok =
        yad.shape().ne == S(width, tokens).ne && (yad.format.encoding == format::Encoding::kF32 ||
                                                  yad.format.encoding == format::Encoding::kF16);
  }
  if (!ValidSinkhornPreParams(d, p, width, tokens) ||
      !d.check(y_ok && y_add_ok && HasF32Shape(d, x, S(width, hc, tokens)) &&
                   HasF32Shape(d, d.s(2), S(hc, tokens)) &&
                   HasF32Shape(d, d.s(3), S(hc, hc, tokens)) && HasF32Shape(d, d.s(5), S(3)) &&
                   HasF32Shape(d, d.s(6), S((2 + hc) * hc)) && HasF32Shape(d, d.s(7), S(width)) &&
                   d.t(d.s(4)).shape().ne == S(width * hc, (2 + hc) * hc).ne,
               GraphError::kShape,
               "Sinkhorn post residual, streams, carries, mixing weights, scales, bases and norm"))
    return {};
  TensorId y_f32 =
      yd.format.encoding == format::Encoding::kF32 ? y : b.Convert(y, format::Encoding::kF32);
  if (y_add.valid()) {
    const TensorId y_add_f32 = d.t(y_add).format.encoding == format::Encoding::kF32
                                   ? y_add
                                   : b.Convert(y_add, format::Encoding::kF32);
    y_f32 = b.Add(y_f32, y_add_f32);
  }
  const TensorId h_out = b.HcPost(y_f32, x, d.s(2), d.s(3), {.streams = p.streams});
  const Outputs body = DecomposeSinkhornHcPreBody(d, h_out, d.s(4), d.s(5), d.s(6), d.s(7), p);
  if (!b.ok() || body.n != 3) return {};
  if (p.dual_normed) {
    const TensorId normed_f16 = b.Convert(body.ids[0], format::Encoding::kF16);
    return Many({h_out, body.ids[0], body.ids[1], body.ids[2], normed_f16});
  }
  return Many({h_out, body.ids[0], body.ids[1], body.ids[2]});
}

Outputs DecomposeHcPrep(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, 5)) {
    return {};
  }
  const auto p = Get<HcNormPostParams>(params);
  if (!d.check(p.streams != 0 && d.t(d.s(0)).ne(1) == p.streams && d.t(d.s(0)).ne(3) == 1,
               GraphError::kShape, "a tensor of its declared streams"))
    return {};
  const bool combine = d.s(3).valid();
  if (!d.check(combine == d.s(4).valid(), GraphError::kArity,
               "the last block's output and its logits together")) {
    return {};
  }
  const TensorId streams = combine ? HcCombineOf(d, d.s(0), d.s(3), d.s(4), p.streams) : d.s(0);
  const TensorId xn = HcNormOf(d, streams, d.s(1), p.eps);
  Outputs o;
  o.ids.at(o.n++) = xn;
  if (d.s(2).valid()) {
    o.ids.at(o.n++) = b.MatMul(d.s(2), xn);
  }
  if (combine) {
    o.ids.at(o.n++) = streams;
  }
  return o;
}

Outputs DecomposeScaledUnary(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(1, 1)) {
    return {};
  }
  const auto p = Get<ScaledUnaryParams>(params);
  return One(b.Unary(b.Scale(d.s(0), p.scale), p.fn));
}

Outputs DecomposeKdaDecayGate(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<KdaDecayGateParams>(params);
  if (!d.check(std::isfinite(p.out_scale) && std::isfinite(p.a_scale), GraphError::kParams,
               "finite KDA decay gate scales")) {
    return {};
  }
  const TensorId g_raw = b.Add(d.s(0), d.s(1));
  const TensorId a_term = p.a_scale == 1.0F ? d.s(2) : b.Scale(d.s(2), p.a_scale);
  const TensorId sig = b.Unary(b.Mul(g_raw, a_term), UnaryFn::kSigmoid);
  return One(p.out_scale == 1.0F ? sig : b.Scale(sig, p.out_scale));
}

Outputs DecomposeHcFold(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, 3)) {
    return {};
  }
  const auto p = Get<HcFoldParams>(params);
  TensorId xn = d.s(0);
  TensorId gate = d.s(1);
  if (d.count() == 3) {
    if (!d.check(p.streams != 0 && d.t(d.s(0)).ne(1) == p.streams && d.t(d.s(0)).ne(3) == 1,
                 GraphError::kShape, "a tensor of its declared streams"))
      return {};
    xn = HcNormOf(d, d.s(0), d.s(1), p.eps);
    gate = d.s(2);
  }
  const TensorId mixed = HcFoldOf(d, xn, gate, p.streams);
  Outputs o = One(mixed);
  if (p.prepared && b.ok()) {
    o.ids.at(o.n++) = b.Prepare(mixed, format::Encoding::kMxfp8, format::Layout::kScaleAtoms);
  }
  if (p.rounded && b.ok()) {
    const auto rounded_enc = d.t(xn).format.encoding == format::Encoding::kF16
                                 ? format::Encoding::kF16
                                 : format::Encoding::kBF16;
    o.ids.at(o.n++) = b.Convert(mixed, rounded_enc);
  }
  return o;
}

Outputs DecomposeMatMulHcFold(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<HcFoldParams>(params);
  if (!d.check(p.streams != 0 && !p.prepared, GraphError::kParams,
               "nonzero streams without MXFP8 preparation")) {
    return {};
  }
  const TensorId gate = b.MatMul(d.s(0), d.s(1));
  if (!b.ok()) return {};
  const TensorId mixed = HcFoldOf(d, d.s(2), gate, p.streams);
  if (!b.ok()) return {};
  const auto rounded_enc = d.t(d.s(2)).format.encoding == format::Encoding::kF16
                               ? format::Encoding::kF16
                               : format::Encoding::kBF16;
  return One(p.rounded ? b.Convert(mixed, rounded_enc) : mixed);
}

Outputs DecomposeHcCombine(D& d, const ParamBytes& params) {
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<HcParams>(params);
  if (!d.check(static_cast<std::uint8_t>(p.mix) <= 1 && static_cast<std::uint8_t>(p.fold) <= 1 &&
                   std::isfinite(p.eps) && std::isfinite(p.scale),
               GraphError::kParams, "known kinds, finite eps and scale")) {
    return {};
  }
  return One(HcCombineOf(d, d.s(0), d.s(1), d.s(2), p.streams));
}

Outputs DecomposePleMix(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(9, kMaxSources)) {
    return {};
  }
  const auto p = Get<PleMixParams>(params);
  const std::size_t owners = d.count() - 8;
  const TensorDesc rt = d.t(d.s(0));
  const TensorDesc kt = d.t(d.s(1));
  const TensorDesc vt = d.t(d.s(2));
  const TensorDesc cwt = d.t(d.s(6));
  const std::uint64_t width = rt.ne(0);
  const std::uint64_t hc = rt.ne(1);
  const std::uint64_t rows = rt.ne(2);
  const std::uint64_t hw = width * hc;
  const std::uint64_t hist = static_cast<std::uint64_t>(p.conv - 1) * p.dil;
  if (!d.check(p.owners == owners && owners <= kPleOwnersMax, GraphError::kArity,
               "a history for each PLE owner") ||
      !d.check(width > 0 && hc >= 2 && rows > 0 && rt.ne(3) == 1 && rows % owners == 0 &&
                   kt.ne(0) == hw && kt.ne(1) == rows && vt.ne(0) == width && vt.ne(1) == rows &&
                   cwt.ne(0) == p.conv && cwt.ne(1) == hw,
               GraphError::kShape, "consistent PLE mix shapes")) {
    return {};
  }
  const auto grouped = [&](TensorId x, TensorId w) {
    TensorId t = b.RmsNorm(b.Reshape(x, S(width, hc, rows)), p.eps);
    t = b.Reshape(t, S(hw, rows));
    t = b.Mul(t, w);
    return b.Reshape(t, S(width, hc, rows));
  };
  const TensorId v3 = b.Repeat(b.Reshape(d.s(2), S(width, 1, rows)), S(width, hc, rows));
  const TensorId key = grouped(d.s(1), d.s(3));
  const TensorId query = grouped(d.s(0), d.s(4));
  const TensorId s =
      b.Scale(b.SumRows(b.Mul(key, query)), 1.0F / std::sqrt(static_cast<float>(width)));
  const TensorId sign = b.Unary(s, UnaryFn::kSgn);
  const TensorId magnitude =
      b.Unary(b.Clamp(b.Unary(s, UnaryFn::kAbs), 1e-6F, std::numeric_limits<float>::infinity()),
              UnaryFn::kSqrt);
  const TensorId gate = b.Unary(b.Mul(sign, magnitude), UnaryFn::kSigmoid);
  const TensorId gated = b.Mul(v3, gate);
  TensorId normalized = grouped(b.Reshape(gated, S(hw, rows)), d.s(5));
  normalized = b.Reshape(normalized, S(hw, rows));
  const TensorId x = b.Reshape(normalized, S(hw, rows, 1));
  if (!b.ok()) return {};
  const TensorDesc xt = d.t(x);
  const TensorDesc cw = d.t(d.s(6));
  const std::uint64_t n = rows / owners;
  TensorId joined{};
  for (std::size_t o = 0; o < owners; ++o) {
    const TensorId hist_state = d.s(8 + o);
    const TensorId history = b.Reshape(hist_state, S(hist, hw, 1));
    const TensorId mine =
        owners == 1 ? x
                    : b.View(x, S(hw, n, 1), Nb{xt.nb[0], xt.nb[1], xt.nb[1] * n, xt.nb[1] * n},
                             o * n * xt.nb[1]);
    const TensorId padded = b.Concat(history, b.Cont(b.Transpose(mine)), 0);
    if (!b.ok()) return {};
    const TensorDesc pt = d.t(padded);
    if (hist > 0) {
      const TensorId tail =
          b.View(padded, S(hist, hw, 1), Nb{pt.nb[0], pt.nb[1], pt.nb[2], pt.nb[2]},
                 (pt.ne(0) - hist) * pt.nb[0]);
      const TensorId kept = b.Reshape(b.Cont(tail), S(hist * hw, 1));
      b.CacheStore(hist_state, kept, d.s(7));
    }
    TensorId sum{};
    for (std::uint32_t k = 0; k < p.conv; ++k) {
      const std::uint64_t start = hist - (static_cast<std::uint64_t>(p.conv - 1 - k) * p.dil);
      const TensorId shifted = b.Cont(b.Transpose(b.View(
          padded, S(n, hw, 1), Nb{pt.nb[0], pt.nb[1], pt.nb[2], pt.nb[2]}, start * pt.nb[0])));
      const TensorId wk = b.Reshape(
          b.Cont(b.View(d.s(6), S(1, hw), Nb{cw.nb[0], cw.nb[1], cw.nb[1] * hw, cw.nb[1] * hw},
                        k * cw.nb[0])),
          S(hw));
      const TensorId term = b.Mul(shifted, wk);
      sum = sum.valid() ? b.Add(sum, term) : term;
    }
    joined = joined.valid() ? b.Concat(joined, sum, 1) : sum;
  }
  const TensorId conv = b.Reshape(b.Cont(b.Unary(joined, UnaryFn::kSilu)), S(width, hc, rows));
  return One(b.Add(d.s(0), b.Add(gated, conv)));
}

Outputs DecomposeGdnConv(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, 3)) {
    return {};
  }
  const auto p = Get<GdnConvParams>(params);
  if (!d.check(p.eps > 0.0f && std::isfinite(p.eps) && std::isfinite(p.scale), GraphError::kParams,
               "positive finite eps and finite scale")) {
    return {};
  }
  const TensorDesc rt = d.t(d.s(0));
  const TensorDesc wt = d.t(d.s(2));
  const std::uint64_t c = rt.ne(0);
  const std::uint64_t t = rt.ne(1);
  if (!d.check(p.head != 0 && p.qk_channels % p.head == 0 && p.qk_channels <= c && wt.ne(1) == c &&
                   wt.ne(0) >= 2,
               GraphError::kShape, "a convolution of whole heads over its channels")) {
    return {};
  }
  const std::uint64_t taps = wt.ne(0) - 1;
  const TensorId history = b.Reshape(d.Packed(d.s(1)), S(taps, c, 1));
  const TensorId input = b.Concat(history, Columns(d, d.s(0)), 0);
  const TensorId conv = b.Unary(b.SsmConv(input, d.s(2)), UnaryFn::kSilu);
  if (!b.ok()) {
    return {};
  }
  if (p.qk_channels == 0) {
    return One(b.Reshape(conv, S(c, t)));
  }
  const std::uint64_t e = 4;
  const std::uint64_t heads = p.qk_channels / p.head;
  TensorId qk = b.Cont(b.View(conv, S(p.head, heads, t), Nb{e, p.head * e, c * e, c * t * e}, 0));
  qk = b.Reshape(b.Scale(b.RmsNorm(qk, p.eps), p.scale), S(p.qk_channels, t));
  if (p.qk_channels == c) {
    return One(qk);
  }
  const std::uint64_t rest = c - p.qk_channels;
  const TensorId tail =
      b.Cont(b.View(conv, S(rest, t), Nb{e, c * e, c * t * e, c * t * e}, p.qk_channels * e));
  return One(b.Concat(qk, tail, 0));
}

Outputs DecomposeGdnHistory(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(1, 2)) {
    return {};
  }
  const auto p = Get<GdnHistoryParams>(params);
  const TensorDesc rt = d.t(d.s(0));
  const std::uint64_t c = rt.ne(0);
  const std::uint64_t t = rt.ne(1);
  if (!d.check(p.taps != 0 && (d.s(1).valid() || t >= p.taps), GraphError::kShape,
               "a history of rows, or of the old history and the rows")) {
    return {};
  }
  TensorId input = Columns(d, d.s(0));
  if (d.s(1).valid()) {
    input = b.Concat(b.Reshape(d.Packed(d.s(1)), S(p.taps, c, 1)), input, 0);
  }
  if (!b.ok()) {
    return {};
  }
  const TensorDesc it = d.t(input);
  const TensorId tail = b.View(input, S(p.taps, c, 1), Nb{it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                               (it.ne(0) - p.taps) * it.nb[0]);
  return One(b.Reshape(b.Cont(tail), S(p.taps * c, 1)));
}

Outputs DecomposeGdnStep(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  const auto p = Get<GdnStepParams>(params);
  const std::size_t n = p.write ? 7 : 6;
  if (!d.need(n, n)) {
    return {};
  }
  const TensorDesc q = d.t(d.s(0));
  const TensorDesc v = d.t(d.s(2));
  const TensorDesc st = d.t(d.s(5));
  if (!d.check(q.ne(0) * v.ne(0) * v.ne(1) == st.ne(0) * st.ne(1) * st.ne(2) * st.ne(3),
               GraphError::kShape, "a state of every value head's matrix")) {
    return {};
  }
  // An F16 or Q16_0 state (components/gdn.cc's state_encoding) widens for the
  // recurrence; its store rounds the new state back.
  TensorId q_in = d.s(0);
  TensorId k_in = d.s(1);
  if (p.grouped && q.ne(1) != v.ne(1)) {
    if (!d.check(q.ne(1) != 0 && v.ne(1) % q.ne(1) == 0, GraphError::kShape,
                 "grouped key heads dividing value heads")) {
      return {};
    }
    const auto grouped = [&](TensorId t) {
      const TensorId one = b.Cont(t, S(q.ne(0), 1, q.ne(1), q.ne(2)));
      return b.Reshape(b.Repeat(one, S(q.ne(0), v.ne(1) / q.ne(1), q.ne(1), q.ne(2))),
                       S(q.ne(0), v.ne(1), q.ne(2), 1));
    };
    q_in = grouped(q_in);
    k_in = grouped(k_in);
  }
  TensorId state = b.Reshape(d.Packed(d.s(5)), S(q.ne(0), v.ne(0), v.ne(1), 1));
  if (st.format.encoding == format::Encoding::kF16 ||
      st.format.encoding == format::Encoding::kQ16_0)
    state = b.Convert(state, format::Encoding::kF32);
  const Outputs ran = b.GatedDeltaNet(q_in, k_in, d.s(2), d.s(3), d.s(4), state);
  if (!p.write || !b.ok()) {
    return One(ran[0]);
  }
  const TensorId rows = b.Reshape(ran[1], S(st.ne(0), st.ne(1), st.ne(2), st.ne(3)));
  return Many({ran[0], b.CacheStore(d.s(5), rows, d.s(6))});
}

// The owner cohort's convolution: each owner's columns through kGdnConv
// and its next history (kGdnHistory) stored over its history at idx, the
// per-owner chain components/gdn.cc emits; the outputs joined in owner
// order.
Outputs DecomposeGdnOwnersConv(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(2, kMaxSources) ||
      !d.check(d.count() >= 4, GraphError::kArity, "a history for each of its owners")) {
    return {};
  }
  const auto p = Get<GdnOwnersConvParams>(params);
  const std::size_t owners = d.count() - 3;
  if (owners == 0) {
    return {};
  }
  const TensorDesc rt = d.t(d.s(0));
  const TensorDesc wt = d.t(d.s(1));
  const std::uint64_t c = rt.ne(0);
  const std::uint64_t total = rt.ne(1);
  if (!d.check(p.owners == owners && owners <= kGdnOwnersMax, GraphError::kArity,
               "a history for each of its owners") ||
      !d.check(p.read_only ? !d.s(2).valid() : d.s(2).valid(), GraphError::kArity,
               "source 2 (idx) present iff !read_only")) {
    return {};
  }
  for (std::size_t o = 0; o < owners; ++o) {
    if (!d.check(d.s(3 + o).valid(), GraphError::kArity, "a history for each of its owners")) {
      return {};
    }
  }
  if (!d.check(
          total % owners == 0 && rt.ne(2) == 1 && rt.ne(3) == 1 && wt.ne(0) >= 2 && wt.ne(1) == c,
          GraphError::kShape, "equal rows for every owner, a weight of its channels")) {
    return {};
  }
  const std::uint64_t n = total / owners;
  const auto taps = static_cast<std::uint32_t>(wt.ne(0) - 1);
  const TensorId rows = d.Packed(d.s(0));
  if (!b.ok()) {
    return {};
  }
  const TensorDesc packed = d.t(rows);
  TensorId joined{};
  for (std::size_t o = 0; o < owners; ++o) {
    const TensorId mine =
        owners == 1 ? rows
                    : b.View(rows, S(c, n),
                             Nb{packed.nb[0], packed.nb[1], packed.nb[1] * n, packed.nb[1] * n},
                             o * n * packed.nb[1]);
    const TensorId history = d.s(3 + o);
    const TensorId out = b.Fused(FusedKind::kGdnConv, std::array{mine, history, d.s(1)}, p.conv)[0];
    if (!p.read_only) {
      const TensorId next =
          b.Fused(FusedKind::kGdnHistory, std::array{mine, n < taps ? history : TensorId{}},
                  GdnHistoryParams{.taps = taps})[0];
      if (!b.ok()) {
        return {};
      }
      const TensorDesc ht = d.t(history);
      b.CacheStore(history, b.Reshape(next, S(ht.ne(0), ht.ne(1), ht.ne(2), ht.ne(3))), d.s(2));
    } else if (!b.ok()) {
      return {};
    }
    joined = joined.valid() ? b.Concat(joined, out, 1) : out;
  }
  return One(joined);
}

// The owner cohort's recurrence: each owner's q, k and v views of the
// joined convolution (q and k repeated in place for key-grouped value
// heads, components/gdn.cc GroupedKeys), its gate and beta rows, and its
// kGdnStep writing its state; the attention joined in owner order.
Outputs DecomposeGdnOwnersStep(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(3, kMaxSources) ||
      !d.check(d.count() >= 5, GraphError::kArity, "a state for each of its owners")) {
    return {};
  }
  const auto p = Get<GdnOwnersStepParams>(params);
  const std::size_t owners = d.count() - 4;
  if (owners == 0) {
    return {};
  }
  if (!d.check(p.owners == owners && owners <= kGdnOwnersMax, GraphError::kArity,
               "a state for each of its owners") ||
      !d.check(p.read_only ? !d.s(3).valid() : d.s(3).valid(), GraphError::kArity,
               "source 3 (idx) present iff !read_only")) {
    return {};
  }
  for (std::size_t o = 0; o < owners; ++o) {
    if (!d.check(d.s(4 + o).valid(), GraphError::kArity, "a state for each of its owners")) {
      return {};
    }
  }
  const TensorId conv = d.Packed(d.s(0));
  const TensorId g = d.Packed(d.s(1));
  const TensorId beta = d.Packed(d.s(2));
  if (!b.ok()) {
    return {};
  }
  const TensorDesc ct = d.t(conv);
  const TensorDesc gt = d.t(g);
  const std::uint64_t c = ct.ne(0);
  const std::uint64_t total = ct.ne(1);
  const std::uint64_t heads = gt.ne(1);
  const std::uint64_t hk = p.k_heads;
  const std::uint64_t dh = p.head;
  const std::uint64_t g_dim = gt.ne(0);
  if (!d.check(ct.format.encoding == format::Encoding::kF32 && total % owners == 0 &&
                   ct.ne(2) == 1 && ct.ne(3) == 1 && heads % hk == 0 &&
                   c == ((2 * hk) + heads) * dh && (g_dim == 1 || g_dim == dh) &&
                   gt.shape().ne == S(g_dim, heads, total).ne &&
                   d.t(beta).shape().ne == S(1, heads, total).ne,
               GraphError::kShape, "F32 q, k and v channels of every owner's rows")) {
    return {};
  }
  const std::uint64_t n = total / owners;
  const std::uint64_t e = 4;
  const Nb heads_nb{e, dh * e, c * e, c * n * e};
  const auto grouped = [&](TensorId t) {
    const TensorId one = b.Cont(t, S(dh, 1, hk, n));
    return b.Reshape(b.Repeat(one, S(dh, heads / hk, hk, n)), S(dh, heads, n, 1));
  };
  TensorId joined{};
  for (std::size_t o = 0; o < owners; ++o) {
    const std::uint64_t base = o * n * c * e;
    TensorId q = b.View(conv, S(dh, hk, n, 1), heads_nb, base);
    TensorId k = b.View(conv, S(dh, hk, n, 1), heads_nb, base + (hk * dh * e));
    const TensorId v = b.View(conv, S(dh, heads, n, 1), heads_nb, base + (2 * hk * dh * e));
    if (p.grouped && hk != heads) {
      q = grouped(q);
      k = grouped(k);
    }
    const auto rows = [&](TensorId t) {
      if (owners == 1) return t;
      const TensorDesc td = d.t(t);
      return b.View(t, S(td.ne(0), heads, n, 1), Nb{td.nb[0], td.nb[1], td.nb[2], td.nb[2] * n},
                    o * n * td.nb[2]);
    };
    const TensorId attn =
        p.read_only
            ? b.Fused(FusedKind::kGdnStep, std::array{q, k, v, rows(g), rows(beta), d.s(4 + o)},
                      GdnStepParams{.write = false})[0]
            : b.Fused(FusedKind::kGdnStep,
                      std::array{q, k, v, rows(g), rows(beta), d.s(4 + o), d.s(3)},
                      GdnStepParams{.write = true})[0];
    if (!b.ok()) {
      return {};
    }
    joined = joined.valid() ? b.Concat(joined, attn, 2) : attn;
  }
  return One(joined);
}

// A prefill's convolution and recurrence: kGdnConv over the rows, its q,
// k and v views (q and k repeated in place for key-grouped value heads, as
// components/gdn.cc emits them), and kGatedDeltaNet over them, the state
// and the gates: the attention and the new state.
Outputs DecomposeGdnChunk(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  const auto p = Get<GdnChunkParams>(params);
  if (!d.need(p.gate != 0 ? 8 : 6, p.gate != 0 ? 8 : 6)) {
    return {};
  }
  const TensorDesc rt = d.t(d.s(0));
  const TensorDesc gt = d.t(d.s(3));
  const TensorDesc st = d.t(d.s(5));
  const std::uint64_t c = rt.ne(0);
  const std::uint64_t n = rt.ne(1);
  const std::uint64_t dh = p.conv.head;
  const std::uint64_t heads = gt.ne(1);
  const std::uint64_t hk = dh == 0 ? 0 : p.conv.qk_channels / 2 / dh;
  if (!d.check(dh != 0 && hk != 0 && heads % hk == 0 && c == ((2 * hk) + heads) * dh &&
                   rt.ne(2) == 1 && rt.ne(3) == 1 && gt.shape().ne == S(1, heads, n, 1).ne &&
                   d.t(d.s(4)).shape().ne == gt.shape().ne &&
                   st.shape().ne == S(dh, dh, heads, 1).ne &&
                   st.format.encoding == format::Encoding::kF32,
               GraphError::kShape, "q, k and v heads of the rows, their gates and F32 state")) {
    return {};
  }
  const TensorId conv = b.Fused(FusedKind::kGdnConv, std::array{d.s(0), d.s(1), d.s(2)}, p.conv)[0];
  if (!b.ok()) {
    return {};
  }
  const std::uint64_t e = 4;
  const Nb heads_nb{e, dh * e, c * e, c * n * e};
  TensorId q = b.View(conv, S(dh, hk, n, 1), heads_nb, 0);
  TensorId k = b.View(conv, S(dh, hk, n, 1), heads_nb, hk * dh * e);
  const TensorId v = b.View(conv, S(dh, heads, n, 1), heads_nb, 2 * hk * dh * e);
  if (p.grouped && hk != heads) {
    const auto grouped = [&](TensorId t) {
      const TensorId one = b.Cont(t, S(dh, 1, hk, n));
      return b.Reshape(b.Repeat(one, S(dh, heads / hk, hk, n)), S(dh, heads, n, 1));
    };
    q = grouped(q);
    k = grouped(k);
  }
  const Outputs ran = b.GatedDeltaNet(q, k, v, d.s(3), d.s(4), d.s(5));
  if (!b.ok()) {
    return {};
  }
  if (p.gate != 0) {
    const NormGateParams np{.eps = p.norm_eps,
                            .gate = p.gate == 2 ? NormGateFn::kSilu : NormGateFn::kSigmoid};
    const TensorId gated = b.Fused(FusedKind::kNormGate, std::array{ran[0], d.s(7), d.s(6)}, np)[0];
    if (!b.ok()) {
      return {};
    }
    return Many({gated, ran[1]});
  }
  return Many({ran[0], ran[1]});
}

Outputs DecomposeGdnGateProducts(D& d, const ParamBytes& /*params*/) {
  Builder& b = d.b();
  if (!d.need(5, 5)) {
    return {};
  }
  const TensorId alpha = b.MatMul(d.s(1), d.s(0));
  const TensorId beta = b.MatMul(d.s(2), d.s(0));
  if (!b.ok()) {
    return {};
  }
  const Outputs gates = b.Fused(FusedKind::kGdnGates, std::array{alpha, beta, d.s(3), d.s(4)});
  if (!b.ok()) {
    return {};
  }
  return Many({gates[0], gates[1]});
}

Outputs DecomposeGdnGates(D& d, const ParamBytes& /*params*/) {
  Builder& b = d.b();
  if (!d.need(4, 4)) {
    return {};
  }
  const TensorDesc at = d.t(d.s(0));
  const std::uint64_t h = at.ne(0);
  const std::uint64_t t = at.ne(1);
  TensorId gate = b.Reshape(d.Packed(d.s(0)), S(h, t, 1));
  gate = b.Mul(b.Unary(b.Add(gate, d.s(2)), UnaryFn::kSoftplus), d.s(3));
  gate = b.Reshape(gate, S(1, h, t, 1));
  const TensorId beta = b.Unary(b.Reshape(d.Packed(d.s(1)), S(1, h, t, 1)), UnaryFn::kSigmoid);
  return Many({gate, beta});
}

// Attention's ordinary fallback keeps scale/softcap before the original
// additive mask, including finite bias masks. Window/sparse fields only name
// cells already excluded by that mask; the dense formula visits all of them.
Outputs Attention(D& d, const AttnParams& p) {
  if (!d.need(3, 5)) return {};
  auto& b = d.b();
  const auto f32 = [&](TensorId id) {
    return d.t(id).format.encoding == format::Encoding::kF32
               ? id
               : b.Convert(id, format::Encoding::kF32);
  };
  const auto q = f32(d.s(0));
  const auto k = d.Packed(f32(d.s(1)));
  const auto v = f32(d.s(2));
  auto scores = b.MatMul(k, q, ProductParams{.accumulate = p.accumulate});
  float scale = p.scale;
  if (p.softcap != 0.0f) {
    scores = b.Softcap(b.Scale(scores, scale), p.softcap);
    scale = 1.0f;
  }
  const auto mask = d.s(3).valid() ? f32(d.s(3)) : TensorId{};
  const auto probabilities =
      b.SoftMax(scores, mask, d.s(4), SoftMaxParams{.scale = scale, .max_bias = p.max_bias});
  const auto product =
      b.MatMul(b.Cont(b.Transpose(v)), probabilities, ProductParams{.accumulate = p.accumulate});
  return One(b.Cont(b.Permute(product, {0, 2, 1, 3})));
}

bool Composite(Op op) { return HasDecomposition(Primitive(op)); }

std::expected<Graph, VerifyError> ExpandOnce(const Graph& graph, bool composites,
                                             std::vector<TensorId>& map, bool& more) {
  Builder b;
  map.assign(graph.tensor_count(), TensorId{});
  more = false;
  std::vector<TensorId> sources;
  std::vector<TensorDesc> requested;
  std::vector<format::Encoding> encodings;
  for (std::size_t n = 0; n < graph.nodes().size(); ++n) {
    const Node& node = graph.nodes()[n];
    b.SetComponent(node.component);
    if (node.batch == Batch::kPerOwner && node.nout > 0) {
      b.SetOwner(graph.tensor(node.out[0]).segment);
    } else {
      b.SetJoined();
    }
    sources.clear();
    for (const TensorId s : node.sources()) {
      sources.push_back(s.valid() ? map.at(s.v) : TensorId{});
    }
    Outputs outs;
    const auto* traits = Traits(node.key);
    const bool split = (node.key.op == Op::kFused &&
                        (traits == nullptr || traits->reference != ReferencePath::kDirect)) ||
                       (composites && Composite(node.key.op));
    if (split) {
      encodings.clear();
      for (const TensorId o : node.outputs()) {
        encodings.push_back(graph.tensor(o).format.encoding);
      }
      outs = Decompose(b, node.key, node.params, sources, encodings);
    } else {
      requested.clear();
      for (const TensorId o : node.outputs()) {
        requested.push_back(graph.tensor(o));
      }
      if (node.key == Primitive(Op::kView) && sources[0].valid() &&
          !SameViewSource(graph.tensor(node.src[0]), b.tensor(sources[0]))) {
        b.Refuse(GraphError::kFormat,
                 "a view's source changed layout in its expansion: the view would read "
                 "other elements");
      } else {
        outs = b.Emit(node.key, node.params, sources, requested,
                      node.nout > 0 ? graph.name(node.out[0]) : std::string_view());
      }
    }
    if (const auto& err = b.error()) {
      VerifyError e = *err;
      e.node = static_cast<std::uint32_t>(n);
      return std::unexpected(e);
    }
    for (std::size_t i = 0; i < node.nout; ++i) {
      map.at(node.out.at(i).v) = outs[i];
    }
  }
  for (const TensorId o : graph.outputs()) {
    b.Output(map.at(o.v));
  }
  for (const TensorId k : graph.keep()) {
    b.Keep(map.at(k.v));
  }
  auto g = std::move(b).Finish();
  if (g) {
    for (const Node& node : g->nodes()) {
      const auto* t = Traits(node.key);
      more =
          more ||
          (node.key.op == Op::kFused && (t == nullptr || t->reference != ReferencePath::kDirect)) ||
          (composites && Composite(node.key.op));
    }
  }
  return g;
}

Outputs DecomposePrimitiveAttention(D& d, const ParamBytes& params) {
  return Attention(d, Get<AttnParams>(params));
}
Outputs DecomposePrimitiveHcPre(D& d, const ParamBytes& params) {
  return HcPre(d, Get<HcParams>(params));
}
Outputs DecomposePrimitiveHcPost(D& d, const ParamBytes& params) {
  return HcPost(d, Get<HcParams>(params));
}
Outputs DecomposePrimitiveHcMix(D& d, const ParamBytes& params) {
  return HcMix(d, Get<HcParams>(params));
}
Outputs DecomposePrimitiveIndexScore(D& d, const ParamBytes& params) {
  if (!d.check(Get<RoundedIndexScoreParams>(params).query == QueryRounding::kF16,
               GraphError::kParams, "FP4 requires native index scoring"))
    return {};
  return IndexScore(d);
}
Outputs DecomposePrimitiveRoundedIndexScore(D& d, const ParamBytes& params) {
  return RoundedIndexScore(d, Get<RoundedIndexScoreParams>(params));
}
Outputs DecomposePrimitiveVisibleTopK(D& d, const ParamBytes& params) {
  return VisibleTopK(d, Get<TopKParams>(params));
}
Outputs DecomposePrimitiveSelectedMask(D& d, const ParamBytes& params) {
  return SelectedMask(d, Get<SelectedMaskParams>(params));
}
Outputs DecomposePrimitivePool(D& d, const ParamBytes& params) {
  return Pool(d, Get<PoolParams>(params));
}
Outputs DecomposePrimitiveRoute(D& d, const ParamBytes& params) {
  return Route(d, Get<RouteParams>(params));
}
Outputs DecomposePrimitiveExpertReduce(D& d, const ParamBytes& /*params*/) {
  return ExpertReduce(d);
}
Outputs DecomposePrimitiveSsmConv(D& d, const ParamBytes& /*params*/) { return SsmConv(d); }
Outputs DecomposePrimitiveGatedDeltaNet(D& d, const ParamBytes& /*params*/) {
  return GatedDeltaNet(d);
}
Outputs DecomposePrimitiveConv1d(D& d, const ParamBytes& params) {
  return Conv1d(d, Get<Conv1dParams>(params));
}
Outputs DecomposePrimitiveConvTranspose1d(D& d, const ParamBytes& params) {
  return ConvTranspose1d(d, Get<ConvTranspose1dParams>(params));
}
Outputs DecomposePrimitivePad(D& d, const ParamBytes& params) {
  return Pad(d, Get<PadParams>(params));
}

Outputs DecomposeIndexerSparseMask(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  const auto p = Get<IndexerSparseMaskParams>(params);
  const std::size_t expected_srcs = p.select_tail != 0 ? 4 : 3;
  if (!d.need(expected_srcs, expected_srcs)) return {};
  const TensorId best = d.s(0);
  const TensorId gmask = d.s(1);
  const TensorId cm_rows = d.s(2);
  const TensorDesc bd = d.t(best);
  const TensorDesc gmd = d.t(gmask);
  const TensorDesc cmd = d.t(cm_rows);
  const std::uint64_t top_groups = bd.ne(0);
  const std::uint64_t rows = bd.ne(1);
  if (!d.check(bd.format.encoding == format::Encoding::kI32 && top_groups > 0 && rows > 0 &&
                   bd.ne(2) == 1 && bd.ne(3) == 1,
               GraphError::kShape, "I32 best [top_groups, rows]") ||
      !d.check(gmd.format.encoding == format::Encoding::kF16 &&
                   (gmd.ne(0) == p.read_groups || gmd.ne(0) == 1) && gmd.ne(1) == rows &&
                   gmd.ne(2) == 1 && gmd.ne(3) == 1,
               GraphError::kShape, "F16 gmask [read_groups|1, rows]") ||
      !d.check(cmd.format.encoding == format::Encoding::kF16 &&
                   (cmd.ne(0) == p.read || cmd.ne(0) == 1) && cmd.ne(1) == rows && cmd.ne(2) == 1 &&
                   cmd.ne(3) == 1,
               GraphError::kShape, "F16 cm_rows [read|1, rows]")) {
    return {};
  }
  if (p.select_tail != 0) {
    const TensorDesc td = d.t(d.s(3));
    if (!d.check(td.format.encoding == format::Encoding::kI32 && td.ne(0) == p.ratio - 1 &&
                     td.ne(1) == rows && td.ne(2) == 1 && td.ne(3) == 1,
                 GraphError::kShape, "I32 tail_ids [ratio - 1, rows]")) {
      return {};
    }
  }

  const float neg_inf = -std::numeric_limits<float>::infinity();
  const TensorId best3 =
      b.View(best, ShapeOf({top_groups, rows, 1, 1}), {bd.nb[0], bd.nb[1], bd.nb[2], bd.nb[3]}, 0);
  const TensorId zeros = b.Fill(ShapeOf({1, top_groups, rows, 1}), 0.0F, format::Encoding::kF16);
  const TensorId all = b.Fill(ShapeOf({p.read_groups, rows}), neg_inf, format::Encoding::kF16);
  const TensorDesc ad = b.tensor(all);
  const TensorId all4 = b.View(all, ShapeOf({1, p.read_groups, rows, 1}),
                               {ad.nb[0], ad.nb[0], ad.nb[1], ad.nb[2]}, 0);
  const TensorId masked = b.CacheStore(all4, zeros, best3);
  const TensorDesc md = b.tensor(masked);
  const TensorId group_rows = b.View(masked, ShapeOf({p.read_groups, rows, 1, 1}),
                                     {md.nb[0], md.nb[2], md.nb[3], md.nb[3]}, 0);
  const TensorId group_sel = b.Add(group_rows, gmask);

  const TensorId g3 =
      b.Convert(b.Reshape(group_sel, ShapeOf({1, p.read_groups, rows, 1})), format::Encoding::kF32);
  const TensorId rep =
      b.Convert(b.Repeat(g3, ShapeOf({p.ratio, p.read_groups, rows, 1})), format::Encoding::kF16);
  const std::uint64_t exp_cols = std::uint64_t{p.read_groups} * std::uint64_t{p.ratio};
  const TensorId exp2 = b.Reshape(rep, ShapeOf({exp_cols, rows}));

  TensorId tok = exp2;
  if (exp_cols < p.read) {
    tok = b.Concat(exp2,
                   b.Fill(ShapeOf({p.read - exp_cols, rows}), neg_inf, format::Encoding::kF16), 0);
  } else if (exp_cols > p.read) {
    const TensorDesc ed = b.tensor(exp2);
    const format::Shape sh = ShapeOf({p.read, rows});
    tok = b.Cont(b.View(exp2, sh, {ed.nb[0], ed.nb[1], ed.nb[1] * rows, ed.nb[1] * rows}, 0));
  }

  if (p.select_tail != 0) {
    const TensorId padded =
        b.Concat(b.Fill(ShapeOf({1, rows}), neg_inf, format::Encoding::kF16), tok, 0);
    const TensorDesc pd = b.tensor(padded);
    const TensorId pad4 = b.View(padded, ShapeOf({1, 1 + std::uint64_t{p.read}, rows, 1}),
                                 {pd.nb[0], pd.nb[0], pd.nb[1], pd.nb[2]}, 0);
    const TensorId tail_zeros =
        b.Fill(ShapeOf({1, p.ratio - 1, rows, 1}), 0.0F, format::Encoding::kF16);
    const TensorId with_tail = b.CacheStore(pad4, tail_zeros, d.s(3));
    const TensorDesc wt_d = b.tensor(with_tail);
    tok = b.Cont(b.View(with_tail, ShapeOf({p.read, rows, 1, 1}),
                        {wt_d.nb[1], wt_d.nb[2], wt_d.nb[3], wt_d.nb[3]}, wt_d.nb[1]));
  }

  return One(b.Add(tok, cm_rows));
}

Outputs DecomposeMlaKvPrep(D& d, const ParamBytes& params) {
  Builder& b = d.b();
  if (!d.need(5, 3 + (2 * kMlaKvPrepOwnersMax))) {
    return {};
  }
  const auto p = Get<MlaKvPrepParams>(params);
  if (!d.check((d.count() - 3) % 2 == 0, GraphError::kArity,
               "cache and store indices for each owner")) {
    return {};
  }
  const std::size_t owners = (d.count() - 3) / 2;
  const TensorId kva = d.s(0);
  const TensorId kv_a_norm = d.s(1);
  const TensorId positions = d.s(2);
  const TensorDesc kva_t = d.t(kva);
  const TensorDesc norm_t = d.t(kv_a_norm);
  const TensorDesc pos_t = d.t(positions);
  const std::uint64_t kd = std::uint64_t{p.kv_lora_rank} + std::uint64_t{p.qk_rope_dim};
  const std::uint64_t rows = kva_t.ne(1);
  if (!d.check(kva_t.format.encoding == format::Encoding::kF32 && kva_t.ne(0) >= kd && rows > 0 &&
                   kva_t.ne(2) == 1 && kva_t.ne(3) == 1,
               GraphError::kShape, "F32 kva [kv_a_width >= kd, rows]") ||
      !d.check(norm_t.format.encoding == format::Encoding::kF32 && norm_t.ne(0) == p.kv_lora_rank &&
                   norm_t.ne(1) == 1 && norm_t.ne(2) == 1 && norm_t.ne(3) == 1,
               GraphError::kShape, "F32 kv_a_norm [kv_lora_rank]") ||
      !d.check(pos_t.format.encoding == format::Encoding::kI32 && pos_t.ne(0) == rows &&
                   pos_t.ne(1) == 1 && pos_t.ne(2) == 1 && pos_t.ne(3) == 1,
               GraphError::kShape, "I32 positions [rows]")) {
    return {};
  }
  std::uint64_t total_owner_rows = 0;
  const format::Encoding cache_enc = d.t(d.s(3)).format.encoding;
  if (!d.check(cache_enc == format::Encoding::kF16 || cache_enc == format::Encoding::kF8E4M3,
               GraphError::kShape, "F16 or FP8 latent KV cache")) {
    return {};
  }
  const bool is_fp8 = cache_enc == format::Encoding::kF8E4M3;
  if (is_fp8 &&
      !d.check(p.kv_lora_rank % 128 == 0 && p.qk_rope_dim % 8 == 0, GraphError::kShape,
               "FP8 latent KV cache requires kv_lora_rank % 128 == 0 and qk_rope_dim % 8 == 0")) {
    return {};
  }
  const std::uint64_t expected_ne0 =
      is_fp8 ? (((std::uint64_t{p.kv_lora_rank} + (2 * std::uint64_t{p.qk_rope_dim}) +
                  (4 * (std::uint64_t{p.kv_lora_rank} / 128)) + 15) /
                 16) *
                16)
             : kd;
  for (std::size_t o = 0; o < owners; ++o) {
    const TensorDesc cache_t = d.t(d.s(3 + (2 * o)));
    const TensorDesc store_t = d.t(d.s(4 + (2 * o)));
    if (!d.check(cache_t.format.encoding == cache_enc && cache_t.ne(0) == expected_ne0 &&
                     cache_t.ne(2) == 1 && cache_t.ne(3) == 1,
                 GraphError::kShape, "F16/FP8 latent KV cache [cell_elems, cells]") ||
        !d.check((store_t.format.encoding == format::Encoding::kI64 ||
                  store_t.format.encoding == format::Encoding::kI32) &&
                     store_t.ne(0) > 0 && store_t.ne(1) == 1 && store_t.ne(2) == 1 &&
                     store_t.ne(3) == 1,
                 GraphError::kShape, "I64/I32 store indices [seg_rows]")) {
      return {};
    }
    total_owner_rows += store_t.ne(0);
  }
  if (!d.check(total_owner_rows == rows, GraphError::kShape,
               "owner store rows must sum to kva rows")) {
    return {};
  }

  const TensorId kva_packed = d.Packed(kva);
  if (!b.ok()) return {};
  const std::uint64_t el = 4;
  const std::uint64_t kva_stride = kva_t.ne(0) * el;
  const TensorId c_kv = b.Cont(b.View(kva_packed, S(p.kv_lora_rank, rows),
                                      Nb{el, kva_stride, kva_stride * rows, kva_stride * rows}, 0));
  const TensorId c_norm = b.Mul(b.RmsNorm(c_kv, p.eps), kv_a_norm);
  TensorId k_rows{};
  if (p.qk_rope_dim > 0) {
    const TensorId k_r =
        b.Cont(b.View(kva_packed, S(p.qk_rope_dim, 1, rows, 1),
                      Nb{el, std::uint64_t{p.qk_rope_dim} * el, kva_stride, kva_stride * rows},
                      std::uint64_t{p.kv_lora_rank} * el));
    TensorId k_r_rot = k_r;
    if (!p.nope) {
      const RopeParams rp{
          .mode = p.rope_mode,
          .dims = p.qk_rope_dim,
          .offset = 0,
          .original_context = p.original_context,
          .base = p.rope_base,
          .scale = p.rope_scale,
          .ext_factor = p.ext_factor,
          .attn_factor = p.attn_factor,
          .beta_fast = p.beta_fast,
          .beta_slow = p.beta_slow,
      };
      k_r_rot = b.Rope(k_r, positions, {}, rp);
    }
    const TensorId k_r_2d = b.Reshape(k_r_rot, S(p.qk_rope_dim, rows));
    k_rows = b.Concat(c_norm, k_r_2d, 0);
  } else {
    k_rows = c_norm;
  }

  const TensorDesc k_desc = d.t(k_rows);
  std::uint64_t row_offset = 0;
  for (std::size_t o = 0; o < owners; ++o) {
    const TensorId cache = d.s(3 + (2 * o));
    const TensorId store = d.s(4 + (2 * o));
    const std::uint64_t seg_rows = d.t(store).ne(0);
    const TensorId slice =
        b.View(k_rows, S(kd, seg_rows),
               Nb{k_desc.nb[0], k_desc.nb[1], k_desc.nb[1] * seg_rows, k_desc.nb[1] * seg_rows},
               row_offset * k_desc.nb[1]);
    if (is_fp8) {
      const TensorDesc cache_t = d.t(cache);
      const TensorId cache_view = b.View(
          cache, S(kd, cache_t.ne(1)),
          Nb{1, expected_ne0, expected_ne0 * cache_t.ne(1), expected_ne0 * cache_t.ne(1)}, 0);
      b.CacheStore(cache_view, slice, store);
    } else {
      b.CacheStore(cache, slice, store);
    }
    row_offset += seg_rows;
  }
  return One(b.View(kv_a_norm, S(1), Nb{4, 4, 4, 4}, 0));
}

using DecomposeHandler = Outputs (*)(D&, const ParamBytes&);
constexpr DecomposeHandler NoDecomposition = nullptr;
#define LLMP_DISPATCH(op, name, params, required, max, infer, validate, layout, partition, \
                      decomposes, handler, ...)                                            \
  static_assert((DecomposeHandler{handler} != nullptr) == decomposes);
#define LLMP_PRIMITIVE(...) LLMP_DISPATCH(__VA_ARGS__)
#define LLMP_FUSED(...) LLMP_DISPATCH(__VA_ARGS__)
#include "ir/op_traits.inc"
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
#undef LLMP_DISPATCH
#define LLMP_DISPATCH(op, name, params, required, max, infer, validate, layout, partition, \
                      decomposes, handler, ...)                                            \
  handler,
#define LLMP_PRIMITIVE(...) LLMP_DISPATCH(__VA_ARGS__)
#define LLMP_FUSED(...)
constexpr auto kPrimitiveDecompositions = std::to_array<DecomposeHandler>({
#include "ir/op_traits.inc"
});
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
#define LLMP_PRIMITIVE(...)
#define LLMP_FUSED(...) LLMP_DISPATCH(__VA_ARGS__)
constexpr auto kFusedDecompositions = std::to_array<DecomposeHandler>({
#include "ir/op_traits.inc"
});
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
#undef LLMP_DISPATCH
static_assert(kPrimitiveDecompositions.size() == kOpCount);
static_assert(kFusedDecompositions.size() == kFusedKindCount);
DecomposeHandler DecompositionOf(OpKey key) {
  if (!Traits(key)) return nullptr;
  return key.op == Op::kFused ? kFusedDecompositions[static_cast<std::size_t>(key.fused)]
                              : kPrimitiveDecompositions[static_cast<std::size_t>(key.op)];
}

}  // namespace

bool HasDecomposition(OpKey key) { return DecompositionOf(key) != nullptr; }

std::optional<std::size_t> AliasedSource(OpKey key, std::size_t output) {
  const OpTraits* traits = Traits(key);
  if (!traits || output >= traits->aliased_outputs.size() || traits->aliased_outputs[output] < 0)
    return std::nullopt;
  return static_cast<std::size_t>(traits->aliased_outputs[output]);
}

Outputs Decompose(Builder& b, OpKey key, const ParamBytes& params,
                  std::span<const TensorId> sources, std::span<const format::Encoding> encodings) {
  D d(b, sources);
  const auto handler = DecompositionOf(key);
  if (!handler) {
    b.Refuse(GraphError::kParams, std::format("{} has no decomposition", OpKeyName(key)));
    return {};
  }
  Outputs o = handler(d, params);
  if (!b.ok()) {
    return {};
  }
  for (std::size_t i = 0; i < o.n && i < encodings.size(); ++i) {
    if (const auto alias = AliasedSource(key, i);
        alias && *alias < sources.size() && sources[*alias].valid()) {
      continue;
    }
    const format::Encoding have = b.tensor(o.ids.at(i)).format.encoding;
    if (encodings[i] != have && ResultEncoding(encodings[i]) && ResultEncoding(have)) {
      o.ids.at(i) = b.Convert(o.ids.at(i), encodings[i]);
    } else if (encodings[i] == format::Encoding::kMxfp8 && have == format::Encoding::kF32) {
      // An output recorded prepared (graph.h PreparedRows).
      o.ids.at(i) = b.Prepare(o.ids.at(i), format::Encoding::kMxfp8, format::Layout::kScaleAtoms);
    }
  }
  return o;
}

namespace {

std::expected<Graph, VerifyError> ExpandImpl(const Graph& graph, bool composites,
                                             std::vector<TensorId>* map) {
  std::vector<TensorId> total;
  std::vector<TensorId> step;
  bool more = false;
  auto g = ExpandOnce(graph, composites, total, more);
  // A decomposition may emit fused or composite ops (kMoeCombine's expert
  // reduction, kHcNormPost's spread): expand again until none is left, a
  // bounded number of times (the deepest nesting is a few levels).
  constexpr int kMaxPasses = 16;
  for (int pass = 1; g && more; ++pass) {
    if (pass == kMaxPasses) {
      return std::unexpected(VerifyError{
          .error = GraphError::kBounds,
          .node = 0,
          .detail = std::format("fused nodes remain after {} expansion passes", kMaxPasses)});
    }
    auto next = ExpandOnce(*g, composites, step, more);
    if (!next) {
      return next;
    }
    for (TensorId& id : total) {
      id = id.valid() ? step.at(id.v) : id;
    }
    g = std::move(next);
  }
  if (g && map != nullptr) {
    *map = std::move(total);
  }
  return g;
}

}  // namespace

std::expected<Graph, VerifyError> Expand(const Graph& graph, bool composites) {
  return ExpandImpl(graph, composites, nullptr);
}

std::expected<ExpansionResult, VerifyError> ExpandWithMap(const Graph& graph, bool composites) {
  std::vector<TensorId> map;
  auto expanded = ExpandImpl(graph, composites, &map);
  if (!expanded) return std::unexpected(std::move(expanded.error()));
  return ExpansionResult{std::move(*expanded), std::move(map)};
}

}  // namespace llmp::ir
