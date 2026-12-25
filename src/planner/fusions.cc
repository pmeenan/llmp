// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "planner/fusions.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "planner/pattern.h"
#include "planner/select.h"
#include "planner/step_shape.h"

namespace llmp::planner::fusions {
namespace {

using format::Encoding;
using ir::FusedKind;
using ir::NodeId;
using ir::Op;
using ir::TensorId;

constexpr ir::OpKey Prim(Op op) { return ir::Primitive(op); }

bool Is(const MatchContext& c, NodeId n, Op op) { return n.valid() && c.node(n).key == Prim(op); }

// The node making `t`.
NodeId Made(const MatchContext& c, TensorId t) {
  return t.valid() ? c.graph().producer(t) : NodeId{};
}

// The one free reader of `t` (one source of one node, and the step does
// not return or keep `t` itself; a kept view of its root is the match's
// to stand for, Building::Closed).
std::optional<NodeId> Only(const MatchContext& c, TensorId t) {
  if (!t.valid()) {
    return std::nullopt;
  }
  const auto readers = c.readers(t);
  if (readers.size() != 1 || c.kept(t) || c.taken(readers.front())) {
    return std::nullopt;
  }
  return readers.front();
}

// The one free reader of `t` when it is a node of `op`.
std::optional<NodeId> OnlyOf(const MatchContext& c, TensorId t, Op op) {
  const auto r = Only(c, t);
  if (!r || !Is(c, *r, op)) {
    return std::nullopt;
  }
  return r;
}

bool IsLeaf(const MatchContext& c, TensorId t) {
  if (!t.valid()) {
    return false;
  }
  const Op op = c.producer(t).key.op;
  return op == Op::kWeight || op == Op::kState || op == Op::kInput;
}

bool Weight(const MatchContext& c, TensorId t) {
  return t.valid() && c.producer(t).key == Prim(Op::kWeight);
}

// A parameter: a weight, or what a component derives from one alone (a
// convert, scale or unary of it: components/defs.h F32Parameters' F32 norm
// weights, zero-centered norms' (1 + w), A's -exp(A_log)), which a fused
// kernel reads as it reads a weight. Source-encoded checkpoints (D-108)
// carry their norms and A unfolded, so their fast forms see these.
bool Parameter(const MatchContext& c, TensorId t, int depth = 4) {
  if (!t.valid()) return false;
  const ir::Node& p = c.producer(t);
  if (p.key == Prim(Op::kWeight)) return true;
  if (depth == 0 || p.nsrc != 1 ||
      (p.key != Prim(Op::kConvert) && p.key != Prim(Op::kScale) && p.key != Prim(Op::kUnary)))
    return false;
  return Parameter(c, p.src[0], depth - 1);
}

float ScaleOf(const MatchContext& c, NodeId n) { return c.node(n).Params<ir::ScaleParams>().scale; }

ir::UnaryFn FnOf(const MatchContext& c, NodeId n) { return c.node(n).Params<ir::UnaryParams>().fn; }

bool IsUnary(const MatchContext& c, NodeId n, ir::UnaryFn fn) {
  return Is(c, n, Op::kUnary) && FnOf(c, n) == fn;
}

// A tensor description as a candidate query takes it.
ir::TensorDesc Desc(const format::TensorFormat& f) {
  ir::TensorDesc d;
  d.format = f;
  d.nb = ir::NaturalStrides(f);
  return d;
}

ir::TensorDesc DenseDesc(Encoding e, std::initializer_list<std::uint64_t> ne) {
  return Desc(ir::Dense(e, ir::ShapeOf(ne)));
}

// Whether the selection has a candidate for a node of `key`.
bool Has(const MatchContext& c, ir::OpKey key, std::span<const ir::TensorDesc* const> sources,
         std::span<const ir::TensorDesc* const> outputs, const ir::ParamBytes& params,
         bool state_span = false) {
  return c.view().HasCandidate(key, sources, outputs, params, state_span);
}

// The sources' descriptions (absent ones null). A node/query has at most
// kMaxSources entries, so keep this transient on the matcher stack.
struct DescPointers {
  std::array<const ir::TensorDesc*, ir::kMaxSources> values{};
  std::size_t size = 0;
  const ir::TensorDesc*& operator[](std::size_t index) { return values.at(index); }
  operator std::span<const ir::TensorDesc* const>() const { return {values.data(), size}; }
};

DescPointers Descs(const MatchContext& c, std::span<const TensorId> ids) {
  DescPointers out;
  if (ids.size() > out.values.size()) return out;
  out.size = ids.size();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const TensorId t = ids[i];
    out.values[i] = t.valid() ? &c.tensor(t) : nullptr;
  }
  return out;
}

// The builder's context for a node made in another's place: its component
// and owner.
void ContextOf(RewriteContext& c, const ir::Node& node) {
  ir::Builder& b = c.builder();
  b.SetComponent(node.component);
  if (node.batch == ir::Batch::kPerOwner && node.nout > 0) {
    b.SetOwner(c.original().tensor(node.out[0]).segment);
  } else {
    b.SetJoined();
  }
}

// What a match emits at its nodes' places: `at[i]` the emission of match
// node i (or -1), each `emit`'s.
struct Emissions final : MatchDetail {
  std::vector<int> at;
  std::function<void(RewriteContext&, int)> emit;
};

// A match under construction: its nodes, and where it emits.
class Building {
 public:
  explicit Building(const MatchContext& c) : c_(c) {}
  // Adds `n` (a node no match took); false if it cannot.
  bool Add(NodeId n) {
    if (!n.valid() || c_.taken(n)) {
      return false;
    }
    if (!std::ranges::contains(nodes_, n)) {
      nodes_.push_back(n);
    }
    return true;
  }
  bool Add(std::initializer_list<NodeId> ns) {
    return std::ranges::all_of(ns, [&](NodeId n) { return Add(n); });
  }
  bool Has(NodeId n) const { return std::ranges::contains(nodes_, n); }
  // Pulls the leaves among `sources` made after `place` into the match
  // (the replacement made at `place` reads them): each a leaf whose every
  // reader is a node of the match.
  bool Pull(NodeId place, std::span<const TensorId> sources) {
    for (const TensorId t : sources) {
      if (!t.valid() || !IsLeaf(c_, t)) {
        continue;
      }
      const NodeId leaf = Made(c_, t);
      if (leaf < place) {
        continue;
      }
      for (const NodeId r : c_.readers(t)) {
        if (!Has(r)) {
          return false;
        }
      }
      if (!Add(leaf)) {
        return false;
      }
      pulled_.push_back(leaf);
    }
    return true;
  }
  // HC parameter conversions can follow the fusion point. Pull only
  // parameter chains and emit dependencies before their consumers.
  bool PullParameters(NodeId place, std::span<const TensorId> sources) {
    for (const TensorId t : sources) {
      if (!t.valid()) continue;
      const NodeId id = Made(c_, t);
      if (id < place || Has(id)) continue;
      if (!Parameter(c_, t) || !Add(id)) return false;
      if (!PullParameters(place, c_.node(id).sources())) return false;
      pulled_.push_back(id);
    }
    return true;
  }
  std::vector<NodeId> TakePulled() { return std::move(pulled_); }
  // Whether every reader of every output of the match's nodes but `outs`
  // is a node of the match, and none is the step's (or the root of what the
  // step keeps, but through one of `outs`: a verify's save of a view of a
  // result the match gives).
  bool Closed(std::span<const TensorId> outs) const {
    for (const NodeId n : nodes_) {
      for (const TensorId o : c_.node(n).outputs()) {
        if (std::ranges::contains(outs, o)) {
          continue;
        }
        if (Escapes(o, outs)) {
          return false;
        }
        for (const NodeId r : c_.readers(o)) {
          if (!Has(r)) {
            return false;
          }
        }
      }
    }
    return true;
  }
  // Whether the step returns or keeps `o`, or a view of it (a root's) not
  // made from one of `outs`.
  bool Escapes(TensorId o, std::span<const TensorId> outs) const {
    if (c_.kept(o)) {
      return true;
    }
    if (c_.tensor(o).is_view() || !c_.external(o)) {
      return false;
    }
    const ir::Graph& g = c_.graph();
    for (const auto list : {g.outputs(), g.keep()}) {
      for (const TensorId k : list) {
        if (g.root(k) != o) continue;
        bool through = false;
        for (TensorId t = k; t.valid() && !through;) {
          through = std::ranges::contains(outs, t);
          const ir::Node& p = c_.producer(t);
          if (!c_.tensor(t).is_view() || p.nsrc == 0) break;
          t = p.src[0];
        }
        if (!through) return true;
      }
    }
    return false;
  }
  // The match: `emit` at the places `places` give (node, emission).
  template <class Emit>
  std::optional<Match> Finish(std::initializer_list<std::pair<NodeId, int>> places, Emit&& emit,
                              std::span<const TensorId> sources = {}) {
    return Finish(std::span<const std::pair<NodeId, int>>(places.begin(), places.size()),
                  std::forward<Emit>(emit), sources);
  }
  template <class Emit>
  std::optional<Match> Finish(std::initializer_list<std::pair<NodeId, int>> places, Emit&& emit,
                              std::initializer_list<TensorId> sources) {
    return Finish(std::span<const std::pair<NodeId, int>>(places.begin(), places.size()),
                  std::forward<Emit>(emit),
                  std::span<const TensorId>(sources.begin(), sources.size()));
  }
  template <class Emit>
  std::optional<Match> Finish(std::span<const std::pair<NodeId, int>> places, Emit&& emit,
                              std::initializer_list<TensorId> sources) {
    return Finish(places, std::forward<Emit>(emit),
                  std::span<const TensorId>(sources.begin(), sources.size()));
  }
  template <class Emit>
  std::optional<Match> Finish(std::span<const std::pair<NodeId, int>> places, Emit&& emit,
                              std::span<const TensorId> sources = {}, bool allow_bf16_seal = false,
                              bool in_place = false, bool allow_mxfp8_seal = false) {
    // These compound substitutions have no transfer proof for an already
    // constrained product recipe. Keep its explicit preparation/product chain;
    // neither another fusion nor a different decomposition may erase the seal.
    // Callers that preserve an existing kBf16F32 or kMxfp8F32 seal verbatim opt
    // in via `allow_bf16_seal` / `allow_mxfp8_seal`.
    for (const auto id : nodes_) {
      const auto& node = c_.node(id);
      if (node.key.op == Op::kMatMul || node.key.op == Op::kMatMulId ||
          node.key == ir::Fused(FusedKind::kGroupedMatMul)) {
        const auto arith = node.Params<ir::ProductParams>().arithmetic;
        const bool preserved = (allow_bf16_seal && arith == ir::ProductArithmetic::kBf16F32) ||
                               (allow_mxfp8_seal && arith == ir::ProductArithmetic::kMxfp8F32);
        if (arith != ir::ProductArithmetic::kImplementation && !preserved) return std::nullopt;
      }
    }
    std::ranges::sort(nodes_);
    // These patterns emit at several places and bypass the primitive
    // patterns' order check. Conservatively reject an intervening access
    // that could change a cached read or observe a moved write, unless every
    // matched node is rewritten strictly in place (no reordering).
    if (!in_place) {
      const ir::Graph& g = c_.graph();
      std::set<TensorId> reads;
      std::set<TensorId> writes;
      const auto written = [&](const ir::Node& n, auto&& f) { ir::ForEachWrite(g, n, f); };
      for (const NodeId id : nodes_) {
        const ir::Node& n = g.node(id);
        for (const TensorId s : n.sources()) {
          if (s.valid()) reads.insert(g.root(s));
        }
        written(n, [&](TensorId t) { writes.insert(t); });
      }
      for (std::uint32_t k = nodes_.front().v + 1; k < nodes_.back().v; ++k) {
        if (Has(NodeId{k})) continue;
        const ir::Node& n = g.node(NodeId{k});
        bool hazard = false;
        written(n, [&](TensorId t) { hazard = hazard || reads.contains(t) || writes.contains(t); });
        for (const TensorId s : n.sources()) {
          hazard = hazard || (s.valid() && writes.contains(g.root(s)));
        }
        if (hazard) return std::nullopt;
      }
    }
    auto detail = std::make_shared<Emissions>();
    detail->at.assign(nodes_.size(), -1);
    for (const auto& [node, id] : places) {
      const auto at = std::ranges::find(nodes_, node);
      detail->at.at(static_cast<std::size_t>(at - nodes_.begin())) = id;
    }
    static_assert(!std::is_lvalue_reference_v<Emit>, "Finish consumes its callable");
    detail->emit = std::forward<Emit>(emit);
    std::vector<TensorId> owned_sources(sources.begin(), sources.end());
    return Match{.nodes = std::move(nodes_),
                 .sources = std::move(owned_sources),
                 .detail = std::move(detail)};
  }

 private:
  const MatchContext& c_;
  std::vector<NodeId> nodes_;
  std::vector<NodeId> pulled_;
};

// Copies the pulled leaves (Building::Pull) at the current place.
void PullLeaves(RewriteContext& c, std::span<const NodeId> pulled) {
  for (const NodeId n : pulled) {
    const ir::Node& leaf = c.original().node(n);
    if (!c.Map(leaf.out[0]).valid()) {
      c.Copy(leaf);
    }
  }
}

// Whether no node strictly between `from` and `to` (outside the match)
// writes or reads `root`'s bytes: a store moved from `from` to `to`.
bool Undisturbed(const MatchContext& c, const Building& m, NodeId from, NodeId to, TensorId root) {
  const ir::Graph& g = c.graph();
  for (std::uint32_t k = from.v + 1; k < to.v; ++k) {
    const NodeId id{k};
    if (m.Has(id)) {
      continue;
    }
    const ir::Node& n = g.node(id);
    // A read of it; every write in place reads its target too.
    for (const TensorId s : n.sources()) {
      if (s.valid() && g.root(s) == root) {
        return false;
      }
    }
    bool written = false;
    ir::ForEachWrite(g, n, [&](TensorId r) { written = written || r == root; });
    if (written) return false;
  }
  return true;
}

// Whether caching a read at `from` is safe until `to`. Pure views do
// not write; stores and fused in-place outputs do.
bool Unwritten(const ir::Graph& g, NodeId from, NodeId to, TensorId tensor) {
  const TensorId root = g.root(tensor);
  for (std::uint32_t k = from.v + 1; k < to.v; ++k) {
    bool written = false;
    ir::ForEachWrite(g, g.node(NodeId{k}), [&](TensorId r) { written = written || r == root; });
    if (written) return false;
  }
  return true;
}

bool Unwritten(const MatchContext& c, NodeId from, NodeId to, TensorId tensor) {
  return Unwritten(c.graph(), from, to, tensor);
}

// ------------------------------------------------------- hyper-connections

// hc.combine's nodes (components/hc.cc CombineEmit): the block's rows
// repeated into every stream, its logits' weights 2 · sigmoid(logits /
// hc), the add onto the streams.
struct Combine {
  NodeId ro, rp, sc1, sg, sc2, rw, mu, add;
  TensorId streams;  // the streams before it
  TensorId out;      // the block's output [W, T]
  TensorId logits;   // [hc, T]
  std::uint64_t hc = 0;
};

std::optional<Combine> CombineAt(const MatchContext& c, NodeId add) {
  if (!Is(c, add, Op::kAdd) || c.taken(add)) {
    return std::nullopt;
  }
  const ir::Node& a = c.node(add);
  Combine m{};
  m.add = add;
  m.streams = a.src[0];
  m.mu = Made(c, a.src[1]);
  if (!Is(c, m.mu, Op::kMul) || Only(c, a.src[1]) != add) {
    return std::nullopt;
  }
  const ir::Node& mu = c.node(m.mu);
  m.rp = Made(c, mu.src[0]);
  m.rw = Made(c, mu.src[1]);
  if (!Is(c, m.rp, Op::kRepeat) || !Is(c, m.rw, Op::kReshape) || Only(c, mu.src[0]) != m.mu ||
      Only(c, mu.src[1]) != m.mu) {
    return std::nullopt;
  }
  m.ro = Made(c, c.node(m.rp).src[0]);
  if (!Is(c, m.ro, Op::kReshape) || Only(c, c.node(m.rp).src[0]) != m.rp) {
    return std::nullopt;
  }
  m.out = c.node(m.ro).src[0];
  m.sc2 = Made(c, c.node(m.rw).src[0]);
  if (!Is(c, m.sc2, Op::kScale) || ScaleOf(c, m.sc2) != 2.0F ||
      c.node(m.sc2).Params<ir::ScaleParams>().bias != 0.0F ||
      Only(c, c.node(m.rw).src[0]) != m.rw) {
    return std::nullopt;
  }
  m.sg = Made(c, c.node(m.sc2).src[0]);
  if (!IsUnary(c, m.sg, ir::UnaryFn::kSigmoid) || Only(c, c.node(m.sc2).src[0]) != m.sc2) {
    return std::nullopt;
  }
  m.sc1 = Made(c, c.node(m.sg).src[0]);
  if (!Is(c, m.sc1, Op::kScale) || Only(c, c.node(m.sg).src[0]) != m.sg) {
    return std::nullopt;
  }
  m.logits = c.node(m.sc1).src[0];
  const ir::TensorDesc& sd = c.tensor(m.streams);
  const ir::TensorDesc& od = c.tensor(m.out);
  const ir::TensorDesc& ld = c.tensor(m.logits);
  m.hc = sd.ne(1);
  if (Only(c, m.logits) != m.sc1 || sd.format.encoding != Encoding::kF32 || m.hc < 2 ||
      od.ne(0) != sd.ne(0) || od.ne(1) != sd.ne(2) || ld.ne(0) != m.hc || ld.ne(1) != sd.ne(2) ||
      ScaleOf(c, m.sc1) != 1.0F / static_cast<float>(m.hc) ||
      c.node(m.sc1).Params<ir::ScaleParams>().bias != 0.0F) {
    return std::nullopt;
  }
  for (const NodeId n : {m.ro, m.rp, m.sc1, m.sg, m.sc2, m.rw, m.mu}) {
    if (c.taken(n)) {
      return std::nullopt;
    }
  }
  return m;
}

// hc.mix's nodes (components/hc.cc MixEmit): each stream's norm and its
// weight (xn), the low-rank gate, the gated streams' fold.
struct Mix {
  NodeId norm, r1, m1;       // xn
  NodeId d, s1, u1, p;       // the products
  NodeId u2, g, r2, s2;      // the fold's sigmoid, product, reshape and scale
  std::vector<NodeId> fold;  // its views, cont and adds
  NodeId inject{};           // the next combine's product of xn, if any
  TensorId x, w_norm, w_down, w_up, w_inject;
  std::uint64_t width = 0, hc = 0, rows = 0;
  float eps = 0;
};

std::optional<Mix> MixAt(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kRmsNorm) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& n = c.node(anchor);
  Mix m{};
  m.norm = anchor;
  m.x = n.src[0];
  m.eps = n.Params<ir::NormParams>().eps;
  const ir::TensorDesc& xd = c.tensor(m.x);
  m.width = xd.ne(0);
  m.hc = xd.ne(1);
  m.rows = xd.ne(2);
  if (xd.format.encoding != Encoding::kF32 || m.hc < 2 || xd.ne(3) != 1) {
    return std::nullopt;
  }
  const std::uint64_t hw = m.width * m.hc;
  const auto r1 = OnlyOf(c, n.out[0], Op::kReshape);
  if (!r1 || c.tensor(c.node(*r1).out[0]).ne(0) != hw) {
    return std::nullopt;
  }
  m.r1 = *r1;
  const auto m1 = OnlyOf(c, c.node(*r1).out[0], Op::kMul);
  if (!m1 || c.node(*m1).src[0] != c.node(*r1).out[0] || !Parameter(c, c.node(*m1).src[1])) {
    return std::nullopt;
  }
  m.m1 = *m1;
  m.w_norm = c.node(*m1).src[1];
  const TensorId xn = c.node(*m1).out[0];
  if (c.external(xn)) {
    return std::nullopt;
  }
  // Its readers: the down product, the fold's product, and perhaps the
  // next combine's inject product.
  for (const NodeId r : c.readers(xn)) {
    if (c.taken(r)) {
      return std::nullopt;
    }
    const ir::Node& reader_node = c.node(r);
    if (reader_node.key == Prim(Op::kMul) && reader_node.src[0] == xn) {
      m.g = r;
      continue;
    }
    if (reader_node.key != Prim(Op::kMatMul) || reader_node.src[1] != xn ||
        !Parameter(c, reader_node.src[0])) {
      return std::nullopt;
    }
    const auto s = OnlyOf(c, reader_node.out[0], Op::kScale);
    if (s) {
      const auto u = Only(c, c.node(*s).out[0]);
      if (u && IsUnary(c, *u, ir::UnaryFn::kSilu) && !m.d.valid()) {
        m.d = r;
        m.s1 = *s;
        m.u1 = *u;
        continue;
      }
    }
    // The inject product's kScale reader may already be taken by a subsequent
    // hc_prep (which absorbs this block's hc_combine) when this mix is matched
    // later by hc_mix; neither hc_prep nor hc_mix consumes that kScale.
    const auto inj_readers = c.readers(reader_node.out[0]);
    if (!m.inject.valid() && c.tensor(reader_node.out[0]).ne(0) == m.hc &&
        !c.kept(reader_node.out[0]) && inj_readers.size() == 1 &&
        Is(c, inj_readers.front(), Op::kScale)) {
      m.inject = r;
    } else {
      return std::nullopt;
    }
  }
  if (!m.d.valid() || !m.g.valid()) {
    return std::nullopt;
  }
  m.w_down = c.node(m.d).src[0];
  const auto p = OnlyOf(c, c.node(m.u1).out[0], Op::kMatMul);
  if (!p || c.node(*p).src[1] != c.node(m.u1).out[0] || !Parameter(c, c.node(*p).src[0])) {
    return std::nullopt;
  }
  m.p = *p;
  m.w_up = c.node(*p).src[0];
  const auto u2 = Only(c, c.node(*p).out[0]);
  if (!u2 || !IsUnary(c, *u2, ir::UnaryFn::kSigmoid) || Only(c, c.node(*u2).out[0]) != m.g ||
      c.node(m.g).src[1] != c.node(*u2).out[0]) {
    return std::nullopt;
  }
  m.u2 = *u2;
  const auto r2 = OnlyOf(c, c.node(m.g).out[0], Op::kReshape);
  if (!r2) {
    return std::nullopt;
  }
  m.r2 = *r2;
  const ir::TensorDesc& shaped = c.tensor(c.node(*r2).out[0]);
  if (shaped.shape().ne != ir::ShapeOf({m.width, m.hc, m.rows}).ne) {
    return std::nullopt;
  }
  // The fold: a view a stream, the first made packed, the others added in
  // order, then the scale.
  const TensorId gated = c.node(*r2).out[0];
  if (c.external(gated)) {
    return std::nullopt;
  }
  const auto gated_readers = c.readers(gated);
  std::vector<NodeId> views;
  for (const NodeId r : gated_readers) {
    if (!Is(c, r, Op::kView) || c.taken(r)) {
      return std::nullopt;
    }
    views.push_back(r);
  }
  if (views.size() != m.hc) {
    return std::nullopt;
  }
  std::ranges::sort(views);
  for (std::size_t h = 0; h < views.size(); ++h) {
    const ir::TensorDesc& vd = c.tensor(c.node(views[h]).out[0]);
    if (vd.shape().ne != ir::ShapeOf({m.width, m.rows}).ne ||
        vd.view_offset != shaped.view_offset + (h * shaped.nb[1]) || vd.nb[0] != shaped.nb[0] ||
        vd.nb[1] != shaped.nb[2]) {
      return std::nullopt;
    }
  }
  const auto c0 = OnlyOf(c, c.node(views[0]).out[0], Op::kCont);
  if (!c0) {
    return std::nullopt;
  }
  m.fold = views;
  m.fold.push_back(*c0);
  TensorId acc = c.node(*c0).out[0];
  for (std::size_t k = 1; k < views.size(); ++k) {
    const auto add = OnlyOf(c, acc, Op::kAdd);
    if (!add || c.node(*add).src[1] != c.node(views[k]).out[0] ||
        Only(c, c.node(views[k]).out[0]) != *add) {
      return std::nullopt;
    }
    m.fold.push_back(*add);
    acc = c.node(*add).out[0];
  }
  const auto s2 = OnlyOf(c, acc, Op::kScale);
  if (!s2) {
    return std::nullopt;
  }
  m.s2 = *s2;
  const auto fold_scale = c.node(*s2).Params<ir::ScaleParams>();
  if (fold_scale.scale != 1.0F / static_cast<float>(m.hc) || fold_scale.bias != 0.0F) {
    return std::nullopt;
  }
  if (m.inject.valid()) {
    m.w_inject = c.node(m.inject).src[0];
  }
  return m;
}

// Whether the mixed stream feeds a router (a product whose only reader is
// routing): an FFN's mix.
bool FeedsRouter(const MatchContext& c, TensorId mixed) {
  for (const NodeId r : c.readers(mixed)) {
    if (!Is(c, r, Op::kMatMul)) {
      continue;
    }
    for (const NodeId q : c.readers(c.node(r).out[0])) {
      if (Is(c, q, Op::kRoute)) {
        return true;
      }
    }
  }
  return false;
}

// Whether any reader of `mixed` consumes MXFP8-prepared rows (either an
// explicit Prepare to MXFP8, or a product whose weight is MXFP8, which
// mxfp8_inputs / routed MXFP8 rewrites will prepare in round 1).
bool NeedsPreparedFold(const MatchContext& c, TensorId mixed) {
  for (const NodeId r : c.readers(mixed)) {
    const ir::Node& q = c.node(r);
    if (q.key == Prim(Op::kPrepare) && q.src[0] == mixed &&
        ir::PreparedRows(c.tensor(q.out[0]).format)) {
      return true;
    }
    if ((q.key == Prim(Op::kMatMul) || q.key == Prim(Op::kMatMulId)) && q.src[1] == mixed &&
        c.tensor(q.src[0]).format.encoding == Encoding::kMxfp8) {
      return true;
    }
    if ((q.key == ir::Fused(FusedKind::kMatMulGlu) ||
         q.key == ir::Fused(FusedKind::kMatMulIdGlu)) &&
        q.src[2] == mixed &&
        (c.tensor(q.src[0]).format.encoding == Encoding::kMxfp8 ||
         c.tensor(q.src[1]).format.encoding == Encoding::kMxfp8)) {
      return true;
    }
  }
  return false;
}

// Whether the mixed stream feeds a router, an explicit F16 convert (for F16
// corridor models like EXL3), or any downstream product whose authenticated
// incumbent arithmetic is BF16-input F32-accumulate.
bool NeedsRoundedFold(const MatchContext& c, TensorId mixed, Encoding corridor) {
  if (corridor == Encoding::kF16) {
    for (const NodeId r : c.readers(mixed)) {
      const ir::Node& q = c.node(r);
      if (q.key == Prim(Op::kConvert) && q.src[0] == mixed &&
          c.tensor(q.out[0]).format.encoding == Encoding::kF16) {
        return true;
      }
      if (q.key == Prim(Op::kMatMul) && q.src[1] == mixed) {
        const Encoding w_enc = c.tensor(q.src[0]).format.encoding;
        if (w_enc == Encoding::kExl3Trellis) {
          return true;
        }
      }
      if (q.key == ir::Fused(FusedKind::kMatMulGlu) && q.src[2] == mixed &&
          c.tensor(q.src[0]).format.encoding == Encoding::kExl3Trellis) {
        return true;
      }
    }
    return false;
  }
  if (FeedsRouter(c, mixed)) return true;
  for (const NodeId r : c.readers(mixed)) {
    const ir::Node& q = c.node(r);
    if (c.external(q.out[0])) continue;
    const bool eligible = (q.key == Prim(Op::kMatMul) && q.src[1] == mixed) ||
                          ((q.key == ir::Fused(FusedKind::kMatMulGlu) ||
                            q.key == ir::Fused(FusedKind::kMatMulIdGlu)) &&
                           q.src[2] == mixed);
    if (eligible && c.view().IncumbentArithmetic(c.graph(), q) == ir::ProductArithmetic::kBf16F32) {
      return true;
    }
  }
  return false;
}

}  // namespace

// hc_prep: a mix as the fast form's kernels run it (llmp.hc.prep, the BF16
// products, llmp.hc.lo, llmp.hc.mix_bf16): the streams normed in BF16, with
// the combine before it (when the mix reads its add) and the next combine's
// logits (its inject product); everything made at xn's place.
std::optional<Match> HcPrepMatch(const MatchContext& c, NodeId anchor) {
  auto mix = MixAt(c, anchor);
  if (!mix) {
    return std::nullopt;
  }
  const Mix& m = *mix;
  if (c.node(m.s1).Params<ir::ScaleParams>().bias != 0.0F) return std::nullopt;
  Building b(c);
  std::optional<Combine> combine;
  if (const NodeId e = Made(c, m.x); Is(c, e, Op::kAdd)) {
    combine = CombineAt(c, e);
  }
  TensorId x = m.x;
  if (combine) {
    // Its streams read nowhere before the replacement's place.
    for (const NodeId r : c.readers(m.x)) {
      if (r != m.norm && r < m.m1) {
        return std::nullopt;
      }
    }
    if (!b.Add({combine->ro, combine->rp, combine->sc1, combine->sg, combine->sc2, combine->rw,
                combine->mu, combine->add})) {
      return std::nullopt;
    }
    x = combine->streams;
  }
  if (!b.Add({m.norm, m.r1, m.m1, m.d, m.s1, m.u1, m.p, m.u2, m.g, m.r2, m.s2})) {
    return std::nullopt;
  }
  for (const NodeId f : m.fold) {
    if (!b.Add(f)) {
      return std::nullopt;
    }
  }
  if (m.inject.valid() && !b.Add(m.inject)) {
    return std::nullopt;
  }
  const std::array<TensorId, 4> leaves = {m.w_norm, m.w_down, m.w_up, m.w_inject};
  if (!b.PullParameters(m.m1, leaves)) {
    return std::nullopt;
  }
  const TensorId mixed = c.node(m.s2).out[0];
  std::array<TensorId, 3> outs{mixed, {}, {}};
  std::size_t out_count = 1;
  if (combine) outs[out_count++] = c.node(combine->add).out[0];
  if (m.inject.valid()) outs[out_count++] = c.node(m.inject).out[0];
  if (!b.Closed(std::span(outs).first(out_count))) {
    return std::nullopt;
  }
  // The candidates: the prep, the products over BF16, the low-rank
  // activation, the fold (prepared, and rounded for a router, past the
  // vector products' rows where its implementation takes them).
  const std::uint64_t hw = m.width * m.hc;
  const std::uint64_t rank = c.tensor(m.w_down).ne(1);
  const ir::HcNormPostParams prep_params{.eps = m.eps, .streams = static_cast<std::uint32_t>(m.hc)};
  const std::array<TensorId, 5> prep_src = {x, m.w_norm, m.w_inject,
                                            combine ? combine->out : TensorId{},
                                            combine ? combine->logits : TensorId{}};
  const Encoding corridor = (c.tensor(m.w_down).format.encoding == Encoding::kF16 &&
                             c.tensor(m.w_up).format.encoding == Encoding::kF16)
                                ? Encoding::kF16
                                : Encoding::kBF16;
  const ir::TensorDesc xn_d = DenseDesc(corridor, {hw, m.rows});
  const ir::TensorDesc logits_d = DenseDesc(Encoding::kF32, {m.hc, m.rows});
  const ir::TensorDesc streams_d = DenseDesc(Encoding::kF32, {m.width, m.hc, m.rows});
  std::array<const ir::TensorDesc*, 3> prep_out{&xn_d, nullptr, nullptr};
  std::size_t prep_out_count = 1;
  if (m.inject.valid()) prep_out[prep_out_count++] = &logits_d;
  if (combine) prep_out[prep_out_count++] = &streams_d;
  if (!Has(c, ir::Fused(FusedKind::kHcPrep), Descs(c, prep_src),
           std::span(prep_out).first(prep_out_count), ir::ToBytes(prep_params))) {
    return std::nullopt;
  }
  // A wave with one selected output per owner must retain a valid final
  // product pair. Check the companion implementation's actual per-row domain
  // before replacing any HC corridor in that wave; unsupported pairs keep the
  // original F32 primitive graph. No backend geometry lives in the matcher.
  if (c.shape() && c.shape()->segments.size() > 1 &&
      !Disabled(c.view().policy(), "owner_row_invariant") &&
      std::ranges::all_of(c.shape()->segments,
                          [](const auto& segment) { return segment.outputs == 1; })) {
    const auto columns = c.shape()->segments.size();
    const auto input = DenseDesc(corridor, {hw, columns});
    const auto low = DenseDesc(Encoding::kF32, {rank, columns});
    const auto activated = DenseDesc(corridor, {rank, columns});
    const auto high = DenseDesc(corridor, {hw, columns});
    const std::array down_sources{&c.tensor(m.w_down), &input};
    const std::array up_sources{&c.tensor(m.w_up), &activated};
    const std::array down_outputs{&low};
    const std::array up_outputs{&high};
    const std::array down_bindings{BindingOf(c.graph(), m.w_down), execution::OperandBinding{}};
    const std::array up_bindings{BindingOf(c.graph(), m.w_up), execution::OperandBinding{}};
    if (!c.view().HasRowInvariantCandidate(Prim(Op::kMatMul), down_sources, down_outputs,
                                           c.node(m.d).params, down_bindings) ||
        !c.view().HasRowInvariantCandidate(Prim(Op::kMatMul), up_sources, up_outputs,
                                           c.node(m.p).params, up_bindings))
      return std::nullopt;
  }
  const ir::TensorDesc lo_d = DenseDesc(Encoding::kF32, {rank, m.rows});
  const ir::TensorDesc lo_b = DenseDesc(corridor, {rank, m.rows});
  const ir::TensorDesc gate_d = DenseDesc(corridor, {hw, m.rows});
  {
    const std::array<const ir::TensorDesc*, 2> s = {&c.tensor(m.w_down), &xn_d};
    const std::array<const ir::TensorDesc*, 1> o = {&lo_d};
    if (!Has(c, Prim(Op::kMatMul), s, o, c.node(m.d).params)) return std::nullopt;
  }
  const ir::ScaledUnaryParams lo_params{.scale = ScaleOf(c, m.s1), .fn = ir::UnaryFn::kSilu};
  {
    const std::array<const ir::TensorDesc*, 1> s = {&lo_d};
    const std::array<const ir::TensorDesc*, 1> o = {&lo_b};
    if (!Has(c, ir::Fused(FusedKind::kScaledUnary), s, o, ir::ToBytes(lo_params))) {
      return std::nullopt;
    }
  }
  {
    const std::array<const ir::TensorDesc*, 2> s = {&c.tensor(m.w_up), &lo_b};
    const std::array<const ir::TensorDesc*, 1> o = {&gate_d};
    if (!Has(c, Prim(Op::kMatMul), s, o, c.node(m.p).params)) return std::nullopt;
  }
  const ir::TensorDesc mixed_d = DenseDesc(Encoding::kF32, {m.width, m.rows});
  const ir::TensorDesc rows_d = Desc(format::TensorFormat{.encoding = Encoding::kMxfp8,
                                                          .layout = format::Layout::kScaleAtoms,
                                                          .shape = ir::ShapeOf({m.width, m.rows})});
  const ir::TensorDesc rounded_d = DenseDesc(corridor, {m.width, m.rows});
  ir::HcFoldParams fold{.streams = static_cast<std::uint32_t>(m.hc)};
  const std::array<const ir::TensorDesc*, 2> fold_src = {&xn_d, &gate_d};
  const auto fold_ok = [&](const ir::HcFoldParams& p) {
    std::array<const ir::TensorDesc*, 3> o{&mixed_d, nullptr, nullptr};
    std::size_t count = 1;
    if (p.prepared) o[count++] = &rows_d;
    if (p.rounded) o[count++] = &rounded_d;
    return Has(c, ir::Fused(FusedKind::kHcFold), fold_src, std::span(o).first(count),
               ir::ToBytes(p));
  };
  // A block's mix (not the head's, which reads the output rows' streams
  // gathered) gives its rows prepared where the fold's implementation takes
  // them, as the fast form's llmp.hc.mix_bf16 does whatever reads them, and
  // rounded for a router.
  const NodeId gathered =
      Is(c, Made(c, m.x), Op::kReshape) ? Made(c, c.node(Made(c, m.x)).src[0]) : NodeId{};
  if (!Is(c, gathered, Op::kGetRows)) {
    ir::HcFoldParams wide = fold;
    wide.prepared = NeedsPreparedFold(c, mixed);
    wide.rounded = NeedsRoundedFold(c, mixed, corridor);
    if ((wide.prepared || wide.rounded) && fold_ok(wide)) {
      fold = wide;
    }
  }
  if (!fold_ok(fold)) {
    return std::nullopt;
  }
  Mix mm = std::move(*mix);
  const NodeId m1 = mm.m1;
  const std::optional<Combine> cm = combine;
  auto pulled = b.TakePulled();
  auto emit = [mm = std::move(mm), cm, pulled = std::move(pulled), prep_params, lo_params, fold, x,
               corridor](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    PullLeaves(r, pulled);
    ContextOf(r, g.node(mm.m1));
    ir::Builder& b = r.builder();
    const std::array<TensorId, 5> src = {r.Map(x), r.Map(mm.w_norm), r.Map(mm.w_inject),
                                         cm ? r.Map(cm->out) : TensorId{},
                                         cm ? r.Map(cm->logits) : TensorId{}};
    const std::array<Encoding, 3> enc = {corridor, Encoding::kF32, Encoding::kF32};
    const ir::Outputs outs = b.Fused(FusedKind::kHcPrep, src, prep_params, enc);
    const TensorId xn = outs[0];
    std::size_t k = 1;
    if (mm.inject.valid()) r.Set(g.node(mm.inject).out[0], outs[k++]);
    if (cm) r.Set(g.node(cm->add).out[0], outs[k++]);
    ContextOf(r, g.node(mm.d));
    const TensorId lo = b.MatMul(r.Map(mm.w_down), xn, g.node(mm.d).Params<ir::ProductParams>());
    const std::array<Encoding, 1> half_enc = {corridor};
    const TensorId lob = b.Fused(FusedKind::kScaledUnary, std::array{lo}, lo_params, half_enc)[0];
    ContextOf(r, g.node(mm.p));
    ir::TensorDesc gate_req;
    gate_req.format.encoding = corridor;
    gate_req.format.layout = format::Layout::kDense;
    const TensorId gate = b.Emit(Prim(Op::kMatMul), g.node(mm.p).params,
                                 std::array{r.Map(mm.w_up), lob}, std::span(&gate_req, 1))[0];
    ContextOf(r, g.node(mm.s2));
    const ir::Outputs folded = b.Fused(FusedKind::kHcFold, std::array{xn, gate}, fold);
    r.Set(g.node(mm.s2).out[0], folded[0]);
    // Its prepared and rounded rows stand for nothing of the original graph
    // yet; hc_fold_inputs (round 1) gives them their readers.
  };
  return b.Finish({{m1, 0}}, std::move(emit));
}

// hc_bf16_residual (round 3): D-126 qualification gate for compacting internal
// 4-stream HC residual buffers between HcPrep / MoeCombineHcPrep / MoeCombineHc
// / HcCombine / HcNorm / HcMix steps from F32 to BF16 during lowering.
std::optional<Match> HcBf16ResidualMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& node = c.node(anchor);
  if (c.taken(anchor)) {
    return std::nullopt;
  }
  if (node.key == ir::Fused(FusedKind::kHcPrep)) {
    if (node.nsrc != 5 || node.nout != 3 || !node.src[0].valid() || !node.src[2].valid() ||
        !node.src[3].valid() || !node.src[4].valid()) {
      return std::nullopt;
    }
    const ir::TensorDesc& xd = c.tensor(node.src[0]);
    const std::uint64_t width = xd.ne(0);
    const std::uint64_t hc = xd.ne(1);
    if (hc != 4 || width == 0 || width > 4096 || (width % 4U) != 0) {
      return std::nullopt;
    }
    const TensorId streams = node.out[2];
    if (!streams.valid() || c.kept(streams) || c.external(streams)) {
      return std::nullopt;
    }
    const auto readers = c.readers(streams);
    if (readers.empty()) {
      return std::nullopt;
    }
    for (const NodeId r : readers) {
      const ir::Node& rn = c.node(r);
      const bool ok =
          ((rn.key == ir::Fused(FusedKind::kHcPrep) && rn.nsrc == 5 && rn.src[0] == streams) ||
           (rn.key == ir::Fused(FusedKind::kHcCombine) && rn.nsrc == 3 && rn.src[0] == streams) ||
           (rn.key == ir::Fused(FusedKind::kHcNorm) && rn.nsrc == 2 && rn.src[0] == streams) ||
           (rn.key == ir::Fused(FusedKind::kHcFold) && rn.nsrc == 3 && rn.src[0] == streams));
      if (!ok) {
        return std::nullopt;
      }
    }
    Building b(c);
    if (!b.Add(anchor)) {
      return std::nullopt;
    }
    const std::array<TensorId, 3> outs = {node.out[0], node.out[1], node.out[2]};
    if (!b.Closed(outs)) {
      return std::nullopt;
    }
    const auto prep_params = node.Params<ir::HcNormPostParams>();
    auto emit = [anchor, prep_params](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      const ir::Node& q = g.node(anchor);
      ContextOf(r, q);
      const std::array<TensorId, 5> src = {r.Map(q.src[0]), r.Map(q.src[1]), r.Map(q.src[2]),
                                           r.Map(q.src[3]), r.Map(q.src[4])};
      const std::array<Encoding, 3> enc = {g.tensor(q.out[0]).format.encoding,
                                           g.tensor(q.out[1]).format.encoding,
                                           g.tensor(q.out[2]).format.encoding};
      const ir::Outputs new_outs = r.builder().Fused(FusedKind::kHcPrep, src, prep_params, enc);
      for (std::size_t i = 0; i < 3; ++i) {
        r.Set(q.out[i], new_outs[i]);
      }
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  if (node.key == ir::Fused(FusedKind::kHcNorm) && node.nsrc == 2 && node.nout == 1 &&
      node.src[0].valid() && node.src[1].valid()) {
    const TensorId streams = node.src[0];
    const NodeId prod = Made(c, streams);
    if (!prod.valid() || c.node(prod).key != ir::Fused(FusedKind::kHcCombine) || c.kept(streams) ||
        c.external(streams)) {
      return std::nullopt;
    }
    const ir::TensorDesc& xd = c.tensor(streams);
    const std::uint64_t width = xd.ne(0);
    const std::uint64_t hc = xd.ne(1);
    if (hc != 4 || width == 0 || width > 4096 || (width % 4U) != 0) {
      return std::nullopt;
    }
    const auto readers = c.readers(streams);
    if (readers.empty()) {
      return std::nullopt;
    }
    for (const NodeId r : readers) {
      const ir::Node& rn = c.node(r);
      const bool ok =
          ((rn.key == ir::Fused(FusedKind::kHcNorm) && rn.nsrc == 2 && rn.src[0] == streams) ||
           (rn.key == ir::Fused(FusedKind::kHcFold) && rn.nsrc == 3 && rn.src[0] == streams) ||
           (rn.key == ir::Fused(FusedKind::kHcCombine) && rn.nsrc == 3 && rn.src[0] == streams) ||
           (rn.key == ir::Fused(FusedKind::kHcPrep) && rn.nsrc == 5 && rn.src[0] == streams));
      if (!ok) {
        return std::nullopt;
      }
    }
    Building b(c);
    if (!b.Add(anchor)) {
      return std::nullopt;
    }
    const std::array<TensorId, 1> outs = {node.out[0]};
    if (!b.Closed(outs)) {
      return std::nullopt;
    }
    const auto norm_params = node.Params<ir::NormParams>();
    auto emit = [anchor, norm_params](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      const ir::Node& q = g.node(anchor);
      ContextOf(r, q);
      const std::array<TensorId, 2> src = {r.Map(q.src[0]), r.Map(q.src[1])};
      const std::array<Encoding, 1> enc = {g.tensor(q.out[0]).format.encoding};
      const ir::Outputs new_outs = r.builder().Fused(FusedKind::kHcNorm, src, norm_params, enc);
      r.Set(q.out[0], new_outs[0]);
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre) && node.nsrc >= 8 && node.nsrc <= 9 &&
      node.nout >= 4 && node.nout <= 5 && node.src[0].valid() && node.src[1].valid() &&
      node.src[2].valid() && node.src[3].valid() && node.src[4].valid() && node.src[5].valid() &&
      node.src[6].valid() && node.src[7].valid() && node.out[0].valid()) {
    const ir::TensorDesc& xd = c.tensor(node.src[1]);
    const std::uint64_t width = xd.ne(0);
    const std::uint64_t hc = xd.ne(1);
    if (hc != 4 || width == 0) {
      return std::nullopt;
    }
    const TensorId h_out = node.out[0];
    if (c.tensor(h_out).format.encoding != Encoding::kF32 || c.kept(h_out) || c.external(h_out)) {
      return std::nullopt;
    }
    const auto readers = c.readers(h_out);
    if (readers.empty()) {
      return std::nullopt;
    }
    for (const NodeId r : readers) {
      const ir::Node& rn = c.node(r);
      if (rn.key != ir::Fused(FusedKind::kSinkhornHcPostPre) || rn.nsrc < 8 || rn.src[1] != h_out) {
        return std::nullopt;
      }
      for (std::size_t j = 0; j < rn.nsrc; ++j) {
        if (j != 1 && rn.src[j] == h_out) {
          return std::nullopt;
        }
      }
    }
    Building b(c);
    if (!b.Add(anchor)) {
      return std::nullopt;
    }
    std::array<TensorId, ir::kMaxOutputs> outs{};
    for (std::size_t i = 0; i < node.nout; ++i) {
      outs[i] = node.out[i];
    }
    if (!b.Closed(std::span(outs).first(node.nout))) {
      return std::nullopt;
    }
    const auto sinkhorn_params = node.Params<ir::SinkhornPreParams>();
    auto emit = [anchor, sinkhorn_params](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      const ir::Node& q = g.node(anchor);
      ContextOf(r, q);
      std::array<TensorId, ir::kMaxSources> src{};
      for (std::size_t i = 0; i < q.nsrc; ++i) {
        src[i] = q.src[i].valid() ? r.Map(q.src[i]) : TensorId{};
      }
      std::array<Encoding, ir::kMaxOutputs> enc{};
      for (std::size_t i = 0; i < q.nout; ++i) {
        enc[i] = g.tensor(q.out[i]).format.encoding;
      }
      const ir::Outputs new_outs =
          r.builder().Fused(FusedKind::kSinkhornHcPostPre, std::span(src).first(q.nsrc),
                            sinkhorn_params, std::span(enc).first(q.nout));
      for (std::size_t i = 0; i < q.nout; ++i) {
        r.Set(q.out[i], new_outs[i]);
      }
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  return std::nullopt;
}

// hc_mix: a mix as GGML-form checkpoints' fused graph runs it (llmp.hc.norm
// at xn's place, llmp.hc.mix at the fold's: the norm again, its products
// GGML's).
std::optional<Match> HcMixMatch(const MatchContext& c, NodeId anchor) {
  auto mix = MixAt(c, anchor);
  if (!mix) {
    return std::nullopt;
  }
  const Mix& m = *mix;
  Building b(c);
  if (!b.Add({m.norm, m.r1, m.m1, m.u2, m.g, m.r2, m.s2})) {
    return std::nullopt;
  }
  for (const NodeId f : m.fold) {
    if (!b.Add(f)) {
      return std::nullopt;
    }
  }
  const TensorId xn = c.node(m.m1).out[0];
  const TensorId mixed = c.node(m.s2).out[0];
  // xn's readers outside: the products (copied over the new xn).
  const std::array<TensorId, 2> outs = {xn, mixed};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const ir::NormParams norm{.eps = m.eps};
  const ir::HcFoldParams fold{.streams = static_cast<std::uint32_t>(m.hc), .eps = m.eps};
  {
    const std::array<TensorId, 2> s = {m.x, m.w_norm};
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(xn)};
    if (!Has(c, ir::Fused(FusedKind::kHcNorm), Descs(c, s), o, ir::ToBytes(norm))) {
      return std::nullopt;
    }
    const std::array<TensorId, 3> s2 = {m.x, m.w_norm, c.node(m.p).out[0]};
    const std::array<const ir::TensorDesc*, 1> o2 = {&c.tensor(mixed)};
    if (!Has(c, ir::Fused(FusedKind::kHcFold), Descs(c, s2), o2, ir::ToBytes(fold))) {
      return std::nullopt;
    }
  }
  Mix mm = std::move(*mix);
  const NodeId m1 = mm.m1;
  const NodeId s2 = mm.s2;
  auto emit = [mm = std::move(mm), norm, fold](RewriteContext& r, int id) {
    const ir::Graph& g = r.original();
    ir::Builder& b = r.builder();
    if (id == 0) {
      ContextOf(r, g.node(mm.m1));
      r.Set(g.node(mm.m1).out[0],
            b.Fused(FusedKind::kHcNorm, std::array{r.Map(mm.x), r.Map(mm.w_norm)}, norm)[0]);
      return;
    }
    ContextOf(r, g.node(mm.s2));
    const std::array<TensorId, 3> s = {r.Map(mm.x), r.Map(mm.w_norm), r.Map(g.node(mm.p).out[0])};
    r.Set(g.node(mm.s2).out[0], b.Fused(FusedKind::kHcFold, s, fold)[0]);
  };
  return b.Finish({{m1, 0}, {s2, 1}}, std::move(emit));
}

// hc_up_fold (round 2): fuse BF16 hc_up kMatMul(w_up, lob) into its sole
// 4-stream kHcFold(xn, gate) consumer after hc_fold_inputs has rewired readers
// to rounded BF16, eliminating gate DRAM traffic and HcMixBf16Kernel launches.
std::optional<Match> HcUpFoldMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& fold = c.node(anchor);
  if (c.taken(anchor) || fold.key != ir::Fused(FusedKind::kHcFold) || fold.nsrc != 2 ||
      fold.nout == 0) {
    return std::nullopt;
  }
  const auto fp = fold.Params<ir::HcFoldParams>();
  if (fp.streams != 4 || fp.prepared) {
    return std::nullopt;
  }
  const TensorId xn = fold.src[0];
  const TensorId gate = fold.src[1];
  if (!xn.valid() || !gate.valid()) {
    return std::nullopt;
  }
  const Encoding corridor = c.tensor(xn).format.encoding;
  if ((corridor != Encoding::kBF16 && corridor != Encoding::kF16) ||
      c.tensor(gate).format.encoding != corridor) {
    return std::nullopt;
  }
  // Preserve selected final-norm HC corridors (kGetRows -> kReshape -> kHcPrep
  // -> ... -> kHcFold) so lowering's selected_hc proof and protected pair
  // contract remain intact.
  if (const NodeId prep_id = Made(c, xn); prep_id.valid() &&
                                          c.node(prep_id).key == ir::Fused(FusedKind::kHcPrep) &&
                                          c.node(prep_id).nsrc == 5 && c.node(prep_id).nout == 1) {
    const NodeId reshape_id = Made(c, c.node(prep_id).src[0]);
    if (Is(c, reshape_id, Op::kReshape) && c.node(reshape_id).nsrc == 1) {
      const NodeId rows_id = Made(c, c.node(reshape_id).src[0]);
      if (Is(c, rows_id, Op::kGetRows) && c.node(rows_id).nsrc == 2) {
        return std::nullopt;
      }
    }
  }
  const NodeId mm_id = Made(c, gate);
  if (!Is(c, mm_id, Op::kMatMul) || c.taken(mm_id) || c.node(mm_id).nsrc != 2) {
    return std::nullopt;
  }
  const auto gate_readers = c.readers(gate);
  if (gate_readers.size() != 1 || gate_readers[0] != anchor || c.kept(gate) || c.external(gate)) {
    return std::nullopt;
  }
  const TensorId w_up = c.node(mm_id).src[0];
  const TensorId lob = c.node(mm_id).src[1];
  const bool w_up_ok = c.tensor(w_up).format.encoding == corridor ||
                       c.tensor(w_up).format.layout == format::Layout::kGgmlBlocks;
  if (!Weight(c, w_up) || !lob.valid() || !w_up_ok || c.tensor(lob).format.encoding != corridor) {
    return std::nullopt;
  }
  const std::uint64_t rows = c.tensor(lob).ne(1);
  const std::uint64_t width = c.tensor(fold.out[0]).ne(0);
  if (rows == 0 || width == 0 || (width % 32U) != 0 || c.tensor(w_up).ne(1) != width * 4U ||
      c.tensor(xn).ne(0) != width * 4U || c.tensor(xn).ne(1) != rows) {
    return std::nullopt;
  }
  // Multi-owner single-output decode waves require row-invariant arithmetic:
  // vector GEMV+fold (rows <= 8) is row-invariant; larger MMA tiles are not.
  if (rows > 8 && c.shape() && c.shape()->segments.size() > 1 &&
      !Disabled(c.view().policy(), "owner_row_invariant") &&
      std::ranges::all_of(c.shape()->segments,
                          [](const auto& segment) { return segment.outputs == 1; })) {
    return std::nullopt;
  }
  const TensorId out0 = fold.out[0];
  const TensorId out1 = (fp.rounded && fold.nout == 2) ? fold.out[1] : TensorId{};
  const auto is_live = [&](TensorId t) {
    return t.valid() && (!c.readers(t).empty() || c.kept(t) || c.external(t));
  };
  const bool out0_live = is_live(out0);
  const bool out1_live = is_live(out1);
  if (!out0_live && !out1_live) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({mm_id, anchor})) {
    return std::nullopt;
  }
  std::array<TensorId, 2> outs{};
  std::size_t out_count = 0;
  if (out0_live) outs[out_count++] = out0;
  if (out1_live) outs[out_count++] = out1;
  if (!b.Closed(std::span(outs).first(out_count))) {
    return std::nullopt;
  }
  const bool emit_rounded_only = !out0_live && out1_live;
  const ir::HcFoldParams fused_params{
      .streams = 4, .prepared = false, .rounded = emit_rounded_only, .eps = 0.0f};
  const std::array<const ir::TensorDesc*, 3> src_descs = {&c.tensor(w_up), &c.tensor(lob),
                                                          &c.tensor(xn)};
  const std::array<const ir::TensorDesc*, 1> out_descs = {emit_rounded_only ? &c.tensor(out1)
                                                                            : &c.tensor(out0)};
  if (!Has(c, ir::Fused(FusedKind::kMatMulHcFold), src_descs, out_descs,
           ir::ToBytes(fused_params))) {
    return std::nullopt;
  }
  if (out0_live && out1_live) {
    const std::array<const ir::TensorDesc*, 1> cvt_s = {&c.tensor(out0)};
    const std::array<const ir::TensorDesc*, 1> cvt_o = {&c.tensor(out1)};
    if (!Has(c, Prim(Op::kConvert), cvt_s, cvt_o, {})) {
      return std::nullopt;
    }
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    ir::Builder& rb = r.builder();
    const TensorId fused = rb.Fused(
        FusedKind::kMatMulHcFold, std::array{r.Map(w_up), r.Map(lob), r.Map(xn)}, fused_params)[0];
    if (emit_rounded_only) {
      r.Set(out1, fused);
    } else if (!out1_live) {
      r.Set(out0, fused);
    } else {
      r.Set(out0, fused);
      r.Set(out1, rb.Convert(fused, corridor));
    }
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// hc_combine: a combine no mix took (before a block that reads the streams
// itself, or the head's gather) as llmp.hc.combine.
std::optional<Match> HcCombineMatch(const MatchContext& c, NodeId anchor) {
  const auto cm = CombineAt(c, anchor);
  if (!cm) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({cm->ro, cm->rp, cm->sc1, cm->sg, cm->sc2, cm->rw, cm->mu, cm->add})) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs = {c.node(cm->add).out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const ir::HcParams params{.streams = static_cast<std::uint32_t>(cm->hc)};
  const std::array<TensorId, 3> s = {cm->streams, cm->out, cm->logits};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  if (!Has(c, ir::Fused(FusedKind::kHcCombine), Descs(c, s), o, ir::ToBytes(params))) {
    return std::nullopt;
  }
  const Combine m = *cm;
  auto emit = [m, params](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(m.add));
    const std::array<TensorId, 3> s = {r.Map(m.streams), r.Map(m.out), r.Map(m.logits)};
    r.Set(g.node(m.add).out[0], r.builder().Fused(FusedKind::kHcCombine, s, params)[0]);
  };
  return b.Finish({{cm->add, 0}}, std::move(emit));
}

// ple_mix: PleEmit's grouped RMSNorms, signed-sqrt sigmoid gate, causal
// depthwise conv + SiLU, residual add, and per-owner in-place history updates
// fused into FusedKind::kPleMix (eliminating ~25 unfused transpose/cont/concat/
// elementwise launches and ~3 GiB of F32 traffic per 4096-row PLE block).
std::optional<Match> PleMixMatch(const MatchContext& c, NodeId anchor) {
  if (c.taken(anchor) || !Is(c, anchor, Op::kAdd)) return std::nullopt;
  const ir::Node& out_add = c.node(anchor);
  const TensorId residual = out_add.src[0];
  const TensorId inner_t = out_add.src[1];
  const ir::TensorDesc& rd = c.tensor(residual);
  const ir::TensorDesc& out_d = c.tensor(out_add.out[0]);
  if (rd.format.encoding != Encoding::kF32 || rd.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(rd) || rd.ne(0) == 0 || rd.ne(1) < 2 || rd.ne(2) == 0 || rd.ne(3) != 1 ||
      out_d.format.encoding != Encoding::kF32 || out_d.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(out_d) || out_d.shape() != rd.shape())
    return std::nullopt;
  const std::uint64_t width = rd.ne(0);
  const std::uint64_t hc = rd.ne(1);
  const std::uint64_t rows = rd.ne(2);
  const std::uint64_t hw = width * hc;

  Building b(c);
  if (!b.Add(anchor)) return std::nullopt;
  const NodeId inner_add = Made(c, inner_t);
  if (!Is(c, inner_add, Op::kAdd) || !b.Add(inner_add)) return std::nullopt;
  const TensorId gated_t = c.node(inner_add).src[0];
  const TensorId conv_r_t = c.node(inner_add).src[1];

  // gated = Mul(v3, gate)
  const NodeId gated_n = Made(c, gated_t);
  if (!Is(c, gated_n, Op::kMul) || !b.Add(gated_n)) return std::nullopt;
  const NodeId v3_n = Made(c, c.node(gated_n).src[0]);
  if (!Is(c, v3_n, Op::kRepeat) ||
      c.tensor(c.node(v3_n).out[0]).shape() != ir::ShapeOf({width, hc, rows}) || !b.Add(v3_n))
    return std::nullopt;
  const NodeId val_r_n = Made(c, c.node(v3_n).src[0]);
  if (!Is(c, val_r_n, Op::kReshape) ||
      c.tensor(c.node(val_r_n).out[0]).shape() != ir::ShapeOf({width, 1, rows}) || !b.Add(val_r_n))
    return std::nullopt;
  const TensorId value = c.node(val_r_n).src[0];
  const ir::TensorDesc& vd = c.tensor(value);
  if (vd.format.encoding != Encoding::kF32 || vd.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(vd) || vd.ne(0) != width || vd.ne(1) != rows || vd.ne(2) != 1 ||
      vd.ne(3) != 1)
    return std::nullopt;

  // gate = Sigmoid(Mul(Sgn(s), Sqrt(Clamp(Abs(s), 1e-6, +inf))))
  const NodeId gate_n = Made(c, c.node(gated_n).src[1]);
  if (!Is(c, gate_n, Op::kUnary) ||
      c.node(gate_n).Params<ir::UnaryParams>().fn != ir::UnaryFn::kSigmoid || !b.Add(gate_n))
    return std::nullopt;
  const NodeId sm_mul = Made(c, c.node(gate_n).src[0]);
  if (!Is(c, sm_mul, Op::kMul) || !b.Add(sm_mul)) return std::nullopt;
  const NodeId sgn_n = Made(c, c.node(sm_mul).src[0]);
  const NodeId sqrt_n = Made(c, c.node(sm_mul).src[1]);
  if (!Is(c, sgn_n, Op::kUnary) ||
      c.node(sgn_n).Params<ir::UnaryParams>().fn != ir::UnaryFn::kSgn ||
      !Is(c, sqrt_n, Op::kUnary) ||
      c.node(sqrt_n).Params<ir::UnaryParams>().fn != ir::UnaryFn::kSqrt || !b.Add({sgn_n, sqrt_n}))
    return std::nullopt;
  const NodeId clamp_n = Made(c, c.node(sqrt_n).src[0]);
  if (!Is(c, clamp_n, Op::kClamp) || !b.Add(clamp_n)) return std::nullopt;
  const auto cp = c.node(clamp_n).Params<ir::ClampParams>();
  if (cp.min != 1e-6F || !std::isinf(cp.max) || cp.max <= 0.0F) return std::nullopt;
  const NodeId abs_n = Made(c, c.node(clamp_n).src[0]);
  if (!Is(c, abs_n, Op::kUnary) ||
      c.node(abs_n).Params<ir::UnaryParams>().fn != ir::UnaryFn::kAbs || !b.Add(abs_n))
    return std::nullopt;
  const TensorId s_t = c.node(sgn_n).src[0];
  if (c.node(abs_n).src[0] != s_t) return std::nullopt;
  const NodeId scale_n = Made(c, s_t);
  if (!Is(c, scale_n, Op::kScale) || !b.Add(scale_n)) return std::nullopt;
  const auto sp = c.node(scale_n).Params<ir::ScaleParams>();
  if (sp.scale != 1.0F / std::sqrt(static_cast<float>(width)) || sp.bias != 0.0F)
    return std::nullopt;
  const NodeId sum_n = Made(c, c.node(scale_n).src[0]);
  if (!Is(c, sum_n, Op::kSumRows) || !b.Add(sum_n)) return std::nullopt;
  const NodeId kq_mul = Made(c, c.node(sum_n).src[0]);
  if (!Is(c, kq_mul, Op::kMul) || !b.Add(kq_mul)) return std::nullopt;

  // Match grouped(in, norm_w): Reshape(Mul(Reshape(RmsNorm(Reshape(in))), norm_w))
  const auto match_grouped = [&](TensorId t, TensorId& in_t, TensorId& norm_w, float& eps) -> bool {
    const NodeId r_out = Made(c, t);
    if (!Is(c, r_out, Op::kReshape) || !b.Add(r_out)) return false;
    const ir::TensorDesc& routd = c.tensor(t);
    if (routd.ne(0) != width || routd.ne(1) != hc || routd.ne(2) != rows || routd.ne(3) != 1)
      return false;
    const NodeId mul_w = Made(c, c.node(r_out).src[0]);
    if (!Is(c, mul_w, Op::kMul) || !b.Add(mul_w)) return false;
    norm_w = c.node(mul_w).src[1];
    const ir::TensorDesc& wd = c.tensor(norm_w);
    if (wd.format.encoding != Encoding::kF32 || wd.format.layout != format::Layout::kDense ||
        !ir::IsContiguous(wd) || wd.ne(0) != hw || wd.ne(1) != 1 || wd.ne(2) != 1 || wd.ne(3) != 1)
      return false;
    const NodeId r_rn = Made(c, c.node(mul_w).src[0]);
    if (!Is(c, r_rn, Op::kReshape) || !b.Add(r_rn)) return false;
    const ir::TensorDesc& rrnd = c.tensor(c.node(mul_w).src[0]);
    if (rrnd.ne(0) != hw || rrnd.ne(1) != rows || rrnd.ne(2) != 1 || rrnd.ne(3) != 1) return false;
    const NodeId rn = Made(c, c.node(r_rn).src[0]);
    if (!Is(c, rn, Op::kRmsNorm) || !b.Add(rn)) return false;
    const ir::TensorDesc& rnd = c.tensor(c.node(rn).src[0]);
    if (rnd.ne(0) != width || rnd.ne(1) != hc || rnd.ne(2) != rows || rnd.ne(3) != 1) return false;
    eps = c.node(rn).Params<ir::NormParams>().eps;
    const NodeId r_in = Made(c, c.node(rn).src[0]);
    if (!Is(c, r_in, Op::kReshape) || !b.Add(r_in)) return false;
    in_t = c.node(r_in).src[0];
    return true;
  };

  TensorId key_raw{}, norm_key{}, query_in{}, norm_query{};
  float eps_k = 0.0F, eps_q = 0.0F;
  if (!match_grouped(c.node(kq_mul).src[0], key_raw, norm_key, eps_k) ||
      !match_grouped(c.node(kq_mul).src[1], query_in, norm_query, eps_q) || query_in != residual ||
      eps_k != eps_q || !(eps_k > 0.0F))
    return std::nullopt;
  const ir::TensorDesc& kd = c.tensor(key_raw);
  if (kd.format.encoding != Encoding::kF32 || kd.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(kd) || kd.ne(0) != hw || kd.ne(1) != rows || kd.ne(2) != 1 || kd.ne(3) != 1)
    return std::nullopt;

  // conv = Reshape(Cont(SiLU(conv_joined)))
  const NodeId conv_r = Made(c, conv_r_t);
  if (!Is(c, conv_r, Op::kReshape) ||
      c.tensor(conv_r_t).shape() != ir::ShapeOf({width, hc, rows}) ||
      c.tensor(c.node(conv_r).src[0]).shape() != ir::ShapeOf({hw, rows}) || !b.Add(conv_r))
    return std::nullopt;
  const NodeId conv_cont = Made(c, c.node(conv_r).src[0]);
  if (!Is(c, conv_cont, Op::kCont) || !b.Add(conv_cont)) return std::nullopt;
  const NodeId conv_silu = Made(c, c.node(conv_cont).src[0]);
  if (!Is(c, conv_silu, Op::kUnary) ||
      c.node(conv_silu).Params<ir::UnaryParams>().fn != ir::UnaryFn::kSilu || !b.Add(conv_silu))
    return std::nullopt;

  // Unwind per-owner Concat(dim=1) chain.
  const auto is_transpose = [&](NodeId id) {
    return Is(c, id, Op::kPermute) &&
           c.node(id).Params<ir::PermuteParams>().axes == std::array<std::uint8_t, 4>{1, 0, 2, 3};
  };
  std::vector<TensorId> owner_sums;
  TensorId cur = c.node(conv_silu).src[0];
  while (true) {
    const NodeId n = Made(c, cur);
    if (Is(c, n, Op::kConcat) && c.node(n).Params<ir::ConcatParams>().dim == 1) {
      if (!b.Add(n)) return std::nullopt;
      owner_sums.push_back(c.node(n).src[1]);
      cur = c.node(n).src[0];
    } else {
      owner_sums.push_back(cur);
      break;
    }
  }
  std::ranges::reverse(owner_sums);
  const std::size_t owners = owner_sums.size();
  if (owners == 0 || rows % owners != 0) return std::nullopt;
  const std::uint64_t n_rows = rows / owners;

  TensorId conv_w{}, idx_t{}, x_t{};
  std::uint32_t conv_taps = 0;
  std::uint32_t dil = 0;
  std::vector<TensorId> hist_states(owners);

  for (std::size_t o = 0; o < owners; ++o) {
    // Unwind Add chain of tap products.
    std::vector<NodeId> tap_muls;
    TensorId sc = owner_sums[o];
    while (true) {
      const NodeId sn = Made(c, sc);
      if (Is(c, sn, Op::kAdd)) {
        if (!b.Add(sn)) return std::nullopt;
        const NodeId rhs = Made(c, c.node(sn).src[1]);
        if (!Is(c, rhs, Op::kMul)) return std::nullopt;
        tap_muls.push_back(rhs);
        sc = c.node(sn).src[0];
      } else if (Is(c, sn, Op::kMul)) {
        tap_muls.push_back(sn);
        break;
      } else {
        return std::nullopt;
      }
    }
    std::ranges::reverse(tap_muls);
    if (tap_muls.size() < 2 || tap_muls.size() > 16) return std::nullopt;
    if (o == 0) {
      conv_taps = static_cast<std::uint32_t>(tap_muls.size());
    } else if (tap_muls.size() != conv_taps) {
      return std::nullopt;
    }
    TensorId padded_t{};
    std::vector<std::uint64_t> starts;
    starts.reserve(conv_taps);
    for (std::uint32_t k = 0; k < conv_taps; ++k) {
      const NodeId mul_n = tap_muls[k];
      if (!b.Add(mul_n)) return std::nullopt;
      const NodeId sh_cont = Made(c, c.node(mul_n).src[0]);
      if (!Is(c, sh_cont, Op::kCont) || !b.Add(sh_cont)) return std::nullopt;
      const NodeId sh_tr = Made(c, c.node(sh_cont).src[0]);
      if (!is_transpose(sh_tr) || !b.Add(sh_tr)) return std::nullopt;
      const NodeId sh_view = Made(c, c.node(sh_tr).src[0]);
      if (!Is(c, sh_view, Op::kView) || !b.Add(sh_view)) return std::nullopt;
      const TensorId pt_id = c.node(sh_view).src[0];
      if (k == 0) {
        padded_t = pt_id;
      } else if (pt_id != padded_t) {
        return std::nullopt;
      }
      const ir::TensorDesc& ptd = c.tensor(padded_t);
      const ir::TensorDesc& vd_sh = c.tensor(c.node(sh_view).out[0]);
      const std::uint64_t pt_base = ptd.is_view() ? ptd.view_offset : 0;
      if (ptd.format.encoding != Encoding::kF32 || ptd.format.layout != format::Layout::kDense ||
          !ir::IsContiguous(ptd) || ptd.nb[0] == 0 || vd_sh.ne(0) != n_rows || vd_sh.ne(1) != hw ||
          vd_sh.ne(2) != 1 || vd_sh.ne(3) != 1 || vd_sh.nb[0] != ptd.nb[0] ||
          vd_sh.nb[1] != ptd.nb[1] || vd_sh.view_offset < pt_base ||
          (vd_sh.view_offset - pt_base) % ptd.nb[0] != 0)
        return std::nullopt;
      starts.push_back((vd_sh.view_offset - pt_base) / ptd.nb[0]);

      const NodeId wk_r = Made(c, c.node(mul_n).src[1]);
      if (!Is(c, wk_r, Op::kReshape) ||
          c.tensor(c.node(wk_r).out[0]).shape() != ir::ShapeOf({hw}) || !b.Add(wk_r))
        return std::nullopt;
      const NodeId wk_cont = Made(c, c.node(wk_r).src[0]);
      if (!Is(c, wk_cont, Op::kCont) || !b.Add(wk_cont)) return std::nullopt;
      const NodeId wk_view = Made(c, c.node(wk_cont).src[0]);
      if (!Is(c, wk_view, Op::kView) || !b.Add(wk_view)) return std::nullopt;
      const TensorId cw_id = c.node(wk_view).src[0];
      if (!conv_w.valid()) {
        conv_w = cw_id;
      } else if (cw_id != conv_w) {
        return std::nullopt;
      }
      const ir::TensorDesc& cwd = c.tensor(conv_w);
      const ir::TensorDesc& wk_vd = c.tensor(c.node(wk_view).out[0]);
      const std::uint64_t cw_base = cwd.is_view() ? cwd.view_offset : 0;
      if (cwd.format.encoding != Encoding::kF32 || cwd.format.layout != format::Layout::kDense ||
          !ir::IsContiguous(cwd) || cwd.ne(0) != conv_taps || cwd.ne(1) != hw || cwd.ne(2) != 1 ||
          cwd.ne(3) != 1 || wk_vd.ne(0) != 1 || wk_vd.ne(1) != hw || wk_vd.ne(2) != 1 ||
          wk_vd.ne(3) != 1 || wk_vd.nb[0] != cwd.nb[0] || wk_vd.nb[1] != cwd.nb[1] ||
          wk_vd.view_offset != cw_base + (k * cwd.nb[0]))
        return std::nullopt;
    }

    const NodeId padded_n = Made(c, padded_t);
    if (!Is(c, padded_n, Op::kConcat) || c.node(padded_n).Params<ir::ConcatParams>().dim != 0 ||
        !b.Add(padded_n))
      return std::nullopt;
    const NodeId hist_r = Made(c, c.node(padded_n).src[0]);
    if (!Is(c, hist_r, Op::kReshape) || !b.Add(hist_r)) return std::nullopt;
    const TensorId hist_state = c.node(hist_r).src[0];
    const ir::TensorDesc& hsd = c.tensor(hist_state);
    const ir::TensorDesc& hrd = c.tensor(c.node(hist_r).out[0]);
    const std::uint64_t hist = hrd.ne(0);
    if (hsd.format.encoding != Encoding::kF32 || hsd.format.layout != format::Layout::kDense ||
        !ir::IsContiguous(hsd) || hrd.ne(1) != hw || hrd.ne(2) != 1 || hrd.ne(3) != 1)
      return std::nullopt;
    if (conv_taps == 1) {
      if (hist != 0 || starts[0] != 0) return std::nullopt;
      dil = 1;
    } else {
      if (hist == 0 || hist % (conv_taps - 1) != 0) return std::nullopt;
      const auto d_cand = static_cast<std::uint32_t>(hist / (conv_taps - 1));
      if (d_cand == 0 || d_cand > 16) return std::nullopt;
      if (o == 0) {
        dil = d_cand;
      } else if (dil != d_cand) {
        return std::nullopt;
      }
      for (std::uint32_t k = 0; k < conv_taps; ++k) {
        if (starts[k] != hist - (static_cast<std::uint64_t>(conv_taps - 1 - k) * dil))
          return std::nullopt;
      }
    }
    hist_states[o] = hist_state;

    // Match CacheStore of tail history into hist_state.
    NodeId store_n{};
    for (const NodeId r : c.readers(padded_t)) {
      if (!Is(c, r, Op::kView) || c.taken(r)) continue;
      const ir::TensorDesc& ptd = c.tensor(padded_t);
      const ir::TensorDesc& td = c.tensor(c.node(r).out[0]);
      const std::uint64_t pt_base = ptd.is_view() ? ptd.view_offset : 0;
      if (td.ne(0) != hist || td.ne(1) != hw || td.ne(2) != 1 || td.ne(3) != 1 ||
          td.nb[0] != ptd.nb[0] || td.nb[1] != ptd.nb[1] ||
          td.view_offset != pt_base + ((ptd.ne(0) - hist) * ptd.nb[0]))
        continue;
      const auto tc = OnlyOf(c, c.node(r).out[0], Op::kCont);
      if (!tc) continue;
      const auto tr = OnlyOf(c, c.node(*tc).out[0], Op::kReshape);
      if (!tr || c.tensor(c.node(*tr).out[0]).shape() != ir::ShapeOf({hist * hw, 1})) continue;
      const auto st = OnlyOf(c, c.node(*tr).out[0], Op::kCacheStore);
      if (!st || c.node(*st).src[0] != hist_state) continue;
      if (!b.Add({r, *tc, *tr, *st})) return std::nullopt;
      store_n = *st;
      break;
    }
    if (!store_n.valid()) return std::nullopt;
    const TensorId this_idx = c.node(store_n).src[2];
    if (!idx_t.valid()) {
      idx_t = this_idx;
    } else if (this_idx != idx_t) {
      return std::nullopt;
    }

    const NodeId xt_cont = Made(c, c.node(padded_n).src[1]);
    if (!Is(c, xt_cont, Op::kCont) || !b.Add(xt_cont)) return std::nullopt;
    const NodeId xt_tr = Made(c, c.node(xt_cont).src[0]);
    if (!is_transpose(xt_tr) || !b.Add(xt_tr)) return std::nullopt;
    const TensorId mine_t = c.node(xt_tr).src[0];
    if (owners == 1) {
      x_t = mine_t;
    } else {
      const NodeId mine_v = Made(c, mine_t);
      if (!Is(c, mine_v, Op::kView) || !b.Add(mine_v)) return std::nullopt;
      const TensorId root_x = c.node(mine_v).src[0];
      if (!x_t.valid()) {
        x_t = root_x;
      } else if (root_x != x_t) {
        return std::nullopt;
      }
      const ir::TensorDesc& xtd = c.tensor(x_t);
      const ir::TensorDesc& mine_d = c.tensor(mine_t);
      const std::uint64_t x_base = xtd.is_view() ? xtd.view_offset : 0;
      if (mine_d.ne(0) != hw || mine_d.ne(1) != n_rows || mine_d.ne(2) != 1 || mine_d.ne(3) != 1 ||
          mine_d.nb[0] != xtd.nb[0] || mine_d.nb[1] != xtd.nb[1] ||
          mine_d.view_offset != x_base + (o * n_rows * xtd.nb[1]))
        return std::nullopt;
    }
  }
  if (!ir::IsContiguous(c.tensor(idx_t))) return std::nullopt;

  // Unwind x_t -> Reshape(Reshape(grouped(Reshape(gated), norm_conv)))
  const NodeId xr3 = Made(c, x_t);
  if (!Is(c, xr3, Op::kReshape) || c.tensor(x_t).shape() != ir::ShapeOf({hw, rows, 1}) ||
      !b.Add(xr3))
    return std::nullopt;
  const NodeId xr2 = Made(c, c.node(xr3).src[0]);
  if (!Is(c, xr2, Op::kReshape) ||
      c.tensor(c.node(xr2).out[0]).shape() != ir::ShapeOf({hw, rows}) || !b.Add(xr2))
    return std::nullopt;
  TensorId gated_in{}, norm_conv{};
  float eps_c = 0.0F;
  if (!match_grouped(c.node(xr2).src[0], gated_in, norm_conv, eps_c) || eps_c != eps_k)
    return std::nullopt;
  const NodeId gated_r = Made(c, gated_in);
  if (!Is(c, gated_r, Op::kReshape) || c.tensor(gated_in).shape() != ir::ShapeOf({hw, rows}) ||
      c.node(gated_r).src[0] != gated_t || !b.Add(gated_r))
    return std::nullopt;

  // Every owner must update a distinct history root.
  for (std::size_t i = 0; i < owners; ++i) {
    const TensorId ri = c.graph().root(hist_states[i]);
    for (std::size_t j = 0; j < i; ++j) {
      if (c.graph().root(hist_states[j]) == ri) return std::nullopt;
    }
  }

  std::vector<TensorId> pull_leaves = {norm_key, norm_query, norm_conv, conv_w, idx_t};
  pull_leaves.insert(pull_leaves.end(), hist_states.begin(), hist_states.end());
  if (!b.Pull(anchor, pull_leaves)) return std::nullopt;
  const std::array<TensorId, 1> outs = {out_add.out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  // Chunk owners into groups of kPleOwnersMax (4, so C4 fits in one node) so every
  // kPleMix node stays within ggml_custom_4d's n_args < GGML_MAX_SRC (7 + 4 = 11 < 12).
  const auto slice_desc = [&](TensorId t, std::size_t dim, std::size_t first,
                              std::size_t count) -> ir::TensorDesc {
    ir::TensorDesc td = c.tensor(t);
    if (count == owners) return td;
    td.format.shape.ne.at(dim) = count * n_rows;
    for (std::size_t d = dim + 1; d < td.nb.size(); ++d) {
      td.nb.at(d) = td.nb.at(d - 1) * td.format.shape.ne.at(d - 1);
    }
    const std::uint64_t base = td.is_view() ? td.view_offset : 0;
    td.view_of = c.graph().root(t);
    td.view_offset = base + (first * n_rows * td.nb.at(dim));
    return td;
  };
  constexpr std::size_t kGroup = ir::kPleOwnersMax;
  for (std::size_t first = 0; first < owners; first += kGroup) {
    const std::size_t count = std::min(kGroup, owners - first);
    const std::uint64_t chunk_rows = count * n_rows;
    const ir::TensorDesc res_chunk = slice_desc(residual, 2, first, count);
    const ir::TensorDesc key_chunk = slice_desc(key_raw, 1, first, count);
    const ir::TensorDesc val_chunk = slice_desc(value, 1, first, count);
    const ir::TensorDesc out_chunk = DenseDesc(Encoding::kF32, {width, hc, chunk_rows});
    const ir::PleMixParams params{
        .eps = eps_k, .conv = conv_taps, .dil = dil, .owners = static_cast<std::uint32_t>(count)};
    std::array<const ir::TensorDesc*, ir::kMaxSources> sd{};
    sd[0] = &res_chunk;
    sd[1] = &key_chunk;
    sd[2] = &val_chunk;
    sd[3] = &c.tensor(norm_key);
    sd[4] = &c.tensor(norm_query);
    sd[5] = &c.tensor(norm_conv);
    sd[6] = &c.tensor(conv_w);
    sd[7] = &c.tensor(idx_t);
    for (std::size_t o = 0; o < count; ++o) sd[8 + o] = &c.tensor(hist_states[first + o]);
    const std::array<const ir::TensorDesc*, 1> od = {count == owners ? &c.tensor(outs[0])
                                                                     : &out_chunk};
    if (!Has(c, ir::Fused(FusedKind::kPleMix), std::span(sd).first(8 + count), od,
             ir::ToBytes(params)))
      return std::nullopt;
  }

  auto pulled = b.TakePulled();
  auto emit = [residual, key_raw, value, norm_key, norm_query, norm_conv, conv_w, idx_t,
               hist_states = std::move(hist_states), owners, n_rows, eps_k, conv_taps, dil,
               pulled = std::move(pulled), anchor](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    PullLeaves(r, pulled);
    ContextOf(r, g.node(anchor));
    ir::Builder& bb = r.builder();
    const TensorId res_all = r.Map(residual);
    const TensorId key_all = r.Map(key_raw);
    const TensorId val_all = r.Map(value);
    const TensorId nk = r.Map(norm_key);
    const TensorId nq = r.Map(norm_query);
    const TensorId nc = r.Map(norm_conv);
    const TensorId cw = r.Map(conv_w);
    const TensorId idx = r.Map(idx_t);
    TensorId joined{};
    for (std::size_t first = 0; first < owners; first += ir::kPleOwnersMax) {
      const std::size_t count = std::min<std::size_t>(ir::kPleOwnersMax, owners - first);
      const auto slice = [&](TensorId t, std::size_t dim) {
        if (count == owners) return t;
        const ir::TensorDesc td = bb.tensor(t);
        format::Shape shape = td.shape();
        shape.ne.at(dim) = count * n_rows;
        auto nb = td.nb;
        for (std::size_t d = dim + 1; d < nb.size(); ++d)
          nb.at(d) = nb.at(d - 1) * shape.ne.at(d - 1);
        return bb.View(t, shape, nb, first * n_rows * td.nb.at(dim));
      };
      std::array<TensorId, ir::kMaxSources> mapped{};
      mapped[0] = slice(res_all, 2);
      mapped[1] = slice(key_all, 1);
      mapped[2] = slice(val_all, 1);
      mapped[3] = nk;
      mapped[4] = nq;
      mapped[5] = nc;
      mapped[6] = cw;
      mapped[7] = idx;
      for (std::size_t o = 0; o < count; ++o) mapped[8 + o] = r.Map(hist_states[first + o]);
      const ir::PleMixParams params{
          .eps = eps_k, .conv = conv_taps, .dil = dil, .owners = static_cast<std::uint32_t>(count)};
      const TensorId chunk =
          bb.Fused(FusedKind::kPleMix, std::span(mapped).first(8 + count), params)[0];
      joined = joined.valid() ? bb.Concat(joined, chunk, 2) : chunk;
    }
    r.Set(g.node(anchor).out[0], joined);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// ------------------------------------------------------------ Gated DeltaNet

// gdn_history: an owner's history update alone (components/gdn.cc Commit:
// the state and its segment's rows into the next history, stored back to
// the state) as llmp.gdn.history.
std::optional<Match> GdnHistoryMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kCacheStore) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& st = c.node(anchor);
  const TensorId state = st.src[0];
  if (!state.valid() || c.producer(state).key != Prim(Op::kState)) {
    return std::nullopt;
  }
  const TensorId kept = st.src[1];
  if (!kept.valid()) {
    return std::nullopt;
  }
  const NodeId r3 = Made(c, kept);
  if (!Is(c, r3, Op::kReshape) || c.taken(r3) || Only(c, kept) != anchor) {
    return std::nullopt;
  }
  const TensorId c2_out = c.node(r3).src[0];
  if (!c2_out.valid()) {
    return std::nullopt;
  }
  const NodeId c2 = Made(c, c2_out);
  if (!Is(c, c2, Op::kCont) || c.taken(c2) || Only(c, c2_out) != r3) {
    return std::nullopt;
  }
  const TensorId tv_out = c.node(c2).src[0];
  if (!tv_out.valid()) {
    return std::nullopt;
  }
  const NodeId tv = Made(c, tv_out);
  if (!Is(c, tv, Op::kView) || c.taken(tv) || Only(c, tv_out) != c2) {
    return std::nullopt;
  }
  const TensorId cat_out = c.node(tv).src[0];
  if (!cat_out.valid()) {
    return std::nullopt;
  }
  const NodeId cat = Made(c, cat_out);
  if (!Is(c, cat, Op::kConcat) || c.taken(cat) || Only(c, cat_out) != tv) {
    return std::nullopt;
  }
  const ir::Node& k = c.node(cat);
  if (k.Params<ir::ConcatParams>().dim != 0) {
    return std::nullopt;
  }
  const NodeId h = Made(c, k.src[0]);
  const NodeId cont = Made(c, k.src[1]);
  if (!Is(c, h, Op::kReshape) || !Is(c, cont, Op::kCont) || c.taken(h) || c.taken(cont) ||
      Only(c, k.src[0]) != cat || Only(c, k.src[1]) != cat) {
    return std::nullopt;
  }
  if (c.node(h).src[0] != state) {
    return std::nullopt;
  }
  const NodeId tr = Made(c, c.node(cont).src[0]);
  if (!Is(c, tr, Op::kPermute) || c.taken(tr) || c.readers(c.node(cont).src[0]).size() != 1) {
    return std::nullopt;
  }
  if (c.node(tr).Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{1, 0, 2, 3}) {
    return std::nullopt;
  }
  const TensorId rows3 = c.node(tr).src[0];
  const ir::TensorDesc& rd = c.tensor(rows3);
  const std::uint64_t ch = rd.ne(0);
  const std::uint64_t n = rd.ne(1);
  if (ch == 0 || rd.ne(2) != 1 || rd.ne(3) != 1 || c.tensor(state).ne(0) % ch != 0 ||
      c.tensor(state).ne(1) != 1 || c.tensor(state).ne(2) != 1 || c.tensor(state).ne(3) != 1) {
    return std::nullopt;
  }
  const std::uint64_t taps = c.tensor(state).ne(0) / ch;
  if (c.tensor(k.src[0]).shape().ne != ir::ShapeOf({taps, ch, 1}).ne) {
    return std::nullopt;
  }
  const ir::TensorDesc& tail = c.tensor(c.node(tv).out[0]);
  const ir::TensorDesc& input = c.tensor(k.out[0]);
  if (tail.shape().ne != ir::ShapeOf({taps, ch, 1}).ne || tail.view_offset != n * input.nb[0] ||
      tail.nb[0] != input.nb[0] || tail.nb[1] != input.nb[1]) {
    return std::nullopt;
  }
  if (c.tensor(c.node(r3).out[0]).shape().ne != ir::ShapeOf({taps * ch, 1}).ne) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({h, tr, cont, cat, tv, c2, r3, anchor})) {
    return std::nullopt;
  }
  if (!st.outputs().empty() && c.external(st.out[0])) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs{st.outputs().empty() ? TensorId{} : st.out[0]};
  const std::size_t out_count = st.outputs().empty() ? 0 : 1;
  if (!b.Closed(std::span(outs).first(out_count))) {
    return std::nullopt;
  }
  const ir::GdnHistoryParams hparams{.taps = static_cast<std::uint32_t>(taps)};
  const bool with_history = n < taps;
  const ir::TensorDesc hist_d = DenseDesc(Encoding::kF32, {taps * ch, 1});
  const ir::TensorDesc rows_d = DenseDesc(rd.format.encoding, {ch, n});
  const std::array<const ir::TensorDesc*, 2> s = {&rows_d,
                                                  with_history ? &c.tensor(state) : nullptr};
  const std::array<const ir::TensorDesc*, 1> o = {&hist_d};
  if (!Has(c, ir::Fused(FusedKind::kGdnHistory), s, o, ir::ToBytes(hparams))) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    ir::Builder& b = r.builder();
    const TensorId rows = b.Reshape(r.Map(rows3), ir::ShapeOf({ch, n}));
    const TensorId hist =
        b.Fused(FusedKind::kGdnHistory, std::array{rows, with_history ? r.Map(state) : TensorId{}},
                hparams)[0];
    const ir::Node& st_node = g.node(anchor);
    r.Set(st_node.out[0], b.CacheStore(r.Map(state), hist, r.Map(st_node.src[2])));
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// gdn_conv: an owner's convolution (components/gdn.cc Emit: its input the
// history then its rows transposed, the history's store, the convolution
// and SiLU, q and k L2-normed, v; a verify's save of the three) as
// llmp.gdn.conv over the rows and the history, and the next history
// (llmp.gdn.history) stored after it.
std::optional<Match> GdnConvMatch(const MatchContext& c, NodeId anchor) {
  if (Is(c, anchor, Op::kCacheStore)) {
    return GdnHistoryMatch(c, anchor);
  }
  if (!Is(c, anchor, Op::kSsmConv) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& sc = c.node(anchor);
  const NodeId cat = Made(c, sc.src[0]);
  if (!Is(c, cat, Op::kConcat) || c.taken(cat)) {
    return std::nullopt;
  }
  const ir::Node& k = c.node(cat);
  const NodeId h = Made(c, k.src[0]);
  const NodeId cont = Made(c, k.src[1]);
  if (!Is(c, h, Op::kReshape) || !Is(c, cont, Op::kCont) || Only(c, k.src[0]) != cat ||
      Only(c, k.src[1]) != cat) {
    return std::nullopt;
  }
  const TensorId state = c.node(h).src[0];
  if (!state.valid() || c.producer(state).key != Prim(Op::kState)) {
    return std::nullopt;
  }
  const NodeId tr = Made(c, c.node(cont).src[0]);
  // (The transposition is a view of the rows a verify keeps for its save:
  // its own reader alone.)
  if (!Is(c, tr, Op::kPermute) || c.readers(c.node(cont).src[0]).size() != 1) {
    return std::nullopt;
  }
  const TensorId rows3 = c.node(tr).src[0];  // [C, n, 1]: the qkv rows (a segment's)
  const ir::TensorDesc& rd = c.tensor(rows3);
  const std::uint64_t ch = rd.ne(0);
  const std::uint64_t n = rd.ne(1);
  if (ch == 0 || rd.ne(2) != 1 || rd.ne(3) != 1 || c.tensor(state).ne(0) % ch != 0 ||
      c.tensor(state).ne(1) != 1 || c.tensor(state).ne(2) != 1 || c.tensor(state).ne(3) != 1 ||
      c.node(tr).Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{1, 0, 2, 3} ||
      k.Params<ir::ConcatParams>().dim != 0)
    return std::nullopt;
  const std::uint64_t taps = c.tensor(state).ne(0) / ch;
  if (c.tensor(k.src[0]).shape().ne != ir::ShapeOf({taps, ch, 1}).ne) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({h, tr, cont, cat, anchor})) {
    return std::nullopt;
  }
  // The history's store (none in a verify).
  NodeId store{};
  for (const NodeId r : c.readers(k.out[0])) {
    if (r == anchor) {
      continue;
    }
    const auto tv = r;
    const auto c2 = Is(c, tv, Op::kView) ? OnlyOf(c, c.node(tv).out[0], Op::kCont) : std::nullopt;
    const auto r3 = c2 ? OnlyOf(c, c.node(*c2).out[0], Op::kReshape) : std::nullopt;
    const auto st = r3 ? OnlyOf(c, c.node(*r3).out[0], Op::kCacheStore) : std::nullopt;
    if (!st || store.valid() || c.node(*st).src[0] != state ||
        c.node(*st).src[1] != c.node(*r3).out[0]) {
      return std::nullopt;
    }
    const ir::TensorDesc& tail = c.tensor(c.node(tv).out[0]);
    const ir::TensorDesc& input = c.tensor(k.out[0]);
    if (tail.shape().ne != ir::ShapeOf({taps, ch, 1}).ne || tail.view_offset != n * input.nb[0] ||
        tail.nb[0] != input.nb[0] || tail.nb[1] != input.nb[1])
      return std::nullopt;
    store = *st;
    if (!b.Add({tv, *c2, *r3, store})) {
      return std::nullopt;
    }
  }
  if (store.valid() && (!c.node(store).outputs().empty() && c.external(c.node(store).out[0]))) {
    return std::nullopt;
  }
  const auto si = Only(c, sc.out[0]);
  if (!si || !IsUnary(c, *si, ir::UnaryFn::kSilu) || !b.Add(*si)) {
    return std::nullopt;
  }
  const TensorId conv = c.node(*si).out[0];
  // q and k L2-normed, v; a verify's concatenation of the three.
  struct L2 {
    NodeId view, cont, norm, scale;
  };
  std::array<L2, 2> qk{};
  std::size_t qk_count = 0;
  NodeId v{};
  NodeId v2{};
  for (const NodeId r : c.readers(conv)) {
    if (!Is(c, r, Op::kView) || c.taken(r)) {
      return std::nullopt;
    }
    const auto ct = OnlyOf(c, c.node(r).out[0], Op::kCont);
    const auto nm = ct ? OnlyOf(c, c.node(*ct).out[0], Op::kRmsNorm) : std::nullopt;
    if (nm) {
      const auto s = Only(c, c.node(*nm).out[0]);
      if (!s || !Is(c, *s, Op::kScale)) {
        return std::nullopt;
      }
      if (qk_count == qk.size()) return std::nullopt;
      qk[qk_count++] = {r, *ct, *nm, *s};
    } else if (ct) {
      v2 = r;                 // a verify's v rows
    } else if (!v.valid()) {  // (a lone row's heads: rank 2)
      v = r;
    } else {
      return std::nullopt;
    }
  }
  if (qk_count != qk.size() || (!v.valid() && !v2.valid())) {
    return std::nullopt;
  }
  std::ranges::sort(qk, {}, &L2::view);
  for (const L2& l : qk) {
    if (!b.Add({l.view, l.cont, l.norm, l.scale})) {
      return std::nullopt;
    }
  }
  if (v.valid() && !b.Add(v)) {
    return std::nullopt;
  }
  const ir::TensorDesc& qd = c.tensor(c.node(qk[0].view).out[0]);
  const std::uint64_t head = qd.ne(0);
  const std::uint64_t hk0 = qd.ne(1);
  const std::uint64_t hk1 = c.tensor(c.node(qk[1].view).out[0]).ne(1);
  const std::uint64_t qk_ch = (hk0 + hk1) * head;
  const float eps = c.node(qk[0].norm).Params<ir::NormParams>().eps;
  const float scale = ScaleOf(c, qk[0].scale);
  if (head == 0 || hk0 == 0 || hk1 == 0 || hk1 % hk0 != 0 || qk_ch >= ch ||
      (v.valid() && (hk1 != hk0 || (ch - qk_ch) % head != 0))) {
    return std::nullopt;
  }
  const std::array<std::uint64_t, 2> hks{hk0, hk1};
  const std::array<std::uint64_t, 2> qk_offs{0, head * hk0 * 4};
  for (std::size_t i = 0; i < qk.size(); ++i) {
    const L2& l = qk[i];
    const ir::TensorDesc& td = c.tensor(c.node(l.view).out[0]);
    const auto sp = c.node(l.scale).Params<ir::ScaleParams>();
    if (td.shape().ne != ir::ShapeOf({head, hks[i], n, 1}).ne || td.view_offset != qk_offs[i] ||
        td.nb[0] != 4 || td.nb[1] != head * 4 || td.nb[2] != ch * 4 ||
        c.node(l.norm).Params<ir::NormParams>().eps != eps || sp.scale != scale || sp.bias != 0.0F)
      return std::nullopt;
  }
  if (v.valid()) {
    const ir::TensorDesc& vd = c.tensor(c.node(v).out[0]);
    if (vd.shape().ne != ir::ShapeOf({head, (ch - qk_ch) / head, n, 1}).ne ||
        vd.view_offset != qk_ch * 4 || vd.nb[0] != 4 || vd.nb[1] != head * 4 || vd.nb[2] != ch * 4)
      return std::nullopt;
  }
  // A verify's save (or a Householder/rectangular GDP recurrence's packed
  // [ch, n] input): q and k rows concatenated, then v's.
  NodeId saved{};
  if (v2.valid()) {
    const auto cv = OnlyOf(c, c.node(v2).out[0], Op::kCont);
    std::array<NodeId, 2> rq{};
    for (std::size_t i = 0; i < qk.size(); ++i) {
      const L2& l = qk[i];
      // The save's [head * hks[i], n] rows (beside, in the key-grouped
      // value-head order, the recurrence's repeat's packing copy).
      std::optional<NodeId> rs;
      for (const NodeId r : c.readers(c.node(l.scale).out[0])) {
        if (Is(c, r, Op::kReshape) &&
            c.tensor(c.node(r).out[0]).shape().ne == ir::ShapeOf({head * hks[i], n}).ne)
          rs = r;
      }
      if (!rs) return std::nullopt;
      rq[i] = *rs;
    }
    // q's and k's rows joined, then v's. For standard GDN (v.valid()), this is
    // a verify's save alone (no reader); for rectangular/Householder GDP
    // (!v.valid()), saved is the packed [ch, n] input to kGdpRecurrenceF32.
    const auto cc1 = OnlyOf(c, c.node(rq[0]).out[0], Op::kConcat);
    const auto cc2 = cc1 ? OnlyOf(c, c.node(*cc1).out[0], Op::kConcat) : std::nullopt;
    if (!cv || !cc1 || !cc2 || Only(c, c.node(rq[1]).out[0]) != *cc1 ||
        Only(c, c.node(*cv).out[0]) != *cc2 ||
        (v.valid() && !c.readers(c.node(*cc2).out[0]).empty())) {
      return std::nullopt;
    }
    const ir::TensorDesc& vrows = c.tensor(c.node(v2).out[0]);
    const ir::Node& first_cat = c.node(*cc1);
    const ir::Node& last_cat = c.node(*cc2);
    if (c.tensor(c.node(rq[0]).out[0]).shape().ne != ir::ShapeOf({head * hk0, n}).ne ||
        c.tensor(c.node(rq[1]).out[0]).shape().ne != ir::ShapeOf({head * hk1, n}).ne ||
        first_cat.Params<ir::ConcatParams>().dim != 0 || first_cat.src[0] != c.node(rq[0]).out[0] ||
        first_cat.src[1] != c.node(rq[1]).out[0] || last_cat.Params<ir::ConcatParams>().dim != 0 ||
        last_cat.src[0] != first_cat.out[0] || last_cat.src[1] != c.node(*cv).out[0] ||
        vrows.shape().ne != ir::ShapeOf({ch - qk_ch, n}).ne || vrows.view_offset != qk_ch * 4 ||
        vrows.nb[0] != 4 || vrows.nb[1] != ch * 4 ||
        c.tensor(last_cat.out[0]).shape().ne != ir::ShapeOf({ch, n}).ne)
      return std::nullopt;
    const NodeId c1 = *cc1;
    saved = *cc2;
    const std::array<NodeId, 6> verify = {rq[0], rq[1], c1, v2, *cv, saved};
    for (const NodeId x : verify) {
      if (!b.Add(x)) return std::nullopt;
    }
  }
  // The rows as the products made them, [C, n].
  if (!store.valid() && !v2.valid()) {
    return std::nullopt;  // neither a step nor a verify
  }
  // Nothing between the history's store and the convolution touches the
  // history (the store now follows the convolution).
  if (store.valid() && !Undisturbed(c, b, store, anchor, c.graph().root(state))) {
    return std::nullopt;
  }
  std::array<TensorId, 5> outs{};
  std::size_t out_count = 0;
  if (v.valid()) {
    outs[out_count++] = c.node(qk[0].scale).out[0];
    outs[out_count++] = c.node(qk[1].scale).out[0];
    outs[out_count++] = c.node(v).out[0];
  }
  if (saved.valid()) outs[out_count++] = c.node(saved).out[0];
  if (store.valid()) outs[out_count++] = c.node(store).out[0];
  if (!b.Closed(std::span(outs).first(out_count))) {
    return std::nullopt;
  }
  const ir::GdnConvParams params{.eps = eps,
                                 .scale = scale,
                                 .qk_channels = static_cast<std::uint32_t>(qk_ch),
                                 .head = static_cast<std::uint32_t>(head)};
  const TensorId w = sc.src[1];
  const ir::TensorDesc rows_d = DenseDesc(rd.format.encoding, {ch, n});
  const ir::TensorDesc conv_d = DenseDesc(Encoding::kF32, {ch, n});
  {
    const std::array<const ir::TensorDesc*, 3> s = {&rows_d, &c.tensor(state), &c.tensor(w)};
    const std::array<const ir::TensorDesc*, 1> o = {&conv_d};
    if (!Has(c, ir::Fused(FusedKind::kGdnConv), s, o, ir::ToBytes(params))) {
      return std::nullopt;
    }
  }
  const ir::GdnHistoryParams hparams{.taps = static_cast<std::uint32_t>(taps)};
  const bool with_history = n < taps;
  if (store.valid()) {
    const ir::TensorDesc hist_d = DenseDesc(Encoding::kF32, {taps * ch, 1});
    const std::array<const ir::TensorDesc*, 2> s = {&rows_d,
                                                    with_history ? &c.tensor(state) : nullptr};
    const std::array<const ir::TensorDesc*, 1> o = {&hist_d};
    if (!Has(c, ir::Fused(FusedKind::kGdnHistory), s, o, ir::ToBytes(hparams))) {
      return std::nullopt;
    }
  }
  const std::array<NodeId, 3> q_k_v = {qk[0].scale, qk[1].scale, v};
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    ir::Builder& b = r.builder();
    const TensorId rows = b.Reshape(r.Map(rows3), ir::ShapeOf({ch, n}));
    const TensorId out =
        b.Fused(FusedKind::kGdnConv, std::array{rows, r.Map(state), r.Map(w)}, params)[0];
    if (store.valid()) {
      const ir::Node& st = g.node(store);
      const TensorId hist =
          b.Fused(FusedKind::kGdnHistory,
                  std::array{rows, with_history ? r.Map(state) : TensorId{}}, hparams)[0];
      r.Set(st.out[0], b.CacheStore(r.Map(state), hist, r.Map(st.src[2])));
    }
    if (v.valid()) {
      const std::uint64_t e = 4;
      for (std::size_t i = 0; i < 3; ++i) {
        const ir::TensorDesc& od = g.tensor(g.node(q_k_v[i]).out[0]);
        const std::uint64_t first = [&] -> std::uint64_t {
          if (i == 0) return 0;
          if (i == 1) return hk0 * head;
          return qk_ch;
        }();
        r.Set(g.node(q_k_v[i]).out[0],
              b.View(out, od.shape(), {e, head * e, ch * e, ch * n * e}, first * e));
      }
    }
    if (saved.valid()) {
      r.Set(g.node(saved).out[0], out);
    }
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// A Gated DeltaNet layer's gates chain at its alpha add (components/gdn.cc
// Emit): alpha's product reshaped, plus dt_bias, softplus, times A,
// reshaped; and beta's, the next sigmoid of a reshaped product of the same
// input.
namespace {
struct GatesChain {
  NodeId alpha, ra, sp, ma, rg, beta, rb, sb;
  TensorId dt, a;
};
std::optional<GatesChain> ParseGates(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kAdd) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& ad = c.node(anchor);
  const NodeId ra = Made(c, ad.src[0]);
  if (!Is(c, ra, Op::kReshape) || !Parameter(c, ad.src[1]) || Only(c, ad.src[0]) != anchor) {
    return std::nullopt;
  }
  const NodeId alpha = Made(c, c.node(ra).src[0]);
  if (!Is(c, alpha, Op::kMatMul) || Only(c, c.node(ra).src[0]) != ra) {
    return std::nullopt;
  }
  const auto sp = Only(c, ad.out[0]);
  if (!sp || !IsUnary(c, *sp, ir::UnaryFn::kSoftplus)) {
    return std::nullopt;
  }
  const auto ma = OnlyOf(c, c.node(*sp).out[0], Op::kMul);
  if (!ma || !Parameter(c, c.node(*ma).src[1])) {
    return std::nullopt;
  }
  const auto rg = OnlyOf(c, c.node(*ma).out[0], Op::kReshape);
  if (!rg) {
    return std::nullopt;
  }
  const TensorId x = c.node(alpha).src[1];
  for (const NodeId r : c.readers(x)) {
    if (r == alpha || !Is(c, r, Op::kMatMul)) {
      continue;
    }
    const auto rr = OnlyOf(c, c.node(r).out[0], Op::kReshape);
    const auto s = rr ? Only(c, c.node(*rr).out[0]) : std::nullopt;
    if (s && IsUnary(c, *s, ir::UnaryFn::kSigmoid) &&
        c.tensor(c.node(*rr).out[0]).ne(1) == c.tensor(c.node(*rg).out[0]).ne(1) && *s > *rg) {
      return GatesChain{.alpha = alpha,
                        .ra = ra,
                        .sp = *sp,
                        .ma = *ma,
                        .rg = *rg,
                        .beta = r,
                        .rb = *rr,
                        .sb = *s,
                        .dt = ad.src[1],
                        .a = c.node(*ma).src[1]};
    }
  }
  return std::nullopt;
}
}  // namespace

// gdn_gates: a verify's gates (the decay's log and beta) as llmp.gdn.gates
// over the alpha and beta products, at beta's place.
std::optional<Match> GdnGatesMatch(const MatchContext& c, NodeId anchor) {
  if (c.shape() == nullptr || c.shape()->phase != Phase::kVerify) {
    return std::nullopt;
  }
  const auto chain = ParseGates(c, anchor);
  if (!chain) return std::nullopt;
  const GatesChain g0 = *chain;
  Building b(c);
  if (!b.Add({g0.ra, anchor, g0.sp, g0.ma, g0.rg, g0.rb, g0.sb})) {
    return std::nullopt;
  }
  const TensorId gate = c.node(g0.rg).out[0];
  const TensorId bout = c.node(g0.sb).out[0];
  for (const NodeId r : c.readers(gate)) {
    if (r < g0.sb) return std::nullopt;
  }
  const std::array<TensorId, 2> outs = {gate, bout};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const std::array<TensorId, 4> s = {c.node(g0.alpha).out[0], c.node(g0.beta).out[0], g0.dt, g0.a};
  const std::array<const ir::TensorDesc*, 2> o = {&c.tensor(gate), &c.tensor(bout)};
  if (!Has(c, ir::Fused(FusedKind::kGdnGates), Descs(c, s), o, {})) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(g0.sb));
    const std::array<TensorId, 4> src = {r.Map(g.node(g0.alpha).out[0]),
                                         r.Map(g.node(g0.beta).out[0]), r.Map(g0.dt), r.Map(g0.a)};
    const ir::Outputs outs = r.builder().Fused(FusedKind::kGdnGates, src);
    r.Set(g.node(g0.rg).out[0], outs[0]);
    r.Set(g.node(g0.sb).out[0], outs[1]);
  };
  return b.Finish({{g0.sb, 0}}, std::move(emit));
}

// gdn_gate_products (GDNP3): the gates chain with both of its products (of
// one input, 16-bit weights, read by nothing else) as one
// llmp.gdn.gate_products at beta's place, in any phase its capability takes
// (the rows it measured a win from); elsewhere gdn_gates (a verify) or the
// products and the elementwise chain stay.
std::optional<Match> GdnGateProductsMatch(const MatchContext& c, NodeId anchor) {
  const auto chain = ParseGates(c, anchor);
  if (!chain) return std::nullopt;
  const GatesChain g0 = *chain;
  const ir::Node& an = c.node(g0.alpha);
  const ir::Node& bn = c.node(g0.beta);
  if (an.nsrc != 2 || bn.nsrc != 2 || an.src[1] != bn.src[1] || !Parameter(c, an.src[0]) ||
      !Parameter(c, bn.src[0]) || Only(c, bn.out[0]) != std::optional<NodeId>{g0.rb})
    return std::nullopt;
  Building b(c);
  if (!b.Add({g0.alpha, g0.ra, anchor, g0.sp, g0.ma, g0.rg, g0.beta, g0.rb, g0.sb})) {
    return std::nullopt;
  }
  const TensorId gate = c.node(g0.rg).out[0];
  const TensorId bout = c.node(g0.sb).out[0];
  for (const NodeId r : c.readers(gate)) {
    if (r < g0.sb) return std::nullopt;
  }
  const std::array<TensorId, 2> outs = {gate, bout};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const std::array<TensorId, 5> s = {an.src[1], an.src[0], bn.src[0], g0.dt, g0.a};
  const std::array<const ir::TensorDesc*, 2> o = {&c.tensor(gate), &c.tensor(bout)};
  if (!Has(c, ir::Fused(FusedKind::kGdnGateProducts), Descs(c, s), o, {})) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(g0.sb));
    const std::array<TensorId, 5> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2]), r.Map(s[3]),
                                         r.Map(s[4])};
    const ir::Outputs made = r.builder().Fused(FusedKind::kGdnGateProducts, src);
    r.Set(g.node(g0.rg).out[0], made[0]);
    r.Set(g.node(g0.sb).out[0], made[1]);
  };
  return b.Finish({{g0.sb, 0}}, std::move(emit));
}

// gdn_step: an owner's recurrence and its state's store (or a verify's
// recurrence alone) as llmp.gdn.step, the state written in place.
std::optional<Match> GdnStepMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kGatedDeltaNet) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& gd = c.node(anchor);
  // An F16 state (components/gdn.cc's state_encoding) reaches the
  // recurrence through its widening conversion, which the kernel's loads take.
  NodeId widen = Made(c, gd.src[5]);
  if (Is(c, widen, Op::kConvert)) {
    if (Only(c, gd.src[5]) != anchor || c.tensor(gd.src[5]).format.encoding != Encoding::kF32) {
      return std::nullopt;
    }
  } else {
    widen = NodeId{};
  }
  const TensorId shaped = widen.valid() ? c.node(widen).src[0] : gd.src[5];
  const NodeId sr = Made(c, shaped);
  if (!Is(c, sr, Op::kReshape) || Only(c, shaped) != (widen.valid() ? widen : anchor)) {
    return std::nullopt;
  }
  const TensorId state = c.node(sr).src[0];
  const Encoding state_enc = c.tensor(state).format.encoding;
  const bool widened_ok = widen.valid()
                              ? (state_enc == Encoding::kF16 || state_enc == Encoding::kQ16_0)
                              : (state_enc == Encoding::kF32);
  if (c.producer(state).key != Prim(Op::kState) || !widened_ok) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({sr, anchor}) || (widen.valid() && !b.Add(widen))) {
    return std::nullopt;
  }
  // Optional single-reader Cont [d, 1, hk, n] -> Repeat [d, H / hk, hk, n] ->
  // Reshape [d, H, n, 1] (components/gdn.cc GroupedKeys) on both q and k:
  // unwrap when both reach contiguous-row [d, hk, n, 1] views with identical
  // strides (AcceptsGdnStep's q_op->memory->nb == k_op->memory->nb).
  TensorId q_src = gd.src[0];
  TensorId k_src = gd.src[1];
  bool grouped = false;
  {
    const ir::TensorDesc& vd = c.tensor(gd.src[2]);
    const std::uint64_t head = vd.ne(0);
    const std::uint64_t hv = vd.ne(1);
    const std::uint64_t n = vd.ne(2);
    struct Unwrapped {
      TensorId src{};
      std::array<NodeId, 3> nodes{};
    };
    const auto unwrap = [&](TensorId t) -> std::optional<Unwrapped> {
      const NodeId rs = Made(c, t);
      if (!Is(c, rs, Op::kReshape) || Only(c, t) != anchor || c.taken(rs) ||
          c.tensor(t).shape().ne != ir::ShapeOf({head, hv, n, 1}).ne) {
        return std::nullopt;
      }
      const TensorId rep_out = c.node(rs).src[0];
      const NodeId rep = Made(c, rep_out);
      if (!Is(c, rep, Op::kRepeat) || Only(c, rep_out) != rs || c.taken(rep)) {
        return std::nullopt;
      }
      const TensorId cont_out = c.node(rep).src[0];
      const NodeId cont = Made(c, cont_out);
      if (!Is(c, cont, Op::kCont) || Only(c, cont_out) != rep || c.taken(cont)) {
        return std::nullopt;
      }
      const TensorId base = c.node(cont).src[0];
      const ir::TensorDesc& bd = c.tensor(base);
      const std::uint64_t hk = bd.ne(1);
      if (hk == 0 || hv <= hk || hv % hk != 0 || bd.format.encoding != Encoding::kF32 ||
          bd.format.layout != format::Layout::kDense ||
          bd.shape().ne != ir::ShapeOf({head, hk, n, 1}).ne || bd.nb[0] != sizeof(float) ||
          bd.view_offset % sizeof(float) != 0 ||
          c.tensor(cont_out).shape().ne != ir::ShapeOf({head, 1, hk, n}).ne ||
          c.tensor(rep_out).shape().ne != ir::ShapeOf({head, hv / hk, hk, n}).ne) {
        return std::nullopt;
      }
      return Unwrapped{.src = base, .nodes = {cont, rep, rs}};
    };
    if (vd.ne(3) == 1) {
      const auto uq = unwrap(gd.src[0]);
      const auto uk = unwrap(gd.src[1]);
      if (uq && uk && uq->nodes[2] != uk->nodes[2] &&
          c.tensor(uq->src).shape().ne == c.tensor(uk->src).shape().ne &&
          c.tensor(uq->src).nb == c.tensor(uk->src).nb &&
          b.Add({uq->nodes[0], uq->nodes[1], uq->nodes[2], uk->nodes[0], uk->nodes[1],
                 uk->nodes[2]})) {
        q_src = uq->src;
        k_src = uk->src;
        grouped = true;
      }
    }
  }
  NodeId store{};
  TensorId idx{};
  if (const auto rs = OnlyOf(c, gd.out[1], Op::kReshape)) {
    const auto st = OnlyOf(c, c.node(*rs).out[0], Op::kCacheStore);
    if (!st || c.node(*st).src[0] != state || !b.Add({*rs, *st})) {
      return std::nullopt;
    }
    store = *st;
    idx = c.node(*st).src[2];
  } else if (!c.readers(gd.out[1]).empty() || c.external(gd.out[1])) {
    return std::nullopt;
  }
  const bool write = store.valid();
  const NodeId place = write ? store : anchor;
  for (const NodeId r : c.readers(gd.out[0])) {
    if (r < place) return std::nullopt;
  }
  if (write && !Undisturbed(c, b, anchor, store, c.graph().root(state))) {
    return std::nullopt;
  }
  std::array<TensorId, 2> outs{gd.out[0], write ? c.node(store).out[0] : TensorId{}};
  const std::size_t out_count = write ? 2 : 1;
  if (!b.Closed(std::span(outs).first(out_count))) {
    return std::nullopt;
  }
  const bool state_only = write && c.readers(gd.out[0]).empty() && !c.external(gd.out[0]);
  const ir::GdnStepParams params{.write = write, .state_only = state_only, .grouped = grouped};
  std::array<TensorId, 7> src{q_src, k_src, gd.src[2], gd.src[3], gd.src[4], state, idx};
  const std::size_t source_count = write ? 7 : 6;
  std::array<const ir::TensorDesc*, 7> source_descs{};
  for (std::size_t i = 0; i < source_count; ++i) source_descs[i] = &c.tensor(src[i]);
  std::array<const ir::TensorDesc*, 2> output_descs{&c.tensor(gd.out[0]),
                                                    write ? &c.tensor(state) : nullptr};
  if (!c.view().HasCandidate(ir::Fused(FusedKind::kGdnStep),
                             std::span(source_descs).first(source_count),
                             std::span(output_descs).first(out_count), ir::ToBytes(params))) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    std::array<TensorId, 7> s{};
    for (std::size_t i = 0; i < source_count; ++i) s[i] = r.Map(src[i]);
    const ir::Outputs out =
        r.builder().Fused(FusedKind::kGdnStep, std::span(s).first(source_count), params);
    r.Set(g.node(anchor).out[0], out[0]);
    if (write) r.Set(g.node(store).out[0], out[1]);
  };
  return b.Finish({{place, 0}}, std::move(emit));
}

// gdn_owners (round 1): one Gated DeltaNet layer's decode as round 0 left
// it, per owner o of O with n rows each (components/gdn.cc Emit): its rows
// (a view at row o · n of the joined qkv rows X, reshaped), llmp.gdn.conv
// over them and its history, llmp.gdn.history and the history's store, the
// q, k and v views of the convolution (q and k repeated in place for
// key-grouped value heads: Cont, Repeat, Reshape), llmp.gdn.step writing
// its state over them and its gate and beta rows; and the attentions joined
// along the rows by a chain of concatenations (or read by nothing). Becomes
// the owner cohort's kGdnOwnersConv and kGdnOwnersStep (each over at most
// kGdnOwnersMax owners, the groups' attentions joined) at the chain's last
// node, each owner's arithmetic its per-owner kernels'. A verify (no
// stores, a save of the convolution) never matches.
std::optional<Match> GdnOwnersMatch(const MatchContext& c, NodeId anchor) {
  const auto fused = [&](NodeId n, FusedKind kind) {
    return n.valid() && c.node(n).key == ir::Fused(kind);
  };
  if (!fused(anchor, FusedKind::kGdnConv) || c.taken(anchor)) return std::nullopt;
  const auto reshape0 = Made(c, c.node(anchor).src[0]);
  if (!Is(c, reshape0, Op::kReshape)) return std::nullopt;
  // The joined rows X [C, O · n, 1], and each owner's view of them in
  // owner order (none for a lone owner: X itself).
  const TensorId first_rows = c.node(reshape0).src[0];
  const NodeId first_view = Made(c, first_rows);
  const bool lone = !Is(c, first_view, Op::kView);
  const TensorId x = lone ? first_rows : c.node(first_view).src[0];
  if (!x.valid()) return std::nullopt;
  const ir::TensorDesc& xd = c.tensor(x);
  const ir::TensorDesc& rd = c.tensor(first_rows);
  const std::uint64_t ch = xd.ne(0);
  const std::uint64_t n = rd.ne(1);
  if (ch == 0 || n == 0 || xd.ne(2) != 1 || xd.ne(3) != 1 || rd.ne(0) != ch || rd.ne(2) != 1 ||
      xd.ne(1) % n != 0 || !ir::IsContiguous(xd))
    return std::nullopt;
  const std::uint64_t owners = xd.ne(1) / n;
  if (owners > 255 || (lone && owners != 1)) return std::nullopt;
  // Decode rows (n == 1, write) or verify rows (1 <= n <= 16, read-only) with
  // several owners, plus single-owner T == 1 KDA decode (g_dim == head,
  // checked once g_dim is known below).
  if (owners == 0 || n > 16) return std::nullopt;
  Building b(c);
  std::vector<NodeId> views(owners);
  if (lone) {
    if (c.readers(x).size() != 1 || c.kept(x)) return std::nullopt;
  } else {
    for (const NodeId r : c.readers(x)) {
      if (!Is(c, r, Op::kView)) return std::nullopt;
      const ir::TensorDesc& vd = c.tensor(c.node(r).out[0]);
      if (vd.shape().ne != rd.shape().ne || vd.nb[0] != xd.nb[0] || vd.nb[1] != xd.nb[1] ||
          vd.view_offset % (n * xd.nb[1]) != 0)
        return std::nullopt;
      // In a verify wave, qkv also has per-owner save views (View -> Reshape
      // -> external save, no kGdnConv reader): leave those views untouched.
      const auto r_readers = c.readers(c.node(r).out[0]);
      const NodeId rs = r_readers.size() == 1 ? r_readers.front() : NodeId{};
      bool feeds_conv = false;
      if (Is(c, rs, Op::kReshape)) {
        for (const NodeId rr : c.readers(c.node(rs).out[0])) {
          if (fused(rr, FusedKind::kGdnConv) && c.node(rr).src[0] == c.node(rs).out[0]) {
            feeds_conv = true;
            break;
          }
        }
      }
      if (!feeds_conv) continue;
      const std::uint64_t o = vd.view_offset / (n * xd.nb[1]);
      if (o >= owners || views[o].valid()) return std::nullopt;
      views[o] = r;
    }
    if (views[0] != first_view || c.kept(x) ||
        !std::ranges::all_of(views, [](NodeId v) { return v.valid(); }))
      return std::nullopt;
  }
  // Each owner's chain.
  struct Owner {
    TensorId history, state, attn, conv_out;
    bool save_conv = false;
  };
  std::vector<Owner> chain(owners);
  TensorId w{};
  TensorId idx{};
  TensorId gate{};
  TensorId beta{};
  ir::GdnConvParams params{};
  std::uint64_t head = 0;
  std::uint64_t hk = 0;
  std::uint64_t hv = 0;
  int grouped = -1;
  bool cohort_write = true;
  const auto only = [&](TensorId t) -> NodeId {
    const auto r = Only(c, t);
    return r ? *r : NodeId{};
  };
  // A gate's or beta's rows of owner o: the tensor itself for a lone owner,
  // else a view at row o · n of the joined [1, H, O · n, 1].
  const auto gate_rows = [&](TensorId t, std::uint64_t o, TensorId& root, NodeId step) {
    if (lone) {
      if (root.valid() && root != t) return false;
      root = t;
      return true;
    }
    const NodeId v = Made(c, t);
    if (!Is(c, v, Op::kView)) return false;
    if (only(t) == step && !c.external(t) && !c.kept(t)) {
      if (!b.Add(v)) return false;
    }
    const TensorId joined = c.node(v).src[0];
    if (root.valid() && root != joined) return false;
    root = joined;
    const ir::TensorDesc& jd = c.tensor(joined);
    const ir::TensorDesc& td = c.tensor(t);
    return (jd.ne(0) == 1 || jd.ne(0) == head) && jd.ne(2) == owners * n && jd.ne(3) == 1 &&
           td.shape().ne == ir::ShapeOf({jd.ne(0), jd.ne(1), n, 1}).ne && td.nb[0] == jd.nb[0] &&
           td.nb[1] == jd.nb[1] && td.nb[2] == jd.nb[2] && td.view_offset == o * n * jd.nb[2];
  };
  for (std::uint64_t o = 0; o < owners; ++o) {
    Owner& own = chain[o];
    // (The views and reshapes stay: bf16_rows may make them again over its
    // BF16 rows, which the cohort then reads through X.)
    const TensorId rows3 = lone ? x : c.node(views[o]).out[0];
    const auto readers = c.readers(rows3);
    const NodeId reshape = readers.size() == 1 ? readers.front() : NodeId{};
    if (!Is(c, reshape, Op::kReshape) || c.kept(rows3)) return std::nullopt;
    const TensorId rows = c.node(reshape).out[0];
    if (c.tensor(rows).shape().ne != ir::ShapeOf({ch, n}).ne || c.kept(rows) || c.external(rows))
      return std::nullopt;
    NodeId conv{};
    NodeId hist{};
    for (const NodeId r : c.readers(rows)) {
      if (fused(r, FusedKind::kGdnConv) && !conv.valid() && c.node(r).src[0] == rows) {
        conv = r;
      } else if (fused(r, FusedKind::kGdnHistory) && !hist.valid() && c.node(r).src[0] == rows) {
        hist = r;
      } else {
        return std::nullopt;
      }
    }
    if (!conv.valid() || (o == 0 && conv != anchor)) return std::nullopt;
    if (o == 0) {
      cohort_write = hist.valid();
      if (cohort_write && n != 1) return std::nullopt;
    } else if (hist.valid() != cohort_write) {
      return std::nullopt;
    }
    if (!b.Add(conv) || (cohort_write && !b.Add(hist))) return std::nullopt;
    const ir::Node& cv = c.node(conv);
    own.history = cv.src[1];
    own.conv_out = cv.out[0];
    own.save_conv = c.external(cv.out[0]) || c.kept(cv.out[0]);
    if (own.save_conv && cohort_write) return std::nullopt;
    if (!own.history.valid() || c.producer(own.history).key != Prim(Op::kState)) {
      return std::nullopt;
    }
    const auto cp = cv.Params<ir::GdnConvParams>();
    if (o == 0) {
      w = cv.src[2];
      params = cp;
    } else if (cv.src[2] != w || cp.eps != params.eps || cp.scale != params.scale ||
               cp.qk_channels != params.qk_channels || cp.head != params.head) {
      return std::nullopt;
    }
    if (cohort_write) {
      // The history: its next value stored over it (the decode's).
      const ir::Node& hn = c.node(hist);
      const std::uint32_t taps = hn.Params<ir::GdnHistoryParams>().taps;
      if (c.tensor(w).ne(0) != std::uint64_t{taps} + 1 ||
          hn.src[1] != (n < taps ? own.history : TensorId{}))
        return std::nullopt;
      const NodeId store = only(hn.out[0]);
      if (!Is(c, store, Op::kCacheStore) || c.node(store).src[0] != own.history ||
          c.node(store).src[1] != hn.out[0] || !b.Add(store))
        return std::nullopt;
      if (o == 0) idx = c.node(store).src[2];
      if (c.node(store).src[2] != idx || !idx.valid()) return std::nullopt;
    }
    // q, k and v: views of the convolution.
    std::array<NodeId, 3> qkv{};
    for (const NodeId r : c.readers(cv.out[0])) {
      if (!Is(c, r, Op::kView) || c.taken(r)) return std::nullopt;
      const ir::TensorDesc& vd = c.tensor(c.node(r).out[0]);
      if (head == 0) {
        head = vd.ne(0);
        hk = cp.qk_channels / 2 / std::max<std::uint32_t>(cp.head, 1);
      }
      const std::array<std::uint64_t, 4> nb{4, head * 4, ch * 4, ch * n * 4};
      if (vd.ne(0) != head || vd.ne(2) != n || vd.ne(3) != 1 || vd.nb != nb) return std::nullopt;
      const std::uint64_t at = vd.view_offset / 4;
      const std::size_t which = [&] -> std::size_t {
        if (at == 0) return 0;
        if (at == hk * head) return 1;
        if (at == 2 * hk * head) return 2;
        return 3;
      }();
      if (which == 3 || qkv[which].valid() || vd.view_offset % 4 != 0) return std::nullopt;
      if (which < 2 && vd.ne(1) != hk) return std::nullopt;
      if (which == 2) {
        if (hv != 0 && vd.ne(1) != hv) return std::nullopt;
        hv = vd.ne(1);
      }
      qkv[which] = r;
    }
    if (!qkv[0].valid() || !qkv[1].valid() || !qkv[2].valid() || head != cp.head ||
        2 * hk * head != cp.qk_channels || ch != ((2 * hk) + hv) * head || hv % hk != 0 ||
        !b.Add({qkv[0], qkv[1], qkv[2]}))
      return std::nullopt;
    // The recurrence: q and k directly (tiled) or repeated (key-grouped).
    const NodeId step = only(c.node(qkv[2]).out[0]);
    if (!fused(step, FusedKind::kGdnStep) || !b.Add(step)) return std::nullopt;
    const ir::Node& st = c.node(step);
    const auto sp_in = st.Params<ir::GdnStepParams>();
    if (sp_in.write != cohort_write || st.src[2] != c.node(qkv[2]).out[0]) return std::nullopt;
    if (cohort_write) {
      if (st.nsrc != 7 || st.src[6] != idx) return std::nullopt;
    } else {
      if (st.nsrc != 6) return std::nullopt;
    }
    const bool step_grouped = sp_in.grouped;
    for (std::size_t i = 0; i < 2; ++i) {
      const TensorId view = c.node(qkv[i]).out[0];
      if (st.src[i] == view) {
        if (only(view) != step) return std::nullopt;
        const int mode = (step_grouped && hv != hk) ? 1 : 0;
        if (grouped != -1 && grouped != mode) return std::nullopt;
        grouped = mode;
        continue;
      }
      if (step_grouped) return std::nullopt;
      // Cont [d, 1, hk, n], Repeat [d, H / hk, hk, n], Reshape [d, H, n, 1].
      const NodeId cont = only(view);
      const NodeId rep = Is(c, cont, Op::kCont) ? only(c.node(cont).out[0]) : NodeId{};
      const NodeId rs = Is(c, rep, Op::kRepeat) ? only(c.node(rep).out[0]) : NodeId{};
      if (!Is(c, rs, Op::kReshape) || c.node(rs).out[0] != st.src[i] || only(st.src[i]) != step ||
          grouped == 0 || hv == hk ||
          c.tensor(c.node(cont).out[0]).shape().ne != ir::ShapeOf({head, 1, hk, n}).ne ||
          c.tensor(c.node(rep).out[0]).shape().ne != ir::ShapeOf({head, hv / hk, hk, n}).ne ||
          c.tensor(st.src[i]).shape().ne != ir::ShapeOf({head, hv, n, 1}).ne ||
          !b.Add({cont, rep, rs}))
        return std::nullopt;
      grouped = 1;
    }
    own.state = st.src[5];
    if (!own.state.valid() || c.producer(own.state).key != Prim(Op::kState) ||
        !gate_rows(st.src[3], o, gate, step) || !gate_rows(st.src[4], o, beta, step))
      return std::nullopt;
    if (cohort_write) {
      if (st.nout != 2 || !c.readers(st.out[1]).empty() || c.external(st.out[1])) {
        return std::nullopt;
      }
    } else if (st.nout != 1) {
      return std::nullopt;
    }
    own.attn = st.out[0];
  }
  const std::uint64_t g_dim = gate.valid() ? c.tensor(gate).ne(0) : 0;
  if (owners < 2 && (n != 1 || !cohort_write || g_dim != head)) return std::nullopt;
  if (grouped < 0 || (g_dim != 1 && g_dim != head) ||
      c.tensor(gate).shape().ne != ir::ShapeOf({g_dim, hv, owners * n, 1}).ne ||
      c.tensor(beta).shape().ne != ir::ShapeOf({1, hv, owners * n, 1}).ne)
    return std::nullopt;
  // Every owner's own state and history.
  std::set<TensorId> roots;
  for (const Owner& own : chain) {
    if (!roots.insert(c.graph().root(own.history)).second ||
        !roots.insert(c.graph().root(own.state)).second)
      return std::nullopt;
  }
  // The attentions joined along the rows in owner order, or read by nothing.
  TensorId joined = chain[0].attn;
  if (owners > 1 && !c.readers(chain[0].attn).empty()) {
    for (std::uint64_t o = 1; o < owners; ++o) {
      const NodeId cat = only(joined);
      if (!Is(c, cat, Op::kConcat) || c.node(cat).Params<ir::ConcatParams>().dim != 2 ||
          c.node(cat).src[0] != joined || c.node(cat).src[1] != chain[o].attn ||
          only(chain[o].attn) != cat || !b.Add(cat))
        return std::nullopt;
      joined = c.node(cat).out[0];
    }
  } else if (owners > 1) {
    for (const Owner& own : chain) {
      if (!c.readers(own.attn).empty() || c.external(own.attn)) return std::nullopt;
    }
    joined = TensorId{};
  }
  std::vector<TensorId> outs;
  outs.reserve(1 + owners);
  if (joined.valid()) outs.push_back(joined);
  for (const Owner& own : chain) {
    if (own.save_conv) outs.push_back(own.conv_out);
  }
  if (!b.Closed(outs)) return std::nullopt;
  // The owner groups' nodes, each queried.
  const std::uint32_t group = ir::kGdnOwnersMax;
  const ir::GdnOwnersStepParams step_params{.owners = 0,
                                            .k_heads = static_cast<std::uint32_t>(hk),
                                            .head = static_cast<std::uint32_t>(head),
                                            .grouped = grouped == 1,
                                            .read_only = !cohort_write};
  const auto query = [&](std::uint32_t count) {
    const ir::TensorDesc rows_d = DenseDesc(xd.format.encoding, {ch, count * n});
    const ir::TensorDesc conv_d = DenseDesc(Encoding::kF32, {ch, count * n});
    const ir::TensorDesc gate_d = DenseDesc(Encoding::kF32, {g_dim, hv, count * n, 1});
    const ir::TensorDesc beta_d = DenseDesc(Encoding::kF32, {1, hv, count * n, 1});
    const ir::TensorDesc attn_d = DenseDesc(Encoding::kF32, {head, hv, count * n, 1});
    DescPointers s;
    s.size = 3 + count;
    s[0] = &rows_d;
    s[1] = &c.tensor(w);
    s[2] = cohort_write ? &c.tensor(idx) : nullptr;
    for (std::uint32_t o = 0; o < count; ++o) s[3 + o] = &c.tensor(chain[o].history);
    const std::array<const ir::TensorDesc*, 1> o1 = {&conv_d};
    if (!Has(c, ir::Fused(FusedKind::kGdnOwnersConv), s, o1,
             ir::ToBytes(ir::GdnOwnersConvParams{
                 .conv = params, .owners = count, .read_only = !cohort_write})))
      return false;
    DescPointers t;
    t.size = 4 + count;
    t[0] = &conv_d;
    t[1] = &gate_d;
    t[2] = &beta_d;
    t[3] = cohort_write ? &c.tensor(idx) : nullptr;
    for (std::uint32_t o = 0; o < count; ++o) t[4 + o] = &c.tensor(chain[o].state);
    const std::array<const ir::TensorDesc*, 1> o2 = {&attn_d};
    ir::GdnOwnersStepParams sp = step_params;
    sp.owners = count;
    return Has(c, ir::Fused(FusedKind::kGdnOwnersStep), t, o2, ir::ToBytes(sp));
  };
  const auto total = static_cast<std::uint32_t>(owners);
  if (!query(std::min(total, group)) ||
      (total > group && total % group != 0 && !query(total % group)))
    return std::nullopt;
  // At the chain's last node.
  NodeId place = anchor;
  for (const Owner& own : chain) place = std::max(place, Made(c, own.attn));
  if (joined.valid()) place = std::max(place, Made(c, joined));
  // The cohort reads and writes every state and history at `place`: nothing
  // else between the first convolution and there touches one.
  for (const TensorId root : roots) {
    if (!Undisturbed(c, b, anchor, place, root)) return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(place));
    ir::Builder& bb = r.builder();
    if (owners > 1) bb.SetJoined();
    const TensorId rows_all = bb.Reshape(r.Map(x), ir::ShapeOf({ch, owners * n}));
    const TensorId gate_all = r.Map(gate);
    const TensorId beta_all = r.Map(beta);
    TensorId attn{};
    for (std::uint32_t first = 0; first < total; first += group) {
      const std::uint32_t count = std::min(group, total - first);
      const auto cols = [&](TensorId t, std::size_t dim) {
        if (count == total) return t;
        const ir::TensorDesc td = bb.tensor(t);
        format::Shape shape = td.shape();
        shape.ne.at(dim) = count * n;
        auto nb = td.nb;
        for (std::size_t d = dim + 1; d < nb.size(); ++d)
          nb.at(d) = nb.at(d - 1) * shape.ne.at(d - 1);
        return bb.View(t, shape, nb, first * n * td.nb.at(dim));
      };
      std::array<TensorId, ir::kMaxSources> s{};
      s[0] = cols(rows_all, 1);
      s[1] = r.Map(w);
      s[2] = cohort_write ? r.Map(idx) : TensorId{};
      for (std::uint32_t o = 0; o < count; ++o) s[3 + o] = r.Map(chain[first + o].history);
      const TensorId conv = bb.Fused(
          FusedKind::kGdnOwnersConv, std::span(s).first(3 + count),
          ir::GdnOwnersConvParams{.conv = params, .owners = count, .read_only = !cohort_write})[0];
      for (std::uint32_t o = 0; o < count; ++o) {
        if (!chain[first + o].save_conv) continue;
        const TensorId slice = count == 1
                                   ? conv
                                   : bb.View(conv, ir::ShapeOf({ch, n}),
                                             {4, ch * 4, ch * n * 4, ch * n * 4}, o * n * ch * 4);
        r.Set(chain[first + o].conv_out, slice);
      }
      std::array<TensorId, ir::kMaxSources> t{};
      t[0] = conv;
      t[1] = cols(gate_all, 2);
      t[2] = cols(beta_all, 2);
      t[3] = cohort_write ? r.Map(idx) : TensorId{};
      for (std::uint32_t o = 0; o < count; ++o) t[4 + o] = r.Map(chain[first + o].state);
      ir::GdnOwnersStepParams sp = step_params;
      sp.owners = count;
      const TensorId out =
          bb.Fused(FusedKind::kGdnOwnersStep, std::span(t).first(4 + count), sp)[0];
      attn = attn.valid() ? bb.Concat(attn, out, 2) : out;
    }
    if (joined.valid()) r.Set(joined, attn);
  };
  return b.Finish({{place, 0}}, std::move(emit));
}

// gdn_chunk (round 1): one owner's Gated DeltaNet prefill as round 0 left it
// (components/gdn.cc Emit): its rows R [C, n], llmp.gdn.conv over them and
// its history, llmp.gdn.history of the rows alone and the history's store,
// the q, k and v views of the convolution (q and k repeated in place for
// key-grouped value heads: Cont, Repeat, Reshape) and kGatedDeltaNet over
// them, its gates and its F32 state (the recurrent state's widening and
// store stay). Becomes kGdnChunk at the recurrence, then the history and
// its store, moved after it (the chunk reads the old history): the
// convolution in the recurrence's loads, no convolution output or repeated
// heads written. Where the selection has a kGdnChunk candidate (its
// capability names the rows it takes); a verify (no store, a save of the
// convolution) and a decode (gdn_owners, gdn_step) never match.
std::optional<Match> GdnChunkMatch(const MatchContext& c, NodeId anchor) {
  const auto fused = [&](NodeId n, FusedKind kind) {
    return n.valid() && c.node(n).key == ir::Fused(kind);
  };
  const auto only = [&](TensorId t) -> NodeId {
    const auto r = Only(c, t);
    return r ? *r : NodeId{};
  };
  if (!fused(anchor, FusedKind::kGdnConv) || c.taken(anchor)) return std::nullopt;
  const ir::Node& cv = c.node(anchor);
  const TensorId rows = cv.src[0];
  const TensorId history = cv.src[1];
  const TensorId w = cv.src[2];
  if (!rows.valid() || !history.valid() || !w.valid() ||
      c.producer(history).key != Prim(Op::kState))
    return std::nullopt;
  const ir::TensorDesc& rd = c.tensor(rows);
  const std::uint64_t ch = rd.ne(0);
  const std::uint64_t n = rd.ne(1);
  if (ch == 0 || n == 0 || rd.ne(2) != 1 || rd.ne(3) != 1 || c.kept(rows) || c.external(rows))
    return std::nullopt;
  const auto cp = cv.Params<ir::GdnConvParams>();
  // The rows' readers: the convolution and the history of the rows alone.
  NodeId hist{};
  for (const NodeId r : c.readers(rows)) {
    if (r == anchor) continue;
    if (!fused(r, FusedKind::kGdnHistory) || hist.valid() || c.node(r).src[0] != rows ||
        c.node(r).src[1].valid())
      return std::nullopt;
    hist = r;
  }
  if (!hist.valid()) return std::nullopt;
  const ir::Node& hn = c.node(hist);
  const auto hparams = hn.Params<ir::GdnHistoryParams>();
  if (c.tensor(w).ne(0) != std::uint64_t{hparams.taps} + 1) return std::nullopt;
  const NodeId store = only(hn.out[0]);
  if (!Is(c, store, Op::kCacheStore) || c.node(store).src[0] != history ||
      c.node(store).src[1] != hn.out[0])
    return std::nullopt;
  Building b(c);
  if (!b.Add({anchor, hist, store})) return std::nullopt;
  // q, k and v: views of the convolution.
  std::uint64_t head = cp.head;
  if (head == 0 || cp.qk_channels % (2 * head) != 0) return std::nullopt;
  const std::uint64_t hk = cp.qk_channels / 2 / head;
  if (2 * hk * head >= ch || (ch - (2 * hk * head)) % head != 0) return std::nullopt;
  const std::uint64_t hv = (ch - (2 * hk * head)) / head;
  if (hk == 0 || hv % hk != 0) return std::nullopt;
  std::array<NodeId, 3> qkv{};
  for (const NodeId r : c.readers(cv.out[0])) {
    if (!Is(c, r, Op::kView) || c.taken(r)) return std::nullopt;
    const ir::TensorDesc& vd = c.tensor(c.node(r).out[0]);
    const std::array<std::uint64_t, 4> nb{4, head * 4, ch * 4, ch * n * 4};
    if (vd.ne(0) != head || vd.ne(2) != n || vd.ne(3) != 1 || vd.nb != nb ||
        vd.view_offset % 4 != 0)
      return std::nullopt;
    const std::uint64_t at = vd.view_offset / 4;
    const std::size_t which = [&] -> std::size_t {
      if (at == 0) return 0;
      if (at == hk * head) return 1;
      if (at == 2 * hk * head) return 2;
      return 3;
    }();
    if (which == 3 || qkv[which].valid() || vd.ne(1) != (which < 2 ? hk : hv)) return std::nullopt;
    qkv[which] = r;
  }
  if (!qkv[0].valid() || !qkv[1].valid() || !qkv[2].valid() || !b.Add({qkv[0], qkv[1], qkv[2]}))
    return std::nullopt;
  // The recurrence over v, and q and k directly (tiled) or repeated
  // (key-grouped).
  const NodeId gd = only(c.node(qkv[2]).out[0]);
  if (!Is(c, gd, Op::kGatedDeltaNet) || c.taken(gd) || !b.Add(gd)) return std::nullopt;
  const ir::Node& st = c.node(gd);
  if (st.nsrc != 6 || st.nout != 2 || st.src[2] != c.node(qkv[2]).out[0]) return std::nullopt;
  int grouped = -1;
  for (std::size_t i = 0; i < 2; ++i) {
    const TensorId view = c.node(qkv[i]).out[0];
    if (st.src[i] == view) {
      if (only(view) != gd || grouped == 1) return std::nullopt;
      grouped = 0;
      continue;
    }
    // Cont [d, 1, hk, n], Repeat [d, H / hk, hk, n], Reshape [d, H, n, 1].
    const NodeId cont = only(view);
    const NodeId rep = Is(c, cont, Op::kCont) ? only(c.node(cont).out[0]) : NodeId{};
    const NodeId rs = Is(c, rep, Op::kRepeat) ? only(c.node(rep).out[0]) : NodeId{};
    if (!Is(c, rs, Op::kReshape) || c.node(rs).out[0] != st.src[i] || only(st.src[i]) != gd ||
        grouped == 0 || hv == hk ||
        c.tensor(c.node(cont).out[0]).shape().ne != ir::ShapeOf({head, 1, hk, n}).ne ||
        c.tensor(c.node(rep).out[0]).shape().ne != ir::ShapeOf({head, hv / hk, hk, n}).ne ||
        c.tensor(st.src[i]).shape().ne != ir::ShapeOf({head, hv, n, 1}).ne ||
        !b.Add({cont, rep, rs}))
      return std::nullopt;
    grouped = 1;
  }
  if (grouped < 0) return std::nullopt;
  const TensorId g = st.src[3];
  const TensorId beta = st.src[4];
  const TensorId state = st.src[5];
  if (!g.valid() || !beta.valid() || !state.valid() ||
      c.tensor(g).shape().ne != ir::ShapeOf({1, hv, n, 1}).ne ||
      c.tensor(beta).shape().ne != c.tensor(g).shape().ne ||
      c.tensor(state).shape().ne != ir::ShapeOf({head, head, hv, 1}).ne ||
      c.tensor(state).format.encoding != Encoding::kF32)
    return std::nullopt;
  // The history's store moves to the recurrence: nothing between reads or
  // writes the history, and nothing before it reads the store.
  for (const NodeId r : c.readers(c.node(store).out[0])) {
    if (r < gd) return std::nullopt;
  }
  if (!Undisturbed(c, b, anchor, gd, c.graph().root(history))) return std::nullopt;
  // The rows are read at the recurrence now: nothing between writes them.
  if (!Unwritten(c.graph(), anchor, gd, rows)) return std::nullopt;
  const std::array<TensorId, 3> outs{st.out[0], st.out[1], c.node(store).out[0]};
  if (!b.Closed(outs)) return std::nullopt;
  const ir::GdnChunkParams params{.conv = cp, .grouped = grouped == 1};
  {
    const ir::TensorDesc rows_d = DenseDesc(rd.format.encoding, {ch, n});
    const std::array<const ir::TensorDesc*, 6> s = {
        &rows_d, &c.tensor(history), &c.tensor(w), &c.tensor(g), &c.tensor(beta), &c.tensor(state)};
    const std::array<const ir::TensorDesc*, 2> o = {&c.tensor(st.out[0]), &c.tensor(st.out[1])};
    if (!Has(c, ir::Fused(FusedKind::kGdnChunk), s, o, ir::ToBytes(params))) return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(gd));
    ir::Builder& bb = r.builder();
    const ir::Outputs out = bb.Fused(
        FusedKind::kGdnChunk,
        std::array{r.Map(rows), r.Map(history), r.Map(w), r.Map(g), r.Map(beta), r.Map(state)},
        params);
    r.Set(gr.node(gd).out[0], out[0]);
    r.Set(gr.node(gd).out[1], out[1]);
    const ir::Node& sn = gr.node(store);
    const TensorId next =
        bb.Fused(FusedKind::kGdnHistory, std::array{r.Map(rows), TensorId{}}, hparams)[0];
    r.Set(sn.out[0], bb.CacheStore(r.Map(history), next, r.Map(sn.src[2])));
  };
  return b.Finish({{gd, 0}}, std::move(emit));
}

// gdn_chunk_gate (GDNP3): one owner's prefill recurrence (kGdnChunk, gdn_chunk's)
// whose attention only its gated output norm (kNormGate, gdn_norm_gate's)
// reads, as the gated kGdnChunk at the norm: the norm in the recurrence's
// epilogue, the attention never written. The chunk's tail between them
// (the history's update and store, the state's reshape and store, and
// whatever reads them) moves after it; Finish refuses an intervening read
// or write of what they touch. Not where the norm writes MXFP8 rows for
// its product's preparation (llmp.gdn.norm_gate's own fold).
std::optional<Match> GdnChunkGateMatch(const MatchContext& c, NodeId anchor) {
  if (!anchor.valid() || c.node(anchor).key != ir::Fused(FusedKind::kNormGate) || c.taken(anchor))
    return std::nullopt;
  const ir::Node& an = c.node(anchor);
  if (an.nsrc != 3 || an.nout != 1) return std::nullopt;
  const TensorId o = an.src[0];
  const NodeId chn = Made(c, o);
  if (!chn.valid() || chn >= anchor || c.node(chn).key != ir::Fused(FusedKind::kGdnChunk) ||
      c.taken(chn))
    return std::nullopt;
  const ir::Node& ch = c.node(chn);
  auto params = ch.Params<ir::GdnChunkParams>();
  if (params.gate != 0 || ch.nsrc != 6 || ch.nout != 2 || ch.out[0] != o ||
      Only(c, o) != std::optional<NodeId>{anchor})
    return std::nullopt;
  const auto np = an.Params<ir::NormGateParams>();
  if (np.gate != ir::NormGateFn::kSigmoid && np.gate != ir::NormGateFn::kSilu) return std::nullopt;
  // Folded into an MXFP8 rows preparation (lower.cc): keep llmp.gdn.norm_gate.
  {
    TensorId t = an.out[0];
    for (int depth = 0; depth < 8; ++depth) {
      const auto r = Only(c, t);
      if (!r) break;
      const ir::Node& rn = c.node(*r);
      if (rn.key == Prim(Op::kPrepare)) return std::nullopt;
      if (rn.key != Prim(Op::kReshape)) break;
      t = rn.out[0];
    }
  }
  Building b(c);
  if (!b.Add({chn, anchor})) return std::nullopt;
  // The tail: every node between them reading what the chunk or the tail
  // made, and the history's update of the chunk's rows (and its readers).
  std::set<TensorId> made{ch.out[1]};
  std::vector<NodeId> tail;
  for (std::uint32_t k = chn.v + 1; k < anchor.v; ++k) {
    const NodeId id{k};
    const ir::Node& n = c.node(id);
    bool joins = n.key == ir::Fused(FusedKind::kGdnHistory) && n.nsrc >= 1 && n.src[0] == ch.src[0];
    for (const TensorId s : n.sources()) joins = joins || (s.valid() && made.contains(s));
    if (!joins) continue;
    if (!b.Add(id)) return std::nullopt;
    tail.push_back(id);
    for (const TensorId t : n.outputs()) made.insert(t);
  }
  // What leaves: the gated output, and what the tail's last nodes made
  // (stores' results) for readers after the norm.
  std::vector<TensorId> outs{an.out[0]};
  for (const NodeId id : tail) {
    for (const TensorId t : c.node(id).outputs()) {
      for (const NodeId r : c.readers(t)) {
        if (r < anchor && !b.Has(r)) return std::nullopt;
      }
      outs.push_back(t);
    }
  }
  if (!b.Closed(outs)) return std::nullopt;
  params.gate = np.gate == ir::NormGateFn::kSilu ? 2 : 1;
  params.norm_eps = np.eps;
  const std::array<TensorId, 8> s{ch.src[0], ch.src[1], ch.src[2], ch.src[3],
                                  ch.src[4], ch.src[5], an.src[2], an.src[1]};
  {
    const std::array<const ir::TensorDesc*, 2> od = {&c.tensor(an.out[0]), &c.tensor(ch.out[1])};
    if (!Has(c, ir::Fused(FusedKind::kGdnChunk), Descs(c, s), od, ir::ToBytes(params)))
      return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(chn));
    std::array<TensorId, 8> src{};
    for (std::size_t i = 0; i < s.size(); ++i) src[i] = r.Map(s[i]);
    const ir::Outputs out = r.builder().Fused(FusedKind::kGdnChunk, src, params);
    r.Set(gr.node(anchor).out[0], out[0]);
    r.Set(gr.node(chn).out[1], out[1]);
    for (const NodeId id : tail) r.Copy(gr.node(id));
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

namespace {

struct GdnChunkBf16Chain {
  std::vector<NodeId> chunks;
  std::vector<NodeId> reshapes;
  std::vector<NodeId> concats;
  NodeId mm_id{};
  TensorId mm_input{};
};

// Collect one or more gated kGdnChunk nodes feeding a single MatMul (or
// kMatMulAdd when `allow_matmul_add` is true) through optional Reshapes and an
// optional Concat tree/chain of arbitrary arity.
std::optional<GdnChunkBf16Chain> CollectGdnChunkBf16Chain(const MatchContext& c, NodeId anchor,
                                                          bool allow_matmul_add) {
  const auto valid_chunk = [&](NodeId id) {
    if (!id.valid() || c.node(id).key != ir::Fused(FusedKind::kGdnChunk) || c.taken(id))
      return false;
    const ir::Node& ch = c.node(id);
    if (ch.nsrc != 8 || ch.nout != 2 || c.external(ch.out[0])) return false;
    if (ch.Params<ir::GdnChunkParams>().gate == 0) return false;
    const ir::TensorDesc& out0 = c.tensor(ch.out[0]);
    return out0.format.encoding == Encoding::kF32 && ir::IsContiguous(out0);
  };
  if (!valid_chunk(anchor)) return std::nullopt;

  // Walk forward from `anchor` through single-reader Reshape/Concat nodes to
  // find the consuming MatMul (or kMatMulAdd).
  std::vector<NodeId> forward_reshapes;
  bool saw_concat = false;
  TensorId cur = c.node(anchor).out[0];
  NodeId mm_id{};
  const std::size_t limit = c.graph().nodes().size();
  for (std::size_t step = 0; step < limit; ++step) {
    const auto reader = Only(c, cur);
    if (!reader || c.taken(*reader)) return std::nullopt;
    const ir::Node& rn = c.node(*reader);
    if (rn.key == Prim(Op::kReshape) && rn.nsrc == 1 && rn.src[0] == cur &&
        !c.external(rn.out[0])) {
      if (!saw_concat) forward_reshapes.push_back(*reader);
      cur = rn.out[0];
      continue;
    }
    if (rn.key == Prim(Op::kConcat) && rn.nsrc == 2 && (rn.src[0] == cur || rn.src[1] == cur) &&
        !c.external(rn.out[0]) && c.tensor(rn.out[0]).format.encoding == Encoding::kF32 &&
        ir::IsContiguous(c.tensor(rn.out[0]))) {
      saw_concat = true;
      cur = rn.out[0];
      continue;
    }
    const bool is_mm = (rn.key == Prim(Op::kMatMul) && rn.nsrc == 2) ||
                       (allow_matmul_add && rn.key == ir::Fused(FusedKind::kMatMulAdd) &&
                        rn.nsrc == 3 && rn.src[2] != cur);
    if (is_mm && rn.src[1] == cur && Weight(c, rn.src[0])) {
      mm_id = *reader;
      break;
    }
    return std::nullopt;
  }
  if (!mm_id.valid()) return std::nullopt;

  GdnChunkBf16Chain chain;
  chain.mm_id = mm_id;
  chain.mm_input = cur;
  if (!saw_concat) {
    chain.chunks.push_back(anchor);
    chain.reshapes = std::move(forward_reshapes);
    return chain;
  }

  // Multi-owner: walk backward from `mm_input` through the Concat/Reshape tree
  // and verify that every leaf is a valid gated kGdnChunk.
  std::set<NodeId> seen;
  std::vector<std::pair<TensorId, NodeId>> stack{{cur, mm_id}};
  while (!stack.empty()) {
    const auto [tid, consumer] = stack.back();
    stack.pop_back();
    if (!tid.valid() || c.external(tid) || Only(c, tid) != std::optional<NodeId>{consumer})
      return std::nullopt;
    const NodeId prod = Made(c, tid);
    if (!prod.valid() || c.taken(prod) || !seen.insert(prod).second) return std::nullopt;
    const ir::Node& pn = c.node(prod);
    if (pn.key == Prim(Op::kReshape) && pn.nsrc == 1 && pn.out[0] == tid) {
      chain.reshapes.push_back(prod);
      stack.emplace_back(pn.src[0], prod);
    } else if (pn.key == Prim(Op::kConcat) && pn.nsrc == 2 && pn.out[0] == tid &&
               c.tensor(tid).format.encoding == Encoding::kF32 && ir::IsContiguous(c.tensor(tid))) {
      chain.concats.push_back(prod);
      stack.emplace_back(pn.src[0], prod);
      stack.emplace_back(pn.src[1], prod);
    } else if (valid_chunk(prod) && pn.out[0] == tid) {
      chain.chunks.push_back(prod);
    } else {
      return std::nullopt;
    }
  }
  if (chain.chunks.empty()) return std::nullopt;
  return chain;
}

bool CheckGdnChunkBf16Candidates(const MatchContext& c, const GdnChunkBf16Chain& chain) {
  for (const NodeId ch_id : chain.chunks) {
    const ir::Node& ch = c.node(ch_id);
    ir::TensorDesc out0_bf16 = c.tensor(ch.out[0]);
    out0_bf16.format.encoding = Encoding::kBF16;
    out0_bf16.nb = ir::NaturalStrides(out0_bf16.format);
    const std::array<const ir::TensorDesc*, 2> od = {&out0_bf16, &c.tensor(ch.out[1])};
    if (!Has(c, ch.key, Descs(c, ch.sources()), od, ch.params)) return false;
  }
  for (const NodeId cat_id : chain.concats) {
    const ir::Node& cat = c.node(cat_id);
    auto to_bf16 = [&](TensorId t) {
      ir::TensorDesc d = c.tensor(t);
      d.format.encoding = Encoding::kBF16;
      d.nb = ir::NaturalStrides(d.format);
      d.view_of = {};
      d.view_offset = 0;
      return d;
    };
    const ir::TensorDesc s0 = to_bf16(cat.src[0]);
    const ir::TensorDesc s1 = to_bf16(cat.src[1]);
    const ir::TensorDesc o0 = to_bf16(cat.out[0]);
    const std::array<const ir::TensorDesc*, 2> s = {&s0, &s1};
    const std::array<const ir::TensorDesc*, 1> o = {&o0};
    if (!Has(c, Prim(Op::kConcat), s, o, cat.params)) return false;
  }
  return true;
}

std::optional<Match> FinishGdnChunkBf16Chain(const MatchContext& c, const GdnChunkBf16Chain& chain,
                                             std::optional<ir::ProductParams> override_mm_params) {
  Building b(c);
  std::vector<NodeId> ordered;
  ordered.reserve(chain.chunks.size() + chain.reshapes.size() + chain.concats.size() + 1);
  for (const NodeId id : chain.chunks) {
    if (!b.Add(id)) return std::nullopt;
    ordered.push_back(id);
  }
  for (const NodeId id : chain.reshapes) {
    if (!b.Add(id)) return std::nullopt;
    ordered.push_back(id);
  }
  for (const NodeId id : chain.concats) {
    if (!b.Add(id)) return std::nullopt;
    ordered.push_back(id);
  }
  if (!b.Add(chain.mm_id)) return std::nullopt;
  ordered.push_back(chain.mm_id);

  std::vector<TensorId> outs;
  outs.reserve(chain.chunks.size() + 1);
  for (const NodeId id : chain.chunks) outs.push_back(c.node(id).out[1]);
  outs.push_back(c.node(chain.mm_id).out[0]);
  if (!b.Closed(outs)) return std::nullopt;

  std::ranges::sort(ordered);
  std::vector<std::pair<NodeId, int>> places;
  places.reserve(ordered.size());
  for (std::size_t i = 0; i < ordered.size(); ++i) {
    places.emplace_back(ordered[i], static_cast<int>(i));
  }

  auto emit = [ordered = std::move(ordered), override_mm_params](RewriteContext& r, int id) {
    const ir::Graph& gr = r.original();
    ir::Builder& bl = r.builder();
    const NodeId nid = ordered.at(static_cast<std::size_t>(id));
    const ir::Node& q = gr.node(nid);
    ContextOf(r, q);
    if (q.key == ir::Fused(FusedKind::kGdnChunk)) {
      std::array<TensorId, 8> src{};
      for (std::size_t i = 0; i < 8; ++i) src[i] = r.Map(q.src[i]);
      ir::TensorDesc out0_bf16 = gr.tensor(q.out[0]);
      out0_bf16.format.encoding = Encoding::kBF16;
      out0_bf16.nb = ir::NaturalStrides(out0_bf16.format);
      const std::array<ir::TensorDesc, 2> req = {out0_bf16, gr.tensor(q.out[1])};
      const ir::Outputs out = bl.Emit(q.key, q.params, src, req);
      r.Set(q.out[0], out[0]);
      r.Set(q.out[1], out[1]);
      return;
    }
    if (q.key == Prim(Op::kReshape)) {
      r.Set(q.out[0], bl.Reshape(r.Map(q.src[0]), gr.tensor(q.out[0]).shape()));
      return;
    }
    if (q.key == Prim(Op::kConcat)) {
      r.Set(q.out[0],
            bl.Concat(r.Map(q.src[0]), r.Map(q.src[1]), q.Params<ir::ConcatParams>().dim));
      return;
    }
    std::array<TensorId, 3> src{};
    for (std::size_t i = 0; i < q.nsrc; ++i) src[i] = r.Map(q.src[i]);
    const std::array<ir::TensorDesc, 1> req = {gr.tensor(q.out[0])};
    const ir::ParamBytes params = override_mm_params ? ir::ToBytes(*override_mm_params) : q.params;
    r.Set(q.out[0], bl.Emit(q.key, params, std::span(src).first(q.nsrc), req)[0]);
  };
  return b.Finish(places, std::move(emit), {}, /*allow_bf16_seal=*/true, /*in_place=*/true);
}

}  // namespace

// gdn_chunk_bf16_out (round 3): one or more gated kGdnChunk nodes whose F32
// outputs feed only a MatMul (through optional Reshapes and Concat joins) whose
// incumbent already rounds its input to BF16 RNE write BF16 directly from each
// chunked kernel's gated-norm epilogue, eliminating the standalone F32->BF16
// ConvertInputKernel and halving epilogue/concat traffic (bit-identical: both
// round F32 -> BF16 RNE).
std::optional<Match> GdnChunkBf16OutMatch(const MatchContext& c, NodeId anchor) {
  auto chain = CollectGdnChunkBf16Chain(c, anchor, /*allow_matmul_add=*/false);
  if (!chain) return std::nullopt;
  const ir::Node& mm = c.node(chain->mm_id);
  if (c.view().IncumbentArithmetic(c.graph(), mm) != ir::ProductArithmetic::kBf16F32) {
    return std::nullopt;
  }
  if (!CheckGdnChunkBf16Candidates(c, *chain)) return std::nullopt;

  ir::TensorDesc mm_in_bf16 = c.tensor(chain->mm_input);
  mm_in_bf16.format.encoding = Encoding::kBF16;
  mm_in_bf16.nb = ir::NaturalStrides(mm_in_bf16.format);
  mm_in_bf16.view_of = {};
  mm_in_bf16.view_offset = 0;
  auto mm_params = mm.Params<ir::ProductParams>();
  mm_params.arithmetic = ir::ProductArithmetic::kBf16F32;
  {
    const std::array<const ir::TensorDesc*, 2> s = {&c.tensor(mm.src[0]), &mm_in_bf16};
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(mm.out[0])};
    if (!Has(c, Prim(Op::kMatMul), s, o, ir::ToBytes(mm_params))) return std::nullopt;
  }
  return FinishGdnChunkBf16Chain(c, *chain, mm_params);
}

// gdn_chunk_bf16_out_fp8 (round 3): one or more gated kGdnChunk nodes whose F32
// outputs feed only a declared-FP8 MatMul or fused.mul_mat_add (through
// optional Reshapes and Concat joins) write BF16 directly from each chunked
// kernel's gated-norm epilogue into fp8::QuantizeBf16, halving the GDN-to-
// out_proj DRAM traffic (D-126).
std::optional<Match> GdnChunkBf16OutFp8Match(const MatchContext& c, NodeId anchor) {
  auto chain = CollectGdnChunkBf16Chain(c, anchor, /*allow_matmul_add=*/true);
  if (!chain) return std::nullopt;
  const ir::Node& mm = c.node(chain->mm_id);
  const auto& wd = c.tensor(mm.src[0]);
  if (wd.format.encoding != Encoding::kFp8Scaled || !wd.format.params.fp8_inputs)
    return std::nullopt;
  if (!CheckGdnChunkBf16Candidates(c, *chain)) return std::nullopt;

  ir::TensorDesc mm_in_bf16 = c.tensor(chain->mm_input);
  if (mm_in_bf16.ne(0) % 8 != 0) return std::nullopt;
  mm_in_bf16.format.encoding = Encoding::kBF16;
  mm_in_bf16.nb = ir::NaturalStrides(mm_in_bf16.format);
  mm_in_bf16.view_of = {};
  mm_in_bf16.view_offset = 0;
  {
    std::array<const ir::TensorDesc*, 3> s{};
    for (std::size_t i = 0; i < mm.nsrc; ++i) s[i] = i == 1 ? &mm_in_bf16 : &c.tensor(mm.src[i]);
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(mm.out[0])};
    if (!Has(c, mm.key, std::span(s).first(mm.nsrc), o, mm.params)) return std::nullopt;
  }
  auto match = FinishGdnChunkBf16Chain(c, *chain, std::nullopt);
  if (match) match->numerical_sites = {chain->mm_id};
  return match;
}

// gdn_norm_gate: the gated output norm (each head's RMS norm times the
// weight and sigmoid(z) or SiLU(z)) as llmp.gdn.norm_gate.
std::optional<Match> GdnNormGateMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kRmsNorm) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& nr = c.node(anchor);
  const auto nm = OnlyOf(c, nr.out[0], Op::kMul);
  if (!nm || c.node(*nm).src[0] != nr.out[0] || !Parameter(c, c.node(*nm).src[1])) {
    return std::nullopt;
  }
  const auto gm = OnlyOf(c, c.node(*nm).out[0], Op::kMul);
  if (!gm || c.node(*gm).src[0] != c.node(*nm).out[0]) {
    return std::nullopt;
  }
  const NodeId sz = Made(c, c.node(*gm).src[1]);
  const bool silu = IsUnary(c, sz, ir::UnaryFn::kSilu);
  if ((!silu && !IsUnary(c, sz, ir::UnaryFn::kSigmoid)) || Only(c, c.node(*gm).src[1]) != *gm ||
      c.taken(sz)) {
    return std::nullopt;
  }
  const TensorId z = c.node(sz).src[0];
  if (!(c.tensor(z).shape().ne == c.tensor(nr.src[0]).shape().ne)) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({anchor, *nm, sz, *gm})) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs = {c.node(*gm).out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const ir::NormGateParams params{.eps = nr.Params<ir::NormParams>().eps,
                                  .gate = silu ? ir::NormGateFn::kSilu : ir::NormGateFn::kSigmoid};
  const std::array<TensorId, 3> s = {nr.src[0], c.node(*nm).src[1], z};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  if (!Has(c, ir::Fused(FusedKind::kNormGate), Descs(c, s), o, ir::ToBytes(params))) {
    return std::nullopt;
  }
  const NodeId gmn = *gm;
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(gmn));
    const std::array<TensorId, 3> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2])};
    r.Set(g.node(gmn).out[0], r.builder().Fused(FusedKind::kNormGate, src, params)[0]);
  };
  return b.Finish({{gmn, 0}}, std::move(emit));
}

// kda_decay_gate: Add(x, dt_b) -> [optional Scale(a_in)] -> Mul -> Unary(Sigmoid) ->
// [optional Scale(out_scale)] into FusedKind::kKdaDecayGate (`llmp.kda.decay_gate`).
std::optional<Match> KdaDecayGateMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kUnary) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& sig = c.node(anchor);
  if (sig.Params<ir::UnaryParams>().fn != ir::UnaryFn::kSigmoid || sig.nsrc != 1 || sig.nout != 1) {
    return std::nullopt;
  }
  NodeId end_id = anchor;
  float out_scale = 1.0F;
  if (!c.external(sig.out[0]) && !c.kept(sig.out[0])) {
    if (const auto r = Only(c, sig.out[0]);
        r && r->valid() && !c.taken(*r) && Is(c, *r, Op::kScale)) {
      const ir::Node& sn = c.node(*r);
      const auto sp = sn.Params<ir::ScaleParams>();
      if (sn.nsrc == 1 && sn.nout == 1 && sn.src[0] == sig.out[0] && sn.batch == sig.batch &&
          sp.bias == 0.0F) {
        out_scale = sp.scale;
        end_id = *r;
      }
    }
  }
  if (!sig.src[0].valid() || c.external(sig.src[0]) || c.kept(sig.src[0]) ||
      Only(c, sig.src[0]) != anchor) {
    return std::nullopt;
  }
  const NodeId mul_id = Made(c, sig.src[0]);
  if (!Is(c, mul_id, Op::kMul) || c.taken(mul_id)) {
    return std::nullopt;
  }
  const ir::Node& mul = c.node(mul_id);
  if (mul.nsrc != 2 || mul.nout != 1 || mul.batch != sig.batch) {
    return std::nullopt;
  }
  const TensorId end_out = c.node(end_id).out[0];
  const ir::TensorDesc& od = c.tensor(end_out);
  if (od.format.encoding != Encoding::kF32 || od.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(od) || od.ne(3) != 1 || od.ne(0) == 0 || od.ne(1) == 0 || od.ne(2) == 0 ||
      !std::isfinite(out_scale)) {
    return std::nullopt;
  }
  const auto is_f32_dense = [&](const ir::TensorDesc& td) {
    return td.format.encoding == Encoding::kF32 && td.format.layout == format::Layout::kDense &&
           ir::IsContiguous(td) && td.segment == od.segment;
  };
  const std::uint64_t d = od.ne(0);
  const std::uint64_t h = od.ne(1);
  const std::uint64_t t = od.ne(2);
  for (std::size_t side = 0; side < 2; ++side) {
    const TensorId add_t = mul.src[side];
    const TensorId a_t = mul.src[1U - side];
    if (!add_t.valid() || !a_t.valid() || c.external(add_t) || c.kept(add_t) ||
        Only(c, add_t) != mul_id) {
      continue;
    }
    const NodeId add_id = Made(c, add_t);
    if (!Is(c, add_id, Op::kAdd) || c.taken(add_id)) continue;
    const ir::Node& add = c.node(add_id);
    if (add.nsrc != 2 || add.nout != 1 || add.batch != sig.batch || !add.src[0].valid() ||
        !add.src[1].valid()) {
      continue;
    }
    TensorId x{};
    TensorId dt_b{};
    const auto& ad0 = c.tensor(add.src[0]);
    const auto& ad1 = c.tensor(add.src[1]);
    const auto dt_shape_ok = [&](const ir::TensorDesc& td) {
      return is_f32_dense(td) && td.ne(3) == 1 && td.ne(1) == h &&
             (td.ne(0) == d || td.ne(0) == 1) && (td.ne(2) == 1 || td.ne(2) == t);
    };
    if (is_f32_dense(ad0) && ad0.shape().ne == od.shape().ne && dt_shape_ok(ad1)) {
      x = add.src[0];
      dt_b = add.src[1];
    } else if (is_f32_dense(ad1) && ad1.shape().ne == od.shape().ne && dt_shape_ok(ad0)) {
      x = add.src[1];
      dt_b = add.src[0];
    } else {
      continue;
    }

    float a_scale = 1.0F;
    TensorId a_in = a_t;
    std::optional<NodeId> a_scale_id{};
    if (!c.external(a_t) && !c.kept(a_t) && Only(c, a_t) == mul_id) {
      const NodeId ap = Made(c, a_t);
      if (Is(c, ap, Op::kScale) && !c.taken(ap)) {
        const ir::Node& asn = c.node(ap);
        const auto asp = asn.Params<ir::ScaleParams>();
        if (asn.nsrc == 1 && asn.nout == 1 && asn.src[0].valid() && asn.batch == sig.batch &&
            asp.bias == 0.0F) {
          a_scale = asp.scale;
          a_in = asn.src[0];
          a_scale_id = ap;
        }
      }
    }
    if (!std::isfinite(a_scale)) continue;
    const ir::TensorDesc& aid = c.tensor(a_in);
    if (!is_f32_dense(aid) || aid.ne(3) != 1 || aid.ne(1) != h ||
        (aid.ne(0) != 1 && aid.ne(0) != d) || (aid.ne(2) != 1 && aid.ne(2) != t)) {
      continue;
    }

    const ir::KdaDecayGateParams params{.out_scale = out_scale, .a_scale = a_scale};
    const std::array<TensorId, 3> sources{x, dt_b, a_in};
    const std::array<const ir::TensorDesc*, 1> outs{&od};
    if (!Has(c, ir::Fused(FusedKind::kKdaDecayGate), Descs(c, sources), outs,
             ir::ToBytes(params))) {
      continue;
    }
    Building b(c);
    if (!b.Add({add_id, mul_id, anchor})) continue;
    if (a_scale_id && !b.Add(*a_scale_id)) continue;
    if (end_id != anchor && !b.Add(end_id)) continue;
    auto emit = [sources, end_id, end_out, params](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      ContextOf(r, g.node(end_id));
      const std::array<TensorId, 3> src{r.Map(sources[0]), r.Map(sources[1]), r.Map(sources[2])};
      r.Set(end_out, r.builder().Fused(FusedKind::kKdaDecayGate, src, params)[0]);
    };
    if (auto finished = b.Finish({{end_id, 0}}, std::move(emit), sources)) {
      return finished;
    }
  }
  return std::nullopt;
}

// --------------------------------------------------------------------- QSA

// interleaved_norm_rope: a head's norm, weight and rotation (llmp.qsa.prep), reading a
// strided view of its product's rows where the components copy them packed
// first (each head's query before its gate; the indexer's query heads
// before its key).
std::optional<Match> InterleavedNormRopeMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kRope) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& ro = c.node(anchor);
  const NodeId mm = Made(c, ro.src[0]);
  if (!Is(c, mm, Op::kMul) || Only(c, ro.src[0]) != anchor || !Parameter(c, c.node(mm).src[1])) {
    return std::nullopt;
  }
  const NodeId nn = Made(c, c.node(mm).src[0]);
  if (!Is(c, nn, Op::kRmsNorm) || Only(c, c.node(mm).src[0]) != mm) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({nn, mm, anchor})) {
    return std::nullopt;
  }
  TensorId x = c.node(nn).src[0];
  const NodeId cont = Made(c, x);
  if (Is(c, cont, Op::kCont) && Only(c, x) == nn &&
      Is(c, Made(c, c.node(cont).src[0]), Op::kView) && !c.taken(cont)) {
    const TensorId view = c.node(cont).src[0];
    if (c.tensor(view).shape().ne == c.tensor(x).shape().ne && b.Add(cont)) {
      x = view;
    }
  }
  const std::array<TensorId, 1> outs = {ro.out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const ir::NormRopeParams params{.eps = c.node(nn).Params<ir::NormParams>().eps,
                                  .rope = ro.Params<ir::RopeParams>()};
  const std::array<TensorId, 4> s = {x, c.node(mm).src[1], ro.src[1], ro.source(2)};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(ro.out[0])};
  if (!Has(c, ir::Fused(FusedKind::kRmsNormMulRope), Descs(c, s), o, ir::ToBytes(params))) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    std::array<TensorId, 4> src{};
    for (std::size_t i = 0; i < s.size(); ++i)
      if (s[i].valid()) src[i] = r.Map(s[i]);
    const std::size_t source_count = s[3].valid() ? 4 : 3;
    r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kRmsNormMulRope,
                                                   std::span(src).first(source_count), params)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

namespace {

// The step's logical cache positions (1-section: each row's cell index, never
// a media grid's rotary coordinates): the input whose typed fact says so
// (ir::InputParams, which the digest holds; never its name).
TensorId Positions1(const MatchContext& c) {
  const ir::Graph& g = c.graph();
  constexpr ir::InputParams kOne{.fact = ir::InputFact::kPositions, .sections = 1};
  for (const TensorId t : g.inputs()) {
    const ir::Node& leaf = g.node(g.producer(t));
    if (g.tensor(t).role == ir::Role::kInput && leaf.key == Prim(Op::kInput) &&
        leaf.Params<ir::InputParams>() == kOne) {
      return t;
    }
  }
  return {};
}

// Segment s's view of the positions (the first of its rows' in section 0):
// the whole input for a step of one segment.
TensorId SegmentPositions(RewriteContext& r, const StepShape* shape, TensorId positions,
                          std::uint8_t segment) {
  if (shape == nullptr || shape->segments.size() <= 1 || segment == ir::kJoinedSegment) {
    return r.Map(positions);
  }
  std::uint64_t first = 0;
  for (std::size_t i = 0; i < segment && i < shape->segments.size(); ++i) {
    first += shape->segments[i].rows;
  }
  const std::uint64_t rows = shape->segments.at(segment).rows;
  return r.builder().View(r.Map(positions), ir::ShapeOf({rows}), {4, 4 * rows, 4 * rows, 4 * rows},
                          first * 4);
}

bool PrimitiveDefinition(const MatchContext& c, Building& match, const ir::Graph& definition,
                         TensorId expected, TensorId actual, std::span<const TensorId> sources,
                         std::span<const TensorId> definition_inputs, const ir::Node& anchor,
                         std::vector<TensorId>& mapped);

}  // namespace

// ------------------------------------------------ DeepSeek local fast forms

// The explicit rounded recipe only: generic IndexScore/TopK is a different
// numerical/visibility contract. Closed() authenticates all eliminated
// observers and the original read/write ordering, including aliases/stores.
std::optional<Match> RoundedIndexMaskMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kSelectedMask) || c.taken(anchor)) return std::nullopt;
  const auto& mask = c.node(anchor);
  const auto top = Made(c, mask.src[1]);
  if (!Is(c, top, Op::kVisibleTopK)) return std::nullopt;
  const auto& select = c.node(top);
  const auto score = Made(c, select.src[0]);
  if (!Is(c, score, Op::kRoundedIndexScore)) return std::nullopt;
  const auto& scored = c.node(score);
  const auto rounded = scored.Params<ir::RoundedIndexScoreParams>();
  const auto selected = mask.Params<ir::SelectedMaskParams>();
  if (rounded.query != ir::QueryRounding::kF16 || rounded.reserved[0] || rounded.reserved[1] ||
      rounded.reserved[2] || scored.src[3] != select.src[1] ||
      c.tensor(scored.src[1]).ne(2) != selected.cells || mask.component != scored.component ||
      select.component != scored.component || mask.batch != scored.batch ||
      select.batch != scored.batch)
    return std::nullopt;
  const ir::RoundedIndexMaskParams params{.top = select.Params<ir::TopKParams>().k,
                                          .raw_cells = selected.raw_cells,
                                          .cells = selected.cells};
  const std::array sources{scored.src[0], scored.src[1], scored.src[2], scored.src[3], mask.src[0]};
  const std::array outputs{mask.out[0]};
  // These are existing boundary tensors, so preserve their authenticated
  // graph roots when querying the native recipe. Descriptor-only queries
  // deliberately have unknown alignment and cannot select this kernel.
  ir::Node candidate = mask;
  candidate.key = ir::Fused(FusedKind::kRoundedIndexMask);
  candidate.SetParams(params);
  candidate.src = {};
  std::ranges::copy(sources, candidate.src.begin());
  candidate.nsrc = static_cast<std::uint8_t>(sources.size());
  Building b(c);
  if (!b.Add({score, top, anchor}) || !b.Closed(outputs) ||
      !c.view().HasCandidate(c.graph(), candidate, candidate.key))
    return std::nullopt;
  return b.Finish(
      {{anchor, 0}},
      [=](RewriteContext& r, int) {
        ContextOf(r, r.original().node(anchor));
        std::array<TensorId, 5> mapped{};
        for (std::size_t i = 0; i < sources.size(); ++i) mapped[i] = r.Map(sources[i]);
        r.Set(mask.out[0], r.builder().Fused(FusedKind::kRoundedIndexMask, mapped, params)[0]);
      },
      sources);
}

// Keep the entire score/TopK/mask path as operands. Only the exact K/V
// concatenation and its two permutations disappear, at Attention's place.
std::optional<Match> StateBankAttentionMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kAttention) || c.taken(anchor) || !c.state_spans()) return std::nullopt;
  const auto& attn = c.node(anchor);
  if (attn.batch != ir::Batch::kPerOwner || c.tensor(attn.out[0]).format.encoding != Encoding::kF32)
    return std::nullopt;
  const auto pk = Made(c, attn.src[1]);
  const auto pv = Made(c, attn.src[2]);
  if (!Is(c, pk, Op::kPermute) || !Is(c, pv, Op::kPermute) ||
      c.node(pk).Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{0, 2, 1, 3} ||
      c.node(pv).Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{0, 2, 1, 3} ||
      c.node(pk).src[0] != c.node(pv).src[0])
    return std::nullopt;
  const auto concat = Made(c, c.node(pk).src[0]);
  if (!Is(c, concat, Op::kConcat) || c.node(concat).Params<ir::ConcatParams>().dim != 2)
    return std::nullopt;
  const auto& join = c.node(concat);
  const auto slices = StateBankSlices(c.graph(), join.src[0], join.src[1]);
  if (!slices || c.tensor(attn.out[0]).segment != (*slices)[0].ref.segment) return std::nullopt;
  // A query sliced from joined products retains its root's joined segment
  // (the IR's alias identity). Preserve that exact operand and its strides;
  // only the same owner's K/V copy is removed.
  const auto query_owner = c.tensor(attn.src[0]).segment;
  if (query_owner != ir::kJoinedSegment && query_owner != (*slices)[0].ref.segment)
    return std::nullopt;
  const auto fact = c.state_spans()(*slices);
  const auto bytes =
      (c.tensor(join.src[0]).ne(2) + c.tensor(join.src[1]).ne(2)) * c.tensor(join.src[0]).nb[2];
  if (!fact || fact->bank.encoding != Encoding::kF16 ||
      fact->bank.cell_bytes != c.tensor(join.src[0]).nb[2] || fact->bank.range.bytes != bytes ||
      fact->bank.range.offset > fact->region_bytes ||
      bytes > fact->region_bytes - fact->bank.range.offset)
    return std::nullopt;
  Building b(c);
  if (!b.Add({concat, pk, pv, anchor}) || !b.Closed(std::array{attn.out[0]})) return std::nullopt;
  const std::array sources = {attn.src[0], join.src[0], join.src[1], attn.source(3),
                              attn.source(4)};
  const std::array outputs = {&c.tensor(attn.out[0])};
  if (!Has(c, ir::Fused(FusedKind::kStateBankAttention), Descs(c, sources), outputs, attn.params,
           true))
    return std::nullopt;
  const auto params = attn.Params<ir::AttnParams>();
  return b.Finish(
      {{anchor, 0}},
      [=](RewriteContext& r, int) {
        ContextOf(r, r.original().node(anchor));
        std::array<TensorId, 5> mapped{};
        for (std::size_t i = 0; i < sources.size(); ++i) mapped[i] = r.Map(sources[i]);
        r.Set(attn.out[0], r.builder().Fused(FusedKind::kStateBankAttention, mapped, params)[0]);
      },
      sources);
}

std::optional<Match> RmsNormRopeTailMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kRope) || c.taken(anchor)) return std::nullopt;
  const ir::Node& ro = c.node(anchor);
  const NodeId norm = Made(c, ro.src[0]);
  if (!Is(c, norm, Op::kRmsNorm) || Only(c, ro.src[0]) != anchor || ro.source(2).valid())
    return std::nullopt;
  const ir::Node& nn = c.node(norm);
  const ir::TensorDesc& q = c.tensor(nn.src[0]);
  const ir::NormRopeParams p{.eps = nn.Params<ir::NormParams>().eps,
                             .rope = ro.Params<ir::RopeParams>()};
  // This opt-in selects the existing packed normal-RoPE tail kernel. Other
  // rotary forms retain the primitive nodes, even with a permissive registry.
  if (q.format.encoding != Encoding::kF32 ||
      c.tensor(nn.out[0]).format.encoding != Encoding::kF32 ||
      c.tensor(ro.out[0]).format.encoding != Encoding::kF32 || !ir::IsContiguous(q) ||
      q.ne(0) == 0 || q.ne(3) != 1 || p.rope.mode != ir::RopeMode::kNormal || p.rope.dims == 0 ||
      p.rope.dims % 2 != 0 || p.rope.dims > q.ne(0) || p.rope.offset != q.ne(0) - p.rope.dims ||
      p.rope.inverse || p.rope.table || nn.component != ro.component || nn.batch != ro.batch ||
      c.tensor(nn.out[0]).segment != c.tensor(ro.out[0]).segment)
    return std::nullopt;
  Building b(c);
  const std::array<TensorId, 2> sources{nn.src[0], ro.src[1]};
  const std::array<TensorId, 1> outputs{ro.out[0]};
  const std::array<const ir::TensorDesc*, 1> descs{&c.tensor(ro.out[0])};
  if (!b.Add({norm, anchor}) || !b.Closed(outputs) ||
      !Has(c, ir::Fused(FusedKind::kRmsNormMulRope), Descs(c, sources), descs, ir::ToBytes(p)))
    return std::nullopt;
  auto emit = [=](RewriteContext& r, int) {
    ContextOf(r, r.original().node(anchor));
    const std::array<TensorId, 2> mapped{r.Map(sources[0]), r.Map(sources[1])};
    r.Set(outputs[0], r.builder().Fused(FusedKind::kRmsNormMulRope, mapped, p)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit), sources);
}

std::optional<Match> InverseRopeGroupedMatMulMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kCont) || c.taken(anchor)) return std::nullopt;
  const ir::Node& cont = c.node(anchor);
  const NodeId perm2 = Made(c, cont.src[0]);
  if (!Is(c, perm2, Op::kPermute) || Only(c, cont.src[0]) != anchor) return std::nullopt;
  const auto p2 = c.node(perm2).Params<ir::PermuteParams>();
  if (p2.axes != std::array<std::uint8_t, 4>{0, 2, 1, 3}) return std::nullopt;

  const NodeId matmul = Made(c, c.node(perm2).src[0]);
  if (!Is(c, matmul, Op::kMatMul) || Only(c, c.node(perm2).src[0]) != perm2) return std::nullopt;
  const ir::Node& mm = c.node(matmul);

  const NodeId perm1 = Made(c, mm.src[1]);
  if (!Is(c, perm1, Op::kPermute) || Only(c, mm.src[1]) != matmul) return std::nullopt;
  const auto p1 = c.node(perm1).Params<ir::PermuteParams>();
  if (p1.axes != std::array<std::uint8_t, 4>{0, 2, 1, 3}) return std::nullopt;

  const NodeId reshape1 = Made(c, c.node(perm1).src[0]);
  if (!Is(c, reshape1, Op::kReshape) || Only(c, c.node(perm1).src[0]) != perm1) return std::nullopt;

  const NodeId rope = Made(c, c.node(reshape1).src[0]);
  if (!Is(c, rope, Op::kRope) || Only(c, c.node(reshape1).src[0]) != reshape1) return std::nullopt;
  const ir::Node& ro = c.node(rope);
  const auto rp = ro.Params<ir::RopeParams>();
  // Match the operation, leaving specialized dimensions and row bounds to
  // the candidate kernel capability.
  if (!rp.inverse || rp.mode != ir::RopeMode::kNormal || rp.dims == 0 || rp.dims % 2 != 0 ||
      rp.table || ro.src[2].valid())
    return std::nullopt;

  const ir::TensorDesc& heads = c.tensor(ro.src[0]);
  if (rp.dims > heads.ne(0) || rp.offset != heads.ne(0) - rp.dims) return std::nullopt;

  NodeId groups_node = Made(c, mm.src[0]);
  TensorId weight_out_a = mm.src[0];
  if (Is(c, groups_node, Op::kReshape) && Only(c, mm.src[0]) == matmul) {
    weight_out_a = c.node(groups_node).src[0];
  }
  const std::array<TensorId, 3> sources = {weight_out_a, ro.src[0], ro.src[1]};
  const std::array<TensorId, 1> outputs = {cont.out[0]};
  const std::array<const ir::TensorDesc*, 1> descs = {&c.tensor(cont.out[0])};

  if (!Has(c, ir::Fused(FusedKind::kInverseRopeGroupedMatMul), Descs(c, sources), descs,
           ir::ToBytes(rp))) {
    return std::nullopt;
  }
  // Authenticate the complete assembly: valid overall input/output sizes
  // alone do not establish which rows and groups the product multiplies.
  ir::Builder definition_builder;
  std::array<TensorId, 3> inputs{};
  for (std::size_t i = 0; i < sources.size(); ++i)
    inputs[i] = definition_builder.Input(c.tensor(sources[i]).format);
  const auto expanded =
      ir::Decompose(definition_builder, ir::Fused(FusedKind::kInverseRopeGroupedMatMul),
                    ir::ToBytes(rp), inputs, {});
  if (!definition_builder.ok()) {
    return std::nullopt;
  }
  if (expanded.n != 1) return std::nullopt;
  definition_builder.Output(expanded[0]);
  auto definition = std::move(definition_builder).Finish();
  if (!definition) {
    return std::nullopt;
  }
  Building b(c);
  std::vector<TensorId> mapped(definition->tensor_count());
  if (!PrimitiveDefinition(c, b, *definition, definition->outputs()[0], outputs[0], sources, inputs,
                           cont, mapped) ||
      !b.Closed(outputs))
    return std::nullopt;

  auto emit = [=](RewriteContext& r, int) {
    ContextOf(r, r.original().node(anchor));
    const std::array<TensorId, 3> mapped = {r.Map(sources[0]), r.Map(sources[1]),
                                            r.Map(sources[2])};
    r.Set(outputs[0], r.builder().Fused(FusedKind::kInverseRopeGroupedMatMul, mapped, rp)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit), sources);
}

namespace {

// The candidate's boundaries; the full assembly is authenticated below
// against its primitive definition, not only these producer op names.
struct CompressorSide {
  TensorId state, current, indices;
};

std::optional<CompressorSide> CompressorSideOf(const MatchContext& c, TensorId t, bool overlap) {
  NodeId n = Made(c, t);
  if (overlap) {
    if (!Is(c, n, Op::kConcat)) return std::nullopt;
    n = Made(c, c.node(n).src[0]);
  }
  if (!Is(c, n, Op::kReshape)) return std::nullopt;
  n = Made(c, c.node(n).src[0]);
  if (overlap) {
    if (!Is(c, n, Op::kCont)) return std::nullopt;
    n = Made(c, c.node(n).src[0]);
    if (!Is(c, n, Op::kView)) return std::nullopt;
    n = Made(c, c.node(n).src[0]);
  }
  if (!Is(c, n, Op::kGetRows)) return std::nullopt;
  const ir::Node& get = c.node(n);
  n = Made(c, get.src[0]);
  if (overlap) {
    if (!Is(c, n, Op::kConcat)) return std::nullopt;
    n = Made(c, c.node(n).src[0]);
  }
  if (!Is(c, n, Op::kConcat)) return std::nullopt;
  return CompressorSide{c.node(n).src[0], c.node(n).src[1], get.src[1]};
}

// Matches the definition's computed DAG against this graph, stopping at
// its explicit boundary inputs. Parameter bytes and every meaningful view
// stride/offset must agree. Boundary leaves retain their actual strides. Callers validate any views
// of those leaves; compressor views follow fresh packed concatenations.
bool PrimitiveDefinition(const MatchContext& c, Building& match, const ir::Graph& definition,
                         TensorId expected, TensorId actual, std::span<const TensorId> sources,
                         std::span<const TensorId> definition_inputs, const ir::Node& anchor,
                         std::vector<TensorId>& mapped) {
  if (!expected.valid() || !actual.valid()) return expected == actual;
  if (mapped.at(expected.v).valid()) return mapped.at(expected.v) == actual;
  const ir::Node& want = definition.node(definition.producer(expected));
  if (want.key == Prim(Op::kInput)) {
    const auto at = std::ranges::find(definition_inputs, expected);
    if (at == definition_inputs.end()) return false;
    return sources[static_cast<std::size_t>(at - definition_inputs.begin())] == actual;
  }
  const NodeId id = Made(c, actual);
  const ir::Node& got = c.node(id);
  const ir::TensorDesc& wd = definition.tensor(expected);
  const ir::TensorDesc& gd = c.tensor(actual);
  // A shared weight's direct view stays joined even inside an owner's
  // fragment. It contains no owner data; all computed values still have
  // to belong to the anchor's owner.
  const bool weight_view = got.key == Prim(Op::kView) && got.nsrc == 1 &&
                           Parameter(c, got.src[0]) && std::ranges::contains(sources, got.src[0]);
  if (want.key != got.key || want.params != got.params || want.nsrc != got.nsrc || want.nout != 1 ||
      got.nout != 1 || wd.shape().ne != gd.shape().ne || wd.format.encoding != gd.format.encoding ||
      wd.format.layout != gd.format.layout || wd.is_view() != gd.is_view() ||
      got.component != anchor.component ||
      (!weight_view &&
       (got.batch != anchor.batch || gd.segment != c.tensor(anchor.out[0]).segment)) ||
      c.taken(id))
    return false;
  for (std::size_t axis = 0; axis < format::kMaxDims; ++axis) {
    if (wd.ne(axis) > 1 && wd.nb[axis] != gd.nb[axis]) return false;
  }
  if (wd.is_view()) {
    // Offsets are part of the formula, including the compressor's current
    // channel half and the distinct scale/base runs of an HC mix.
    if (wd.view_offset != gd.view_offset) return false;
  }
  for (std::size_t i = 0; i < want.nsrc; ++i) {
    if (!PrimitiveDefinition(c, match, definition, want.src[i], got.src[i], sources,
                             definition_inputs, anchor, mapped))
      return false;
  }
  mapped.at(expected.v) = actual;
  return match.Add(id);
}

}  // namespace

std::optional<Match> SoftmaxPoolCompressMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kPool) || c.taken(anchor)) return std::nullopt;
  const ir::Node& pool = c.node(anchor);
  const auto pp = pool.Params<ir::PoolParams>();
  if (pp.kind != ir::PoolKind::kSoftmax || pool.nsrc != 2) return std::nullopt;
  const bool overlap = Is(c, Made(c, pool.src[0]), Op::kConcat);
  if (overlap && pp.ratio % 2 != 0) return std::nullopt;
  const ir::CompressorParams params{.ratio = pp.ratio / (overlap ? 2U : 1U), .overlap = overlap};
  const auto values = CompressorSideOf(c, pool.src[0], overlap);
  const auto scores = CompressorSideOf(c, pool.src[1], overlap);
  if (!values || !scores || values->indices != scores->indices) return std::nullopt;
  const std::array<TensorId, 5> sources{values->state, scores->state, values->current,
                                        scores->current, values->indices};
  const std::array<TensorId, 1> outputs{pool.out[0]};
  const std::array<const ir::TensorDesc*, 1> descs{&c.tensor(outputs[0])};
  if (!Has(c, ir::Fused(FusedKind::kSoftmaxPoolCompress), Descs(c, sources), descs,
           ir::ToBytes(params)))
    return std::nullopt;
  ir::Builder b;
  std::array<TensorId, 5> inputs{};
  for (std::size_t i = 0; i < sources.size(); ++i) inputs[i] = b.Input(c.tensor(sources[i]).format);
  const auto expanded =
      ir::Decompose(b, ir::Fused(FusedKind::kSoftmaxPoolCompress), ir::ToBytes(params), inputs, {});
  if (!b.ok()) {
    return std::nullopt;
  }
  if (expanded.n != 1) return std::nullopt;
  b.Output(expanded[0]);
  auto definition = std::move(b).Finish();
  if (!definition) {
    return std::nullopt;
  }
  Building match(c);
  std::vector<TensorId> mapped(definition->tensor_count());
  if (!PrimitiveDefinition(c, match, *definition, definition->outputs()[0], outputs[0], sources,
                           inputs, pool, mapped) ||
      !match.Closed(outputs))
    return std::nullopt;
  auto emit = [=](RewriteContext& r, int) {
    ContextOf(r, r.original().node(anchor));
    std::array<TensorId, 5> mapped_sources{};
    for (std::size_t i = 0; i < sources.size(); ++i) mapped_sources[i] = r.Map(sources[i]);
    r.Set(outputs[0],
          r.builder().Fused(FusedKind::kSoftmaxPoolCompress, mapped_sources, params)[0]);
  };
  return match.Finish({{anchor, 0}}, std::move(emit), sources);
}

std::optional<Match> SinkhornHcPreMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kMul) || c.taken(anchor)) return std::nullopt;
  const ir::Node& last = c.node(anchor);
  const NodeId norm = Made(c, last.src[0]);
  const NodeId fold = Is(c, norm, Op::kRmsNorm) ? Made(c, c.node(norm).src[0]) : NodeId{};
  if (!Is(c, fold, Op::kHcPre)) return std::nullopt;
  const TensorId x = c.node(fold).src[0];
  const auto& xd = c.tensor(x);
  if (c.max_decode_rows() > 1 && xd.ne(2) > c.max_decode_rows()) return std::nullopt;
  const NodeId pre = Made(c, c.node(fold).src[1]);
  const NodeId sigmoid = Is(c, pre, Op::kScale) ? Made(c, c.node(pre).src[0]) : NodeId{};
  const NodeId add =
      IsUnary(c, sigmoid, ir::UnaryFn::kSigmoid) ? Made(c, c.node(sigmoid).src[0]) : NodeId{};
  const NodeId mul = Is(c, add, Op::kAdd) ? Made(c, c.node(add).src[0]) : NodeId{};
  const NodeId run = Is(c, mul, Op::kMul) ? Made(c, c.node(mul).src[0]) : NodeId{};
  const NodeId product = Is(c, run, Op::kView) ? Made(c, c.node(run).src[0]) : NodeId{};
  if (!Is(c, product, Op::kMatMul)) return std::nullopt;
  const NodeId scale_view = Made(c, c.node(mul).src[1]);
  const NodeId base_view = Made(c, c.node(add).src[1]);
  if (!Is(c, scale_view, Op::kView) || !Is(c, base_view, Op::kView)) return std::nullopt;
  const std::array<TensorId, 5> sources{x, c.node(product).src[0], c.node(scale_view).src[0],
                                        c.node(base_view).src[0], last.src[1]};
  // The definition's input stand-ins are packed. Its views of scale/base
  // address these whole weights, never an offset within a containing root.
  if (!ir::IsContiguous(xd)) return std::nullopt;
  for (std::size_t i = 1; i < sources.size(); ++i)
    if (!Parameter(c, sources[i]) || !ir::IsContiguous(c.tensor(sources[i]))) return std::nullopt;
  const TensorId mixes = c.node(product).out[0];
  for (const NodeId comb_id : c.readers(mixes)) {
    if (!Is(c, comb_id, Op::kHcMix)) continue;
    const ir::Node& comb = c.node(comb_id);
    const auto hp = comb.Params<ir::HcParams>();
    if (hp.mix != ir::HcMixKind::kSinkhorn || comb.src[1] != sources[2] ||
        comb.src[2] != sources[3])
      continue;
    const ir::SinkhornPreParams params{.streams = hp.streams,
                                       .eps = c.node(norm).Params<ir::NormParams>().eps,
                                       .hc_eps = hp.eps,
                                       .iterations = hp.iterations};
    ir::Builder b;
    std::array<TensorId, 5> inputs{};
    for (std::size_t i = 0; i < sources.size(); ++i)
      inputs[i] = b.Input(c.tensor(sources[i]).format);
    const auto expanded =
        ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(params), inputs, {});
    if (!b.ok()) {
      continue;
    }
    if (expanded.n != 3) continue;
    for (const TensorId out : expanded.span()) b.Output(out);
    auto definition = std::move(b).Finish();
    if (!definition) {
      continue;
    }
    for (std::uint32_t j = product.v + 1; j < anchor.v; ++j) {
      const NodeId post_id{j};
      if (!Is(c, post_id, Op::kScale)) continue;
      const std::array<TensorId, 3> outputs{last.out[0], c.node(post_id).out[0], comb.out[0]};
      std::vector<TensorId> mapped(definition->tensor_count());
      Building match(c);
      bool matches = true;
      for (std::size_t i = 0; i < outputs.size() && matches; ++i)
        matches = PrimitiveDefinition(c, match, *definition, definition->outputs()[i], outputs[i],
                                      sources, inputs, last, mapped);
      if (!matches || !match.Closed(outputs)) continue;
      // Both carries were computed earlier in the primitive graph. They
      // must not escape to a reader before their replacement is emitted.
      for (const TensorId out : outputs)
        for (const NodeId reader : c.readers(out))
          if (reader < anchor && !match.Has(reader)) matches = false;
      if (!matches || !Has(c, ir::Fused(FusedKind::kSinkhornHcPre), Descs(c, sources),
                           Descs(c, outputs), ir::ToBytes(params)))
        continue;
      auto emit = [=](RewriteContext& r, int) {
        ContextOf(r, r.original().node(anchor));
        std::array<TensorId, 5> mapped_sources{};
        for (std::size_t i = 0; i < sources.size(); ++i) mapped_sources[i] = r.Map(sources[i]);
        const auto out = r.builder().Fused(FusedKind::kSinkhornHcPre, mapped_sources, params);
        for (std::size_t i = 0; i < outputs.size(); ++i) r.Set(outputs[i], out[i]);
      };
      return match.Finish({{anchor, 0}}, std::move(emit), sources);
    }
  }
  return std::nullopt;
}

std::optional<Match> HcPostFlatNormMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kRmsNorm) || c.taken(anchor)) return std::nullopt;
  const ir::Node& norm = c.node(anchor);
  const NodeId flat_id = Made(c, norm.src[0]);
  const NodeId post_id = Is(c, flat_id, Op::kReshape) ? Made(c, c.node(flat_id).src[0]) : NodeId{};
  if (!Is(c, post_id, Op::kHcPost) || Only(c, norm.src[0]) != anchor) return std::nullopt;
  const ir::Node& post = c.node(post_id);
  if (post.nsrc != 4 || !post.src[3].valid()) return std::nullopt;
  const auto hp = post.Params<ir::HcParams>();
  if (post.params != ir::ToBytes(ir::HcParams{.streams = hp.streams})) return std::nullopt;
  const auto& pd = c.tensor(post.out[0]);
  const auto& fd = c.tensor(norm.src[0]);
  const auto& nd = c.tensor(norm.out[0]);
  // A post belongs to the preceding combine, while the flat norm belongs
  // to the next mix. The direct data edge crosses components, but never
  // owners; the flat reshape and norm must share their component.
  if (c.node(flat_id).component != norm.component || post.batch != norm.batch ||
      c.node(flat_id).batch != norm.batch || pd.segment != nd.segment || fd.segment != nd.segment ||
      pd.format.encoding != Encoding::kF32 || nd.format.encoding != Encoding::kF32 ||
      fd.shape().ne != ir::ShapeOf({pd.ne(0) * pd.ne(1), pd.ne(2)}).ne || fd.view_offset != 0 ||
      !ir::IsContiguous(pd) || !ir::IsContiguous(fd))
    return std::nullopt;
  // The paired helper reads packed boundaries; strided consumers retain
  // the primitive sequence instead of selecting a pair that cannot launch.
  for (const TensorId source : post.sources())
    if (!ir::IsContiguous(c.tensor(source))) return std::nullopt;
  const ir::HcNormPostParams params{.eps = norm.Params<ir::NormParams>().eps,
                                    .streams = hp.streams};
  const std::array<TensorId, 2> outputs{post.out[0], norm.out[0]};
  if (!Has(c, ir::Fused(FusedKind::kHcNormPost), Descs(c, post.sources()), Descs(c, outputs),
           ir::ToBytes(params)))
    return std::nullopt;
  Building match(c);
  if (!match.Add({post_id, flat_id, anchor}) || !match.Closed(outputs)) return std::nullopt;
  std::array<TensorId, 4> sources{};
  std::ranges::copy(post.sources(), sources.begin());
  auto emit = [=](RewriteContext& r, int) {
    ContextOf(r, r.original().node(post_id));
    std::array<TensorId, ir::kMaxSources> mapped{};
    for (std::size_t i = 0; i < post.nsrc; ++i) mapped[i] = r.Map(sources[i]);
    const auto out = r.builder().Fused(FusedKind::kHcNormPost,
                                       std::span<const TensorId>(mapped).first(post.nsrc), params);
    for (std::size_t i = 0; i < outputs.size(); ++i) r.Set(outputs[i], out[i]);
  };
  return match.Finish({{post_id, 0}}, std::move(emit), sources);
}

namespace {

template <std::size_t kSources, std::size_t kOutputs>
std::optional<Match> FinishSinkhornCorridor(const MatchContext& c, const ir::Node& end_node,
                                            bool want_post, NodeId place, bool pull_weights,
                                            std::span<const NodeId> body_nodes,
                                            const std::array<TensorId, kSources>& sources,
                                            const std::array<TensorId, kOutputs>& outputs,
                                            const ir::SinkhornPreParams& params) {
  const FusedKind kind = want_post ? FusedKind::kSinkhornHcPostPre : FusedKind::kSinkhornHcInit;
  const std::size_t normed_idx = want_post ? 1 : 0;
  const std::size_t weight_start = want_post ? 4 : 1;

  std::vector<NodeId> conv_y_nodes;
  TensorId y_raw{};
  std::vector<NodeId> add_y_nodes;
  TensorId add_s0{};
  TensorId add_s1{};
  if constexpr (kSources == 8) {
    const TensorId y = sources[0];
    const ir::TensorDesc& yd = c.tensor(y);
    if (yd.format.encoding == Encoding::kF32 || yd.format.encoding == Encoding::kF16) {
      std::vector<NodeId> post_cv;
      TensorId cur = y;
      NodeId reader = place;
      auto step_chain = [&](Encoding enc) -> bool {
        for (;;) {
          if (c.external(cur) || c.kept(cur) || Only(c, cur) != reader ||
              c.tensor(cur).view_offset != 0)
            return false;
          const NodeId nid = Made(c, cur);
          if (!nid.valid() || c.taken(nid)) return false;
          const ir::Node& node = c.node(nid);
          if (node.key != Prim(Op::kReshape) && node.key != Prim(Op::kView)) break;
          if (node.nsrc != 1 || node.nout != 1 || node.batch != end_node.batch) return false;
          const TensorId src = node.src[0];
          if (!src.valid()) return false;
          const ir::TensorDesc& sd = c.tensor(src);
          if (sd.format.encoding != enc || sd.format.layout != format::Layout::kDense ||
              !ir::IsContiguous(sd) || sd.view_offset != 0 || sd.shape().ne != yd.shape().ne ||
              sd.segment != yd.segment) {
            return false;
          }
          post_cv.push_back(nid);
          reader = nid;
          cur = src;
        }
        return true;
      };
      if (step_chain(yd.format.encoding)) {
        const NodeId maybe_conv = Made(c, cur);
        if (yd.format.encoding == Encoding::kF32 && Is(c, maybe_conv, Op::kConvert) &&
            !c.taken(maybe_conv) && !c.external(cur) && !c.kept(cur) && Only(c, cur) == reader) {
          const ir::Node& cv = c.node(maybe_conv);
          const TensorId raw = cv.nsrc == 1 ? cv.src[0] : TensorId{};
          if (raw.valid() && cv.batch == end_node.batch &&
              c.tensor(raw).format.encoding == Encoding::kF16 &&
              c.tensor(raw).format.layout == format::Layout::kDense &&
              ir::IsContiguous(c.tensor(raw)) && c.tensor(raw).view_offset == 0 &&
              c.tensor(raw).shape().ne == yd.shape().ne && c.tensor(raw).segment == yd.segment &&
              Unwritten(c, maybe_conv, place, raw)) {
            conv_y_nodes = post_cv;
            conv_y_nodes.push_back(maybe_conv);
            y_raw = raw;
            reader = maybe_conv;
            while (!c.external(y_raw) && !c.kept(y_raw) && Only(c, y_raw) == reader &&
                   c.tensor(y_raw).view_offset == 0) {
              const NodeId up = Made(c, y_raw);
              if (!up.valid() || c.taken(up)) break;
              const ir::Node& un = c.node(up);
              if ((un.key != Prim(Op::kReshape) && un.key != Prim(Op::kView)) || un.nsrc != 1 ||
                  un.nout != 1 || un.batch != end_node.batch) {
                break;
              }
              const TensorId earlier = un.src[0];
              if (!earlier.valid()) break;
              const ir::TensorDesc& ed = c.tensor(earlier);
              if (ed.format.encoding != Encoding::kF16 ||
                  ed.format.layout != format::Layout::kDense || !ir::IsContiguous(ed) ||
                  ed.view_offset != 0 || ed.shape().ne != yd.shape().ne ||
                  ed.segment != yd.segment || !Unwritten(c, up, place, earlier)) {
                break;
              }
              conv_y_nodes.push_back(up);
              reader = up;
              y_raw = earlier;
            }
          }
        }
        if (!y_raw.valid() && want_post && !c.external(cur) && !c.kept(cur) &&
            Only(c, cur) == reader) {
          const NodeId maybe_add = Made(c, cur);
          if (Is(c, maybe_add, Op::kAdd) && !c.taken(maybe_add)) {
            const ir::Node& an = c.node(maybe_add);
            if (an.nsrc == 2 && an.nout == 1 && an.batch == end_node.batch && an.src[0].valid() &&
                an.src[1].valid()) {
              const ir::TensorDesc& d0 = c.tensor(an.src[0]);
              const ir::TensorDesc& d1 = c.tensor(an.src[1]);
              const auto add_ok = [&](const ir::TensorDesc& td) {
                return (td.format.encoding == Encoding::kF32 ||
                        td.format.encoding == Encoding::kF16) &&
                       td.format.layout == format::Layout::kDense && ir::IsContiguous(td) &&
                       td.shape().ne == yd.shape().ne && td.segment == yd.segment;
              };
              bool chain_unwritten = true;
              for (const NodeId up : post_cv) {
                if (!Unwritten(c, up, place, c.node(up).src[0])) {
                  chain_unwritten = false;
                  break;
                }
              }
              if (chain_unwritten && add_ok(d0) && add_ok(d1) &&
                  Unwritten(c, maybe_add, place, an.src[0]) &&
                  Unwritten(c, maybe_add, place, an.src[1])) {
                add_y_nodes = std::move(post_cv);
                add_y_nodes.push_back(maybe_add);
                add_s0 = an.src[0];
                add_s1 = an.src[1];
              }
            }
          }
        }
      }
    }
  }

  const TensorId normed_out = outputs[normed_idx];
  const ir::TensorDesc& normed_f32_desc = c.tensor(normed_out);
  const auto make_f16_desc = [](ir::TensorDesc td) {
    td.format.encoding = Encoding::kF16;
    td.nb = ir::NaturalStrides(td.format);
    td.view_of = {};
    td.view_offset = 0;
    return td;
  };
  const ir::TensorDesc normed_f16_desc = make_f16_desc(normed_f32_desc);

  enum class RebindKind : std::uint8_t { kReshape, kPad, kLeaf };
  struct RebindAction {
    NodeId node{};
    RebindKind kind = RebindKind::kLeaf;
    std::size_t x_slot = 0;
    bool direct = false;
    bool leaf_out = false;
  };

  std::vector<NodeId> normed_convs;
  std::vector<RebindAction> trellis_rebinds;
  bool base_has_other_readers = false;

  const auto is_trellis_rebind_leaf =
      [&](NodeId qid, TensorId src_t, const ir::TensorDesc& f16_src) -> std::optional<std::size_t> {
    if (!qid.valid() || qid < place || c.taken(qid)) return std::nullopt;
    const ir::Node& q = c.node(qid);
    if (q.batch != end_node.batch || q.nout != 1) return std::nullopt;
    std::size_t x_slot = ir::kMaxSources;
    if (q.key == Prim(Op::kMatMul)) {
      const auto pp = q.Params<ir::ProductParams>();
      if (q.nsrc == 2 && q.src[1] == src_t && pp.accumulate == ir::Accumulate::kDefault &&
          pp.arithmetic == ir::ProductArithmetic::kImplementation && Weight(c, q.src[0])) {
        const Encoding w_enc = c.tensor(q.src[0]).format.encoding;
        const std::uint64_t cols = f16_src.ne(1) * f16_src.ne(2) * f16_src.ne(3);
        if (w_enc == Encoding::kExl3Trellis || (w_enc == Encoding::kF16 && cols > 8)) {
          x_slot = 1;
        }
      }
    } else if (q.key == Prim(Op::kMatMulId) || q.key == ir::Fused(FusedKind::kMatMulIdAdd) ||
               q.key == ir::Fused(FusedKind::kMatMulIdCombine)) {
      if (q.nsrc >= 3 && q.src[1] == src_t && Weight(c, q.src[0]) &&
          c.tensor(q.src[0]).format.encoding == Encoding::kExl3Trellis) {
        if (q.key == Prim(Op::kMatMulId)) {
          const auto pp = q.Params<ir::ProductParams>();
          if (pp.accumulate != ir::Accumulate::kDefault ||
              pp.arithmetic != ir::ProductArithmetic::kImplementation) {
            return std::nullopt;
          }
        }
        x_slot = 1;
      }
    } else if (q.key == ir::Fused(FusedKind::kMatMulGlu) ||
               q.key == ir::Fused(FusedKind::kMatMulIdGlu)) {
      if (q.nsrc >= 3 && q.src[2] == src_t && Weight(c, q.src[0]) &&
          c.tensor(q.src[0]).format.encoding == Encoding::kExl3Trellis) {
        x_slot = 2;
      }
    } else if (q.key == ir::Fused(FusedKind::kRoutedExperts)) {
      if (q.nsrc >= 6 && q.src[3] == src_t && Weight(c, q.src[0]) &&
          c.tensor(q.src[0]).format.encoding == Encoding::kExl3Trellis) {
        x_slot = 3;
      }
    }
    if (x_slot >= q.nsrc) return std::nullopt;
    for (std::size_t i = 0; i < q.nsrc; ++i) {
      if (i != x_slot && q.src[i] == src_t) return std::nullopt;
    }
    std::array<const ir::TensorDesc*, ir::kMaxSources> srcs{};
    for (std::size_t i = 0; i < q.nsrc; ++i) {
      if (i == x_slot) {
        srcs[i] = &f16_src;
      } else if (q.src[i].valid()) {
        srcs[i] = &c.tensor(q.src[i]);
      }
    }
    const std::array<const ir::TensorDesc*, 1> outs = {&c.tensor(q.out[0])};
    if (!Has(c, q.key, std::span(srcs).first(q.nsrc), outs, q.params)) return std::nullopt;
    return x_slot;
  };

  auto try_collect_chain = [&](NodeId first_node, std::vector<RebindAction>& out) -> bool {
    if (!first_node.valid() || first_node < place || c.taken(first_node)) return false;
    if (const auto slot = is_trellis_rebind_leaf(first_node, normed_out, normed_f16_desc)) {
      out.push_back({.node = first_node,
                     .kind = RebindKind::kLeaf,
                     .x_slot = *slot,
                     .direct = true,
                     .leaf_out = true});
      return true;
    }
    const auto try_reshape_or_pad = [&](auto& self, NodeId cur, TensorId parent_out,
                                        const ir::TensorDesc& parent_f16, bool direct_child,
                                        int depth) -> bool {
      if (!cur.valid() || cur < place || c.taken(cur)) return false;
      const ir::Node& cn = c.node(cur);
      const bool is_rs = Is(c, cur, Op::kReshape);
      const bool is_pd = Is(c, cur, Op::kPad);
      if ((!is_rs && !is_pd) || cn.nsrc != 1 || cn.nout != 1 || cn.src[0] != parent_out ||
          cn.batch != end_node.batch || depth > 2) {
        return false;
      }
      const TensorId cur_out = cn.out[0];
      if (c.external(cur_out) || c.kept(cur_out) || c.readers(cur_out).empty()) return false;
      const ir::TensorDesc cur_f16 = make_f16_desc(c.tensor(cur_out));
      const std::array<const ir::TensorDesc*, 1> s1 = {&parent_f16};
      const std::array<const ir::TensorDesc*, 1> o1 = {&cur_f16};
      if (!Has(c, cn.key, s1, o1, cn.params)) return false;
      out.push_back({.node = cur,
                     .kind = is_rs ? RebindKind::kReshape : RebindKind::kPad,
                     .x_slot = 0,
                     .direct = direct_child,
                     .leaf_out = false});
      for (const NodeId rr : c.readers(cur_out)) {
        if (const auto slot = is_trellis_rebind_leaf(rr, cur_out, cur_f16)) {
          out.push_back({.node = rr,
                         .kind = RebindKind::kLeaf,
                         .x_slot = *slot,
                         .direct = false,
                         .leaf_out = true});
        } else if (!self(self, rr, cur_out, cur_f16, false, depth + 1)) {
          return false;
        }
      }
      return true;
    };
    return try_reshape_or_pad(try_reshape_or_pad, first_node, normed_out, normed_f16_desc, true, 0);
  };

  if (!c.external(normed_out) && !c.kept(normed_out) && !c.readers(normed_out).empty()) {
    for (const NodeId reader : c.readers(normed_out)) {
      if (!c.taken(reader) && Is(c, reader, Op::kConvert)) {
        const ir::Node& rn = c.node(reader);
        const ir::TensorDesc& out_d = rn.nout == 1 ? c.tensor(rn.out[0]) : ir::TensorDesc{};
        if (rn.nsrc == 1 && rn.nout == 1 && rn.src[0] == normed_out && rn.batch == end_node.batch &&
            out_d.format.encoding == Encoding::kF16 &&
            out_d.format.layout == format::Layout::kDense && ir::IsContiguous(out_d) &&
            out_d.shape().ne == normed_f32_desc.shape().ne &&
            out_d.segment == normed_f32_desc.segment) {
          normed_convs.push_back(reader);
          continue;
        }
      }
      std::vector<RebindAction> chain;
      if (try_collect_chain(reader, chain)) {
        for (const RebindAction& act : chain) trellis_rebinds.push_back(act);
      } else {
        base_has_other_readers = true;
      }
    }
  }
  if (!trellis_rebinds.empty()) {
    std::ranges::sort(trellis_rebinds, {}, [](const RebindAction& a) { return a.node.v; });
    trellis_rebinds.erase(
        std::ranges::unique(trellis_rebinds, [](const RebindAction& a,
                                                const RebindAction& b) { return a.node == b.node; })
            .begin(),
        trellis_rebinds.end());
  }

  enum class NormMode : std::uint8_t { kF32, kF16, kDual };
  const std::array<bool, 2> rebind_choices{!trellis_rebinds.empty(), false};
  for (const bool use_rebinds : rebind_choices) {
    if (use_rebinds && trellis_rebinds.empty()) continue;
    const bool has_other_readers =
        use_rebinds ? base_has_other_readers : (base_has_other_readers || !trellis_rebinds.empty());
    const bool any_f16_consumers =
        !normed_convs.empty() || (use_rebinds && !trellis_rebinds.empty());

    std::array<NormMode, 2> norm_modes{NormMode::kF32, NormMode::kF32};
    std::size_t norm_mode_count = 1;
    if (any_f16_consumers) {
      norm_modes[0] = has_other_readers ? NormMode::kDual : NormMode::kF16;
      norm_modes[1] = NormMode::kF32;
      norm_mode_count = 2;
    }

    for (const int y_mode : {1, 2, 0}) {
      if (y_mode == 1 && !y_raw.valid()) continue;
      if (y_mode == 2 && (!want_post || !add_s0.valid() || !add_s1.valid())) continue;
      for (std::size_t nm_idx = 0; nm_idx < norm_mode_count; ++nm_idx) {
        const NormMode try_norm = norm_modes[nm_idx];
        const bool apply_rebinds = use_rebinds && (try_norm != NormMode::kF32);
        if (use_rebinds && !apply_rebinds) continue;

        std::array<TensorId, 9> eff_sources_buf{};
        std::copy(sources.begin(), sources.end(), eff_sources_buf.begin());
        std::size_t src_count = kSources;
        if (y_mode == 1) {
          eff_sources_buf[0] = y_raw;
        } else if (y_mode == 2) {
          eff_sources_buf[0] = add_s0;
          eff_sources_buf[8] = add_s1;
          src_count = 9;
        }
        const std::span<const TensorId> eff_sources(eff_sources_buf.data(), src_count);

        Building match(c);
        bool added = true;
        for (const NodeId nid : body_nodes) added = added && match.Add(nid);
        if (y_mode == 1) {
          for (const NodeId nid : conv_y_nodes) added = added && match.Add(nid);
        } else if (y_mode == 2) {
          for (const NodeId nid : add_y_nodes) added = added && match.Add(nid);
        }
        if (try_norm != NormMode::kF32) {
          for (const NodeId cid : normed_convs) added = added && match.Add(cid);
          if (apply_rebinds) {
            for (const RebindAction& act : trellis_rebinds) added = added && match.Add(act.node);
          }
        }
        if (!added) continue;
        if (pull_weights &&
            !match.PullParameters(place, std::span<const TensorId>(eff_sources_buf.data(), kSources)
                                             .subspan(weight_start))) {
          continue;
        }

        std::vector<TensorId> closed_outs;
        closed_outs.reserve(outputs.size() + (try_norm != NormMode::kF32
                                                  ? (normed_convs.size() +
                                                     (apply_rebinds ? trellis_rebinds.size() : 0))
                                                  : 0));
        for (std::size_t i = 0; i < outputs.size(); ++i) {
          if (try_norm == NormMode::kF16 && i == normed_idx) continue;
          closed_outs.push_back(outputs[i]);
        }
        std::vector<TensorId> conv_outs;
        if (try_norm != NormMode::kF32) {
          conv_outs.reserve(normed_convs.size());
          for (const NodeId cid : normed_convs) {
            const TensorId co = c.node(cid).out[0];
            conv_outs.push_back(co);
            closed_outs.push_back(co);
          }
          if (apply_rebinds) {
            for (const RebindAction& act : trellis_rebinds) {
              if (act.leaf_out) closed_outs.push_back(c.node(act.node).out[0]);
            }
          }
        }
        if (!match.Closed(closed_outs)) continue;

        bool reader_before_place = false;
        for (const TensorId out : closed_outs) {
          for (const NodeId reader : c.readers(out)) {
            if (reader < place && !match.Has(reader)) {
              reader_before_place = true;
              break;
            }
          }
          if (reader_before_place) break;
        }
        if (reader_before_place) continue;

        ir::SinkhornPreParams eff_params = params;
        eff_params.dual_normed = (try_norm == NormMode::kDual);
        std::array<const ir::TensorDesc*, kOutputs + 1> out_descs_buf{};
        std::size_t out_count = kOutputs;
        for (std::size_t i = 0; i < kOutputs; ++i) {
          out_descs_buf[i] = (try_norm == NormMode::kF16 && i == normed_idx)
                                 ? &normed_f16_desc
                                 : &c.tensor(outputs[i]);
        }
        if (try_norm == NormMode::kDual) {
          out_descs_buf[kOutputs] = &normed_f16_desc;
          out_count = kOutputs + 1;
        }
        if (!Has(c, ir::Fused(kind), Descs(c, eff_sources),
                 std::span<const ir::TensorDesc*>(out_descs_buf.data(), out_count),
                 ir::ToBytes(eff_params))) {
          continue;
        }

        auto pulled = match.TakePulled();
        std::array<Encoding, kOutputs + 1> out_encodings_buf{};
        for (std::size_t i = 0; i < kOutputs; ++i) {
          out_encodings_buf[i] =
              (try_norm == NormMode::kF16 && i == normed_idx) ? Encoding::kF16 : Encoding::kF32;
        }
        if (try_norm == NormMode::kDual) out_encodings_buf[kOutputs] = Encoding::kF16;
        std::vector<Encoding> out_encodings(out_encodings_buf.begin(),
                                            out_encodings_buf.begin() + out_count);

        std::vector<std::pair<NodeId, int>> places;
        std::vector<RebindAction> rebinds_for_emit;
        std::vector<TensorId> finish_sources(eff_sources.begin(), eff_sources.end());
        places.emplace_back(place, 0);
        if (apply_rebinds) {
          rebinds_for_emit = trellis_rebinds;
          for (std::size_t i = 0; i < rebinds_for_emit.size(); ++i) {
            places.emplace_back(rebinds_for_emit[i].node, static_cast<int>(i + 1));
            for (const TensorId s : c.node(rebinds_for_emit[i].node).sources()) {
              if (!s.valid() || s == normed_out || match.Has(Made(c, s))) continue;
              if (!std::ranges::contains(finish_sources, s)) finish_sources.push_back(s);
            }
          }
        }

        auto emit = [eff_sources_buf, src_count, outputs, eff_params, place, kind, normed_idx,
                     try_norm, out_encodings = std::move(out_encodings),
                     conv_outs = std::move(conv_outs), pulled = std::move(pulled),
                     rebinds = std::move(rebinds_for_emit)](RewriteContext& r, int id) {
          if (id == 0) {
            if (!pulled.empty()) PullLeaves(r, pulled);
            ContextOf(r, r.original().node(place));
            std::array<TensorId, 9> mapped_sources{};
            for (std::size_t i = 0; i < src_count; ++i)
              mapped_sources[i] = r.Map(eff_sources_buf[i]);
            const auto out =
                r.builder().FusedBytes(kind, std::span(mapped_sources).first(src_count),
                                       ir::ToBytes(eff_params), out_encodings);
            TensorId f16_normed{};
            for (std::size_t i = 0; i < kOutputs; ++i) {
              if (try_norm == NormMode::kF16 && i == normed_idx) {
                f16_normed = out[i];
                for (const TensorId co : conv_outs) r.Set(co, out[i]);
              } else {
                r.Set(outputs[i], out[i]);
              }
            }
            if (try_norm == NormMode::kDual) {
              f16_normed = out[kOutputs];
              for (const TensorId co : conv_outs) r.Set(co, out[kOutputs]);
            }
            if (f16_normed.valid()) r.local().push_back(f16_normed);
            return;
          }
          const RebindAction& act = rebinds.at(static_cast<std::size_t>(id - 1));
          const ir::Graph& g = r.original();
          const ir::Node& orig = g.node(act.node);
          ContextOf(r, orig);
          ir::Builder& bl = r.builder();
          const TensorId in_src = act.direct ? r.local().at(0) : r.Map(orig.src[act.x_slot]);
          if (act.kind == RebindKind::kReshape) {
            r.Set(orig.out[0], bl.Reshape(in_src, g.tensor(orig.out[0]).shape()));
            return;
          }
          if (act.kind == RebindKind::kPad) {
            r.Set(orig.out[0], bl.Pad(in_src, orig.Params<ir::PadParams>()));
            return;
          }
          std::array<TensorId, ir::kMaxSources> srcs{};
          for (std::size_t i = 0; i < orig.nsrc; ++i) {
            if (i == act.x_slot) {
              srcs[i] = in_src;
            } else if (orig.src[i].valid()) {
              srcs[i] = r.Map(orig.src[i]);
            }
          }
          const std::array<ir::TensorDesc, 1> req = {g.tensor(orig.out[0])};
          r.Set(orig.out[0],
                bl.Emit(orig.key, orig.params, std::span(srcs).first(orig.nsrc), req)[0]);
        };
        if (auto finished = match.Finish(places, std::move(emit), finish_sources)) {
          return finished;
        }
      }
    }
  }
  return std::nullopt;
}

std::optional<Match> MatchSinkhornCorridorImpl(const MatchContext& c, NodeId anchor,
                                               bool want_post) {
  if (c.taken(anchor)) return std::nullopt;
  const ir::Node& end_node = c.node(anchor);

  // Round-1 upgrade over decode Round-0 FusedKind::kSinkhornHcPre + upstream Op::kHcPost.
  if (want_post && end_node.key == ir::Fused(FusedKind::kSinkhornHcPre)) {
    if (end_node.nsrc != 5 || end_node.nout != 3) return std::nullopt;
    const NodeId post_id = Made(c, end_node.src[0]);
    if (!Is(c, post_id, Op::kHcPost) || c.taken(post_id)) return std::nullopt;
    const ir::Node& post = c.node(post_id);
    if (post.nsrc != 4 || !post.src[3].valid()) return std::nullopt;
    const auto sp = end_node.Params<ir::SinkhornPreParams>();
    if (sp.streams != 4 || post.params != ir::ToBytes(ir::HcParams{.streams = sp.streams})) {
      return std::nullopt;
    }
    if (post.batch != end_node.batch ||
        c.tensor(post.out[0]).segment != c.tensor(end_node.out[0]).segment) {
      return std::nullopt;
    }
    const std::array<TensorId, 8> sources{post.src[0],     post.src[1],     post.src[2],
                                          post.src[3],     end_node.src[1], end_node.src[2],
                                          end_node.src[3], end_node.src[4]};
    const std::array<TensorId, 4> outputs{post.out[0], end_node.out[0], end_node.out[1],
                                          end_node.out[2]};
    if (!ir::IsContiguous(c.tensor(sources[0])) || !ir::IsContiguous(c.tensor(sources[1]))) {
      return std::nullopt;
    }
    for (std::size_t i = 4; i < sources.size(); ++i) {
      if (!Parameter(c, sources[i]) || !ir::IsContiguous(c.tensor(sources[i]))) return std::nullopt;
    }
    if (c.tensor(sources[2]).format.layout != format::Layout::kDense ||
        c.tensor(sources[2]).nb[0] != sizeof(float) ||
        c.tensor(sources[3]).format.layout != format::Layout::kDense ||
        c.tensor(sources[3]).nb[0] != sizeof(float)) {
      return std::nullopt;
    }
    const NodeId place = post_id;
    const std::array<NodeId, 2> body_nodes{post_id, anchor};
    return FinishSinkhornCorridor(c, end_node, /*want_post=*/true, place, /*pull_weights=*/true,
                                  body_nodes, sources, outputs, sp);
  }

  // Round-1 upgrade over decode Round-0 FusedKind::kSinkhornHcPre when not fed by a fusable
  // 4-source Op::kHcPost (e.g., Layer 0 Init site).
  if (!want_post && end_node.key == ir::Fused(FusedKind::kSinkhornHcPre)) {
    if (end_node.nsrc != 5 || end_node.nout != 3) return std::nullopt;
    const auto sp = end_node.Params<ir::SinkhornPreParams>();
    const TensorId h_src = end_node.src[0];
    if (sp.streams != 4 || !ir::IsContiguous(c.tensor(h_src))) return std::nullopt;
    const NodeId maybe_post = Made(c, h_src);
    const bool fusable_hc_post =
        Is(c, maybe_post, Op::kHcPost) && !c.taken(maybe_post) && c.node(maybe_post).nsrc == 4 &&
        c.node(maybe_post).src[3].valid() &&
        c.node(maybe_post).params == ir::ToBytes(ir::HcParams{.streams = 4}) &&
        c.node(maybe_post).batch == end_node.batch &&
        c.tensor(c.node(maybe_post).out[0]).segment == c.tensor(end_node.out[0]).segment &&
        ir::IsContiguous(c.tensor(c.node(maybe_post).src[0])) &&
        ir::IsContiguous(c.tensor(c.node(maybe_post).src[1])) &&
        c.tensor(c.node(maybe_post).src[2]).format.layout == format::Layout::kDense &&
        c.tensor(c.node(maybe_post).src[2]).nb[0] == sizeof(float) &&
        c.tensor(c.node(maybe_post).src[3]).format.layout == format::Layout::kDense &&
        c.tensor(c.node(maybe_post).src[3]).nb[0] == sizeof(float);
    if (fusable_hc_post) return std::nullopt;
    const std::array<TensorId, 5> sources{end_node.src[0], end_node.src[1], end_node.src[2],
                                          end_node.src[3], end_node.src[4]};
    for (std::size_t i = 1; i < sources.size(); ++i) {
      if (!Parameter(c, sources[i]) || !ir::IsContiguous(c.tensor(sources[i]))) return std::nullopt;
    }
    const std::array<TensorId, 3> outputs{end_node.out[0], end_node.out[1], end_node.out[2]};
    const std::array<NodeId, 1> body_nodes{anchor};
    return FinishSinkhornCorridor(c, end_node, /*want_post=*/false, anchor, /*pull_weights=*/false,
                                  body_nodes, sources, outputs, sp);
  }

  // Unfused primitive chain / Round-0 (kHcNormPost + kRmsNormMul) form.
  TensorId folded{};
  TensorId norm{};
  TensorId normed_out{};
  float rms_eps = 0.0F;
  std::vector<NodeId> body_nodes;
  if (end_node.key == ir::Fused(FusedKind::kRmsNormMul)) {
    if (end_node.nsrc != 2 || end_node.nout != 1) return std::nullopt;
    folded = end_node.src[0];
    norm = end_node.src[1];
    normed_out = end_node.out[0];
    rms_eps = end_node.Params<ir::NormParams>().eps;
    body_nodes.push_back(anchor);
  } else if (Is(c, anchor, Op::kMul)) {
    const NodeId norm_id = Made(c, end_node.src[0]);
    if (!Is(c, norm_id, Op::kRmsNorm) || c.taken(norm_id)) return std::nullopt;
    folded = c.node(norm_id).src[0];
    norm = end_node.src[1];
    normed_out = end_node.out[0];
    rms_eps = c.node(norm_id).Params<ir::NormParams>().eps;
    body_nodes.push_back(norm_id);
    body_nodes.push_back(anchor);
  } else {
    return std::nullopt;
  }
  if (!Parameter(c, norm) || !ir::IsContiguous(c.tensor(norm))) return std::nullopt;

  const NodeId fold_id = Made(c, folded);
  if (!Is(c, fold_id, Op::kHcPre) || c.taken(fold_id)) return std::nullopt;
  if (c.node(fold_id).params !=
      ir::ToBytes(ir::HcParams{.fold = ir::HcFold::kWeights, .streams = 4})) {
    return std::nullopt;
  }
  const TensorId h_src = c.node(fold_id).src[0];
  const TensorId pre_t = c.node(fold_id).src[1];
  if (!ir::IsContiguous(c.tensor(h_src))) return std::nullopt;
  const std::uint64_t width = c.tensor(h_src).ne(0);
  const std::uint64_t tokens = c.tensor(h_src).ne(2);
  if (width == 0 || tokens == 0 || c.tensor(h_src).ne(1) != 4) return std::nullopt;

  const NodeId pre_scale_id = Made(c, pre_t);
  if (!Is(c, pre_scale_id, Op::kScale) || c.taken(pre_scale_id)) return std::nullopt;
  const auto pre_sp = c.node(pre_scale_id).Params<ir::ScaleParams>();
  if (pre_sp.scale != 1.0F) return std::nullopt;
  const float hc_eps = pre_sp.bias;

  const NodeId pre_sig_id = Made(c, c.node(pre_scale_id).src[0]);
  const NodeId pre_add_id = IsUnary(c, pre_sig_id, ir::UnaryFn::kSigmoid) && !c.taken(pre_sig_id)
                                ? Made(c, c.node(pre_sig_id).src[0])
                                : NodeId{};
  const NodeId pre_mul_id = Is(c, pre_add_id, Op::kAdd) && !c.taken(pre_add_id)
                                ? Made(c, c.node(pre_add_id).src[0])
                                : NodeId{};
  if (!Is(c, pre_mul_id, Op::kMul) || c.taken(pre_mul_id)) return std::nullopt;

  const NodeId pre_run_v = Made(c, c.node(pre_mul_id).src[0]);
  const NodeId pre_scale_v = Made(c, c.node(pre_mul_id).src[1]);
  const NodeId pre_base_v = Made(c, c.node(pre_add_id).src[1]);
  if (!Is(c, pre_run_v, Op::kView) || c.taken(pre_run_v) || !Is(c, pre_scale_v, Op::kView) ||
      c.taken(pre_scale_v) || !Is(c, pre_base_v, Op::kView) || c.taken(pre_base_v)) {
    return std::nullopt;
  }

  const TensorId mixes = c.node(pre_run_v).src[0];
  const TensorId scale = c.node(pre_scale_v).src[0];
  const TensorId base = c.node(pre_base_v).src[0];
  if (!Parameter(c, scale) || !Parameter(c, base) || !ir::IsContiguous(c.tensor(scale)) ||
      !ir::IsContiguous(c.tensor(base))) {
    return std::nullopt;
  }
  const auto& pre_run_td = c.tensor(c.node(pre_run_v).out[0]);
  const auto& pre_scale_td = c.tensor(c.node(pre_scale_v).out[0]);
  const auto& pre_base_td = c.tensor(c.node(pre_base_v).out[0]);
  const auto& mixes_td = c.tensor(c.node(pre_run_v).src[0]);
  if (pre_run_td.view_offset != 0 || pre_run_td.ne(0) != 4 || pre_run_td.ne(1) != tokens ||
      pre_run_td.ne(2) != 1 || pre_run_td.ne(3) != 1 || pre_run_td.nb[0] != mixes_td.nb[0] ||
      pre_run_td.nb[1] != mixes_td.nb[1] || pre_scale_td.view_offset != 0 ||
      pre_scale_td.ne(0) != 1 || pre_scale_td.ne(1) != 1 || pre_scale_td.ne(2) != 1 ||
      pre_scale_td.ne(3) != 1 || pre_base_td.view_offset != 0 || pre_base_td.ne(0) != 4 ||
      pre_base_td.ne(1) != 1 || pre_base_td.ne(2) != 1 || pre_base_td.ne(3) != 1 ||
      pre_base_td.nb[0] != sizeof(float)) {
    return std::nullopt;
  }

  const NodeId mix_prod_id = Made(c, mixes);
  if (!Is(c, mix_prod_id, Op::kMatMul) || c.taken(mix_prod_id) ||
      c.node(mix_prod_id).params != ir::ToBytes(ir::ProductParams{})) {
    return std::nullopt;
  }
  const TensorId fn = c.node(mix_prod_id).src[0];
  const TensorId flat_norm = c.node(mix_prod_id).src[1];
  if (!Parameter(c, fn) || !ir::IsContiguous(c.tensor(fn))) return std::nullopt;

  // Locate comb (Op::kHcMix kSinkhorn) and post tail reading `mixes`.
  NodeId comb_id{};
  NodeId post_run_v{};
  NodeId post_mul_id{};
  NodeId post_scale_v{};
  NodeId post_add_id{};
  NodeId post_base_v{};
  NodeId post_sig_id{};
  NodeId post_scale_id{};
  for (const NodeId r : c.readers(mixes)) {
    if (c.taken(r)) continue;
    if (Is(c, r, Op::kHcMix)) {
      const auto& rn = c.node(r);
      const auto hp = rn.Params<ir::HcParams>();
      if (rn.src[0] == mixes && rn.src[1] == scale && rn.src[2] == base &&
          hp.mix == ir::HcMixKind::kSinkhorn && hp.streams == 4 && hp.iterations >= 1 &&
          hp.mix_offset == 0 && hp.scale_index == 0 && hp.eps == hc_eps &&
          rn.params == ir::ToBytes(ir::HcParams{.mix = ir::HcMixKind::kSinkhorn,
                                                .streams = 4,
                                                .iterations = hp.iterations,
                                                .eps = hc_eps})) {
        comb_id = r;
      }
      continue;
    }
    if (Is(c, r, Op::kView) && r != pre_run_v) {
      const auto& vtd = c.tensor(c.node(r).out[0]);
      if (vtd.view_offset != 4 * mixes_td.nb[0] || vtd.ne(0) != 4 || vtd.ne(1) != tokens ||
          vtd.ne(2) != 1 || vtd.ne(3) != 1 || vtd.nb[0] != mixes_td.nb[0] ||
          vtd.nb[1] != mixes_td.nb[1]) {
        continue;
      }
      const NodeId m = OnlyOf(c, c.node(r).out[0], Op::kMul).value_or(NodeId{});
      const NodeId a =
          m.valid() ? OnlyOf(c, c.node(m).out[0], Op::kAdd).value_or(NodeId{}) : NodeId{};
      const NodeId s =
          a.valid() ? OnlyOf(c, c.node(a).out[0], Op::kUnary).value_or(NodeId{}) : NodeId{};
      const NodeId sc =
          s.valid() ? OnlyOf(c, c.node(s).out[0], Op::kScale).value_or(NodeId{}) : NodeId{};
      if (!m.valid() || !a.valid() || !s.valid() || !sc.valid() || c.taken(m) || c.taken(a) ||
          c.taken(s) || c.taken(sc) || !IsUnary(c, s, ir::UnaryFn::kSigmoid)) {
        continue;
      }
      const auto psp = c.node(sc).Params<ir::ScaleParams>();
      if (psp.scale != 2.0F || psp.bias != 0.0F) continue;
      const NodeId sv = Made(c, c.node(m).src[1]);
      const NodeId bv = Made(c, c.node(a).src[1]);
      if (!Is(c, sv, Op::kView) || c.taken(sv) || !Is(c, bv, Op::kView) || c.taken(bv)) continue;
      const auto& svd = c.tensor(c.node(sv).out[0]);
      const auto& bvd = c.tensor(c.node(bv).out[0]);
      if (c.node(sv).src[0] != scale || svd.view_offset != sizeof(float) || svd.ne(0) != 1 ||
          svd.ne(1) != 1 || svd.ne(2) != 1 || svd.ne(3) != 1 || c.node(bv).src[0] != base ||
          bvd.view_offset != 4 * sizeof(float) || bvd.ne(0) != 4 || bvd.ne(1) != 1 ||
          bvd.ne(2) != 1 || bvd.ne(3) != 1 || bvd.nb[0] != sizeof(float)) {
        continue;
      }
      post_run_v = r;
      post_mul_id = m;
      post_scale_v = sv;
      post_add_id = a;
      post_base_v = bv;
      post_sig_id = s;
      post_scale_id = sc;
    }
  }
  if (!comb_id.valid() || !post_scale_id.valid()) return std::nullopt;

  const ir::SinkhornPreParams params{
      .streams = 4,
      .eps = rms_eps,
      .hc_eps = hc_eps,
      .iterations = c.node(comb_id).Params<ir::HcParams>().iterations,
  };

  body_nodes.insert(body_nodes.end(),
                    {fold_id, pre_scale_id, pre_sig_id, pre_add_id, pre_mul_id, pre_run_v,
                     pre_scale_v, pre_base_v, mix_prod_id, comb_id, post_run_v, post_mul_id,
                     post_scale_v, post_add_id, post_base_v, post_sig_id, post_scale_id});

  const NodeId top_id = Made(c, flat_norm);
  if (!top_id.valid() || c.taken(top_id)) return std::nullopt;
  const ir::Node& top = c.node(top_id);

  if (want_post) {
    TensorId y{}, residual{}, post_in{}, comb_in{};
    NodeId place{};
    if (top.key == ir::Fused(FusedKind::kHcNormPost)) {
      if (top.nsrc != 4 || top.nout != 2 || top.out[1] != flat_norm || top.out[0] != h_src) {
        return std::nullopt;
      }
      const auto np = top.Params<ir::HcNormPostParams>();
      if (np.streams != 4 || np.eps != rms_eps || top.batch != end_node.batch ||
          c.tensor(h_src).segment != c.tensor(normed_out).segment) {
        return std::nullopt;
      }
      y = top.src[0];
      residual = top.src[1];
      post_in = top.src[2];
      comb_in = top.src[3];
      place = top_id;
      body_nodes.push_back(top_id);
    } else if (Is(c, top_id, Op::kRmsNorm) && top.Params<ir::NormParams>().eps == rms_eps) {
      const NodeId flat_id = Made(c, top.src[0]);
      const NodeId post_id = Is(c, flat_id, Op::kReshape) && !c.taken(flat_id)
                                 ? Made(c, c.node(flat_id).src[0])
                                 : NodeId{};
      if (!Is(c, post_id, Op::kHcPost) || c.taken(post_id) ||
          Only(c, top.src[0]).value_or(NodeId{}) != top_id) {
        return std::nullopt;
      }
      const ir::Node& post_node = c.node(post_id);
      if (post_node.nsrc != 4 || !post_node.src[3].valid() || post_node.out[0] != h_src ||
          post_node.params != ir::ToBytes(ir::HcParams{.streams = 4}) ||
          post_node.batch != end_node.batch || c.node(flat_id).batch != end_node.batch ||
          top.batch != end_node.batch || c.tensor(h_src).segment != c.tensor(normed_out).segment ||
          c.tensor(top.src[0]).segment != c.tensor(normed_out).segment ||
          c.tensor(top.out[0]).segment != c.tensor(normed_out).segment) {
        return std::nullopt;
      }
      y = post_node.src[0];
      residual = post_node.src[1];
      post_in = post_node.src[2];
      comb_in = post_node.src[3];
      place = post_id;
      body_nodes.push_back(post_id);
      body_nodes.push_back(flat_id);
      body_nodes.push_back(top_id);
    } else {
      return std::nullopt;
    }

    if (!ir::IsContiguous(c.tensor(y)) || !ir::IsContiguous(c.tensor(residual)) ||
        c.tensor(post_in).format.layout != format::Layout::kDense ||
        c.tensor(post_in).nb[0] != sizeof(float) ||
        c.tensor(comb_in).format.layout != format::Layout::kDense ||
        c.tensor(comb_in).nb[0] != sizeof(float)) {
      return std::nullopt;
    }
    const std::array<TensorId, 8> sources{y, residual, post_in, comb_in, fn, scale, base, norm};
    const std::array<TensorId, 4> outputs{h_src, normed_out, c.node(post_scale_id).out[0],
                                          c.node(comb_id).out[0]};
    return FinishSinkhornCorridor(c, end_node, /*want_post=*/true, place, /*pull_weights=*/true,
                                  body_nodes, sources, outputs, params);
  }

  // !want_post: Init site (Reshape(h_src) -> RmsNorm -> ... -> kRmsNormMul/Mul).
  if (!Is(c, top_id, Op::kRmsNorm) || top.Params<ir::NormParams>().eps != rms_eps) {
    return std::nullopt;
  }
  const NodeId flat_id = Made(c, top.src[0]);
  if (!Is(c, flat_id, Op::kReshape) || c.taken(flat_id) || c.node(flat_id).src[0] != h_src ||
      Only(c, top.src[0]).value_or(NodeId{}) != top_id || top.batch != end_node.batch ||
      c.node(flat_id).batch != end_node.batch ||
      c.tensor(h_src).segment != c.tensor(normed_out).segment ||
      c.tensor(top.src[0]).segment != c.tensor(normed_out).segment ||
      c.tensor(top.out[0]).segment != c.tensor(normed_out).segment) {
    return std::nullopt;
  }
  body_nodes.push_back(flat_id);
  body_nodes.push_back(top_id);
  const std::array<TensorId, 5> sources{h_src, fn, scale, base, norm};
  const std::array<TensorId, 3> outputs{normed_out, c.node(post_scale_id).out[0],
                                        c.node(comb_id).out[0]};
  return FinishSinkhornCorridor(c, end_node, /*want_post=*/false, anchor, /*pull_weights=*/false,
                                body_nodes, sources, outputs, params);
}

}  // namespace

std::optional<Match> SinkhornHcCorridorMatch(const MatchContext& c, NodeId anchor) {
  return MatchSinkhornCorridorImpl(c, anchor, /*want_post=*/true);
}

std::optional<Match> SinkhornHcInitCorridorMatch(const MatchContext& c, NodeId anchor) {
  return MatchSinkhornCorridorImpl(c, anchor, /*want_post=*/false);
}

// mean_pool_norm_rope_store: an owner's block keys (their raw rows pooled, normed, rotated
// and rounded, stored at their cells) as llmp.qsa.pool, which writes only
// the blocks the step completes.
std::optional<Match> MeanPoolNormRopeStoreMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kCacheStore) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& cs = c.node(anchor);
  const TensorId blocks = cs.src[0];
  if (c.producer(blocks).key != Prim(Op::kState) ||
      c.tensor(blocks).format.encoding != Encoding::kBF16) {
    return std::nullopt;
  }
  const NodeId r2 = Made(c, cs.src[1]);
  const NodeId cv = Is(c, r2, Op::kReshape) ? Made(c, c.node(r2).src[0]) : NodeId{};
  const NodeId ro = Is(c, cv, Op::kConvert) ? Made(c, c.node(cv).src[0]) : NodeId{};
  const NodeId r1 = Is(c, ro, Op::kRope) ? Made(c, c.node(ro).src[0]) : NodeId{};
  const NodeId m = Is(c, r1, Op::kReshape) ? Made(c, c.node(r1).src[0]) : NodeId{};
  const NodeId n = Is(c, m, Op::kMul) ? Made(c, c.node(m).src[0]) : NodeId{};
  const NodeId po = Is(c, n, Op::kRmsNorm) ? Made(c, c.node(n).src[0]) : NodeId{};
  if (!Is(c, po, Op::kPool) || !Parameter(c, c.node(m).src[1]) || c.node(ro).source(2).valid()) {
    return std::nullopt;
  }
  const auto pool = c.node(po).Params<ir::PoolParams>();
  if (pool.kind != ir::PoolKind::kMean) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({po, n, m, r1, ro, cv, r2, anchor})) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs = {cs.out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const TensorId positions = Positions1(c);
  if (!positions.valid()) {
    return std::nullopt;
  }
  const ir::BlockPoolParams params{.eps = c.node(n).Params<ir::NormParams>().eps,
                                   .ratio = pool.ratio,
                                   .rope = c.node(ro).Params<ir::RopeParams>()};
  const std::array<TensorId, 6> s = {c.node(po).src[0], blocks,    c.node(m).src[1],
                                     c.node(ro).src[1], cs.src[2], positions};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(blocks)};
  if (!Has(c, ir::Fused(FusedKind::kMeanPoolNormRopeStore), Descs(c, s), o, ir::ToBytes(params))) {
    return std::nullopt;
  }
  const StepShape* shape = c.shape();
  const std::uint8_t segment = c.tensor(blocks).segment;
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    const TensorId pos = SegmentPositions(r, shape, positions, segment);
    ContextOf(r, g.node(anchor));
    const std::array<TensorId, 6> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2]),
                                         r.Map(s[3]), r.Map(s[4]), pos};
    r.Set(g.node(anchor).out[0],
          r.builder().Fused(FusedKind::kMeanPoolNormRopeStore, src, params)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// block_sparse_attention: an owner's selection past the indexer's budget and its
// attention as llmp.qsa.topk and llmp.qsa.attn: the kept cells listed and
// attended alone (no mask of every cell by every row).
std::optional<Match> BlockSparseAttentionMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kAttention) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& at = c.node(anchor);
  const auto ap = at.Params<ir::AttnParams>();
  if (!ap.sparse_any || at.source(4).valid()) {
    return std::nullopt;
  }
  const NodeId pq = Made(c, at.src[0]);
  const NodeId ad2 = Made(c, at.src[3]);
  if (!Is(c, pq, Op::kPermute) || !Is(c, ad2, Op::kAdd) || Only(c, at.src[0]) != anchor ||
      Only(c, at.src[3]) != anchor) {
    return std::nullopt;
  }
  const NodeId rs3 = Made(c, c.node(ad2).src[0]);
  const NodeId vm = Made(c, c.node(ad2).src[1]);
  const NodeId cs = Is(c, rs3, Op::kReshape) ? Made(c, c.node(rs3).src[0]) : NodeId{};
  if (!Is(c, vm, Op::kView) || !Is(c, cs, Op::kCacheStore)) {
    return std::nullopt;
  }
  const NodeId f2 = Made(c, c.node(cs).src[0]);
  const NodeId f3 = Made(c, c.node(cs).src[1]);
  const NodeId tk = Made(c, c.node(cs).src[2]);
  const NodeId ad1 = Is(c, tk, Op::kTopK) ? Made(c, c.node(tk).src[0]) : NodeId{};
  if (!Is(c, f2, Op::kFill) || !Is(c, f3, Op::kFill) || !Is(c, ad1, Op::kAdd)) {
    return std::nullopt;
  }
  const NodeId rs2 = Made(c, c.node(ad1).src[0]);
  const TensorId causal = c.node(ad1).src[1];
  const NodeId rp = Is(c, rs2, Op::kReshape) ? Made(c, c.node(rs2).src[0]) : NodeId{};
  const NodeId rs1 = Is(c, rp, Op::kRepeat) ? Made(c, c.node(rp).src[0]) : NodeId{};
  const NodeId is = Is(c, rs1, Op::kReshape) ? Made(c, c.node(rs1).src[0]) : NodeId{};
  if (!Is(c, is, Op::kIndexScore)) {
    return std::nullopt;
  }
  const ir::Node& isn = c.node(is);
  if (isn.Params<ir::RoundedIndexScoreParams>().query != ir::QueryRounding::kF16)
    return std::nullopt;
  const NodeId f1 = Made(c, isn.src[2]);
  const NodeId rb = Made(c, isn.src[3]);
  const NodeId scb = Is(c, rb, Op::kReshape) ? Made(c, c.node(rb).src[0]) : NodeId{};
  const NodeId cl = Is(c, scb, Op::kScale) ? Made(c, c.node(scb).src[0]) : NodeId{};
  if (!Is(c, f1, Op::kFill) || !Is(c, cl, Op::kClamp)) {
    return std::nullopt;
  }
  const auto clamp = c.node(cl).Params<ir::ClampParams>();
  const auto bias_scale = c.node(scb).Params<ir::ScaleParams>();
  if (c.node(f1).Params<ir::FillParams>().value != 1.0F ||
      c.node(f2).Params<ir::FillParams>().value != -std::numeric_limits<float>::infinity() ||
      c.node(f3).Params<ir::FillParams>().value != 0.0F || clamp.min != -1e9F ||
      clamp.max != 0.0F || bias_scale.scale != -1.0F || bias_scale.bias != 0.0F ||
      c.node(pq).Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{0, 2, 1, 3}) {
    return std::nullopt;
  }
  const TensorId seen = c.node(cl).src[0];
  const TensorId keys = isn.src[1];
  // The index queries: the rounded rows of the prep (one owner), or a view
  // of them (several).
  TensorId qi = isn.src[0];
  NodeId qi_view{};
  NodeId convert{};
  if (Is(c, Made(c, qi), Op::kView)) {
    qi_view = Made(c, qi);
    qi = c.node(qi_view).src[0];
  }
  if (Is(c, Made(c, qi), Op::kConvert)) {
    convert = Made(c, qi);
  } else {
    return std::nullopt;
  }
  if (c.tensor(c.node(convert).out[0]).format.encoding != Encoding::kBF16) return std::nullopt;
  const TensorId qi_f32 = c.node(convert).src[0];
  // The result's rows.
  const auto ra = OnlyOf(c, at.out[0], Op::kReshape);
  if (!ra) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({pq, anchor, *ra, f1, cl, scb, rb, is, rs1, rp, rs2, ad1, tk, f2, f3, cs, rs3, vm,
              ad2})) {
    return std::nullopt;
  }
  if (qi_view.valid() && !b.Add(qi_view)) {
    return std::nullopt;
  }
  if (!qi_view.valid() && Only(c, c.node(convert).out[0]) == is && !b.Add(convert)) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs = {c.node(*ra).out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const TensorId positions = Positions1(c);
  if (!positions.valid()) {
    return std::nullopt;
  }
  const TensorId q = c.node(pq).src[0];
  const TensorId mask = c.node(vm).src[0];
  const auto tkp = c.node(tk).Params<ir::TopKParams>();
  const auto rpd = c.tensor(c.node(rp).out[0]);
  const ir::BlockSparseAttnParams params{
      .attn = ap, .width = tkp.k, .ratio = static_cast<std::uint32_t>(rpd.ne(0))};
  // The index queries in F32 (the selection rounds them): the prep's rows,
  // or the owner's view of them.
  const ir::TensorDesc& qid = c.tensor(qi_f32);
  const std::uint64_t t = c.tensor(q).ne(2);
  std::uint64_t qi_offset = 0;
  if (qi_view.valid()) {
    // The view's offset in rows of the rounded queries, in the F32 ones'.
    const ir::TensorDesc& vd = c.tensor(isn.src[0]);
    const ir::TensorDesc& cd = c.tensor(c.node(convert).out[0]);
    qi_offset = vd.view_offset / cd.nb[2] * qid.nb[2];
  }
  const std::array<TensorId, 9> s = {q,      at.src[1], at.src[2], qi_f32,   keys,
                                     causal, seen,      mask,      positions};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(c.node(*ra).out[0])};
  // The block keys as rows [dim, blocks] (the scoring's view of them is
  // [dim, 1, blocks, 1]).
  const ir::TensorDesc& kd = c.tensor(keys);
  const std::uint64_t n_blocks = kd.ne(1) * kd.ne(2);
  ir::TensorDesc kv = kd;
  kv.format.shape = ir::ShapeOf({kd.ne(0), n_blocks});
  kv.nb = {kd.nb[0], kd.nb[2], kd.nb[2] * n_blocks, kd.nb[2] * n_blocks};
  if (kd.ne(1) != 1 && kd.ne(2) != 1) {
    return std::nullopt;
  }
  {
    auto sd = Descs(c, s);
    ir::TensorDesc qv = qid;
    if (qi_view.valid()) {
      qv.format.shape = ir::ShapeOf({qid.ne(0), qid.ne(1), t});
      // Query the exact packed owner view emitted below, including its
      // singleton stride and offset, rather than the joined source's extent.
      qv.nb[3] = qid.nb[2] * t;
      qv.view_offset += qi_offset;
    }
    sd[3] = &qv;
    sd[4] = &kv;
    if (!Has(c, ir::Fused(FusedKind::kBlockSparseAttention), sd, o, ir::ToBytes(params))) {
      return std::nullopt;
    }
  }
  const StepShape* shape = c.shape();
  const NodeId ran = *ra;
  const std::uint8_t segment = c.tensor(at.out[0]).segment;
  const bool viewed = qi_view.valid();
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    ir::Builder& b = r.builder();
    TensorId qi_in = r.Map(qi_f32);
    if (viewed) {
      const ir::TensorDesc& qd = g.tensor(qi_f32);
      qi_in = b.View(qi_in, ir::ShapeOf({qd.ne(0), qd.ne(1), t}),
                     {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * t}, qi_offset);
    }
    const TensorId pos = SegmentPositions(r, shape, positions, segment);
    ContextOf(r, g.node(anchor));
    // The keys' rows: a view of what the scoring's view reads.
    // (Of the view's own source, the stored keys, so that the read follows
    // their store.)
    const ir::TensorDesc& kg = g.tensor(s[4]);
    const ir::Node& kn = g.node(g.producer(s[4]));
    const bool of_view = kn.key == Prim(Op::kView);
    const TensorId stored = of_view ? kn.src[0] : s[4];
    const std::uint64_t offset = of_view ? kg.view_offset - g.tensor(stored).view_offset : 0;
    const TensorId key_rows = b.View(r.Map(stored), ir::ShapeOf({kg.ne(0), n_blocks}),
                                     {kv.nb[0], kv.nb[1], kv.nb[2], kv.nb[3]}, offset);
    const std::array<TensorId, 9> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2]), qi_in, key_rows,
                                         r.Map(s[5]), r.Map(s[6]), r.Map(s[7]), pos};
    r.Set(g.node(ran).out[0], b.Fused(FusedKind::kBlockSparseAttention, src, params)[0]);
  };
  return b.Finish({{ran, 0}}, std::move(emit));
}

// prepared_head_gate: each head's output times sigmoid of its gate, for an output
// product past the vector product's rows (its input prepared from it:
// llmp.qsa.gate_quantize), as kHeadGate.
std::optional<Match> PreparedHeadGateMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kMul) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& g4 = c.node(anchor);
  const NodeId g3 = Made(c, g4.src[1]);
  if (!IsUnary(c, g3, ir::UnaryFn::kSigmoid) || Only(c, g4.src[1]) != anchor) {
    return std::nullopt;
  }
  const NodeId g2 = Made(c, c.node(g3).src[0]);
  const NodeId g1 = Is(c, g2, Op::kCont) ? Made(c, c.node(g2).src[0]) : NodeId{};
  if (!Is(c, g1, Op::kView) || Only(c, c.node(g3).src[0]) != g3 ||
      Only(c, c.node(g2).src[0]) != g2) {
    return std::nullopt;
  }
  const TensorId q_full = c.node(g1).src[0];
  const ir::TensorDesc& qd = c.tensor(q_full);
  const ir::TensorDesc& vd = c.tensor(c.node(g1).out[0]);
  const std::uint64_t head = vd.ne(0);
  if (vd.view_offset != head * 4 || qd.ne(0) != 2 * c.tensor(g4.src[0]).ne(0)) {
    return std::nullopt;
  }
  // Only before a product the vector product does not take.
  const auto o = OnlyOf(c, g4.out[0], Op::kMatMul);
  if (!o) {
    return std::nullopt;
  }
  const ir::TensorDesc& od = c.tensor(c.node(*o).src[0]);
  const ir::TensorDesc prepared = Desc(format::TensorFormat{.encoding = Encoding::kMxfp8,
                                                            .layout = format::Layout::kScaleAtoms,
                                                            .shape = c.tensor(g4.out[0]).shape()});
  {
    const std::array<const ir::TensorDesc*, 2> s = {&od, &prepared};
    const std::array<const ir::TensorDesc*, 1> out = {&c.tensor(c.node(*o).out[0])};
    if (!Has(c, Prim(Op::kMatMul), s, out, c.node(*o).params)) {
      return std::nullopt;
    }
  }
  // The gate and the product over its prepared rows.
  Building b(c);
  const NodeId product = *o;
  if (!b.Add({g1, g2, g3, anchor, product})) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs = {c.node(product).out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const ir::HeadGateParams params{.head = static_cast<std::uint32_t>(head)};
  const std::array<TensorId, 2> s = {g4.src[0], q_full};
  const std::array<const ir::TensorDesc*, 1> out = {&prepared};
  if (!Has(c, ir::Fused(FusedKind::kHeadGate), Descs(c, s), out, ir::ToBytes(params))) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int id) {
    const ir::Graph& g = r.original();
    ir::Builder& bl = r.builder();
    if (id == 0) {
      ContextOf(r, g.node(anchor));
      const std::array<TensorId, 2> src = {r.Map(s[0]), r.Map(s[1])};
      const std::array<ir::TensorDesc, 1> req = {prepared};
      r.local().assign(1,
                       bl.Emit(ir::Fused(FusedKind::kHeadGate), ir::ToBytes(params), src, req)[0]);
      return;
    }
    const ir::Node& q = g.node(product);
    ContextOf(r, q);
    const std::array<TensorId, 2> src = {r.Map(q.src[0]), r.local()[0]};
    const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
    r.Set(q.out[0], bl.Emit(q.key, q.params, src, req)[0]);
  };
  auto match = b.Finish({{anchor, 0}, {product, 1}}, std::move(emit));
  if (match) {
    match->numerical_change = NumericalChange::kMxfp8ProductInput;
    const std::array sites{product};
    match->numerical_sites.assign(sites.begin(), sites.end());
  }
  return match;
}

// --------------------------------------------------------------------- MoE

namespace {

// A per-expert scale gathered a slot (components/moe.cc EmitExperts'
// `gathered`): its reshape, repeat and rows.
struct Gathered {
  NodeId rs, rp, gr;
  TensorId scale;
};

std::optional<Gathered> GatheredAt(const MatchContext& c, TensorId t, TensorId ids) {
  const NodeId gr = Made(c, t);
  if (!Is(c, gr, Op::kGetRows) || c.node(gr).src[1] != ids) {
    return std::nullopt;
  }
  const NodeId rp = Made(c, c.node(gr).src[0]);
  const NodeId rs = Is(c, rp, Op::kRepeat) ? Made(c, c.node(rp).src[0]) : NodeId{};
  if (!Is(c, rs, Op::kReshape) || Only(c, c.node(gr).src[0]) != gr ||
      Only(c, c.node(rp).src[0]) != rp) {
    return std::nullopt;
  }
  const TensorId scale = c.node(rs).src[0];
  const ir::TensorDesc& sd = c.tensor(scale);
  if (!Weight(c, scale) &&
      (sd.format.encoding != Encoding::kF32 || sd.format.layout != format::Layout::kDense ||
       sd.ne(1) != 1 || sd.ne(2) != 1 || sd.ne(3) != 1)) {
    return std::nullopt;
  }
  return Gathered{.rs = rs, .rp = rp, .gr = gr, .scale = scale};
}

// The shared expert's gated sum after the experts' reduce: sigmoid(logit),
// the shared output times it, the add. With `ungated`, also an ungated
// shared expert's (no sg, ms or logit): its down product, a product of the
// reduce's component, added as it is. Never another tensor: a residual add
// of the stream (a model without a shared expert) keeps its own form.
struct SharedSum {
  NodeId sg, ms, add;
  TensorId shared, logit;
};

std::optional<SharedSum> SharedSumAt(const MatchContext& c, NodeId reduce, bool ungated = false) {
  const auto add = OnlyOf(c, c.node(reduce).out[0], Op::kAdd);
  if (!add || c.node(*add).src[0] != c.node(reduce).out[0]) {
    return std::nullopt;
  }
  const NodeId ms = Made(c, c.node(*add).src[1]);
  if (ungated && Is(c, ms, Op::kMatMul) && c.node(ms).component == c.node(reduce).component) {
    return SharedSum{.sg = {}, .ms = {}, .add = *add, .shared = c.node(*add).src[1], .logit = {}};
  }
  if (!Is(c, ms, Op::kMul) || Only(c, c.node(*add).src[1]) != *add || c.taken(ms)) {
    return std::nullopt;
  }
  const NodeId sg = Made(c, c.node(ms).src[1]);
  if (!IsUnary(c, sg, ir::UnaryFn::kSigmoid) || Only(c, c.node(ms).src[1]) != ms || c.taken(sg)) {
    return std::nullopt;
  }
  return SharedSum{
      .sg = sg, .ms = ms, .add = *add, .shared = c.node(ms).src[0], .logit = c.node(sg).src[0]};
}

}  // namespace

// moe_router: the routing and the shared expert's gate logit as
// llmp.moe.router (one kernel at the routing's place).
std::optional<Match> MoeRouterMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kRoute) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& rt = c.node(anchor);
  const auto rp = rt.Params<ir::RouteParams>();
  if (rp.kind != ir::RouteKind::kSoftmaxTopK || rt.source(1).valid() || rt.source(2).valid()) {
    return std::nullopt;
  }
  const NodeId product = Made(c, rt.src[0]);
  if (!Is(c, product, Op::kMatMul)) {
    return std::nullopt;
  }
  const TensorId x = c.node(product).src[1];
  // The gate logit: Σ x · gate, by a node of the same component.
  NodeId mx{};
  NodeId sr{};
  for (const NodeId r : c.readers(x)) {
    if (!Is(c, r, Op::kMul) || c.taken(r) || c.node(r).component != rt.component ||
        c.node(r).src[0] != x || !Parameter(c, c.node(r).src[1])) {
      continue;
    }
    const auto s = OnlyOf(c, c.node(r).out[0], Op::kSumRows);
    if (s) {
      mx = r;
      sr = *s;
    }
  }
  if (!mx.valid()) {
    return std::nullopt;
  }
  const TensorId gate_w = c.node(mx).src[1];
  Building b(c);
  if (!b.Add({anchor, mx, sr})) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> leaves = {gate_w};
  if (!b.Pull(anchor, leaves)) {
    return std::nullopt;
  }
  const std::array<TensorId, 3> outs = {rt.out[0], rt.out[1], c.node(sr).out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const std::array<TensorId, 3> s = {rt.src[0], x, gate_w};
  const std::array<const ir::TensorDesc*, 3> o = {&c.tensor(outs[0]), &c.tensor(outs[1]),
                                                  &c.tensor(outs[2])};
  if (!Has(c, ir::Fused(FusedKind::kMoeRouter), Descs(c, s), o, ir::ToBytes(rp))) {
    return std::nullopt;
  }
  auto pulled = b.TakePulled();
  const NodeId srn = sr;
  auto emit = [s, rp, pulled = std::move(pulled), srn, anchor](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    PullLeaves(r, pulled);
    ContextOf(r, g.node(anchor));
    const std::array<TensorId, 3> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2])};
    const ir::Outputs out = r.builder().Fused(FusedKind::kMoeRouter, src, rp);
    r.Set(g.node(anchor).out[0], out[0]);
    r.Set(g.node(anchor).out[1], out[1]);
    r.Set(g.node(srn).out[0], out[2]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// moe_experts: the routed experts of a stacked gate and up (the CUTLASS
// layout's, NVFP4 with per-expert tensor scales or MXFP8 without them) with
// the shared expert's gated sum as one node (llmp.moe.gemv / llmp.mxfp8.moe.gemv
// or the grouped GEMMs, and the combine), at the sum's place.
std::optional<Match> MoeExpertsMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kExpertReduce) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& er = c.node(anchor);
  const TensorId ids = er.src[2];
  const NodeId mi2 = Made(c, er.src[0]);
  if (!Is(c, mi2, Op::kMatMulId)) {
    return std::nullopt;
  }
  const bool scaled = er.source(3).valid();
  std::optional<Gathered> gd;
  if (scaled) {
    gd = GatheredAt(c, er.src[3], ids);
    if (!gd) {
      return std::nullopt;
    }
  }
  const NodeId act_node = Made(c, c.node(mi2).src[1]);
  // Ungated squared-ReLU: MatMulId(up) [-> Mul(up_scale)] -> Unary(kRelu) -> Mul(r, r).
  bool ungated_relu2 = false;
  NodeId mi1{};
  NodeId v1{};
  NodeId v2{};
  NodeId mg{};
  NodeId mu{};
  NodeId relu_node{};
  NodeId gl{};
  std::optional<Gathered> gg;
  std::optional<Gathered> gu;
  if (Is(c, act_node, Op::kGlu)) {
    gl = act_node;
    if (scaled) {
      mg = Made(c, c.node(gl).src[0]);
      mu = Made(c, c.node(gl).src[1]);
      if (!Is(c, mg, Op::kMul) || !Is(c, mu, Op::kMul)) {
        return std::nullopt;
      }
      gg = GatheredAt(c, c.node(mg).src[1], ids);
      gu = GatheredAt(c, c.node(mu).src[1], ids);
      v1 = Made(c, c.node(mg).src[0]);
      v2 = Made(c, c.node(mu).src[0]);
      if (!gg || !gu) {
        return std::nullopt;
      }
    } else {
      v1 = Made(c, c.node(gl).src[0]);
      v2 = Made(c, c.node(gl).src[1]);
    }
    if (!Is(c, v1, Op::kView) || !Is(c, v2, Op::kView) || c.node(v1).src[0] != c.node(v2).src[0]) {
      return std::nullopt;
    }
    mi1 = Made(c, c.node(v1).src[0]);
    if (!Is(c, mi1, Op::kMatMulId) || c.node(mi1).src[2] != ids) {
      return std::nullopt;
    }
    const ir::TensorDesc& pt = c.tensor(c.node(mi1).out[0]);
    const ir::TensorDesc& gd_v = c.tensor(c.node(v1).out[0]);
    const ir::TensorDesc& ud_v = c.tensor(c.node(v2).out[0]);
    const std::uint64_t f = gd_v.ne(0);
    if (f == 0 || pt.ne(0) != 2 * f ||
        gd_v.shape().ne != std::array{f, pt.ne(1), pt.ne(2), pt.ne(3)} ||
        ud_v.shape().ne != gd_v.shape().ne || gd_v.nb[0] != pt.nb[0] || gd_v.nb[1] != pt.nb[1] ||
        gd_v.nb[2] != pt.nb[2] || ud_v.nb[0] != pt.nb[0] || ud_v.nb[1] != pt.nb[1] ||
        ud_v.nb[2] != pt.nb[2] || gd_v.view_offset != 0 || ud_v.view_offset != f * pt.nb[0]) {
      return std::nullopt;
    }
  } else if (Is(c, act_node, Op::kMul) && c.node(act_node).src[0] == c.node(act_node).src[1]) {
    relu_node = Made(c, c.node(act_node).src[0]);
    if (!Is(c, relu_node, Op::kUnary) ||
        c.node(relu_node).Params<ir::UnaryParams>().fn != ir::UnaryFn::kRelu) {
      return std::nullopt;
    }
    if (scaled) {
      mu = Made(c, c.node(relu_node).src[0]);
      if (!Is(c, mu, Op::kMul)) {
        return std::nullopt;
      }
      gu = GatheredAt(c, c.node(mu).src[1], ids);
      mi1 = Made(c, c.node(mu).src[0]);
      if (!gu) {
        return std::nullopt;
      }
    } else {
      mi1 = Made(c, c.node(relu_node).src[0]);
    }
    if (!Is(c, mi1, Op::kMatMulId) || c.node(mi1).src[2] != ids) {
      return std::nullopt;
    }
    ungated_relu2 = true;
  } else {
    return std::nullopt;
  }
  const auto p1 = c.node(mi1).Params<ir::ProductParams>();
  const auto p2 = c.node(mi2).Params<ir::ProductParams>();
  if (p1.hint != ir::ProductHint::kNone || p2.hint != ir::ProductHint::kNone ||
      (p1.arithmetic != ir::ProductArithmetic::kImplementation &&
       p1.arithmetic != ir::ProductArithmetic::kMxfp8F32) ||
      (p2.arithmetic != ir::ProductArithmetic::kImplementation &&
       p2.arithmetic != ir::ProductArithmetic::kMxfp8F32)) {
    return std::nullopt;
  }
  // The products' input: x a slot [W, 1, T]; or (EmitExperts'
  // scale_expert_input) x repeated a slot [W, U, T] times the routing's
  // weights [1, U, T], the reduce's weights then ones.
  const auto shaped = [&](TensorId t, std::uint64_t a, std::uint64_t b0, std::uint64_t b1) {
    const ir::TensorDesc& d = c.tensor(t);
    return d.ne(0) == a && d.ne(1) == b0 && d.ne(2) == b1 && d.ne(3) == 1;
  };
  const NodeId in = Made(c, c.node(mi1).src[1]);
  NodeId ri = in;
  NodeId rp{};
  NodeId rw{};
  NodeId fill{};
  TensorId weights = er.src[1];
  const bool scale_input = Is(c, in, Op::kMul);
  if (scale_input) {
    rp = Made(c, c.node(in).src[0]);
    ri = Is(c, rp, Op::kRepeat) ? Made(c, c.node(rp).src[0]) : NodeId{};
    rw = Made(c, c.node(in).src[1]);
    fill = Made(c, er.src[1]);
    if (!Is(c, ri, Op::kReshape) || !Is(c, rw, Op::kReshape) || !Is(c, fill, Op::kFill)) {
      return std::nullopt;
    }
    weights = c.node(rw).src[0];
    const std::uint64_t w = c.tensor(c.node(ri).src[0]).ne(0);
    const std::uint64_t u = c.tensor(ids).ne(0);
    const std::uint64_t t = c.tensor(ids).ne(1);
    const ir::TensorDesc& fd = c.tensor(er.src[1]);
    if (!shaped(c.node(ri).src[0], w, t, 1) || !shaped(c.node(ri).out[0], w, 1, t) ||
        !shaped(c.node(rp).out[0], w, u, t) || !shaped(weights, u, t, 1) ||
        !shaped(c.node(rw).out[0], 1, u, t) || !shaped(c.node(in).out[0], w, u, t) ||
        !shaped(er.src[1], u, t, 1) || fd.format.encoding != Encoding::kF32 ||
        c.node(fill).Params<ir::FillParams>().value != 1.0F) {
      return std::nullopt;
    }
  } else if (!Is(c, ri, Op::kReshape)) {
    return std::nullopt;
  }
  const auto sum = SharedSumAt(c, anchor, true);
  Building b(c);
  // A scale tied to both gate and up may share one gathered chain (Add
  // takes a node once).
  bool added = false;
  if (scaled) {
    added = ungated_relu2 ? b.Add({ri, mi1, gu->rs, gu->rp, gu->gr, mu, relu_node, act_node, mi2,
                                   gd->rs, gd->rp, gd->gr, anchor})
                          : b.Add({ri, mi1, v1, v2, gg->rs, gg->rp, gg->gr, mg, gu->rs, gu->rp,
                                   gu->gr, mu, gl, mi2, gd->rs, gd->rp, gd->gr, anchor});
  } else {
    added = ungated_relu2 ? b.Add({ri, mi1, relu_node, act_node, mi2, anchor})
                          : b.Add({ri, mi1, v1, v2, gl, mi2, anchor});
  }
  if (!added || (scale_input && !b.Add({rp, rw, in, fill})) || (sum && !b.Add(sum->add)) ||
      (sum && sum->ms.valid() && !b.Add({sum->sg, sum->ms}))) {
    return std::nullopt;
  }
  const NodeId out_node = sum ? sum->add : anchor;
  const std::array<TensorId, 1> outs = {c.node(out_node).out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const TensorId x = c.node(ri).src[0];
  const ir::MoeExpertsParams params{
      .glu = ungated_relu2 ? ir::GluParams{} : c.node(gl).Params<ir::GluParams>(),
      .hidden = static_cast<std::uint32_t>(ungated_relu2 ? c.tensor(c.node(mi1).out[0]).ne(0)
                                                         : c.tensor(c.node(v1).out[0]).ne(0)),
      .scale_input = scale_input,
      .ungated_relu2 = ungated_relu2};
  const std::array<TensorId, 10> s = {c.node(mi1).src[0],
                                      c.node(mi2).src[0],
                                      x,
                                      ids,
                                      weights,
                                      sum ? sum->shared : TensorId{},
                                      sum ? sum->logit : TensorId{},
                                      (!ungated_relu2 && gg) ? gg->scale : TensorId{},
                                      gu ? gu->scale : TensorId{},
                                      gd ? gd->scale : TensorId{}};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  if (!Has(c, ir::Fused(FusedKind::kMoeExperts), Descs(c, s), o, ir::ToBytes(params))) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(out_node));
    std::array<TensorId, 10> src{};
    for (std::size_t i = 0; i < s.size(); ++i) {
      src.at(i) = s.at(i).valid() ? r.Map(s.at(i)) : TensorId{};
    }
    r.Set(g.node(out_node).out[0], r.builder().Fused(FusedKind::kMoeExperts, src, params)[0]);
  };
  auto match = b.Finish({{out_node, 0}}, std::move(emit));
  if (match && c.tensor(s[0]).format.encoding == Encoding::kMxfp8) {
    match->numerical_change = NumericalChange::kMxfp8ProductInput;
    const std::array sites{mi1, mi2};
    match->numerical_sites.assign(sites.begin(), sites.end());
  }
  return match;
}

// routed_experts: separate gate and up products of the routed experts, their
// optional biases and 128-padded trellis pad/slice pairs, their GLU, the down
// product and the reduce (with the down scale, where there is one):
// components/moe.cc EmitExperts' unscaled-product form, as one node for an
// implementation that runs the whole expert MLP (ExLlamaV3's fused decode and
// prefill MoEs). No product scale, stacked gate_up or input-scaled routing:
// those keep their other forms.
std::optional<Match> RoutedExpertsMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kExpertReduce) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& er = c.node(anchor);
  const TensorId ids = er.src[2];
  std::vector<NodeId> extra_nodes;

  const auto unwrap_bias = [&](TensorId t, TensorId& bias_out) -> TensorId {
    const NodeId add = Made(c, t);
    if (!add.valid() || c.node(add).key != ir::Fused(FusedKind::kAddId) || c.taken(add) ||
        c.node(add).nsrc != 3 || c.node(add).src[2] != ids) {
      return t;
    }
    extra_nodes.push_back(add);
    TensorId bias = c.node(add).src[1];
    const NodeId rs = Made(c, bias);
    if (Is(c, rs, Op::kReshape) && !c.taken(rs) && Only(c, bias) == add) {
      const auto& src_t = c.tensor(c.node(rs).src[0]);
      const auto& dst_t = c.tensor(bias);
      if (src_t.ne(0) == dst_t.ne(0) && src_t.ne(1) == dst_t.ne(1) && src_t.ne(2) == 1 &&
          src_t.ne(3) == 1) {
        extra_nodes.push_back(rs);
        bias = c.node(rs).src[0];
        const NodeId cv = Made(c, bias);
        if (Is(c, cv, Op::kConvert) && !c.taken(cv) && Only(c, bias) == rs) {
          extra_nodes.push_back(cv);
          bias = c.node(cv).src[0];
        }
      }
    }
    bias_out = bias;
    return c.node(add).src[0];
  };

  const auto unwrap_slice = [&](TensorId t) -> TensorId {
    const NodeId cont = Made(c, t);
    if (!Is(c, cont, Op::kCont) || c.taken(cont)) return t;
    const NodeId view = Made(c, c.node(cont).src[0]);
    if (!Is(c, view, Op::kView) || c.taken(view)) return t;
    const auto& vt = c.tensor(c.node(view).out[0]);
    const auto& st = c.tensor(c.node(view).src[0]);
    if (vt.view_offset != 0 || vt.ne(0) >= st.ne(0) || vt.ne(1) != st.ne(1) ||
        vt.ne(2) != st.ne(2) || vt.ne(3) != st.ne(3) || vt.nb[0] != st.nb[0] ||
        vt.nb[1] != st.nb[1] || vt.nb[2] != st.nb[2]) {
      return t;
    }
    extra_nodes.push_back(cont);
    extra_nodes.push_back(view);
    return c.node(view).src[0];
  };

  const auto is_zero_pad_dim0 = [&](NodeId n) -> bool {
    if (!Is(c, n, Op::kPad) || c.taken(n)) return false;
    const auto pp = c.node(n).Params<ir::PadParams>();
    return pp.mode == ir::PadMode::kConstant && pp.value == 0.0F && pp.lo[0] == 0 &&
           pp.lo[1] == 0 && pp.lo[2] == 0 && pp.lo[3] == 0 && pp.hi[0] > 0 && pp.hi[1] == 0 &&
           pp.hi[2] == 0 && pp.hi[3] == 0;
  };

  TensorId down_bias{};
  const TensorId down_pre_bias = unwrap_bias(er.src[0], down_bias);
  const TensorId down_raw = unwrap_slice(down_pre_bias);
  const NodeId md = Made(c, down_raw);
  if (!Is(c, md, Op::kMatMulId) || c.taken(md) || c.node(md).src[2] != ids) {
    return std::nullopt;
  }
  TensorId act_src = c.node(md).src[1];
  const NodeId pad_act = Made(c, act_src);
  if (is_zero_pad_dim0(pad_act)) {
    extra_nodes.push_back(pad_act);
    act_src = c.node(pad_act).src[0];
  }
  const NodeId gl = Made(c, act_src);
  if (!Is(c, gl, Op::kGlu) || c.taken(gl) || c.node(gl).nsrc != 2 || !c.node(gl).src[1].valid()) {
    return std::nullopt;
  }
  TensorId gate_bias{};
  TensorId up_bias{};
  const TensorId g_pre_bias = unwrap_bias(c.node(gl).src[0], gate_bias);
  const TensorId u_pre_bias = unwrap_bias(c.node(gl).src[1], up_bias);
  const TensorId g_raw = unwrap_slice(g_pre_bias);
  const TensorId u_raw = unwrap_slice(u_pre_bias);
  const NodeId mg = Made(c, g_raw);
  const NodeId mu = Made(c, u_raw);
  if (!Is(c, mg, Op::kMatMulId) || !Is(c, mu, Op::kMatMulId) || mg == mu || c.taken(mg) ||
      c.taken(mu) || c.node(mg).src[2] != ids || c.node(mu).src[2] != ids ||
      c.node(mg).src[1] != c.node(mu).src[1]) {
    return std::nullopt;
  }
  const auto product_kind = [&](NodeId n) -> std::optional<ir::ProductArithmetic> {
    const auto params = c.node(n).Params<ir::ProductParams>();
    if (params.accumulate != ir::Accumulate::kDefault || params.hint != ir::ProductHint::kNone) {
      return std::nullopt;
    }
    if (params.arithmetic != ir::ProductArithmetic::kImplementation &&
        params.arithmetic != ir::ProductArithmetic::kMxfp8F32) {
      return std::nullopt;
    }
    return params.arithmetic;
  };
  const auto ag = product_kind(mg);
  const auto au = product_kind(mu);
  const auto ad = product_kind(md);
  if (!ag || !au || !ad || *ag != *au || *ag != *ad) {
    return std::nullopt;
  }
  TensorId in_src = c.node(mg).src[1];
  NodeId pad_in{};
  const NodeId maybe_pad_in = Made(c, in_src);
  if (is_zero_pad_dim0(maybe_pad_in)) {
    pad_in = maybe_pad_in;
    extra_nodes.push_back(pad_in);
    in_src = c.node(pad_in).src[0];
  }
  const NodeId ri = Made(c, in_src);
  if (!Is(c, ri, Op::kReshape) || c.taken(ri)) {
    return std::nullopt;
  }
  const TensorId x = c.node(ri).src[0];
  const ir::TensorDesc& xt = c.tensor(x);
  const ir::TensorDesc& it = c.tensor(c.node(ri).out[0]);
  if (xt.ne(2) != 1 || xt.ne(3) != 1 || it.ne(0) != xt.ne(0) || it.ne(1) != 1 ||
      it.ne(2) != xt.ne(1) || c.tensor(er.out[0]).ne(0) != xt.ne(0)) {
    return std::nullopt;
  }
  // The down scale, gathered as EmitExperts gathers it, from a parameter
  // (components' F32Parameters convert a source-encoded scale, Gemma 4's
  // BF16 per_expert_scale, to F32 first; the convert stays outside the match).
  std::optional<Gathered> gd;
  if (er.source(3).valid()) {
    const NodeId gr = Made(c, er.src[3]);
    if (!Is(c, gr, Op::kGetRows) || c.node(gr).src[1] != ids) return std::nullopt;
    const NodeId rp = Made(c, c.node(gr).src[0]);
    const NodeId rs = Is(c, rp, Op::kRepeat) ? Made(c, c.node(rp).src[0]) : NodeId{};
    if (!Is(c, rs, Op::kReshape) || !Parameter(c, c.node(rs).src[0]) ||
        Only(c, c.node(gr).src[0]) != gr || Only(c, c.node(rp).src[0]) != rp) {
      return std::nullopt;
    }
    gd = Gathered{.rs = rs, .rp = rp, .gr = gr, .scale = c.node(rs).src[0]};
  }
  Building b(c);
  if (!b.Add({mg, mu, gl, md, anchor}) || (gd && !b.Add({gd->rs, gd->rp, gd->gr}))) {
    return std::nullopt;
  }
  for (const NodeId extra : extra_nodes) {
    if (!b.Add(extra)) return std::nullopt;
  }
  // The input's reshape, where only the two products (or their shared pad) read it.
  const auto reshape_readers = c.readers(c.node(ri).out[0]);
  if (std::ranges::all_of(
          reshape_readers,
          [&](NodeId r) { return r == mg || r == mu || (pad_in.valid() && r == pad_in); }) &&
      !b.Add(ri)) {
    return std::nullopt;
  }
  const auto try_build = [&](Building b_try, NodeId out_node,
                             TensorId y_init) -> std::optional<Match> {
    const std::array<TensorId, 1> outs = {c.node(out_node).out[0]};
    if (!b_try.Closed(outs)) {
      return std::nullopt;
    }
    ir::MoeExpertsParams params{
        .glu = c.node(gl).Params<ir::GluParams>(),
        .hidden = static_cast<std::uint32_t>(c.tensor(c.node(gl).out[0]).ne(0))};
    const std::array<TensorId, 11> all = {c.node(mg).src[0],
                                          c.node(mu).src[0],
                                          c.node(md).src[0],
                                          x,
                                          ids,
                                          er.src[1],
                                          gd ? gd->scale : TensorId{},
                                          gate_bias,
                                          up_bias,
                                          down_bias,
                                          y_init};
    std::size_t count = 6;
    for (std::size_t i = 6; i < all.size(); ++i) {
      if (all[i].valid()) count = i + 1;
    }
    const std::span<const TensorId> s(all.data(), count);
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
    bool upgraded_mxfp8 = false;
    if (*ag == ir::ProductArithmetic::kMxfp8F32) {
      params.glu.arithmetic = ir::ProductArithmetic::kMxfp8F32;
      if (!Has(c, ir::Fused(FusedKind::kRoutedExperts), Descs(c, s), o, ir::ToBytes(params))) {
        return std::nullopt;
      }
    } else {
      const bool mxfp8_candidate = std::ranges::contains(c.view().policy().numerical_candidates,
                                                         NumericalChange::kMxfp8ProductInput);
      const bool all_qualified =
          mxfp8_candidate ||
          (c.view().Qualification(NumericalChange::kMxfp8ProductInput, c.graph(), c.node(mg)) &&
           c.view().Qualification(NumericalChange::kMxfp8ProductInput, c.graph(), c.node(mu)) &&
           c.view().Qualification(NumericalChange::kMxfp8ProductInput, c.graph(), c.node(md)));
      if (all_qualified) {
        ir::MoeExpertsParams fp8_params = params;
        fp8_params.glu.arithmetic = ir::ProductArithmetic::kMxfp8F32;
        if (Has(c, ir::Fused(FusedKind::kRoutedExperts), Descs(c, s), o, ir::ToBytes(fp8_params))) {
          params = fp8_params;
          upgraded_mxfp8 = true;
        }
      }
      if (!upgraded_mxfp8 &&
          !Has(c, ir::Fused(FusedKind::kRoutedExperts), Descs(c, s), o, ir::ToBytes(params))) {
        return std::nullopt;
      }
    }
    auto emit = [=](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      ContextOf(r, g.node(out_node));
      std::array<TensorId, 11> src{};
      for (std::size_t i = 0; i < count; ++i) {
        src.at(i) = all.at(i).valid() ? r.Map(all.at(i)) : TensorId{};
      }
      r.Set(g.node(out_node).out[0],
            r.builder().Fused(FusedKind::kRoutedExperts,
                              std::span<const TensorId>(src.data(), count), params)[0]);
    };
    const std::array<std::pair<NodeId, int>, 1> place{{{out_node, 0}}};
    auto match = b_try.Finish(place, std::move(emit), {}, false, false,
                              *ag == ir::ProductArithmetic::kMxfp8F32);
    if (match && upgraded_mxfp8) {
      match->numerical_change = NumericalChange::kMxfp8ProductInput;
      match->numerical_sites = {mg, mu, md};
    }
    return match;
  };
  // Prefer in-place accumulation onto a single-consumer, non-escaping F32
  // addend (e.g. `Add(routed, shexp)`): emitting `kRoutedExperts` at `add`
  // schedules `shexp` first into `out` and lets fused prefill skip zeroing
  // `out` and eliminate downstream `y_add` reads. Falls back to the 10-source
  // form when no implementation accepts source 10 (e.g. decode coop).
  if (const auto add = OnlyOf(c, er.out[0], Op::kAdd)) {
    const ir::Node& an = c.node(*add);
    if (an.nsrc == 2 && an.batch == er.batch) {
      const TensorId other = (an.src[0] == er.out[0]) ? an.src[1] : an.src[0];
      if ((an.src[0] == er.out[0] || an.src[1] == er.out[0]) && other.valid() &&
          other != er.out[0] && !b.Has(Made(c, other)) && Only(c, other) == *add &&
          !c.external(other)) {
        const ir::TensorDesc& od = c.tensor(other);
        const ir::TensorDesc& ed = c.tensor(er.out[0]);
        const ir::TensorDesc& add_out_d = c.tensor(an.out[0]);
        if (od.role == ir::Role::kActivation && !od.is_view() &&
            od.format.encoding == Encoding::kF32 && od.format.layout == format::Layout::kDense &&
            ir::IsContiguous(od) && od.shape().ne == ed.shape().ne &&
            add_out_d.format.encoding == Encoding::kF32 && add_out_d.shape().ne == ed.shape().ne &&
            od.segment == ed.segment && add_out_d.segment == ed.segment) {
          Building b_accum = b;
          if (b_accum.Add(*add)) {
            if (auto match = try_build(std::move(b_accum), *add, other)) {
              return match;
            }
          }
        }
      }
    }
  }
  return try_build(std::move(b), anchor, TensorId{});
}

// moe_glu: the experts' products times their scales and the GLU (GGML's
// expert layout: llmp.moe.glu).
std::optional<Match> MoeGluMatch(const MatchContext& c, NodeId anchor) {
  if ((!Is(c, anchor, Op::kGlu) && !Is(c, anchor, Op::kMul)) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& gl = c.node(anchor);
  if (Is(c, anchor, Op::kMul) && gl.nsrc == 2 && gl.src[0] == gl.src[1]) {
    const NodeId relu = Made(c, gl.src[0]);
    if (!Is(c, relu, Op::kUnary) ||
        c.node(relu).Params<ir::UnaryParams>().fn != ir::UnaryFn::kRelu) {
      return std::nullopt;
    }
    const NodeId mu = Made(c, c.node(relu).src[0]);
    if (!Is(c, mu, Op::kMul)) {
      return std::nullopt;
    }
    const NodeId pu = Made(c, c.node(mu).src[0]);
    if (!Is(c, pu, Op::kMatMulId)) {
      return std::nullopt;
    }
    const TensorId ids = c.node(pu).src[2];
    const auto gu = GatheredAt(c, c.node(mu).src[1], ids);
    if (!gu) {
      return std::nullopt;
    }
    Building b(c);
    if (!b.Add({gu->rs, gu->rp, gu->gr, mu, relu, anchor})) {
      return std::nullopt;
    }
    const std::array<TensorId, 1> outs = {gl.out[0]};
    if (!b.Closed(outs)) {
      return std::nullopt;
    }
    const ir::GluParams params{.kind = ir::GluKind::kRelu2};
    const std::array<TensorId, 5> s = {c.node(pu).out[0], c.node(pu).out[0], ids, gu->scale,
                                       gu->scale};
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(gl.out[0])};
    if (!Has(c, ir::Fused(FusedKind::kMoeGlu), Descs(c, s), o, ir::ToBytes(params))) {
      return std::nullopt;
    }
    auto emit = [=](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      ContextOf(r, g.node(anchor));
      std::array<TensorId, 5> src{};
      for (std::size_t i = 0; i < s.size(); ++i) src.at(i) = r.Map(s.at(i));
      r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kMoeGlu, src, params)[0]);
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  if (!Is(c, anchor, Op::kGlu) || gl.nsrc != 2 || !gl.src[1].valid()) {
    return std::nullopt;
  }
  const NodeId mg = Made(c, gl.src[0]);
  const NodeId mu = Made(c, gl.src[1]);
  if (!Is(c, mg, Op::kMul) || !Is(c, mu, Op::kMul)) {
    return std::nullopt;
  }
  const NodeId pg = Made(c, c.node(mg).src[0]);
  const NodeId pu = Made(c, c.node(mu).src[0]);
  if (!Is(c, pg, Op::kMatMulId) || !Is(c, pu, Op::kMatMulId)) {
    return std::nullopt;
  }
  const TensorId ids = c.node(pg).src[2];
  const auto gg = GatheredAt(c, c.node(mg).src[1], ids);
  const auto gu = GatheredAt(c, c.node(mu).src[1], ids);
  if (!gg || !gu || c.node(pu).src[2] != ids) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({gg->rs, gg->rp, gg->gr, mg, gu->rs, gu->rp, gu->gr, mu, anchor})) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs = {gl.out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const auto params = gl.Params<ir::GluParams>();
  const std::array<TensorId, 5> s = {c.node(pg).out[0], c.node(pu).out[0], ids, gg->scale,
                                     gu->scale};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(gl.out[0])};
  if (!Has(c, ir::Fused(FusedKind::kMoeGlu), Descs(c, s), o, ir::ToBytes(params))) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    std::array<TensorId, 5> src{};
    for (std::size_t i = 0; i < s.size(); ++i) src.at(i) = r.Map(s.at(i));
    r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kMoeGlu, src, params)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// moe_combine: the experts' reduce (with their down scales, where they have
// them) and the shared expert's gated sum (llmp.moe.combine).
std::optional<Match> MoeCombineMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kExpertReduce) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& er = c.node(anchor);
  const auto gated_sum = SharedSumAt(c, anchor);
  // Prefer the existing gated recipe whenever its complete dataflow matches.
  // An ungated shared output plus an unscaled ordered expert reduction.
  // Keep the exact add order and closed intermediate; no ID sorting or weight
  // normalization is introduced by the replacement.
  if (!er.source(3).valid() && !gated_sum) {
    const auto add = OnlyOf(c, er.out[0], Op::kAdd);
    if (add && c.node(*add).src[0] == er.out[0]) {
      const auto shared = c.node(*add).src[1];
      const std::array<TensorId, 4> sources = {er.src[0], er.src[2], er.src[1], shared};
      const std::array<TensorId, 1> outs = {c.node(*add).out[0]};
      const std::array<const ir::TensorDesc*, 1> outputs = {&c.tensor(outs[0])};
      Building plain(c);
      if (plain.Add({anchor, *add}) && plain.Closed(outs) &&
          Has(c, ir::Fused(FusedKind::kMoeCombine), Descs(c, sources), outputs, {})) {
        auto emit = [=](RewriteContext& r, int) {
          ContextOf(r, r.original().node(*add));
          std::array<TensorId, 4> mapped{};
          for (std::size_t i = 0; i < sources.size(); ++i) mapped[i] = r.Map(sources[i]);
          r.Set(outs[0], r.builder().Fused(FusedKind::kMoeCombine, mapped)[0]);
        };
        return plain.Finish({{*add, 0}}, std::move(emit));
      }
    }
  }
  const TensorId ids = er.src[2];
  // The down scale, gathered as EmitExperts gathers it, from a parameter
  // (components' F32Parameters convert a source-encoded scale, Gemma 4's
  // BF16 per_expert_scale, to F32 first; the convert stays outside the match).
  std::optional<Gathered> gd;
  if (er.source(3).valid()) {
    const NodeId gr = Made(c, er.src[3]);
    if (!Is(c, gr, Op::kGetRows) || c.node(gr).src[1] != ids) return std::nullopt;
    const NodeId rp = Made(c, c.node(gr).src[0]);
    const NodeId rs = Is(c, rp, Op::kRepeat) ? Made(c, c.node(rp).src[0]) : NodeId{};
    if (!Is(c, rs, Op::kReshape) || !Parameter(c, c.node(rs).src[0]) ||
        Only(c, c.node(gr).src[0]) != gr || Only(c, c.node(rp).src[0]) != rp) {
      return std::nullopt;
    }
    gd = Gathered{.rs = rs, .rp = rp, .gr = gr, .scale = c.node(rs).src[0]};
  }
  auto sum = gated_sum;
  if (!sum && gd) {
    sum = SharedSumAt(c, anchor, true);
  }
  if (!sum) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({anchor, sum->add}) || (sum->ms.valid() && !b.Add({sum->sg, sum->ms}))) {
    return std::nullopt;
  }
  if (gd && !b.Add({gd->rs, gd->rp, gd->gr})) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs = {c.node(sum->add).out[0]};
  if (!b.Closed(outs)) {
    return std::nullopt;
  }
  const std::array<TensorId, 6> s{er.src[0],   ids,        er.src[1],
                                  sum->shared, sum->logit, gd ? gd->scale : TensorId{}};
  const std::size_t source_count = gd ? 6 : 5;
  std::array<const ir::TensorDesc*, 6> source_descs{};
  for (std::size_t i = 0; i < source_count; ++i) {
    source_descs[i] = s[i].valid() ? &c.tensor(s[i]) : nullptr;
  }
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  if (!c.view().HasCandidate(ir::Fused(FusedKind::kMoeCombine),
                             std::span(source_descs).first(source_count), o, {})) {
    return std::nullopt;
  }
  const NodeId add = sum->add;
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(add));
    std::array<TensorId, 6> src{};
    for (std::size_t i = 0; i < source_count; ++i) {
      src[i] = s[i].valid() ? r.Map(s[i]) : TensorId{};
    }
    r.Set(g.node(add).out[0],
          r.builder().Fused(FusedKind::kMoeCombine, std::span(src).first(source_count))[0]);
  };
  return b.Finish({{add, 0}}, std::move(emit));
}

// --------------------------------------------------------- product inputs

namespace {

// The format of an input prepared for MXFP8 tensor-core products.
ir::TensorDesc MxfpRows(const ir::TensorDesc& x) {
  return Desc(format::TensorFormat{
      .encoding = Encoding::kMxfp8, .layout = format::Layout::kScaleAtoms, .shape = x.shape()});
}

ir::TensorDesc Q8Rows(const ir::TensorDesc& x) {
  return Desc(format::TensorFormat{
      .encoding = Encoding::kQ8_1, .layout = format::Layout::kGgmlBlocks, .shape = x.shape()});
}

// Products of input `x`, each with a candidate over it prepared as
// `prepared`: the anchor the first.
template <class Takes>
std::optional<Match> PreparedInputs(
    const MatchContext& c, NodeId anchor, TensorId x, const ir::TensorDesc& prepared, Takes&& takes,
    Encoding encoding, format::Layout layout,
    ir::ProductArithmetic arithmetic = ir::ProductArithmetic::kImplementation) {
  std::vector<NodeId> products;
  std::vector<NodeId> unqualified;
  const auto change = encoding == Encoding::kMxfp8 ? NumericalChange::kMxfp8ProductInput
                                                   : NumericalChange::kQ8VectorReduction;
  for (const NodeId r : c.readers(x)) {
    if (r < anchor || c.taken(r) || std::ranges::contains(products, r)) {
      continue;
    }
    if (!Unwritten(c, anchor, r, x)) continue;
    const ir::Node& q = c.node(r);
    if (!takes(q)) {
      continue;
    }
    ir::ParamBytes params = q.params;
    if (arithmetic != ir::ProductArithmetic::kImplementation) {
      // Sharing a preparation requires the selected incumbent's complete
      // arithmetic fact, not a candidate for a different prepared algorithm.
      const bool routed_glu = q.key == ir::Fused(FusedKind::kMatMulIdGlu);
      if ((q.key != Prim(Op::kMatMul) && q.key != Prim(Op::kMatMulId) && !routed_glu) ||
          c.view().IncumbentArithmetic(c.graph(), q) != arithmetic)
        continue;
      if (routed_glu) {
        auto experts = q.Params<ir::MoeExpertsParams>();
        // A qualified numerical recipe must reach its own candidate selection,
        // rather than first being sealed to the ordinary incumbent's arithmetic.
        if (experts.glu.arithmetic == ir::ProductArithmetic::kImplementation &&
            (c.view().NumericallyQualified(change, c.graph(), q) ||
             std::ranges::contains(c.view().policy().numerical_candidates, change)))
          continue;
        experts.glu.arithmetic = arithmetic;
        params = ir::ToBytes(experts);
      } else {
        auto product = q.Params<ir::ProductParams>();
        // A qualified numerical recipe must reach its own candidate selection,
        // rather than first being sealed to the ordinary incumbent's arithmetic.
        // Explicit product contracts still constrain every prepared competitor.
        if (product.arithmetic == ir::ProductArithmetic::kImplementation &&
            (c.view().Qualification(change, c.graph(), q) ||
             std::ranges::contains(c.view().policy().numerical_candidates, change)))
          continue;
        product.arithmetic = arithmetic;
        params = ir::ToBytes(product);
      }
    }
    std::array<const ir::TensorDesc*, ir::kMaxSources> s{};
    for (std::size_t i = 0; i < q.nsrc; ++i) {
      const TensorId t = q.src.at(i);
      if (t == x) {
        s[i] = &prepared;
      } else if (t.valid()) {
        s[i] = &c.tensor(t);
      } else {
        s[i] = nullptr;
      }
    }
    std::array<const ir::TensorDesc*, ir::kMaxOutputs> o{};
    for (std::size_t i = 0; i < q.nout; ++i) o[i] = &c.tensor(q.out[i]);
    if (c.view().HasCandidate(q.key, std::span(s).first(q.nsrc),
                              std::span<const ir::TensorDesc* const>(o).first(q.nout), params)) {
      if (arithmetic == ir::ProductArithmetic::kImplementation && r != anchor &&
          !c.view().NumericallyQualified(change, c.graph(), q) &&
          !std::ranges::contains(c.view().policy().numerical_candidates, change)) {
        unqualified.push_back(r);
        continue;
      }
      products.push_back(r);
    }
  }
  if (products.empty() || products.front() != anchor) {
    return std::nullopt;
  }
  {
    const std::array<const ir::TensorDesc*, 1> s = {&c.tensor(x)};
    const std::array<const ir::TensorDesc*, 1> o = {&prepared};
    if (!c.view().HasCandidate(Prim(Op::kPrepare), s, o)) {
      return std::nullopt;
    }
  }
  Building b(c);
  for (const NodeId n : products)
    if (!b.Add(n)) return std::nullopt;
  std::vector<NodeId> nodes;
  nodes.assign(products.begin(), products.end());
  auto emit = [x, nodes = std::move(nodes), encoding, layout, arithmetic](RewriteContext& r,
                                                                          int id) {
    const ir::Graph& g = r.original();
    const ir::Node& q = g.node(nodes.at(static_cast<std::size_t>(id)));
    ContextOf(r, q);
    ir::Builder& b = r.builder();
    if (id == 0) {
      r.local().assign(1, b.Prepare(r.Map(x), encoding, layout));
    }
    std::array<TensorId, ir::kMaxSources> src{};
    for (std::size_t i = 0; i < q.nsrc; ++i) {
      const TensorId t = q.src.at(i);
      src[i] = t == x ? r.local()[0] : r.Map(t);
    }
    std::array<ir::TensorDesc, ir::kMaxOutputs> req{};
    for (std::size_t i = 0; i < q.nout; ++i) req[i] = g.tensor(q.out[i]);
    ir::ParamBytes params = q.params;
    if (arithmetic != ir::ProductArithmetic::kImplementation) {
      if (q.key == ir::Fused(FusedKind::kMatMulIdGlu)) {
        auto experts = q.Params<ir::MoeExpertsParams>();
        experts.glu.arithmetic = arithmetic;
        params = ir::ToBytes(experts);
      } else {
        auto product = q.Params<ir::ProductParams>();
        product.arithmetic = arithmetic;
        params = ir::ToBytes(product);
      }
    }
    const ir::Outputs out =
        b.Emit(q.key, params, std::span(src).first(q.nsrc), std::span(req).first(q.nout));
    for (std::size_t i = 0; i < q.nout; ++i) r.Set(q.out.at(i), out[i]);
  };
  std::vector<std::pair<NodeId, int>> places;
  places.reserve(products.size());
  for (std::size_t i = 0; i < products.size(); ++i) {
    places.emplace_back(products[i], static_cast<int>(i));
  }
  auto match = b.Finish(places, std::move(emit), {x});
  if (match) {
    if (arithmetic == ir::ProductArithmetic::kImplementation) {
      match->numerical_sites = std::move(products);
      match->unqualified_sites = std::move(unqualified);
    }
  }
  return match;
}

}  // namespace

// mxfp8_inputs: the MXFP8 products past the vector product's rows over one
// input read its MXFP8 rows, prepared once (llmp.mxfp8.quantize; the fast
// form's tensor-core products).
std::optional<Match> Mxfp8InputsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor)) {
    return std::nullopt;
  }
  const TensorId x = p.src[1];
  const ir::TensorDesc& xd = c.tensor(x);
  if (xd.format.encoding != Encoding::kF32 || xd.ne(2) != 1 || xd.ne(3) != 1) {
    return std::nullopt;
  }
  const auto mxfp8 = [&](const ir::Node& q) {
    return q.key == Prim(Op::kMatMul) && q.src[1] == x &&
           c.tensor(q.src[0]).format.encoding == Encoding::kMxfp8 &&
           c.producer(q.src[0]).key == Prim(Op::kWeight);
  };
  if (!mxfp8(p)) {
    return std::nullopt;
  }
  return PreparedInputs(c, anchor, x, MxfpRows(xd), mxfp8, Encoding::kMxfp8,
                        format::Layout::kScaleAtoms);
}

// A routed product whose own selection, unprepared, is a device-measured
// first choice (measured_ranks.h MeasuredRoutedMmvqRanks: GGML's MMVQ ahead
// of llmp.vecq.experts end to end at that encoding, shape and row count):
// neither its Q8_1 preparation nor its GLU form takes it there.
namespace {
bool RoutedMeasuredIncumbent(const MatchContext& c, const ir::Node& q) {
  return q.key == Prim(Op::kMatMulId) && c.view().MeasuredIncumbent(c.graph(), q);
}
}  // namespace

// vecq_glu: a quantized GLU of decode rows (llmp.vecq's GLU form: dense
// gate and up of one type and shape, or routed experts' with optional
// per-expert F32 biases and without scales), for vecq_inputs (round 1) to
// prepare its input.
std::optional<Match> VecQGluMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kGlu) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& gl = c.node(anchor);
  if (gl.nsrc != 2 || !gl.src[1].valid()) {
    return std::nullopt;
  }
  auto unwrap_add_id = [&](TensorId t, NodeId& add_out, NodeId& rs_out, TensorId& bias_out,
                           TensorId& add_ids_out) -> NodeId {
    const NodeId n = Made(c, t);
    if (n.valid() && c.node(n).key == ir::Fused(FusedKind::kAddId) && !c.taken(n) &&
        c.node(n).nsrc == 3 && Only(c, t) == anchor) {
      const ir::Node& an = c.node(n);
      if (Only(c, an.src[0]) == n) {
        add_out = n;
        bias_out = an.src[1];
        add_ids_out = an.src[2];
        const NodeId rs = Made(c, bias_out);
        if (Is(c, rs, Op::kReshape) && !c.taken(rs) && Only(c, bias_out) == n) {
          const auto& st = c.tensor(c.node(rs).src[0]);
          const auto& dt = c.tensor(bias_out);
          if (st.ne(0) == dt.ne(0) && st.ne(1) == dt.ne(1) && st.ne(2) == 1 && st.ne(3) == 1) {
            rs_out = rs;
            bias_out = c.node(rs).src[0];
          }
        }
        return Made(c, an.src[0]);
      }
    }
    return n;
  };
  NodeId gate_add{};
  NodeId up_add{};
  NodeId gate_bias_rs{};
  NodeId up_bias_rs{};
  TensorId gate_bias{};
  TensorId up_bias{};
  TensorId gate_add_ids{};
  TensorId up_add_ids{};
  const NodeId pg = unwrap_add_id(gl.src[0], gate_add, gate_bias_rs, gate_bias, gate_add_ids);
  const NodeId pu = unwrap_add_id(gl.src[1], up_add, up_bias_rs, up_bias, up_add_ids);
  const bool has_bias = gate_add.valid() || up_add.valid();
  const bool dense = !has_bias && Is(c, pg, Op::kMatMul) && Is(c, pu, Op::kMatMul);
  const bool routed = Is(c, pg, Op::kMatMulId) && Is(c, pu, Op::kMatMulId);
  if ((!dense && !routed) || c.taken(pg) || c.taken(pu) ||
      (!gate_add.valid() && Only(c, gl.src[0]) != anchor) ||
      (!up_add.valid() && Only(c, gl.src[1]) != anchor)) {
    return std::nullopt;
  }
  const ir::Node& gn = c.node(pg);
  const ir::Node& un = c.node(pu);
  if ((gate_add.valid() && gate_add_ids != gn.src[2]) ||
      (up_add.valid() && up_add_ids != un.src[2])) {
    return std::nullopt;
  }
  const auto default_product = [](const ir::Node& node) {
    const auto params = node.Params<ir::ProductParams>();
    return params.accumulate == ir::Accumulate::kDefault && params.hint == ir::ProductHint::kNone &&
           params.arithmetic == ir::ProductArithmetic::kImplementation;
  };
  // The fused GLU encodes default products. Numerical authority for an input
  // preparation cannot erase a separate requested accumulation or recipe seal.
  if (!default_product(gn) || !default_product(un)) return std::nullopt;
  if (routed && (RoutedMeasuredIncumbent(c, gn) || RoutedMeasuredIncumbent(c, un)))
    return std::nullopt;
  if (gn.src[1] != un.src[1] || (routed && gn.src[2] != un.src[2]) ||
      !(c.tensor(gn.src[0]).format == c.tensor(un.src[0]).format)) {
    return std::nullopt;
  }
  TensorId x = gn.src[1];
  NodeId reshape{};
  if (routed) {
    reshape = Made(c, x);
    if (!Is(c, reshape, Op::kReshape) || c.taken(reshape)) {
      return std::nullopt;
    }
    x = c.node(reshape).src[0];
  }
  const ir::TensorDesc prepared = Q8Rows(c.tensor(x));
  Building b(c);
  if (!b.Add({pg, pu, anchor})) {
    return std::nullopt;
  }
  if (gate_add.valid() && !b.Add(gate_add)) return std::nullopt;
  if (up_add.valid() && !b.Add(up_add)) return std::nullopt;
  if (gate_bias_rs.valid() && !b.Add(gate_bias_rs)) return std::nullopt;
  if (up_bias_rs.valid() && !b.Add(up_bias_rs)) return std::nullopt;
  const std::array<TensorId, 1> outs = {gl.out[0]};
  const auto glu = gl.Params<ir::GluParams>();
  if (dense) {
    const std::array<TensorId, 3> s = {gn.src[0], un.src[0], x};
    auto sd = Descs(c, s);
    sd[2] = &prepared;
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
    if (!Has(c, ir::Fused(FusedKind::kMatMulGlu), sd, o, ir::ToBytes(glu))) {
      return std::nullopt;
    }
    if (!b.Closed(outs)) {
      return std::nullopt;
    }
    // A shared expert beside routed ones (their input's) takes the GLU form
    // only where theirs does (as the fast form runs its MoE: both, or
    // neither).
    for (const NodeId rs : c.readers(x)) {
      if (!Is(c, rs, Op::kReshape)) continue;
      for (const NodeId q : c.readers(c.node(rs).out[0])) {
        if (!Is(c, q, Op::kMatMulId)) continue;
        // (Its GLU may be a match's already.)
        auto qr = c.readers(c.node(q).out[0]);
        if (qr.size() == 1 && c.node(qr.front()).key == ir::Fused(FusedKind::kAddId)) {
          qr = c.readers(c.node(qr.front()).out[0]);
        }
        if (qr.size() != 1 || !Is(c, qr.front(), Op::kGlu)) return std::nullopt;
        const ir::Node& rgl = c.node(qr.front());
        auto unwrap_r = [&](TensorId t, TensorId& rb) -> NodeId {
          const NodeId rn = Made(c, t);
          if (rn.valid() && c.node(rn).key == ir::Fused(FusedKind::kAddId) &&
              c.node(rn).nsrc == 3) {
            rb = c.node(rn).src[1];
            return Made(c, c.node(rn).src[0]);
          }
          return rn;
        };
        TensorId rgb{};
        TensorId rub{};
        const NodeId rpg = unwrap_r(rgl.src[0], rgb);
        const NodeId rpu = unwrap_r(rgl.src[1], rub);
        if (!Is(c, rpg, Op::kMatMulId) || !Is(c, rpu, Op::kMatMulId)) return std::nullopt;
        if (RoutedMeasuredIncumbent(c, c.node(rpg)) || RoutedMeasuredIncumbent(c, c.node(rpu)))
          return std::nullopt;
        const ir::MoeExpertsParams rp{
            .glu = rgl.Params<ir::GluParams>(),
            .hidden = static_cast<std::uint32_t>(c.tensor(c.node(rpg).out[0]).ne(0))};
        const std::array<const ir::TensorDesc*, 1> ro = {&c.tensor(rgl.out[0])};
        if (rgb.valid() || rub.valid()) {
          const std::array<TensorId, 6> rsrc = {
              c.node(rpg).src[0], c.node(rpu).src[0], x, c.node(rpg).src[2], rgb, rub};
          auto rd = Descs(c, rsrc);
          rd[2] = &prepared;
          if (!Has(c, ir::Fused(FusedKind::kMatMulIdGlu), rd, ro, ir::ToBytes(rp))) {
            return std::nullopt;
          }
        } else {
          const std::array<TensorId, 4> rsrc = {c.node(rpg).src[0], c.node(rpu).src[0], x,
                                                c.node(rpg).src[2]};
          auto rd = Descs(c, rsrc);
          rd[2] = &prepared;
          if (!Has(c, ir::Fused(FusedKind::kMatMulIdGlu), rd, ro, ir::ToBytes(rp))) {
            return std::nullopt;
          }
        }
      }
    }
    auto emit = [=](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      ContextOf(r, g.node(anchor));
      const std::array<TensorId, 3> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2])};
      r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kMatMulGlu, src, glu)[0]);
    };
    auto match = b.Finish({{anchor, 0}}, std::move(emit));
    if (match) {
      const std::array sites{pg, pu};
      match->numerical_sites.assign(sites.begin(), sites.end());
    }
    return match;
  }
  // Routed: the reshape of x read by both products only.
  for (const NodeId rd : c.readers(c.node(reshape).out[0])) {
    if (rd != pg && rd != pu) return std::nullopt;
  }
  if (!b.Add(reshape) || !b.Closed(outs)) {
    return std::nullopt;
  }
  const ir::MoeExpertsParams params{
      .glu = glu, .hidden = static_cast<std::uint32_t>(c.tensor(gn.out[0]).ne(0))};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  if (has_bias) {
    const std::array<TensorId, 6> s = {gn.src[0], un.src[0], x, gn.src[2], gate_bias, up_bias};
    auto sd = Descs(c, s);
    sd[2] = &prepared;
    if (!Has(c, ir::Fused(FusedKind::kMatMulIdGlu), sd, o, ir::ToBytes(params))) {
      return std::nullopt;
    }
    auto emit = [=](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      ContextOf(r, g.node(anchor));
      const std::array<TensorId, 6> src = {r.Map(s[0]),
                                           r.Map(s[1]),
                                           r.Map(s[2]),
                                           r.Map(s[3]),
                                           s[4].valid() ? r.Map(s[4]) : TensorId{},
                                           s[5].valid() ? r.Map(s[5]) : TensorId{}};
      r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kMatMulIdGlu, src, params)[0]);
    };
    auto match = b.Finish({{anchor, 0}}, std::move(emit));
    if (match) {
      const std::array sites{pg, pu};
      match->numerical_sites.assign(sites.begin(), sites.end());
    }
    return match;
  }
  const std::array<TensorId, 4> s = {gn.src[0], un.src[0], x, gn.src[2]};
  auto sd = Descs(c, s);
  sd[2] = &prepared;
  if (!Has(c, ir::Fused(FusedKind::kMatMulIdGlu), sd, o, ir::ToBytes(params))) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    const std::array<TensorId, 4> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2]), r.Map(s[3])};
    r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kMatMulIdGlu, src, params)[0]);
  };
  auto match = b.Finish({{anchor, 0}}, std::move(emit));
  if (match) {
    const std::array sites{pg, pu};
    match->numerical_sites.assign(sites.begin(), sites.end());
  }
  return match;
}

// grouped_glu (Q35FUSE): routed experts' gate and up products of one input
// and their GLU as fused.mul_mat_id_glu over the unprepared F32 input, where
// an implementation takes it (the decode module's fused grouped pipe at
// prefill rows: each sum the grouped product's, the GLU GGML's own formula,
// so no numerical change). After vecq_glu, whose quantized decode form wins
// where both apply.
std::optional<Match> GroupedGluMatch(const MatchContext& c, NodeId anchor) {
  if (c.taken(anchor)) return std::nullopt;
  const ir::Node& gl = c.node(anchor);
  const auto default_product = [](const ir::Node& node) {
    const auto params = node.Params<ir::ProductParams>();
    return params.accumulate == ir::Accumulate::kDefault && params.hint == ir::ProductHint::kNone &&
           params.arithmetic == ir::ProductArithmetic::kImplementation;
  };
  // Ungated routed ReLU^2: MatMulId(up, Reshape(x), ids) -> [Mul(Gathered(up_scale))] ->
  // Unary(kRelu) -> Mul(r, r) fused into kMatMulIdGlu(up, up, x, ids[, up_scale], kRelu2) with
  // optional BF16 output directly into down's MatMulId (bit-identical to separate MatMulId +
  // [Mul(up_scale)] + Relu2 + BF16 rounding).
  if (Is(c, anchor, Op::kMul) && gl.nsrc == 2 && gl.src[0] == gl.src[1]) {
    const NodeId relu = Made(c, gl.src[0]);
    if (!Is(c, relu, Op::kUnary) || c.taken(relu) ||
        c.node(relu).Params<ir::UnaryParams>().fn != ir::UnaryFn::kRelu)
      return std::nullopt;
    NodeId pu = Made(c, c.node(relu).src[0]);
    NodeId mu{};
    std::optional<Gathered> gu;
    if (Is(c, pu, Op::kMul) && !c.taken(pu)) {
      mu = pu;
      const NodeId prod = Made(c, c.node(mu).src[0]);
      if (!Is(c, prod, Op::kMatMulId) || c.taken(prod)) return std::nullopt;
      gu = GatheredAt(c, c.node(mu).src[1], c.node(prod).src[2]);
      if (!gu) return std::nullopt;
      pu = prod;
    }
    if (!Is(c, pu, Op::kMatMulId) || c.taken(pu)) return std::nullopt;
    const ir::Node& un = c.node(pu);
    if (!default_product(un) || RoutedMeasuredIncumbent(c, un)) return std::nullopt;
    const NodeId reshape = Made(c, un.src[1]);
    if (!Is(c, reshape, Op::kReshape) || c.taken(reshape)) return std::nullopt;
    const TensorId x = c.node(reshape).src[0];
    const ir::TensorDesc& xd = c.tensor(x);
    if (xd.format.encoding != Encoding::kF32 || xd.ne(2) != 1 || xd.ne(3) != 1) return std::nullopt;
    for (const NodeId rd : c.readers(c.node(reshape).out[0]))
      if (rd != pu) return std::nullopt;
    Building b(c);
    if (!b.Add({pu, relu, anchor, reshape})) return std::nullopt;
    if (gu && !b.Add({gu->rs, gu->rp, gu->gr, mu})) return std::nullopt;
    const std::array<TensorId, 1> outs = {gl.out[0]};
    if (!b.Closed(outs)) return std::nullopt;
    const ir::MoeExpertsParams params{
        .glu = ir::GluParams{.kind = ir::GluKind::kRelu2},
        .hidden = static_cast<std::uint32_t>(c.tensor(un.out[0]).ne(0))};
    const std::array<TensorId, 5> s = {un.src[0], un.src[0], x, un.src[2],
                                       gu ? gu->scale : TensorId{}};
    const std::size_t nsrc = gu ? 5U : 4U;
    const auto sd = Descs(c, std::span<const TensorId>(s.data(), nsrc));
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
    if (const auto down_opt = OnlyOf(c, outs[0], Op::kMatMulId); down_opt) {
      const ir::Node& dn = c.node(*down_opt);
      if (dn.src[1] == outs[0] &&
          c.view().IncumbentArithmetic(c.graph(), dn) == ir::ProductArithmetic::kBf16F32) {
        ir::TensorDesc y_bf16 = c.tensor(outs[0]);
        y_bf16.format.encoding = Encoding::kBF16;
        y_bf16.nb = ir::NaturalStrides(y_bf16.format);
        y_bf16.view_of = {};
        y_bf16.view_offset = 0;
        const std::array<const ir::TensorDesc*, 1> o_bf16 = {&y_bf16};
        const std::array<const ir::TensorDesc*, 3> d_sd = {&c.tensor(dn.src[0]), &y_bf16,
                                                           &c.tensor(dn.src[2])};
        const std::array<const ir::TensorDesc*, 1> d_o = {&c.tensor(dn.out[0])};
        if (Has(c, ir::Fused(FusedKind::kMatMulIdGlu), sd, o_bf16, ir::ToBytes(params)) &&
            Has(c, Prim(Op::kMatMulId), d_sd, d_o, dn.params)) {
          Building bd(c);
          const std::array<TensorId, 1> d_outs = {dn.out[0]};
          const bool added = bd.Add({pu, relu, anchor, reshape, *down_opt}) &&
                             (!gu || bd.Add({gu->rs, gu->rp, gu->gr, mu}));
          if (added && bd.Closed(d_outs)) {
            const NodeId down_id = *down_opt;
            auto emit_bf16 = [anchor, down_id, s, nsrc, params, y_bf16](RewriteContext& r, int id) {
              const ir::Graph& g = r.original();
              ir::Builder& bl = r.builder();
              if (id == 0) {
                ContextOf(r, g.node(anchor));
                std::array<TensorId, 5> src{};
                for (std::size_t i = 0; i < nsrc; ++i) src[i] = r.Map(s[i]);
                const std::array<ir::TensorDesc, 1> req = {y_bf16};
                r.local().assign(1, bl.Emit(ir::Fused(FusedKind::kMatMulIdGlu), ir::ToBytes(params),
                                            std::span<const TensorId>(src.data(), nsrc), req)[0]);
                return;
              }
              const ir::Node& q = g.node(down_id);
              ContextOf(r, q);
              const std::array<TensorId, 3> dsrc = {r.Map(q.src[0]), r.local()[0], r.Map(q.src[2])};
              const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
              r.Set(q.out[0], bl.Emit(q.key, q.params, dsrc, req)[0]);
            };
            return bd.Finish({{anchor, 0}, {down_id, 1}}, std::move(emit_bf16));
          }
        }
      }
    }
    if (!Has(c, ir::Fused(FusedKind::kMatMulIdGlu), sd, o, ir::ToBytes(params)))
      return std::nullopt;
    auto emit = [=](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      ContextOf(r, g.node(anchor));
      std::array<TensorId, 5> src{};
      for (std::size_t i = 0; i < nsrc; ++i) src[i] = r.Map(s[i]);
      r.Set(g.node(anchor).out[0],
            r.builder().Fused(FusedKind::kMatMulIdGlu, std::span<const TensorId>(src.data(), nsrc),
                              params)[0]);
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  if (!Is(c, anchor, Op::kGlu)) return std::nullopt;
  if (gl.nsrc != 2 || !gl.src[1].valid()) return std::nullopt;
  const auto mg = Made(c, gl.src[0]), mu = Made(c, gl.src[1]);
  const bool scaled = Is(c, mg, Op::kMul) && Is(c, mu, Op::kMul);
  const auto vg = scaled ? Made(c, c.node(mg).src[0]) : mg;
  const auto vu = scaled ? Made(c, c.node(mu).src[0]) : mu;
  const bool stacked = Is(c, vg, Op::kView) && Is(c, vu, Op::kView);
  const auto pg = stacked ? Made(c, c.node(vg).src[0]) : vg;
  const auto pu = stacked ? Made(c, c.node(vu).src[0]) : vu;
  if (!Is(c, pg, Op::kMatMulId) || !Is(c, pu, Op::kMatMulId) || c.taken(pg) || c.taken(pu) ||
      Only(c, gl.src[0]) != anchor || Only(c, gl.src[1]) != anchor)
    return std::nullopt;
  const ir::Node& gn = c.node(pg);
  const ir::Node& un = c.node(pu);
  if ((stacked || scaled) && c.tensor(gn.src[0]).format.encoding != Encoding::kNvfp4)
    return std::nullopt;
  const auto hidden = c.tensor(gl.out[0]).ne(0);
  if (stacked) {
    if (pg != pu) return std::nullopt;
    const auto& pair = c.tensor(gn.out[0]);
    const auto half = [&](NodeId view, std::uint64_t offset) {
      const auto& v = c.tensor(c.node(view).out[0]);
      return v.view_offset == offset && v.ne(0) == hidden && v.ne(1) == pair.ne(1) &&
             v.ne(2) == pair.ne(2) && v.ne(3) == 1 && v.nb[0] == pair.nb[0] &&
             v.nb[1] == pair.nb[1] && v.nb[2] == pair.nb[2];
    };
    if (pair.ne(0) != 2 * hidden || !half(vg, 0) || !half(vu, hidden * pair.nb[0]))
      return std::nullopt;
  }
  std::optional<Gathered> gg, gu;
  if (scaled) {
    gg = GatheredAt(c, c.node(mg).src[1], gn.src[2]);
    gu = GatheredAt(c, c.node(mu).src[1], gn.src[2]);
    const auto canonical = [&](const Gathered& gather) {
      const auto experts = c.tensor(gn.src[0]).ne(2);
      const auto& rs = c.tensor(c.node(gather.rs).out[0]);
      const auto& rp = c.tensor(c.node(gather.rp).out[0]);
      return rs.ne(0) == 1 && rs.ne(1) == experts && rs.ne(2) == 1 && rs.ne(3) == 1 &&
             rp.ne(0) == 1 && rp.ne(1) == experts && rp.ne(2) == c.tensor(gn.src[2]).ne(1) &&
             rp.ne(3) == 1;
    };
    if (!gg || !gu || !canonical(*gg) || !canonical(*gu)) return std::nullopt;
  }
  if (!default_product(gn) || !default_product(un)) return std::nullopt;
  // A measured incumbent keeps its products (as vecq_glu's routed form).
  if (RoutedMeasuredIncumbent(c, gn) || RoutedMeasuredIncumbent(c, un)) return std::nullopt;
  if (gn.src[1] != un.src[1] || gn.src[2] != un.src[2] ||
      !(c.tensor(gn.src[0]).format == c.tensor(un.src[0]).format))
    return std::nullopt;
  const NodeId reshape = Made(c, gn.src[1]);
  if (!Is(c, reshape, Op::kReshape) || c.taken(reshape)) return std::nullopt;
  const TensorId x = c.node(reshape).src[0];
  const ir::TensorDesc& xd = c.tensor(x);
  if ((xd.format.encoding != Encoding::kF32 && xd.format.encoding != Encoding::kBF16) ||
      xd.ne(2) != 1 || xd.ne(3) != 1)
    return std::nullopt;
  for (const NodeId rd : c.readers(c.node(reshape).out[0]))
    if (rd != pg && rd != pu) return std::nullopt;
  Building b(c);
  const auto add = [&](Building& match) {
    return match.Add({pg, pu, anchor, reshape}) && (!stacked || match.Add({vg, vu})) &&
           (!scaled || match.Add({mg, mu, gg->rs, gg->rp, gg->gr, gu->rs, gu->rp, gu->gr}));
  };
  if (!add(b)) return std::nullopt;
  const std::array<TensorId, 1> outs = {gl.out[0]};
  if (!b.Closed(outs)) return std::nullopt;
  const ir::MoeExpertsParams params{.glu = gl.Params<ir::GluParams>(),
                                    .hidden = static_cast<std::uint32_t>(hidden),
                                    .stacked_gate_up = stacked,
                                    .expert_scales = scaled};
  std::vector<TensorId> s = {gn.src[0], un.src[0], x, gn.src[2]};
  if (scaled) {
    s.push_back(gg->scale);
    s.push_back(gu->scale);
  }
  const auto sd = Descs(c, s);
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  // Q35-MLX-PF3: if the GLU's only reader is a MatMulId (down) whose incumbent
  // arithmetic rounds its input to BF16 and both sides accept BF16, emit BF16
  // directly (bit-identical, halves intermediate [F, U, T] traffic).
  if (const auto down_opt = OnlyOf(c, outs[0], Op::kMatMulId); down_opt) {
    const ir::Node& dn = c.node(*down_opt);
    if (dn.src[1] == outs[0] &&
        c.view().IncumbentArithmetic(c.graph(), dn) == ir::ProductArithmetic::kBf16F32) {
      ir::TensorDesc y_bf16 = c.tensor(outs[0]);
      y_bf16.format.encoding = Encoding::kBF16;
      y_bf16.nb = ir::NaturalStrides(y_bf16.format);
      y_bf16.view_of = {};
      y_bf16.view_offset = 0;
      const std::array<const ir::TensorDesc*, 1> o_bf16 = {&y_bf16};
      const std::array<const ir::TensorDesc*, 3> d_sd = {&c.tensor(dn.src[0]), &y_bf16,
                                                         &c.tensor(dn.src[2])};
      const std::array<const ir::TensorDesc*, 1> d_o = {&c.tensor(dn.out[0])};
      if (Has(c, ir::Fused(FusedKind::kMatMulIdGlu), sd, o_bf16, ir::ToBytes(params)) &&
          Has(c, Prim(Op::kMatMulId), d_sd, d_o, dn.params)) {
        Building bd(c);
        const std::array<TensorId, 1> d_outs = {dn.out[0]};
        if (add(bd) && bd.Add(*down_opt) && bd.Closed(d_outs)) {
          const NodeId down_id = *down_opt;
          auto emit_bf16 = [anchor, down_id, s, params, y_bf16](RewriteContext& r, int id) {
            const ir::Graph& g = r.original();
            ir::Builder& bl = r.builder();
            if (id == 0) {
              ContextOf(r, g.node(anchor));
              std::vector<TensorId> src;
              for (auto id_src : s) src.push_back(r.Map(id_src));
              const std::array<ir::TensorDesc, 1> req = {y_bf16};
              r.local().assign(
                  1, bl.Emit(ir::Fused(FusedKind::kMatMulIdGlu), ir::ToBytes(params), src, req)[0]);
              return;
            }
            const ir::Node& q = g.node(down_id);
            ContextOf(r, q);
            const std::array<TensorId, 3> dsrc = {r.Map(q.src[0]), r.local()[0], r.Map(q.src[2])};
            const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
            r.Set(q.out[0], bl.Emit(q.key, q.params, dsrc, req)[0]);
          };
          return bd.Finish({{anchor, 0}, {down_id, 1}}, std::move(emit_bf16));
        }
      }
    }
  }
  if (!Has(c, ir::Fused(FusedKind::kMatMulIdGlu), sd, o, ir::ToBytes(params))) return std::nullopt;
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    std::vector<TensorId> src;
    for (auto id_src : s) src.push_back(r.Map(id_src));
    r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kMatMulIdGlu, src, params)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// mul_mat_id_glu (F4c): routed experts' gate and up products (with optional
// per-expert F32 biases) and their GLU as fused.mul_mat_id_glu over the F32
// input for GGML's MMVQ / mul_mat_vec_q_moe fusion (no numerical change: same
// Q8_1 quantization, dot product order, bias add and GLU formula).
std::optional<Match> MulMatIdGluMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kGlu) || c.taken(anchor)) return std::nullopt;
  const ir::Node& gl = c.node(anchor);
  if (gl.nsrc != 2 || !gl.src[1].valid()) return std::nullopt;
  auto unwrap_add_id = [&](TensorId t, NodeId& add_out, NodeId& rs_out, TensorId& bias_out,
                           TensorId& add_ids_out) -> NodeId {
    const NodeId n = Made(c, t);
    if (n.valid() && c.node(n).key == ir::Fused(FusedKind::kAddId) && !c.taken(n) &&
        c.node(n).nsrc == 3 && Only(c, t) == anchor) {
      const ir::Node& an = c.node(n);
      if (Only(c, an.src[0]) == n) {
        add_out = n;
        bias_out = an.src[1];
        add_ids_out = an.src[2];
        const NodeId rs = Made(c, bias_out);
        if (Is(c, rs, Op::kReshape) && !c.taken(rs) && Only(c, bias_out) == n) {
          const auto& st = c.tensor(c.node(rs).src[0]);
          const auto& dt = c.tensor(bias_out);
          if (st.ne(0) == dt.ne(0) && st.ne(1) == dt.ne(1) && st.ne(2) == 1 && st.ne(3) == 1) {
            rs_out = rs;
            bias_out = c.node(rs).src[0];
          }
        }
        return Made(c, an.src[0]);
      }
    }
    return n;
  };
  NodeId gate_add{};
  NodeId up_add{};
  NodeId gate_bias_rs{};
  NodeId up_bias_rs{};
  TensorId gate_bias{};
  TensorId up_bias{};
  TensorId gate_add_ids{};
  TensorId up_add_ids{};
  const NodeId pg = unwrap_add_id(gl.src[0], gate_add, gate_bias_rs, gate_bias, gate_add_ids);
  const NodeId pu = unwrap_add_id(gl.src[1], up_add, up_bias_rs, up_bias, up_add_ids);
  if (!Is(c, pg, Op::kMatMulId) || !Is(c, pu, Op::kMatMulId) || c.taken(pg) || c.taken(pu) ||
      (!gate_add.valid() && Only(c, gl.src[0]) != anchor) ||
      (!up_add.valid() && Only(c, gl.src[1]) != anchor)) {
    return std::nullopt;
  }
  const ir::Node& gn = c.node(pg);
  const ir::Node& un = c.node(pu);
  if ((gate_add.valid() && gate_add_ids != gn.src[2]) ||
      (up_add.valid() && up_add_ids != un.src[2])) {
    return std::nullopt;
  }
  const auto default_product = [](const ir::Node& node) {
    const auto params = node.Params<ir::ProductParams>();
    return params.accumulate == ir::Accumulate::kDefault && params.hint == ir::ProductHint::kNone &&
           params.arithmetic == ir::ProductArithmetic::kImplementation;
  };
  if (!default_product(gn) || !default_product(un)) return std::nullopt;
  if (RoutedMeasuredIncumbent(c, gn) || RoutedMeasuredIncumbent(c, un)) return std::nullopt;
  if (gn.src[1] != un.src[1] || gn.src[2] != un.src[2] ||
      !(c.tensor(gn.src[0]).format == c.tensor(un.src[0]).format)) {
    return std::nullopt;
  }
  const NodeId reshape = Made(c, gn.src[1]);
  if (!Is(c, reshape, Op::kReshape) || c.taken(reshape)) return std::nullopt;
  const TensorId x = c.node(reshape).src[0];
  const ir::TensorDesc& xd = c.tensor(x);
  if (xd.format.encoding != Encoding::kF32 || !ir::IsContiguous(xd) || xd.ne(2) != 1 ||
      xd.ne(3) != 1) {
    return std::nullopt;
  }
  for (const NodeId rd : c.readers(c.node(reshape).out[0])) {
    if (rd != pg && rd != pu) return std::nullopt;
  }
  Building b(c);
  if (!b.Add({pg, pu, anchor, reshape})) return std::nullopt;
  if (gate_add.valid() && !b.Add(gate_add)) return std::nullopt;
  if (up_add.valid() && !b.Add(up_add)) return std::nullopt;
  if (gate_bias_rs.valid() && !b.Add(gate_bias_rs)) return std::nullopt;
  if (up_bias_rs.valid() && !b.Add(up_bias_rs)) return std::nullopt;
  const std::array<TensorId, 1> outs = {gl.out[0]};
  if (!b.Closed(outs)) return std::nullopt;
  const ir::MoeExpertsParams params{
      .glu = gl.Params<ir::GluParams>(),
      .hidden = static_cast<std::uint32_t>(c.tensor(gn.out[0]).ne(0))};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  const bool has_bias = gate_add.valid() || up_add.valid();
  if (has_bias) {
    const std::array<TensorId, 6> s = {gn.src[0], un.src[0], x, gn.src[2], gate_bias, up_bias};
    const auto sd = Descs(c, s);
    if (!Has(c, ir::Fused(FusedKind::kMatMulIdGlu), sd, o, ir::ToBytes(params))) {
      return std::nullopt;
    }
    auto emit = [=](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      ContextOf(r, g.node(anchor));
      const std::array<TensorId, 6> src = {r.Map(s[0]),
                                           r.Map(s[1]),
                                           r.Map(s[2]),
                                           r.Map(s[3]),
                                           s[4].valid() ? r.Map(s[4]) : TensorId{},
                                           s[5].valid() ? r.Map(s[5]) : TensorId{}};
      r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kMatMulIdGlu, src, params)[0]);
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  const std::array<TensorId, 4> s = {gn.src[0], un.src[0], x, gn.src[2]};
  const auto sd = Descs(c, s);
  if (!Has(c, ir::Fused(FusedKind::kMatMulIdGlu), sd, o, ir::ToBytes(params))) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(anchor));
    const std::array<TensorId, 4> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2]), r.Map(s[3])};
    r.Set(g.node(anchor).out[0], r.builder().Fused(FusedKind::kMatMulIdGlu, src, params)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// mul_mat_id_add (F4c): a remaining F32-input routed expert product followed by
// its per-expert bias add (fused.add_id) as fused.mul_mat_id_add
// (ggml.mul_mat_id_add.mmvq_fused). Anchored on Op::kMatMulId in round 2 (after
// round-1 vecq_inputs claims Q8_1-prepared products). No numerical change.
std::optional<Match> MulMatIdAddMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kMatMulId) || c.taken(anchor)) return std::nullopt;
  const ir::Node& pn = c.node(anchor);
  const auto pp = pn.Params<ir::ProductParams>();
  if (pp.accumulate != ir::Accumulate::kDefault || pp.hint != ir::ProductHint::kNone ||
      pp.arithmetic != ir::ProductArithmetic::kImplementation) {
    return std::nullopt;
  }
  if (c.tensor(pn.src[1]).format.encoding != Encoding::kF32) return std::nullopt;
  const auto add_opt = Only(c, pn.out[0]);
  if (!add_opt || c.taken(*add_opt)) return std::nullopt;
  const NodeId add_id = *add_opt;
  const ir::Node& add = c.node(add_id);
  if (add.key != ir::Fused(FusedKind::kAddId) || add.nsrc != 3 || add.src[0] != pn.out[0] ||
      !add.src[1].valid() || add.src[2] != pn.src[2]) {
    return std::nullopt;
  }
  TensorId bias = add.src[1];
  NodeId bias_rs{};
  const NodeId rs = Made(c, bias);
  if (Is(c, rs, Op::kReshape) && !c.taken(rs) && Only(c, bias) == add_id) {
    const auto& st = c.tensor(c.node(rs).src[0]);
    const auto& dt = c.tensor(bias);
    if (st.ne(0) == dt.ne(0) && st.ne(1) == dt.ne(1) && st.ne(2) == 1 && st.ne(3) == 1) {
      bias_rs = rs;
      bias = c.node(rs).src[0];
    }
  }
  Building b(c);
  if (!b.Add({anchor, add_id})) return std::nullopt;
  if (bias_rs.valid() && !b.Add(bias_rs)) return std::nullopt;
  const std::array<TensorId, 1> outs = {add.out[0]};
  if (!b.Closed(outs)) return std::nullopt;
  const std::array<TensorId, 4> s = {pn.src[0], pn.src[1], pn.src[2], bias};
  const auto sd = Descs(c, s);
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  if (!Has(c, ir::Fused(FusedKind::kMatMulIdAdd), sd, o, {})) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    ContextOf(r, g.node(add_id));
    const std::array<TensorId, 4> src = {r.Map(s[0]), r.Map(s[1]), r.Map(s[2]), r.Map(s[3])};
    r.Set(g.node(add_id).out[0], r.builder().Fused(FusedKind::kMatMulIdAdd, src)[0]);
  };
  return b.Finish({{add_id, 0}}, std::move(emit));
}

// ----------------------------------------------------------------- round 1

// hc_fold_inputs: a fold's prepared and rounded rows (kHcFold's outputs 1
// and 2) for its readers: a preparation of its result into MXFP8 rows or
// BF16 stands for them, and a BF16 product past the vector rows (a router's
// past 8 rows, any past 16) reads the rounded rows.
std::optional<Match> HcFoldInputsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& n = c.node(anchor);
  const bool is_matmul = n.key == Prim(Op::kMatMul);
  const bool is_glu = n.key == ir::Fused(FusedKind::kMatMulGlu);
  const bool is_id_glu = n.key == ir::Fused(FusedKind::kMatMulIdGlu);
  if (c.taken(anchor) || !(n.key == Prim(Op::kPrepare) || n.key == Prim(Op::kConvert) ||
                           is_matmul || is_glu || is_id_glu)) {
    return std::nullopt;
  }
  const TensorId x = is_matmul ? n.src[1] : ((is_glu || is_id_glu) ? n.src[2] : n.src[0]);
  const NodeId f = Made(c, x);
  if (!f.valid() || c.node(f).key != ir::Fused(FusedKind::kHcFold) || c.node(f).out[0] != x) {
    return std::nullopt;
  }
  const auto fp = c.node(f).Params<ir::HcFoldParams>();
  const ir::Node& fn = c.node(f);
  const TensorId prepared = fp.prepared ? fn.out[1] : TensorId{};
  const TensorId rounded = fp.rounded ? fn.out[fp.prepared ? 2 : 1] : TensorId{};
  const ir::TensorDesc& od = c.tensor(n.out[0]);
  TensorId stands{};
  if (n.key == Prim(Op::kPrepare) && prepared.valid() && ir::PreparedRows(od.format)) {
    stands = prepared;
  } else if (n.key == Prim(Op::kConvert) && rounded.valid() &&
             od.format.encoding == c.tensor(rounded).format.encoding) {
    stands = rounded;
  }
  if (stands.valid() && c.tensor(stands).format == od.format) {
    Building b(c);
    b.Add(anchor);
    auto emit = [=](RewriteContext& r, int) {
      r.Set(r.original().node(anchor).out[0], r.Map(stands));
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  if (!(is_matmul || is_glu || is_id_glu) || c.external(n.out[0]) || !rounded.valid() ||
      c.tensor(rounded).format.encoding != Encoding::kBF16 ||
      c.view().IncumbentArithmetic(c.graph(), n) != ir::ProductArithmetic::kBf16F32) {
    return std::nullopt;
  }
  if (is_matmul) {
    auto params = n.Params<ir::ProductParams>();
    params.arithmetic = ir::ProductArithmetic::kBf16F32;
    const std::array<const ir::TensorDesc*, 2> s = {&c.tensor(n.src[0]), &c.tensor(rounded)};
    const std::array<const ir::TensorDesc*, 1> o = {&od};
    if (!Has(c, Prim(Op::kMatMul), s, o, ir::ToBytes(params))) {
      return std::nullopt;
    }
    Building b(c);
    b.Add(anchor);
    auto emit = [=](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      const ir::Node& q = g.node(anchor);
      ContextOf(r, q);
      const std::array<TensorId, 2> src = {r.Map(q.src[0]), r.Map(rounded)};
      const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
      r.Set(q.out[0], r.builder().Emit(q.key, ir::ToBytes(params), src, req)[0]);
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  if (is_glu) {
    auto params = n.Params<ir::GluParams>();
    params.arithmetic = ir::ProductArithmetic::kBf16F32;
    const auto param_bytes = ir::ToBytes(params);
    const std::array<const ir::TensorDesc*, 3> s = {&c.tensor(n.src[0]), &c.tensor(n.src[1]),
                                                    &c.tensor(rounded)};
    const std::array<const ir::TensorDesc*, 1> o = {&od};
    if (!Has(c, n.key, s, o, param_bytes)) {
      return std::nullopt;
    }
    Building b(c);
    b.Add(anchor);
    auto emit = [=](RewriteContext& r, int) {
      const ir::Graph& g = r.original();
      const ir::Node& q = g.node(anchor);
      ContextOf(r, q);
      const std::array<TensorId, 3> src = {r.Map(q.src[0]), r.Map(q.src[1]), r.Map(rounded)};
      const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
      r.Set(q.out[0], r.builder().Emit(q.key, param_bytes, src, req)[0]);
    };
    return b.Finish({{anchor, 0}}, std::move(emit));
  }
  auto params = n.Params<ir::MoeExpertsParams>();
  params.glu.arithmetic = ir::ProductArithmetic::kBf16F32;
  const auto param_bytes = ir::ToBytes(params);
  std::vector<const ir::TensorDesc*> s;
  s.reserve(n.nsrc);
  for (std::size_t i = 0; i < n.nsrc; ++i) {
    s.push_back(i == 2 ? &c.tensor(rounded) : &c.tensor(n.src[i]));
  }
  const std::array<const ir::TensorDesc*, 1> o = {&od};
  if (!Has(c, n.key, s, o, param_bytes)) {
    return std::nullopt;
  }
  Building b(c);
  b.Add(anchor);
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    const ir::Node& q = g.node(anchor);
    ContextOf(r, q);
    std::vector<TensorId> src;
    src.reserve(q.nsrc);
    for (std::size_t i = 0; i < q.nsrc; ++i) {
      src.push_back(i == 2 ? r.Map(rounded) : r.Map(q.src[i]));
    }
    const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
    r.Set(q.out[0], r.builder().Emit(q.key, param_bytes, src, req)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// Share an incumbent's authenticated BF16 RNE input conversion and F32
// accumulation. The selected source declares these facts for its actual path;
// neither dtype, row count nor a prepared candidate alone proves equivalence.
// A step's outputs (a head) and a fold's reader are separate contracts.
std::optional<Match> Bf16InputsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (c.taken(anchor)) {
    return std::nullopt;
  }
  const auto input_of = [](const ir::Node& q) -> TensorId {
    if (q.key == Prim(Op::kMatMul)) return q.src[1];
    if (q.key == ir::Fused(FusedKind::kMatMulIdGlu) || q.key == ir::Fused(FusedKind::kMatMulGlu))
      return q.src[2];
    return {};
  };
  const TensorId x = input_of(p);
  if (!x.valid()) {
    return std::nullopt;
  }
  const ir::TensorDesc& xd = c.tensor(x);
  if (xd.format.encoding != Encoding::kF32 || xd.ne(2) != 1 || xd.ne(3) != 1) {
    return std::nullopt;
  }
  // (A fold's rounded rows are hc_fold_inputs' to give.)
  if (const NodeId f = Made(c, x); f.valid() && c.node(f).key == ir::Fused(FusedKind::kHcFold) &&
                                   c.node(f).Params<ir::HcFoldParams>().rounded) {
    return std::nullopt;
  }
  const auto bf16 = [&](const ir::Node& q) {
    if (c.external(q.out[0])) return false;
    if (q.key == Prim(Op::kMatMul)) {
      return q.src[1] == x && c.producer(q.src[0]).key == Prim(Op::kWeight);
    }
    if (q.key == ir::Fused(FusedKind::kMatMulIdGlu) || q.key == ir::Fused(FusedKind::kMatMulGlu)) {
      return q.src[2] == x && c.producer(q.src[0]).key == Prim(Op::kWeight) &&
             c.producer(q.src[1]).key == Prim(Op::kWeight);
    }
    return false;
  };
  if (!bf16(p)) {
    return std::nullopt;
  }
  ir::TensorDesc rounded = xd;
  rounded.format.encoding = Encoding::kBF16;
  rounded.nb = ir::NaturalStrides(rounded.format);
  rounded.view_of = {};
  rounded.view_offset = 0;
  // A conversion, not a preparation: llmp.bf16.
  std::vector<NodeId> products;
  for (const NodeId r : c.readers(x)) {
    if (r < anchor || c.taken(r) || std::ranges::contains(products, r)) continue;
    if (!Unwritten(c, anchor, r, x)) continue;
    const ir::Node& q = c.node(r);
    if (!bf16(q) || c.view().IncumbentArithmetic(c.graph(), q) != ir::ProductArithmetic::kBf16F32)
      continue;
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(q.out[0])};
    if (q.key == Prim(Op::kMatMul)) {
      auto params = q.Params<ir::ProductParams>();
      params.arithmetic = ir::ProductArithmetic::kBf16F32;
      const std::array<const ir::TensorDesc*, 2> s = {&c.tensor(q.src[0]), &rounded};
      if (c.view().HasCandidate(q.key, s, o, ir::ToBytes(params))) products.push_back(r);
    } else if (q.key == ir::Fused(FusedKind::kMatMulGlu)) {
      auto params = q.Params<ir::GluParams>();
      params.arithmetic = ir::ProductArithmetic::kBf16F32;
      const std::array<const ir::TensorDesc*, 3> s = {&c.tensor(q.src[0]), &c.tensor(q.src[1]),
                                                      &rounded};
      if (c.view().HasCandidate(q.key, s, o, ir::ToBytes(params))) products.push_back(r);
    } else {
      auto params = q.Params<ir::MoeExpertsParams>();
      params.glu.arithmetic = ir::ProductArithmetic::kBf16F32;
      std::vector<const ir::TensorDesc*> s;
      s.reserve(q.nsrc);
      for (std::size_t i = 0; i < q.nsrc; ++i) {
        s.push_back(i == 2 ? &rounded : &c.tensor(q.src[i]));
      }
      if (c.view().HasCandidate(q.key, s, o, ir::ToBytes(params))) products.push_back(r);
    }
  }
  if (products.empty() || products.front() != anchor) {
    return std::nullopt;
  }
  // A lone quantized dense product converts in its own scratch without adding a
  // graph tensor; share across sibling products, dense BF16 weights, a routed
  // grouped GLU, or a lone quantized product (whose incumbent already rounds
  // inputs to BF16 and accepts BF16 directly) whose input producer fuses the
  // BF16 conversion directly (glu_bf16_out / SigmoidMulBf16 / GdnNormGate).
  if (products.size() == 1) {
    const ir::Node& only = c.node(products.front());
    if (only.key == Prim(Op::kMatMul) && c.tensor(only.src[0]).format.encoding != Encoding::kBF16) {
      const NodeId prod = Made(c, x);
      const bool producer_fusable =
          prod.valid() &&
          (c.node(prod).key == Prim(Op::kGlu) || c.node(prod).key == Prim(Op::kMul) ||
           c.node(prod).key == ir::Fused(FusedKind::kNormGate) ||
           c.node(prod).key == ir::Fused(FusedKind::kMatMulGlu));
      if (!producer_fusable) {
        return std::nullopt;
      }
    }
  }
  {
    const std::array<const ir::TensorDesc*, 1> s = {&xd};
    const std::array<const ir::TensorDesc*, 1> o = {&rounded};
    if (!c.view().HasCandidate(Prim(Op::kConvert), s, o)) return std::nullopt;
  }
  Building b(c);
  for (const NodeId q : products)
    if (!b.Add(q)) return std::nullopt;
  std::vector<NodeId> nodes;
  nodes.assign(products.begin(), products.end());
  auto emit = [x, nodes = std::move(nodes)](RewriteContext& r, int id) {
    const ir::Graph& g = r.original();
    const ir::Node& q = g.node(nodes.at(static_cast<std::size_t>(id)));
    ContextOf(r, q);
    ir::Builder& b = r.builder();
    // Converted once, unless a match of the same round made it in BF16
    // (qk_attention's output).
    if (id == 0) {
      const TensorId mx = r.Map(x);
      r.local().assign(
          1, b.tensor(mx).format.encoding == Encoding::kBF16 ? mx : b.Convert(mx, Encoding::kBF16));
    }
    const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
    if (q.key == Prim(Op::kMatMul)) {
      const std::array<TensorId, 2> src = {r.Map(q.src[0]), r.local()[0]};
      auto params = q.Params<ir::ProductParams>();
      params.arithmetic = ir::ProductArithmetic::kBf16F32;
      r.Set(q.out[0], b.Emit(q.key, ir::ToBytes(params), src, req)[0]);
    } else if (q.key == ir::Fused(FusedKind::kMatMulGlu)) {
      auto params = q.Params<ir::GluParams>();
      params.arithmetic = ir::ProductArithmetic::kBf16F32;
      const std::array<TensorId, 3> src = {r.Map(q.src[0]), r.Map(q.src[1]), r.local()[0]};
      r.Set(q.out[0], b.Emit(q.key, ir::ToBytes(params), src, req)[0]);
    } else {
      auto params = q.Params<ir::MoeExpertsParams>();
      params.glu.arithmetic = ir::ProductArithmetic::kBf16F32;
      std::vector<TensorId> src;
      src.reserve(q.nsrc);
      for (std::size_t i = 0; i < q.nsrc; ++i) {
        src.push_back(i == 2 ? r.local()[0] : r.Map(q.src[i]));
      }
      r.Set(q.out[0], b.Emit(q.key, ir::ToBytes(params), src, req)[0]);
    }
  };
  std::vector<std::pair<NodeId, int>> places;
  places.reserve(products.size());
  for (std::size_t i = 0; i < products.size(); ++i)
    places.emplace_back(products[i], static_cast<int>(i));
  auto match = b.Finish(places, std::move(emit), {x});
  if (match) {
    match->numerical_sites = std::move(products);
  }
  return match;
}

// bf16_rows: an MXFP8 tensor-core product whose rows only the convolution
// or a gated norm's gate read (through reshapes) records them in BF16, as
// the fast form's products give them.
std::optional<Match> Bf16RowsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor) ||
      c.tensor(p.out[0]).format.encoding != Encoding::kF32 ||
      (!ir::PreparedRows(c.tensor(p.src[1]).format) &&
       c.tensor(p.src[1]).format.encoding != Encoding::kBF16)) {
    return std::nullopt;
  }
  // Its readers through reshapes and views (an owner's rows): a
  // convolution's rows or a gated norm's gate only. The reshapes and views
  // are the match's, made again over the BF16 rows.
  std::vector<TensorId> frontier;
  std::vector<NodeId> shaped;
  frontier.push_back(p.out[0]);
  bool any = false;
  while (!frontier.empty()) {
    const TensorId t = frontier.back();
    frontier.pop_back();
    if (c.external(t)) return std::nullopt;
    for (const NodeId r : c.readers(t)) {
      const ir::Node& q = c.node(r);
      if (q.key == Prim(Op::kReshape) || q.key == Prim(Op::kView)) {
        if (c.taken(r)) return std::nullopt;
        shaped.push_back(r);
        frontier.push_back(q.out[0]);
      } else if (q.key == ir::Fused(FusedKind::kGdnConv) ||
                 q.key == ir::Fused(FusedKind::kGdnHistory) ||
                 q.key == ir::Fused(FusedKind::kGdnOwnersConv) ||
                 (q.key == ir::Fused(FusedKind::kNormGate) && q.src[2] == t)) {
        any = true;
      } else if (q.key == ir::Fused(FusedKind::kGdnChunk) &&
                 (q.src[0] == t || (q.nsrc > 6 && q.src[6] == t))) {
        // Round-1 gdn_chunk / round-2 gdn_chunk_gate may have already fused
        // kGdnConv or kNormGate into kGdnChunk; verify kGdnChunk accepts BF16
        // on this device (e.g. sm_121 accepts BF16 x/z, sm_86 rejects BF16 x).
        ir::TensorDesc td = c.tensor(t);
        td.format.encoding = Encoding::kBF16;
        for (auto& stride : td.nb) stride /= 2;
        td.view_offset /= 2;
        std::array<const ir::TensorDesc*, ir::kMaxSources> qs{};
        for (std::size_t i = 0; i < q.nsrc; ++i) {
          qs[i] = (q.src[i] == t) ? &td : &c.tensor(q.src[i]);
        }
        std::array<const ir::TensorDesc*, ir::kMaxOutputs> qo{};
        for (std::size_t i = 0; i < q.nout; ++i) {
          qo[i] = &c.tensor(q.out[i]);
        }
        if (!c.view().HasCandidate(q.key, std::span(qs).first(q.nsrc), std::span(qo).first(q.nout),
                                   q.params)) {
          return std::nullopt;
        }
        any = true;
      } else {
        return std::nullopt;
      }
    }
  }
  if (!any) {
    return std::nullopt;
  }
  ir::TensorDesc out = c.tensor(p.out[0]);
  out.format.encoding = Encoding::kBF16;
  out.nb = ir::NaturalStrides(out.format);
  const std::array<const ir::TensorDesc*, 2> s = {&c.tensor(p.src[0]), &c.tensor(p.src[1])};
  const std::array<const ir::TensorDesc*, 1> o = {&out};
  if (!Has(c, Prim(Op::kMatMul), s, o, p.params)) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add(anchor)) return std::nullopt;
  std::ranges::sort(shaped);
  for (const NodeId n : shaped)
    if (!b.Add(n)) return std::nullopt;
  std::vector<std::pair<NodeId, int>> places;
  places.emplace_back(anchor, 0);
  for (std::size_t i = 0; i < shaped.size(); ++i)
    places.emplace_back(shaped[i], static_cast<int>(i + 1));
  auto emit = [anchor, out, shaped = std::move(shaped)](RewriteContext& r, int id) {
    const ir::Graph& g = r.original();
    ir::Builder& bl = r.builder();
    if (id == 0) {
      const ir::Node& q = g.node(anchor);
      ContextOf(r, q);
      const std::array<TensorId, 2> src = {r.Map(q.src[0]), r.Map(q.src[1])};
      const std::array<ir::TensorDesc, 1> req = {out};
      r.Set(q.out[0], bl.Emit(q.key, q.params, src, req)[0]);
      return;
    }
    // A reshape or view of the rows, in BF16 units (half the F32 bytes).
    const ir::Node& q = g.node(shaped.at(static_cast<std::size_t>(id - 1)));
    ContextOf(r, q);
    const ir::TensorDesc& qd = g.tensor(q.out[0]);
    const TensorId src = r.Map(q.src[0]);
    if (q.key == Prim(Op::kReshape)) {
      r.Set(q.out[0], bl.Reshape(src, qd.shape()));
      return;
    }
    const ir::TensorDesc& sd = g.tensor(q.src[0]);
    const std::uint64_t base = sd.is_view() ? sd.view_offset : 0;
    std::array<std::uint64_t, 4> nb{};
    for (std::size_t d = 0; d < 4; ++d) nb.at(d) = qd.nb.at(d) / 2;
    const std::uint64_t offset = (qd.view_offset - base) / 2;  // from its source
    r.Set(q.out[0], bl.View(src, qd.shape(), nb, offset));
  };
  auto match = b.Finish(places, std::move(emit), {}, /*allow_bf16_seal=*/true, /*in_place=*/true);
  return match;
}

// grouped_down_combine (M3.7 W16B): fuse a routed expert down product
// (Op::kMatMulId) with its sole reader (kMoeCombine or Op::kExpertReduce,
// without per-expert down_scale) into kMatMulIdCombine, eliminating the
// [W, U, T] intermediate buffer and standalone MoeCombineKernel pass.
std::optional<Match> GroupedDownCombineMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& comb = c.node(anchor);
  if (c.taken(anchor) || comb.nout != 1) {
    return std::nullopt;
  }
  TensorId down_t{};
  TensorId ids{};
  TensorId weights{};
  TensorId shared{};
  TensorId shared_gate{};
  if (comb.key == ir::Fused(FusedKind::kMoeCombine)) {
    if (comb.nsrc < 4 || comb.nsrc > 6 || (comb.nsrc == 6 && comb.src[5].valid())) {
      return std::nullopt;
    }
    down_t = comb.src[0];
    ids = comb.src[1];
    weights = comb.src[2];
    shared = comb.src[3];
    if (comb.nsrc >= 5) shared_gate = comb.src[4];
  } else if (comb.key == Prim(Op::kExpertReduce)) {
    if (comb.nsrc < 3 || comb.source(3).valid()) {
      return std::nullopt;
    }
    down_t = comb.src[0];
    weights = comb.src[1];
    ids = comb.src[2];
  } else {
    return std::nullopt;
  }
  if (!down_t.valid() || !ids.valid() || !weights.valid() || Only(c, down_t) != anchor) {
    return std::nullopt;
  }
  const NodeId down_id = Made(c, down_t);
  if (!Is(c, down_id, Op::kMatMulId) || c.taken(down_id)) {
    return std::nullopt;
  }
  const ir::Node& dn = c.node(down_id);
  if (dn.nsrc != 3 || dn.src[2] != ids) {
    return std::nullopt;
  }
  const auto dp = dn.Params<ir::ProductParams>();
  if (dp.accumulate != ir::Accumulate::kDefault || dp.hint != ir::ProductHint::kNone ||
      (dp.arithmetic != ir::ProductArithmetic::kImplementation &&
       dp.arithmetic != ir::ProductArithmetic::kBf16F32)) {
    return std::nullopt;
  }
  if (shared_gate.valid() && !shared.valid()) {
    return std::nullopt;
  }
  std::array<TensorId, 6> src{dn.src[0], dn.src[1], dn.src[2], weights, shared, shared_gate};
  const std::size_t nsrc = shared_gate.valid() ? 6U : (shared.valid() ? 5U : 4U);
  std::array<const ir::TensorDesc*, 6> sd{};
  for (std::size_t i = 0; i < nsrc; ++i) {
    sd[i] = src[i].valid() ? &c.tensor(src[i]) : nullptr;
  }
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(comb.out[0])};
  if (!c.view().HasCandidate(ir::Fused(FusedKind::kMatMulIdCombine), std::span(sd).first(nsrc), o,
                             {})) {
    return std::nullopt;
  }
  Building b(c);
  const std::array<TensorId, 1> outs = {comb.out[0]};
  if (!b.Add({down_id, anchor}) || !b.Closed(outs)) {
    return std::nullopt;
  }
  auto emit = [anchor, src, nsrc](RewriteContext& r, int) {
    const ir::Graph& g = r.original();
    const ir::Node& q = g.node(anchor);
    ContextOf(r, q);
    std::array<TensorId, 6> mapped{};
    for (std::size_t i = 0; i < nsrc; ++i) {
      mapped[i] = src[i].valid() ? r.Map(src[i]) : TensorId{};
    }
    const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
    r.Set(q.out[0], r.builder().Emit(ir::Fused(FusedKind::kMatMulIdCombine), {},
                                     std::span(mapped).first(nsrc), req)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// bf16_moe_down (Q35-MLX-PF3): a routed expert down product whose only reader
// is kMoeCombine emits BF16 directly into combine, halving the [W, U, T]
// intermediate traffic when both sides accept BF16 (prefill rows).
std::optional<Match> Bf16MoeDownMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& comb = c.node(anchor);
  if (comb.key != ir::Fused(FusedKind::kMoeCombine) || c.taken(anchor) || comb.nsrc < 4) {
    return std::nullopt;
  }
  const TensorId down_t = comb.src[0];
  if (!down_t.valid() || c.tensor(down_t).format.encoding != Encoding::kF32 ||
      Only(c, down_t) != anchor) {
    return std::nullopt;
  }
  const NodeId down_id = Made(c, down_t);
  if (!Is(c, down_id, Op::kMatMulId) || c.taken(down_id)) {
    return std::nullopt;
  }
  const ir::Node& dn = c.node(down_id);
  ir::TensorDesc down_bf16 = c.tensor(down_t);
  down_bf16.format.encoding = Encoding::kBF16;
  down_bf16.nb = ir::NaturalStrides(down_bf16.format);
  down_bf16.view_of = {};
  down_bf16.view_offset = 0;
  const std::array<const ir::TensorDesc*, 3> d_sd = {&c.tensor(dn.src[0]), &c.tensor(dn.src[1]),
                                                     &c.tensor(dn.src[2])};
  const std::array<const ir::TensorDesc*, 1> d_o = {&down_bf16};
  if (!Has(c, Prim(Op::kMatMulId), d_sd, d_o, dn.params)) {
    return std::nullopt;
  }
  std::array<const ir::TensorDesc*, ir::kMaxSources> c_sd{};
  c_sd[0] = &down_bf16;
  for (std::size_t i = 1; i < comb.nsrc; ++i) {
    c_sd[i] = comb.src[i].valid() ? &c.tensor(comb.src[i]) : nullptr;
  }
  const std::array<const ir::TensorDesc*, 1> c_o = {&c.tensor(comb.out[0])};
  if (!c.view().HasCandidate(comb.key, std::span(c_sd).first(comb.nsrc), c_o, comb.params)) {
    return std::nullopt;
  }
  Building b(c);
  const std::array<TensorId, 1> outs = {comb.out[0]};
  if (!b.Add({down_id, anchor}) || !b.Closed(outs)) {
    return std::nullopt;
  }
  auto emit = [down_id, anchor, down_bf16](RewriteContext& r, int id) {
    const ir::Graph& g = r.original();
    ir::Builder& bl = r.builder();
    if (id == 0) {
      const ir::Node& q = g.node(down_id);
      ContextOf(r, q);
      const std::array<TensorId, 3> src = {r.Map(q.src[0]), r.Map(q.src[1]), r.Map(q.src[2])};
      const std::array<ir::TensorDesc, 1> req = {down_bf16};
      r.local().assign(1, bl.Emit(q.key, q.params, src, req)[0]);
      return;
    }
    const ir::Node& q = g.node(anchor);
    ContextOf(r, q);
    std::array<TensorId, ir::kMaxSources> src{};
    src[0] = r.local()[0];
    for (std::size_t i = 1; i < q.nsrc; ++i) {
      src[i] = q.src[i].valid() ? r.Map(q.src[i]) : TensorId{};
    }
    const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
    r.Set(q.out[0], bl.Emit(q.key, q.params, std::span(src).first(q.nsrc), req)[0]);
  };
  auto match = b.Finish({{down_id, 0}, {anchor, 1}}, std::move(emit));
  if (match) {
    match->numerical_sites = {down_id};
  }
  return match;
}

// bf16_moe_act_out (round 2): a MoE activation (kMoeGlu kRelu2 or Op::kGlu
// kSwiGlu/kGeGluTanh) whose only reader is a routed down product (Op::kMatMulId)
// whose incumbent already rounds its F32 input to BF16 RNE (kBf16F32) emits BF16
// directly into down, halving [F, U, T] DRAM traffic with exact bit-identical
// MMA inputs.
std::optional<Match> Bf16MoeActOutMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& act = c.node(anchor);
  if (c.taken(anchor) || act.nout != 1) return std::nullopt;
  const bool is_moe_glu = act.key == ir::Fused(FusedKind::kMoeGlu);
  const bool is_glu = act.key == Prim(Op::kGlu);
  if (!is_moe_glu && !is_glu) return std::nullopt;
  const auto gp = act.Params<ir::GluParams>();
  if (gp.swapped || gp.limit != 0.0F) return std::nullopt;
  if (is_moe_glu && gp.kind != ir::GluKind::kRelu2) return std::nullopt;
  if (is_glu && gp.kind != ir::GluKind::kSwiGlu && gp.kind != ir::GluKind::kGeGluTanh) {
    return std::nullopt;
  }
  const TensorId act_t = act.out[0];
  if (!act_t.valid() || c.tensor(act_t).format.encoding != Encoding::kF32 || c.external(act_t)) {
    return std::nullopt;
  }
  const auto only_down = Only(c, act_t);
  if (!only_down || c.taken(*only_down)) {
    return std::nullopt;
  }
  const NodeId down_id = *only_down;
  const ir::Node& dn = c.node(down_id);
  const bool is_down_combine = dn.key == ir::Fused(FusedKind::kMatMulIdCombine);
  if ((!Is(c, down_id, Op::kMatMulId) && !is_down_combine) || dn.nsrc < 3 || dn.src[1] != act_t) {
    return std::nullopt;
  }
  if (c.view().IncumbentArithmetic(c.graph(), dn) != ir::ProductArithmetic::kBf16F32) {
    return std::nullopt;
  }
  ir::TensorDesc act_bf16 = c.tensor(act_t);
  act_bf16.format.encoding = Encoding::kBF16;
  act_bf16.nb = ir::NaturalStrides(act_bf16.format);
  act_bf16.view_of = {};
  act_bf16.view_offset = 0;
  std::array<const ir::TensorDesc*, ir::kMaxSources> a_sd{};
  for (std::size_t i = 0; i < act.nsrc; ++i) {
    a_sd[i] = act.src[i].valid() ? &c.tensor(act.src[i]) : nullptr;
  }
  const std::array<const ir::TensorDesc*, 1> a_o = {&act_bf16};
  if (!c.view().HasCandidate(act.key, std::span(a_sd).first(act.nsrc), a_o, act.params)) {
    return std::nullopt;
  }
  std::array<const ir::TensorDesc*, ir::kMaxSources> d_sd{};
  for (std::size_t i = 0; i < dn.nsrc; ++i) {
    d_sd[i] = (i == 1) ? &act_bf16 : (dn.src[i].valid() ? &c.tensor(dn.src[i]) : nullptr);
  }
  const std::array<const ir::TensorDesc*, 1> d_o = {&c.tensor(dn.out[0])};
  if (!c.view().HasCandidate(dn.key, std::span(d_sd).first(dn.nsrc), d_o, dn.params)) {
    return std::nullopt;
  }
  Building b(c);
  const std::array<TensorId, 1> outs = {dn.out[0]};
  if (!b.Add({anchor, down_id}) || !b.Closed(outs)) {
    return std::nullopt;
  }
  auto emit = [anchor, down_id, act_bf16](RewriteContext& r, int id) {
    const ir::Graph& g = r.original();
    ir::Builder& bl = r.builder();
    if (id == 0) {
      const ir::Node& q = g.node(anchor);
      ContextOf(r, q);
      std::array<TensorId, ir::kMaxSources> src{};
      for (std::size_t i = 0; i < q.nsrc; ++i) {
        src[i] = q.src[i].valid() ? r.Map(q.src[i]) : TensorId{};
      }
      const std::array<ir::TensorDesc, 1> req = {act_bf16};
      r.local().assign(1, bl.Emit(q.key, q.params, std::span(src).first(q.nsrc), req)[0]);
      return;
    }
    const ir::Node& q = g.node(down_id);
    ContextOf(r, q);
    std::array<TensorId, ir::kMaxSources> src{};
    for (std::size_t i = 0; i < q.nsrc; ++i) {
      src[i] = (i == 1) ? r.local()[0] : (q.src[i].valid() ? r.Map(q.src[i]) : TensorId{});
    }
    const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
    r.Set(q.out[0], bl.Emit(q.key, q.params, std::span(src).first(q.nsrc), req)[0]);
  };
  return b.Finish({{anchor, 0}, {down_id, 1}}, std::move(emit));
}

// vecq_inputs: decode rows' quantized products over one input (dense,
// routed, their GLU forms) read its Q8_1 blocks, prepared once (llmp.q8_1
// then llmp.vecq: a GGML-form checkpoint's fast decode).
std::optional<Match> VecQInputsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (c.taken(anchor)) {
    return std::nullopt;
  }
  const auto input = [&](const ir::Node& q) -> TensorId {
    if (q.key == Prim(Op::kMatMul) || q.key == Prim(Op::kMatMulId)) return q.src[1];
    if (q.key == ir::Fused(FusedKind::kMatMulIdAdd)) return q.src[1];
    if (q.key == ir::Fused(FusedKind::kMatMulGlu)) return q.src[2];
    if (q.key == ir::Fused(FusedKind::kMatMulIdGlu)) return q.src[2];
    return {};
  };
  const TensorId x = input(p);
  if (!x.valid()) {
    return std::nullopt;
  }
  const ir::TensorDesc& xd = c.tensor(x);
  if (xd.format.encoding != Encoding::kF32 || !ir::IsContiguous(xd)) {
    return std::nullopt;
  }
  const auto takes = [&](const ir::Node& q) {
    if (input(q) != x) return false;
    // A product with a hint (a Hadamard operand) is no prepared product's.
    // An F32 accumulation (ffn.moe's router_f32) is: the prepared product
    // sums its Q8_1 blocks in F32, as GGML's own MMVQ/MMQ over a quantized
    // weight does whatever the requested accumulation (both quantize the
    // input to Q8_1 first), so preparing it once changes no arithmetic.
    if (q.key == Prim(Op::kMatMul) && q.Params<ir::ProductParams>().hint != ir::ProductHint::kNone)
      return false;
    const TensorId w = q.src[0];
    return c.producer(w).key == Prim(Op::kWeight) &&
           c.tensor(w).format.layout == format::Layout::kGgmlBlocks &&
           !RoutedMeasuredIncumbent(c, q);
  };
  if (!takes(p)) {
    return std::nullopt;
  }
  // The GLU forms' and the routed product's prepared input is the input
  // itself in their sources (kMatMulIdGlu's x [W, T]; kMatMulId's b, which
  // is the activations [F, U, T] a slot: prepared per slot).
  const ir::TensorDesc prepared = Q8Rows(xd);
  if (auto equivalent =
          PreparedInputs(c, anchor, x, prepared, takes, Encoding::kQ8_1,
                         format::Layout::kGgmlBlocks, ir::ProductArithmetic::kBlock32Q8SumF32))
    return equivalent;
  auto changed =
      PreparedInputs(c, anchor, x, prepared, takes, Encoding::kQ8_1, format::Layout::kGgmlBlocks);
  if (changed) changed->numerical_change = NumericalChange::kQ8VectorReduction;
  return changed;
}

std::optional<GroupedProduct> GroupedProductOf(const ir::Graph& g, NodeId product_id) {
  const auto is = [&](NodeId n, Op op) {
    return n.valid() && n.v < g.nodes().size() && g.node(n).key == Prim(op);
  };
  const auto made = [&](TensorId t) {
    return t.valid() && t.v < g.tensor_count() ? g.producer(t) : NodeId{};
  };
  const auto only = [&](TensorId t) -> std::optional<NodeId> {
    if (!t.valid() || std::ranges::contains(g.outputs(), t) || std::ranges::contains(g.keep(), t))
      return std::nullopt;
    std::optional<NodeId> found;
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i) {
      for (const TensorId s : g.nodes()[i].sources()) {
        if (s != t) continue;
        if (found) return std::nullopt;
        found = NodeId{i};
      }
    }
    return found;
  };
  if (!is(product_id, Op::kMatMul)) return std::nullopt;
  constexpr std::array<std::uint8_t, 4> swap{0, 2, 1, 3};
  const auto& product = g.node(product_id);
  const auto params = product.Params<ir::ProductParams>();
  if (params.accumulate != ir::Accumulate::kDefault || params.hint != ir::ProductHint::kNone ||
      params.arithmetic != ir::ProductArithmetic::kImplementation)
    return std::nullopt;
  // The operands' producers first: `only` scans the graph, and planning
  // asks of every product, most of which are no grouped product (F16).
  const auto input_id = made(product.src[1]);
  const auto weight_id = made(product.src[0]);
  const bool direct_3d = is(weight_id, Op::kWeight);
  if (!is(input_id, Op::kPermute) || (!direct_3d && !is(weight_id, Op::kReshape)) ||
      g.node(input_id).Params<ir::PermuteParams>().axes != swap)
    return std::nullopt;
  const auto output_id = only(product.out[0]);
  if (!output_id || !is(*output_id, Op::kPermute)) return std::nullopt;
  const auto& output = g.node(*output_id);
  if (output.Params<ir::PermuteParams>().axes != swap || only(product.src[1]) != product_id)
    return std::nullopt;
  const auto consumer = only(output.out[0]);
  if (!consumer || (!is(*consumer, Op::kCont) && !is(*consumer, Op::kConcat))) return std::nullopt;
  const bool has_cont = is(*consumer, Op::kCont);
  const auto x = g.node(input_id).src[0];
  const auto w = product.src[0];
  const auto leaf = direct_3d ? w : g.node(weight_id).src[0];
  const auto& original = g.tensor(leaf);
  const auto& grouped = g.tensor(w);
  const auto& input = g.tensor(x);
  const auto* reference = std::get_if<ir::WeightRef>(&original.binding);
  if (!reference || reference->expert_array ||
      g.tensor(product.out[0]).format.encoding != Encoding::kF32 ||
      g.tensor(output.out[0]).format.encoding != Encoding::kF32 || !is(made(leaf), Op::kWeight) ||
      original.is_view() || original.format.stacked != 1 ||
      original.format.layout != format::Layout::kGgmlBlocks || grouped.view_offset != 0 ||
      grouped.format.shape.rank != 3 || grouped.ne(3) != 1 || grouped.ne(0) != original.ne(0) ||
      grouped.ne(2) < 2 || !ir::IsContiguous(grouped) ||
      (direct_3d
           ? (original.format.shape.rank != 3 || original.ne(1) != grouped.ne(1) ||
              original.ne(2) != grouped.ne(2))
           : (original.format.shape.rank != 2 || original.ne(1) / grouped.ne(2) != grouped.ne(1) ||
              original.ne(1) % grouped.ne(2) != 0)) ||
      input.format.encoding != Encoding::kF32 || input.format.layout != format::Layout::kDense ||
      input.nb[0] != sizeof(float) || input.nb[1] % sizeof(float) != 0 ||
      input.nb[2] % sizeof(float) != 0 || input.nb[1] < sizeof(float) * grouped.ne(0) ||
      input.ne(0) != grouped.ne(0) || input.ne(1) != grouped.ne(2) || input.ne(3) != 1 ||
      product.component != g.node(weight_id).component ||
      product.component != g.node(made(leaf)).component ||
      product.component != g.node(input_id).component || product.component != output.component ||
      !Unwritten(g, input_id, *output_id, x))
    return std::nullopt;
  if (has_cont) {
    const auto& packed = g.tensor(g.node(*consumer).out[0]);
    const std::uint64_t flat_n = grouped.ne(1) * grouped.ne(2);
    if (packed.format.encoding != Encoding::kF32 || packed.ne(3) != 1 ||
        ((packed.ne(0) != flat_n || packed.ne(1) != input.ne(2) || packed.ne(2) != 1) &&
         (packed.ne(0) != grouped.ne(1) || packed.ne(1) != grouped.ne(2) ||
          packed.ne(2) != input.ne(2))) ||
        product.component != g.node(*consumer).component)
      return std::nullopt;
  }
  const auto parts = format::PartsOf(original.format);
  if (!parts || parts->size() != 1 || (*parts)[0].role != format::PartRole::kData)
    return std::nullopt;
  return GroupedProduct{.product = product_id,
                        .input_permute = input_id,
                        .output_permute = *output_id,
                        .assembly = has_cont ? *consumer : NodeId{},
                        .leaf = leaf,
                        .weight = w,
                        .input = x};
}

// A grouped product's actual layout chain, over an immutable 2D weight
// resource reshaped into its complete groups or a direct 3D weight resource.
// No equal-shape authority.
std::optional<Match> GroupedVecQMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kPermute) || c.taken(anchor)) return std::nullopt;
  const auto& output = c.node(anchor);
  const auto product_id = Made(c, output.src[0]);
  const auto grouped_product = GroupedProductOf(c.graph(), product_id);
  if (!grouped_product || grouped_product->output_permute != anchor ||
      Only(c, output.src[0]) != anchor || Only(c, c.node(product_id).src[1]) != product_id)
    return std::nullopt;
  const auto& product = c.node(product_id);
  const auto input_id = grouped_product->input_permute;
  const auto x = grouped_product->input;
  const auto w = grouped_product->weight;
  const auto& grouped = c.tensor(w);
  const auto& input = c.tensor(x);
  auto params = product.Params<ir::ProductParams>();
  const bool has_cont = grouped_product->assembly.valid();
  const auto result = DenseDesc(Encoding::kF32, {grouped.ne(1), grouped.ne(2), input.ne(2)});
  const std::array<const ir::TensorDesc*, 2> query_sources{&grouped, &input};
  const std::array<const ir::TensorDesc*, 1> outputs{&result};
  // The fused node reads the same weight and input as the product.
  const std::array bindings{BindingOf(c.graph(), w), BindingOf(c.graph(), x)};
  const auto find_candidate = [&](const ir::ParamBytes& query_params) {
    std::optional<std::size_t> after;
    while (const auto candidate =
               c.view().NextCandidate(ir::Fused(FusedKind::kGroupedMatMul), query_sources, outputs,
                                      query_params, after, false, true, bindings)) {
      after = candidate;
      const auto& capability = c.view().registry().at(*candidate).capability;
      if (capability && std::ranges::all_of(capability->launches, [&](std::string_view name) {
            return c.view().registry().Find(name).has_value();
          })) {
        return true;
      }
    }
    return false;
  };
  bool equivalent_arithmetic = false;
  if (c.view().IncumbentArithmetic(c.graph(), product) == ir::ProductArithmetic::kBlock32Q8SumF32) {
    auto eq_params = params;
    eq_params.arithmetic = ir::ProductArithmetic::kBlock32Q8SumF32;
    if (find_candidate(ir::ToBytes(eq_params))) {
      params = eq_params;
      equivalent_arithmetic = true;
    }
  }
  if (!equivalent_arithmetic && !find_candidate(product.params)) return std::nullopt;
  // The final packed assembly remains an ordinary Cont when it is a graph
  // output; otherwise its contiguous grouped result reshapes in place. When
  // there is no Cont (e.g. w_kb feeding Concat), replace up to output_permute.
  const bool fold_cont = has_cont && !c.external(c.node(grouped_product->assembly).out[0]);
  Building b(c);
  if (fold_cont) {
    const NodeId cont_id = grouped_product->assembly;
    const TensorId cont_out = c.node(cont_id).out[0];
    if (!b.Add({input_id, product_id, anchor, cont_id}) || !b.Closed(std::array{cont_out}))
      return std::nullopt;
    const auto shape = c.tensor(cont_out).shape();
    auto emit = [=](RewriteContext& r, int) {
      ContextOf(r, r.original().node(anchor));
      const std::array src{r.Map(w), r.Map(x)};
      const TensorId grouped_out = r.builder().Fused(FusedKind::kGroupedMatMul, src, params)[0];
      r.Set(cont_out, r.builder().Reshape(grouped_out, shape));
    };
    auto match = b.Finish({{cont_id, 0}}, std::move(emit), {w, x});
    if (match && !equivalent_arithmetic) {
      match->numerical_change = NumericalChange::kQ8VectorReduction;
      const std::array sites{product_id};
      match->numerical_sites.assign(sites.begin(), sites.end());
    }
    return match;
  }
  if (!b.Add({input_id, product_id, anchor}) || !b.Closed(std::array{output.out[0]}))
    return std::nullopt;
  auto emit = [=](RewriteContext& r, int) {
    ContextOf(r, r.original().node(anchor));
    const std::array src{r.Map(w), r.Map(x)};
    r.Set(output.out[0], r.builder().Fused(FusedKind::kGroupedMatMul, src, params)[0]);
  };
  auto match = b.Finish({{anchor, 0}}, std::move(emit), {w, x});
  if (match && !equivalent_arithmetic) {
    match->numerical_change = NumericalChange::kQ8VectorReduction;
    const std::array sites{product_id};
    match->numerical_sites.assign(sites.begin(), sites.end());
  }
  return match;
}

// trellis_products: an EXL3 trellis product's F16 input conversion, its F16
// bias addition (with F16 KV-cache views when only an F16 store reads them,
// or widened back to F32 otherwise), or a step output's F16 product widened
// back to F32.
std::optional<Match> TrellisProductsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor)) {
    return std::nullopt;
  }
  const TensorId x = p.src[1];
  const ir::TensorDesc& xd = c.tensor(x);
  // A batched trellis product already rounds its F32 input to F16.
  // Convert directly from the row-contiguous permuted view at the copy's
  // original position, leaving the product and its output layout unchanged.
  if (xd.ne(2) > 1 && xd.ne(3) == 1 && xd.format.encoding == Encoding::kF32) {
    const auto copy = Made(c, x);
    const auto weight = p.src[0];
    const auto& wd = c.tensor(weight);
    if (!Is(c, copy, Op::kCont) || Only(c, x) != anchor || c.kept(x) || c.external(x) ||
        !Weight(c, weight) || wd.format.encoding != Encoding::kExl3Trellis ||
        wd.format.layout != format::Layout::kExl3Tiles || wd.ne(2) != xd.ne(2) ||
        p.Params<ir::ProductParams>().arithmetic != ir::ProductArithmetic::kImplementation)
      return std::nullopt;
    const auto view = c.node(copy).src[0];
    const auto& vd = c.tensor(view);
    const auto packed = DenseDesc(Encoding::kF16, {xd.ne(0), xd.ne(1), xd.ne(2)});
    if (vd.shape().ne != xd.shape().ne || vd.nb[0] != sizeof(float) ||
        vd.format.encoding != Encoding::kF32 || !Is(c, Made(c, view), Op::kPermute) ||
        !Has(c, Prim(Op::kConvert), std::array{&vd}, std::array{&packed}, {}) ||
        !Has(c, p.key, std::array{&wd, &packed}, std::array{&c.tensor(p.out[0])}, p.params))
      return std::nullopt;
    Building match(c);
    if (!match.Add({copy, anchor}) || !match.Closed(p.outputs())) return std::nullopt;
    auto emit = [=](RewriteContext& r, int id) {
      ContextOf(r, r.original().node(id == 0 ? copy : anchor));
      if (id == 0) {
        r.local().push_back(r.builder().Convert(r.Map(view), Encoding::kF16));
      } else {
        const std::array src{r.Map(weight), r.local()[0]};
        const std::array req{r.original().tensor(p.out[0])};
        r.Set(p.out[0], r.builder().Emit(p.key, p.params, src, req)[0]);
      }
    };
    return match.Finish({{copy, 0}, {anchor, 1}}, std::move(emit), {view, weight});
  }
  const bool x_already_f16 = xd.format.encoding == Encoding::kF16;
  if ((xd.format.encoding != Encoding::kF32 && !x_already_f16) || xd.ne(2) != 1 || xd.ne(3) != 1 ||
      !ir::IsContiguous(xd)) {
    return std::nullopt;
  }
  const auto trellis_product = [&](const ir::Node& q) {
    return q.key == Prim(Op::kMatMul) && q.src[1] == x && Weight(c, q.src[0]) &&
           q.Params<ir::ProductParams>().arithmetic == ir::ProductArithmetic::kImplementation &&
           c.tensor(q.src[0]).format.encoding == Encoding::kExl3Trellis &&
           c.tensor(q.src[0]).format.layout == format::Layout::kExl3Tiles &&
           c.tensor(q.out[0]).format.encoding == Encoding::kF32;
  };
  if (!trellis_product(p)) {
    return std::nullopt;
  }
  ir::TensorDesc x_f16 = xd;
  x_f16.format.encoding = Encoding::kF16;
  x_f16.nb = ir::NaturalStrides(x_f16.format);
  x_f16.view_of = {};
  x_f16.view_offset = 0;
  if (!x_already_f16 && !Has(c, Prim(Op::kConvert), std::array<const ir::TensorDesc*, 1>{&xd},
                             std::array<const ir::TensorDesc*, 1>{&x_f16}, {})) {
    return std::nullopt;
  }
  enum class Kind : std::uint8_t { kF32Out, kF16Widen, kBiasedF16, kGdnRowsF16 };
  // NOLINTBEGIN(readability-redundant-member-init)
  // Explicit {} member initializer stays: removing it broke
  // -Werror=missing-designated-field-initializers below.
  struct Item {
    NodeId matmul{};
    Kind kind = Kind::kF32Out;
    NodeId add{};
    bool store_f16 = false;
    std::vector<NodeId> shaped{};
  };
  // NOLINTEND(readability-redundant-member-init)
  std::vector<Item> items;
  for (const NodeId r : c.readers(x)) {
    if (r < anchor || c.taken(r) ||
        std::ranges::any_of(items, [&](const Item& it) { return it.matmul == r; })) {
      continue;
    }
    if (!Unwritten(c, anchor, r, x)) continue;
    const ir::Node& q = c.node(r);
    if (!trellis_product(q)) continue;
    const ir::TensorDesc& wd = c.tensor(q.src[0]);
    const ir::TensorDesc& out_f32 = c.tensor(q.out[0]);
    ir::TensorDesc out_f16 = out_f32;
    out_f16.format.encoding = Encoding::kF16;
    out_f16.nb = ir::NaturalStrides(out_f16.format);
    out_f16.view_of = {};
    out_f16.view_offset = 0;
    if (const auto add_id = OnlyOf(c, q.out[0], Op::kAdd);
        add_id && !c.taken(*add_id) && c.node(*add_id).src[0] == q.out[0] &&
        Weight(c, c.node(*add_id).src[1]) &&
        c.tensor(c.node(*add_id).src[1]).format.encoding == Encoding::kF16) {
      const TensorId bias_id = c.node(*add_id).src[1];
      const TensorId add_out = c.node(*add_id).out[0];
      if (!Has(c, Prim(Op::kMatMul), std::array<const ir::TensorDesc*, 2>{&wd, &x_f16},
               std::array<const ir::TensorDesc*, 1>{&out_f16}, q.params) ||
          !Has(c, Prim(Op::kAdd),
               std::array<const ir::TensorDesc*, 2>{&out_f16, &c.tensor(bias_id)},
               std::array<const ir::TensorDesc*, 1>{&out_f16}, {})) {
        continue;
      }
      std::vector<TensorId> frontier;
      frontier.push_back(add_out);
      std::vector<NodeId> shaped;
      bool store_f16 = true;
      bool any_store = false;
      while (!frontier.empty() && store_f16) {
        const TensorId t = frontier.back();
        frontier.pop_back();
        if (c.external(t) || c.kept(t)) {
          store_f16 = false;
          break;
        }
        for (const NodeId nr : c.readers(t)) {
          if (c.taken(nr)) {
            store_f16 = false;
            break;
          }
          const ir::Node& nq = c.node(nr);
          if (nq.key == Prim(Op::kReshape) || nq.key == Prim(Op::kView)) {
            if (!std::ranges::contains(shaped, nr)) {
              shaped.push_back(nr);
            }
            frontier.push_back(nq.out[0]);
          } else if (nq.key == Prim(Op::kCacheStore) && nq.src[1] == t &&
                     c.tensor(nq.src[0]).format.encoding == Encoding::kF16) {
            any_store = true;
          } else {
            store_f16 = false;
            break;
          }
        }
      }
      store_f16 = store_f16 && any_store;
      if (!store_f16 && !Has(c, Prim(Op::kConvert), std::array<const ir::TensorDesc*, 1>{&out_f16},
                             std::array<const ir::TensorDesc*, 1>{&c.tensor(add_out)}, {})) {
        continue;
      }
      std::ranges::sort(shaped);
      items.push_back({.matmul = r,
                       .kind = Kind::kBiasedF16,
                       .add = *add_id,
                       .store_f16 = store_f16,
                       .shaped = std::move(shaped)});
      continue;
    }
    const bool feeds_glu =
        c.readers(q.out[0]).size() == 1 && c.node(c.readers(q.out[0])[0]).key == Prim(Op::kGlu);
    const bool can_f32 =
        Has(c, Prim(Op::kMatMul), std::array<const ir::TensorDesc*, 2>{&wd, &x_f16},
            std::array<const ir::TensorDesc*, 1>{&out_f32}, q.params) ||
        (feeds_glu && Has(c, ir::Fused(FusedKind::kPreparedProducts),
                          std::array<const ir::TensorDesc*, 3>{&wd, &wd, &x_f16},
                          std::array<const ir::TensorDesc*, 2>{&out_f32, &out_f32}, q.params));
    const bool can_f16 =
        Has(c, Prim(Op::kMatMul), std::array<const ir::TensorDesc*, 2>{&wd, &x_f16},
            std::array<const ir::TensorDesc*, 1>{&out_f16}, q.params) &&
        Has(c, Prim(Op::kConvert), std::array<const ir::TensorDesc*, 1>{&out_f16},
            std::array<const ir::TensorDesc*, 1>{&out_f32}, {});
    // When every reader of the projection through reshapes/views feeds GDN/KDA
    // convolution/history kernels directly (not scalar-gate GdnChunk when F32
    // matmul output is available), keep F16 directly into GdnConv/GdnHistory to
    // avoid standalone [C, T] F16->F32 convert_unary launches.
    std::vector<NodeId> gdn_shaped;
    bool gdn_f16 = false;
    bool gdn_scalar_chunk = false;
    if (Has(c, Prim(Op::kMatMul), std::array<const ir::TensorDesc*, 2>{&wd, &x_f16},
            std::array<const ir::TensorDesc*, 1>{&out_f16}, q.params)) {
      std::vector<TensorId> frontier;
      frontier.push_back(q.out[0]);
      bool valid = true;
      bool any = false;
      while (!frontier.empty() && valid) {
        const TensorId t = frontier.back();
        frontier.pop_back();
        if (c.external(t) || c.kept(t)) {
          valid = false;
          break;
        }
        for (const NodeId nr : c.readers(t)) {
          if (c.taken(nr)) {
            valid = false;
            break;
          }
          const ir::Node& nq = c.node(nr);
          if (nq.key == Prim(Op::kReshape) || nq.key == Prim(Op::kView)) {
            const auto& nqd = c.tensor(nq.out[0]);
            const auto& nqs = c.tensor(nq.src[0]);
            const std::uint64_t base = nqs.is_view() ? nqs.view_offset : 0;
            if (nq.key == Prim(Op::kView) &&
                (nqd.nb[0] % 2 != 0 || nqd.nb[1] % 2 != 0 || nqd.nb[2] % 2 != 0 ||
                 nqd.nb[3] % 2 != 0 || nqd.view_offset % 4 != 0 || nqd.view_offset < base)) {
              valid = false;
              break;
            }
            if (!std::ranges::contains(gdn_shaped, nr)) gdn_shaped.push_back(nr);
            frontier.push_back(nq.out[0]);
          } else if ((nq.key == ir::Fused(FusedKind::kGdnConv) ||
                      nq.key == ir::Fused(FusedKind::kGdnHistory) ||
                      nq.key == ir::Fused(FusedKind::kGdnOwnersConv)) &&
                     nq.src[0] == t) {
            ir::TensorDesc td = c.tensor(t);
            td.format.encoding = Encoding::kF16;
            for (auto& stride : td.nb) stride /= 2;
            td.view_offset /= 2;
            std::array<const ir::TensorDesc*, ir::kMaxSources> qs{};
            for (std::size_t i = 0; i < nq.nsrc; ++i) {
              qs[i] = (i == 0) ? &td : &c.tensor(nq.src[i]);
            }
            std::array<const ir::TensorDesc*, ir::kMaxOutputs> qo{};
            for (std::size_t i = 0; i < nq.nout; ++i) {
              qo[i] = &c.tensor(nq.out[i]);
            }
            if (!c.view().HasCandidate(nq.key, std::span(qs).first(nq.nsrc),
                                       std::span(qo).first(nq.nout), nq.params)) {
              valid = false;
              break;
            }
            if (nq.key == ir::Fused(FusedKind::kGdnConv) && td.ne(1) >= 64) {
              for (const NodeId vr : c.readers(nq.out[0])) {
                if (!Is(c, vr, Op::kView)) continue;
                for (const NodeId cr : c.readers(c.node(vr).out[0])) {
                  const ir::Node& gn = c.node(cr);
                  if (gn.key == Prim(Op::kGatedDeltaNet) && c.tensor(gn.src[3]).ne(0) == 1) {
                    gdn_scalar_chunk = true;
                  }
                }
              }
            }
            any = true;
          } else {
            valid = false;
            break;
          }
        }
      }
      gdn_f16 = valid && any;
    }
    if (gdn_f16 && (!can_f32 || !gdn_scalar_chunk)) {
      std::ranges::sort(gdn_shaped);
      items.push_back({.matmul = r, .kind = Kind::kGdnRowsF16, .shaped = std::move(gdn_shaped)});
    } else if (!x_already_f16 && can_f32 && (!c.external(q.out[0]) || !can_f16)) {
      items.push_back({.matmul = r, .kind = Kind::kF32Out});
    } else if (!x_already_f16 && can_f16) {
      items.push_back({.matmul = r, .kind = Kind::kF16Widen});
    }
  }
  if (items.empty() || items.front().matmul != anchor) {
    return std::nullopt;
  }
  enum class ActKind : std::uint8_t {
    kMatMulF32,
    kMatMulF16Widen,
    kMatMulF16ForBias,
    kBiasAddWiden,
    kBiasAddF16,
    kShapedF16,
  };
  struct Action {
    NodeId node{};
    ActKind kind = ActKind::kMatMulF32;
  };
  Building b(c);
  std::vector<Action> actions;
  std::vector<TensorId> sources;
  sources.push_back(x);
  for (const Item& it : items) {
    if (!b.Add(it.matmul)) return std::nullopt;
    sources.push_back(c.node(it.matmul).src[0]);
    if (it.kind == Kind::kF32Out) {
      actions.push_back({.node = it.matmul, .kind = ActKind::kMatMulF32});
    } else if (it.kind == Kind::kF16Widen) {
      actions.push_back({.node = it.matmul, .kind = ActKind::kMatMulF16Widen});
    } else if (it.kind == Kind::kGdnRowsF16) {
      actions.push_back({.node = it.matmul, .kind = ActKind::kMatMulF16ForBias});
      for (const NodeId s : it.shaped) {
        if (!b.Add(s)) return std::nullopt;
        actions.push_back({.node = s, .kind = ActKind::kShapedF16});
      }
    } else {
      if (!b.Add(it.add)) return std::nullopt;
      sources.push_back(c.node(it.add).src[1]);
      actions.push_back({.node = it.matmul, .kind = ActKind::kMatMulF16ForBias});
      actions.push_back(
          {.node = it.add, .kind = it.store_f16 ? ActKind::kBiasAddF16 : ActKind::kBiasAddWiden});
      for (const NodeId s : it.shaped) {
        if (!b.Add(s)) return std::nullopt;
        actions.push_back({.node = s, .kind = ActKind::kShapedF16});
      }
    }
  }
  std::vector<std::pair<NodeId, int>> places;
  places.reserve(actions.size());
  for (std::size_t i = 0; i < actions.size(); ++i) {
    places.emplace_back(actions[i].node, static_cast<int>(i));
  }
  auto emit = [x, actions = std::move(actions)](RewriteContext& r, int id) {
    const ir::Graph& g = r.original();
    const Action& act = actions.at(static_cast<std::size_t>(id));
    const ir::Node& q = g.node(act.node);
    ContextOf(r, q);
    ir::Builder& bl = r.builder();
    if (r.local().empty()) {
      const TensorId mx = r.Map(x);
      r.local().push_back(
          bl.tensor(mx).format.encoding == Encoding::kF16 ? mx : bl.Convert(mx, Encoding::kF16));
    }
    switch (act.kind) {
      case ActKind::kMatMulF32: {
        const std::array<TensorId, 2> src = {r.Map(q.src[0]), r.local()[0]};
        const std::array<ir::TensorDesc, 1> req = {g.tensor(q.out[0])};
        r.Set(q.out[0], bl.Emit(q.key, q.params, src, req)[0]);
        return;
      }
      case ActKind::kMatMulF16Widen:
      case ActKind::kMatMulF16ForBias: {
        ir::TensorDesc out_f16 = g.tensor(q.out[0]);
        out_f16.format.encoding = Encoding::kF16;
        out_f16.nb = ir::NaturalStrides(out_f16.format);
        out_f16.view_of = {};
        out_f16.view_offset = 0;
        const std::array<TensorId, 2> src = {r.Map(q.src[0]), r.local()[0]};
        const std::array<ir::TensorDesc, 1> req = {out_f16};
        const TensorId mm = bl.Emit(q.key, q.params, src, req)[0];
        r.Set(q.out[0], act.kind == ActKind::kMatMulF16Widen ? bl.Convert(mm, Encoding::kF32) : mm);
        return;
      }
      case ActKind::kBiasAddWiden: {
        const TensorId biased = bl.Add(r.Map(q.src[0]), r.Map(q.src[1]));
        r.Set(q.out[0], bl.Convert(biased, Encoding::kF32));
        return;
      }
      case ActKind::kBiasAddF16: {
        r.Set(q.out[0], bl.Add(r.Map(q.src[0]), r.Map(q.src[1])));
        return;
      }
      case ActKind::kShapedF16: {
        const ir::TensorDesc& qd = g.tensor(q.out[0]);
        const TensorId src = r.Map(q.src[0]);
        if (q.key == Prim(Op::kReshape)) {
          r.Set(q.out[0], bl.Reshape(src, qd.shape()));
          return;
        }
        const ir::TensorDesc& sd = g.tensor(q.src[0]);
        const std::uint64_t base = sd.is_view() ? sd.view_offset : 0;
        std::array<std::uint64_t, 4> nb{};
        for (std::size_t d = 0; d < 4; ++d) nb.at(d) = qd.nb.at(d) / 2;
        const std::uint64_t offset = (qd.view_offset - base) / 2;
        r.Set(q.out[0], bl.View(src, qd.shape(), nb, offset));
        return;
      }
    }
  };
  auto match = b.Finish(places, std::move(emit), sources);
  return match;
}

// ---------------------------------------------------------------- Mamba2 SSM

std::optional<Match> MatMulRelu2Match(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kMul) || c.taken(anchor)) return std::nullopt;
  const ir::Node& mul = c.node(anchor);
  if (mul.src[0] != mul.src[1]) return std::nullopt;
  const NodeId relu = Made(c, mul.src[0]);
  if (!Is(c, relu, Op::kUnary) || c.node(relu).Params<ir::UnaryParams>().fn != ir::UnaryFn::kRelu) {
    return std::nullopt;
  }
  const TensorId u = c.node(relu).src[0];
  const NodeId mm = Made(c, u);
  if (!Is(c, mm, Op::kMatMul)) return std::nullopt;
  const ir::Node& prod = c.node(mm);
  const auto pp = prod.Params<ir::ProductParams>();
  if (pp.accumulate != ir::Accumulate::kDefault || pp.hint != ir::ProductHint::kNone ||
      pp.arithmetic != ir::ProductArithmetic::kImplementation) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({mm, relu, anchor})) return std::nullopt;
  const TensorId w = prod.src[0];
  const TensorId x = prod.src[1];
  const ir::TensorDesc& wd = c.tensor(w);
  const ir::TensorDesc& xd = c.tensor(x);
  const ir::TensorDesc& ud = c.tensor(u);
  const ir::TensorDesc& od = c.tensor(mul.out[0]);
  if (xd.format.encoding != Encoding::kF32 || ud.format.encoding != Encoding::kF32 ||
      od.format.encoding != Encoding::kF32 || !ir::IsContiguous(xd) || !ir::IsContiguous(ud) ||
      !ir::IsContiguous(od) || ud.shape().ne != od.shape().ne) {
    return std::nullopt;
  }
  if (!Unwritten(c, mm, anchor, w) || !Unwritten(c, mm, anchor, x)) return std::nullopt;
  const std::array<TensorId, 1> outs{mul.out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  const std::array<const ir::TensorDesc*, 2> s = {&wd, &xd};
  const std::array<const ir::TensorDesc*, 1> o = {&od};
  if (!Has(c, ir::Fused(FusedKind::kMatMulRelu2), s, o, {})) return std::nullopt;

  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(mm));
    const TensorId out =
        r.builder().Fused(FusedKind::kMatMulRelu2, std::array{r.Map(w), r.Map(x)})[0];
    r.Set(gr.node(anchor).out[0], out);
  };
  return b.Finish({{anchor, 0}}, std::move(emit), {w, x});
}

std::optional<Match> ClampedRelu2Match(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kMul) || c.taken(anchor)) return std::nullopt;
  const ir::Node& mul = c.node(anchor);
  if (mul.src[0] != mul.src[1]) return std::nullopt;
  const NodeId relu = Made(c, mul.src[0]);
  if (!Is(c, relu, Op::kUnary) || c.node(relu).Params<ir::UnaryParams>().fn != ir::UnaryFn::kRelu) {
    return std::nullopt;
  }
  const NodeId conv_f32 = Made(c, c.node(relu).src[0]);
  if (!Is(c, conv_f32, Op::kConvert) ||
      c.tensor(c.node(conv_f32).out[0]).format.encoding != Encoding::kF32) {
    return std::nullopt;
  }
  const NodeId conv_bf16 = Made(c, c.node(conv_f32).src[0]);
  if (!Is(c, conv_bf16, Op::kConvert) ||
      c.tensor(c.node(conv_bf16).out[0]).format.encoding != Encoding::kBF16) {
    return std::nullopt;
  }
  const NodeId sc_hi = Made(c, c.node(conv_bf16).src[0]);
  if (!Is(c, sc_hi, Op::kScale)) return std::nullopt;
  const auto p_hi = c.node(sc_hi).Params<ir::ScaleParams>();
  if (!std::isfinite(p_hi.scale) || p_hi.scale <= 0.0F || p_hi.bias != 0.0F) {
    return std::nullopt;
  }
  const NodeId tanh_id = Made(c, c.node(sc_hi).src[0]);
  if (!Is(c, tanh_id, Op::kUnary) ||
      c.node(tanh_id).Params<ir::UnaryParams>().fn != ir::UnaryFn::kTanh) {
    return std::nullopt;
  }
  const NodeId sc_lo = Made(c, c.node(tanh_id).src[0]);
  if (!Is(c, sc_lo, Op::kScale)) return std::nullopt;
  const auto p_lo = c.node(sc_lo).Params<ir::ScaleParams>();
  if (p_lo.bias != 0.0F || p_lo.scale != (1.0F / p_hi.scale)) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({sc_lo, tanh_id, sc_hi, conv_bf16, conv_f32, relu, anchor})) return std::nullopt;
  const TensorId x = c.node(sc_lo).src[0];
  const ir::TensorDesc& xd = c.tensor(x);
  const ir::TensorDesc& od = c.tensor(mul.out[0]);
  if (xd.format.encoding != Encoding::kF32 || od.format.encoding != Encoding::kF32 ||
      !ir::IsContiguous(xd) || !ir::IsContiguous(od) || xd.shape().ne != od.shape().ne) {
    return std::nullopt;
  }
  for (const NodeId mid : {sc_lo, tanh_id, sc_hi, conv_bf16, conv_f32, relu}) {
    const ir::TensorDesc& md = c.tensor(c.node(mid).out[0]);
    const Encoding want = mid == conv_bf16 ? Encoding::kBF16 : Encoding::kF32;
    if (md.format.encoding != want || !ir::IsContiguous(md) || md.shape().ne != od.shape().ne) {
      return std::nullopt;
    }
  }
  if (!Unwritten(c, sc_lo, anchor, x)) return std::nullopt;
  const std::array<TensorId, 1> outs{mul.out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  const ir::ClampedRelu2Params params{.clamp_scale = p_hi.scale};
  const std::array<const ir::TensorDesc*, 1> s = {&xd};
  const std::array<const ir::TensorDesc*, 1> o = {&od};
  if (!Has(c, ir::Fused(FusedKind::kClampedRelu2), s, o, ir::ToBytes(params))) return std::nullopt;

  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(anchor));
    const TensorId out =
        r.builder().Fused(FusedKind::kClampedRelu2, std::array{r.Map(x)}, params)[0];
    r.Set(gr.node(anchor).out[0], out);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

std::optional<Match> Relu2Match(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kMul) || c.taken(anchor)) return std::nullopt;
  const ir::Node& mul = c.node(anchor);
  if (mul.src[0] != mul.src[1]) return std::nullopt;
  const NodeId relu = Made(c, mul.src[0]);
  if (!Is(c, relu, Op::kUnary) || c.node(relu).Params<ir::UnaryParams>().fn != ir::UnaryFn::kRelu) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({relu, anchor})) return std::nullopt;
  const TensorId x = c.node(relu).src[0];
  const ir::TensorDesc& xd = c.tensor(x);
  const ir::TensorDesc& od = c.tensor(mul.out[0]);
  if (xd.format.encoding != Encoding::kF32 || od.format.encoding != Encoding::kF32 ||
      !ir::IsContiguous(xd) || !ir::IsContiguous(od) || xd.shape().ne != od.shape().ne) {
    return std::nullopt;
  }
  if (!Unwritten(c, Made(c, x), anchor, x)) return std::nullopt;
  const std::array<TensorId, 1> outs{mul.out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  const std::array<const ir::TensorDesc*, 1> s = {&xd};
  const std::array<const ir::TensorDesc*, 1> o = {&od};
  if (!Has(c, ir::Fused(FusedKind::kRelu2), s, o, {})) return std::nullopt;

  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(anchor));
    const TensorId out = r.builder().Fused(FusedKind::kRelu2, std::array{r.Map(x)})[0];
    r.Set(gr.node(anchor).out[0], out);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

std::optional<Match> DualGateProjTanhMixMatch(const MatchContext& c, NodeId anchor) {
  if (c.taken(anchor) || c.node(anchor).key != ir::Fused(FusedKind::kTanhGateMix)) {
    return std::nullopt;
  }
  const ir::Node& tn = c.node(anchor);
  if (tn.nsrc != 4) return std::nullopt;
  const TensorId x = tn.src[0];
  const TensorId m = tn.src[1];
  const TensorId forget_raw = tn.src[2];
  const TensorId gain_raw = tn.src[3];
  const NodeId f_id = Made(c, forget_raw);
  const NodeId g_id = Made(c, gain_raw);
  if (f_id == g_id || !Is(c, f_id, Op::kMatMul) || !Is(c, g_id, Op::kMatMul) || c.taken(f_id) ||
      c.taken(g_id)) {
    return std::nullopt;
  }
  if (Only(c, forget_raw) != anchor || Only(c, gain_raw) != anchor) return std::nullopt;
  const ir::Node& fn = c.node(f_id);
  const ir::Node& gn = c.node(g_id);
  const auto fp = fn.Params<ir::ProductParams>();
  const auto gp = gn.Params<ir::ProductParams>();
  const auto ok_params = [](const ir::ProductParams& p) {
    return (p.accumulate == ir::Accumulate::kDefault || p.accumulate == ir::Accumulate::kF32) &&
           p.hint == ir::ProductHint::kNone &&
           p.arithmetic == ir::ProductArithmetic::kImplementation && !p.reserved[0] &&
           !p.reserved[1];
  };
  if (!ok_params(fp) || !ok_params(gp) || fn.src[1] != gn.src[1]) return std::nullopt;
  const TensorId down = fn.src[1];
  const TensorId forget_w = fn.src[0];
  const TensorId gain_w = gn.src[0];
  if (!Unwritten(c, f_id, anchor, down) || !Unwritten(c, f_id, anchor, forget_w) ||
      !Unwritten(c, g_id, anchor, down) || !Unwritten(c, g_id, anchor, gain_w)) {
    return std::nullopt;
  }

  Building b(c);
  if (!b.Add({f_id, g_id, anchor})) return std::nullopt;
  const std::array<TensorId, 1> outs = {tn.out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  const std::array<TensorId, 5> s = {x, m, down, forget_w, gain_w};
  const auto sd = Descs(c, s);
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  if (!Has(c, ir::Fused(FusedKind::kDualGateProjTanhMix), sd, o, {})) return std::nullopt;

  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(anchor));
    const std::array<TensorId, 5> src = {r.Map(x), r.Map(m), r.Map(down), r.Map(forget_w),
                                         r.Map(gain_w)};
    r.Set(gr.node(anchor).out[0], r.builder().Fused(FusedKind::kDualGateProjTanhMix, src)[0]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

std::optional<Match> ShortConvAddMatch(const MatchContext& c, NodeId anchor) {
  if (c.taken(anchor) || c.node(anchor).key != ir::Fused(FusedKind::kShortConv)) {
    return std::nullopt;
  }
  const ir::Node& conv = c.node(anchor);
  const auto p = conv.Params<ir::ShortConvParams>();
  if (p.owners == 0 || p.owners > ir::kShortConvOwnersMax ||
      conv.nsrc != 5 + std::size_t{p.owners} || conv.src[4].valid()) {
    return std::nullopt;
  }
  const auto add_opt = Only(c, conv.out[0]);
  if (!add_opt || c.taken(*add_opt)) return std::nullopt;
  const NodeId add_id = *add_opt;
  if (!Is(c, add_id, Op::kAdd)) return std::nullopt;
  const ir::Node& add = c.node(add_id);
  if (add.nsrc != 2) return std::nullopt;
  const TensorId other = add.src[0] == conv.out[0] ? add.src[1] : add.src[0];
  if (!other.valid() || other == conv.out[0]) return std::nullopt;

  const ir::TensorDesc& out_d = c.tensor(conv.out[0]);
  const std::uint64_t width = out_d.ne(0);
  const std::uint64_t total = out_d.ne(1);
  if (out_d.ne(2) != 1 || out_d.ne(3) != 1) return std::nullopt;

  // Optionally unwrap Slot(r, slot) = Reshape(Cont(View(r, [W, 1, R]))) into a
  // direct strided 2D View(r, [W, R]) so C2..C4 also skip the Cont copy.
  NodeId unwrap_rs{};
  NodeId unwrap_ct{};
  NodeId unwrap_vw{};
  TensorId view_root{};
  ir::TensorDesc addend_desc = c.tensor(other);
  std::uint64_t relative_view_offset = 0;
  bool emit_strided_view = false;

  const NodeId rs = Made(c, other);
  if (Is(c, rs, Op::kReshape) && !c.taken(rs) && Only(c, other) == add_id) {
    const TensorId ct_out = c.node(rs).src[0];
    const NodeId ct = Made(c, ct_out);
    if (Is(c, ct, Op::kCont) && !c.taken(ct) && Only(c, ct_out) == rs) {
      const TensorId vw_out = c.node(ct).src[0];
      const NodeId vw = Made(c, vw_out);
      if (Is(c, vw, Op::kView)) {
        const ir::TensorDesc& vd = c.tensor(vw_out);
        const TensorId candidate_root = c.node(vw).src[0];
        const ir::TensorDesc& root_desc = c.tensor(candidate_root);
        const std::uint64_t root_base = root_desc.is_view() ? root_desc.view_offset : 0;
        if (vd.format.encoding == Encoding::kF32 && vd.format.layout == format::Layout::kDense &&
            vd.ne(0) == width && vd.ne(1) == 1 && vd.ne(2) == total && vd.ne(3) == 1 &&
            vd.nb[0] == sizeof(float) && vd.nb[2] >= width * sizeof(float) &&
            (vd.nb[2] % sizeof(float)) == 0 && vd.view_offset >= root_base &&
            Unwritten(c, ct, add_id, candidate_root)) {
          unwrap_rs = rs;
          unwrap_ct = ct;
          if (!c.taken(vw) && Only(c, vw_out) == ct) unwrap_vw = vw;
          view_root = candidate_root;
          addend_desc = vd;
          addend_desc.format.shape = out_d.format.shape;
          addend_desc.nb = {vd.nb[0], vd.nb[2], vd.nb[2] * total, vd.nb[2] * total};
          relative_view_offset = vd.view_offset - root_base;
          emit_strided_view = true;
        }
      }
    }
  }

  if (addend_desc.format.encoding != Encoding::kF32 ||
      addend_desc.format.layout != format::Layout::kDense ||
      addend_desc.format.shape.ne != out_d.format.shape.ne || addend_desc.nb[0] != sizeof(float) ||
      addend_desc.nb[1] < width * sizeof(float) || (addend_desc.nb[1] % sizeof(float)) != 0) {
    return std::nullopt;
  }

  Building b(c);
  if (!b.Add({anchor, add_id})) return std::nullopt;
  if (unwrap_rs.valid() && !b.Add({unwrap_rs, unwrap_ct})) return std::nullopt;
  if (unwrap_vw.valid() && !b.Add(unwrap_vw)) return std::nullopt;
  for (std::size_t i = 0; i < 4; ++i) {
    if (conv.src[i].valid() && !Unwritten(c, anchor, add_id, conv.src[i])) return std::nullopt;
  }
  for (std::uint8_t o = 0; o < p.owners; ++o) {
    if (!Undisturbed(c, b, anchor, add_id, c.graph().root(conv.src[5 + o]))) return std::nullopt;
  }
  const std::array<TensorId, 1> outs = {add.out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  std::vector<const ir::TensorDesc*> sd(conv.nsrc, nullptr);
  for (std::size_t i = 0; i < conv.nsrc; ++i) {
    if (i == 4) {
      sd[i] = &addend_desc;
    } else if (conv.src[i].valid()) {
      sd[i] = &c.tensor(conv.src[i]);
    }
  }
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(outs[0])};
  if (!Has(c, ir::Fused(FusedKind::kShortConv), sd, o, conv.params)) return std::nullopt;

  const auto view_shape = addend_desc.format.shape;
  const auto view_nb = addend_desc.nb;
  const std::uint64_t view_offset = relative_view_offset;
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    const ir::Node& orig_conv = gr.node(anchor);
    ContextOf(r, gr.node(add_id));
    TensorId addend_id{};
    if (emit_strided_view) {
      addend_id = r.builder().View(r.Map(view_root), view_shape, view_nb, view_offset);
    } else {
      addend_id = r.Map(other);
    }
    std::vector<TensorId> srcs(orig_conv.nsrc);
    for (std::size_t i = 0; i < orig_conv.nsrc; ++i) {
      if (i == 4) {
        srcs[i] = addend_id;
      } else if (orig_conv.src[i].valid()) {
        srcs[i] = r.Map(orig_conv.src[i]);
      }
    }
    r.Set(gr.node(add_id).out[0], r.builder().Fused(FusedKind::kShortConv, srcs,
                                                    orig_conv.Params<ir::ShortConvParams>())[0]);
  };
  return b.Finish({{add_id, 0}}, std::move(emit));
}

std::optional<Match> SsmGateNormMatch(const MatchContext& c, NodeId anchor) {
  if (!Is(c, anchor, Op::kRmsNorm) || c.taken(anchor)) return std::nullopt;
  const ir::Node& norm = c.node(anchor);
  const float eps = norm.Params<ir::NormParams>().eps;
  const auto only = [&](TensorId t) -> NodeId {
    const auto r = Only(c, t);
    return r ? *r : NodeId{};
  };

  Building b(c);
  if (!b.Add(anchor)) return std::nullopt;

  const ir::TensorDesc& in_d = c.tensor(norm.src[0]);
  if (in_d.format.encoding != Encoding::kF32 || in_d.ne(3) != 1) return std::nullopt;

  std::uint64_t groups = 1;
  std::uint64_t dim = in_d.ne(0);
  std::uint64_t rows = in_d.ne(1);
  TensorId gated = norm.src[0];
  TensorId normed = norm.out[0];

  if (in_d.ne(2) > 1 ||
      (in_d.ne(2) == 1 && Is(c, Made(c, norm.src[0]), Op::kReshape) &&
       c.tensor(c.node(Made(c, norm.src[0])).src[0]).ne(0) == in_d.ne(0) * in_d.ne(1) &&
       in_d.ne(1) > 1)) {
    // Grouped: Reshape([group_size, groups, rows]) -> RmsNorm -> Reshape([d_inner, rows]).
    const NodeId in_r = Made(c, norm.src[0]);
    const NodeId out_r = only(norm.out[0]);
    if (!Is(c, in_r, Op::kReshape) || !Is(c, out_r, Op::kReshape) || only(norm.src[0]) != anchor ||
        !b.Add({in_r, out_r})) {
      return std::nullopt;
    }
    groups = in_d.ne(1);
    dim = in_d.ne(0) * groups;
    rows = in_d.ne(2);
    gated = c.node(in_r).src[0];
    normed = c.node(out_r).out[0];
    if (c.tensor(gated).shape().ne != ir::ShapeOf({dim, rows}).ne ||
        c.tensor(normed).shape().ne != ir::ShapeOf({dim, rows}).ne) {
      return std::nullopt;
    }
  } else if (in_d.ne(2) != 1) {
    return std::nullopt;
  }

  const NodeId mul_w = only(normed);
  if (!Is(c, mul_w, Op::kMul) || c.node(mul_w).src[0] != normed || !b.Add(mul_w)) {
    return std::nullopt;
  }
  const TensorId norm_w = c.node(mul_w).src[1];
  if (!norm_w.valid() || c.tensor(norm_w).shape().ne != ir::ShapeOf({dim}).ne ||
      c.tensor(norm_w).format.encoding != Encoding::kF32) {
    return std::nullopt;
  }

  const NodeId mul_g = Made(c, gated);
  if (!Is(c, mul_g, Op::kMul) || only(gated) != (groups > 1 ? Made(c, norm.src[0]) : anchor) ||
      !b.Add(mul_g)) {
    return std::nullopt;
  }
  const TensorId y = c.node(mul_g).src[0];
  const TensorId gate_z = c.node(mul_g).src[1];
  const NodeId silu = Made(c, gate_z);
  if (!IsUnary(c, silu, ir::UnaryFn::kSilu) || only(gate_z) != mul_g || !b.Add(silu)) {
    return std::nullopt;
  }
  TensorId z = c.node(silu).src[0];
  const NodeId cont_z = Made(c, z);
  if (Is(c, cont_z, Op::kCont) && only(z) == silu && b.Add(cont_z)) {
    z = c.node(cont_z).src[0];
  }

  const ir::TensorDesc& yd = c.tensor(y);
  const ir::TensorDesc& zd = c.tensor(z);
  if (yd.format.encoding != Encoding::kF32 || zd.format.encoding != Encoding::kF32 ||
      yd.shape().ne != ir::ShapeOf({dim, rows}).ne ||
      zd.shape().ne != ir::ShapeOf({dim, rows}).ne || !ir::IsContiguous(yd) || zd.nb[0] != 4 ||
      zd.nb[1] < dim * 4 || zd.nb[1] % 4 != 0) {
    return std::nullopt;
  }
  if (!Unwritten(c, Made(c, y), mul_w, y) || !Unwritten(c, Made(c, z), mul_w, z) ||
      !Unwritten(c, Made(c, norm_w), mul_w, norm_w)) {
    return std::nullopt;
  }
  const std::array<TensorId, 1> outs{c.node(mul_w).out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  const ir::SsmGateNormParams params{.eps = eps, .groups = static_cast<std::uint32_t>(groups)};
  const std::array<const ir::TensorDesc*, 3> s = {&yd, &zd, &c.tensor(norm_w)};
  const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(c.node(mul_w).out[0])};
  if (!Has(c, ir::Fused(FusedKind::kSsmGateNorm), s, o, ir::ToBytes(params))) {
    return std::nullopt;
  }

  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(mul_w));
    const TensorId out = r.builder().Fused(
        FusedKind::kSsmGateNorm, std::array{r.Map(y), r.Map(z), r.Map(norm_w)}, params)[0];
    r.Set(gr.node(mul_w).out[0], out);
  };
  return b.Finish({{mul_w, 0}}, std::move(emit));
}

// ssm_gate_norm_bf16_out (round 3): a kSsmGateNorm whose F32 output feeds only
// a MatMul (through optional Reshapes) whose incumbent already rounds its input
// to BF16 RNE writes BF16 directly, eliminating the standalone F32->BF16
// ConvertInputKernel and halving epilogue write traffic (bit-identical: both
// round F32 -> BF16 RNE).
std::optional<Match> SsmGateNormBf16OutMatch(const MatchContext& c, NodeId anchor) {
  if (!anchor.valid() || c.node(anchor).key != ir::Fused(FusedKind::kSsmGateNorm) ||
      c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& gn = c.node(anchor);
  if (gn.nsrc != 3 || gn.nout != 1 || c.external(gn.out[0])) return std::nullopt;
  const ir::TensorDesc& out0 = c.tensor(gn.out[0]);
  if (out0.format.encoding != Encoding::kF32 || !ir::IsContiguous(out0)) return std::nullopt;

  std::vector<NodeId> reshapes;
  TensorId cur = gn.out[0];
  NodeId mm_id{};
  for (int depth = 0; depth < 4; ++depth) {
    const auto reader = Only(c, cur);
    if (!reader || c.taken(*reader)) return std::nullopt;
    const ir::Node& rn = c.node(*reader);
    if (rn.key == Prim(Op::kReshape) && rn.nsrc == 1 && rn.src[0] == cur &&
        !c.external(rn.out[0])) {
      reshapes.push_back(*reader);
      cur = rn.out[0];
      continue;
    }
    if (rn.key == Prim(Op::kMatMul) && rn.nsrc == 2 && rn.src[1] == cur && Weight(c, rn.src[0])) {
      mm_id = *reader;
      break;
    }
    return std::nullopt;
  }
  if (!mm_id.valid()) return std::nullopt;
  const ir::Node& mm = c.node(mm_id);
  if (c.view().IncumbentArithmetic(c.graph(), mm) != ir::ProductArithmetic::kBf16F32) {
    return std::nullopt;
  }

  ir::TensorDesc out0_bf16 = out0;
  out0_bf16.format.encoding = Encoding::kBF16;
  out0_bf16.nb = ir::NaturalStrides(out0_bf16.format);
  {
    const std::array<const ir::TensorDesc*, 1> od = {&out0_bf16};
    if (!Has(c, gn.key, Descs(c, gn.sources()), od, gn.params)) return std::nullopt;
  }

  ir::TensorDesc mm_in_bf16 = c.tensor(cur);
  mm_in_bf16.format.encoding = Encoding::kBF16;
  mm_in_bf16.nb = ir::NaturalStrides(mm_in_bf16.format);
  mm_in_bf16.view_of = {};
  mm_in_bf16.view_offset = 0;
  auto mm_params = mm.Params<ir::ProductParams>();
  mm_params.arithmetic = ir::ProductArithmetic::kBf16F32;
  {
    const std::array<const ir::TensorDesc*, 2> s = {&c.tensor(mm.src[0]), &mm_in_bf16};
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(mm.out[0])};
    if (!Has(c, Prim(Op::kMatMul), s, o, ir::ToBytes(mm_params))) return std::nullopt;
  }

  Building b(c);
  if (!b.Add(anchor)) return std::nullopt;
  for (const NodeId r : reshapes) {
    if (!b.Add(r)) return std::nullopt;
  }
  if (!b.Add(mm_id)) return std::nullopt;
  const std::array<TensorId, 1> outs = {mm.out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  std::vector<std::pair<NodeId, int>> places;
  places.emplace_back(anchor, 0);
  for (std::size_t i = 0; i < reshapes.size(); ++i) {
    places.emplace_back(reshapes[i], static_cast<int>(i + 1));
  }
  places.emplace_back(mm_id, static_cast<int>(reshapes.size() + 1));

  auto emit = [anchor, out0_bf16, reshapes = std::move(reshapes), mm_id, mm_params](
                  RewriteContext& r, int id) {
    const ir::Graph& gr = r.original();
    ir::Builder& bl = r.builder();
    if (id == 0) {
      const ir::Node& q = gr.node(anchor);
      ContextOf(r, q);
      const std::array<TensorId, 3> src = {r.Map(q.src[0]), r.Map(q.src[1]), r.Map(q.src[2])};
      const std::array<ir::TensorDesc, 1> req = {out0_bf16};
      r.Set(q.out[0], bl.Emit(q.key, q.params, src, req)[0]);
      return;
    }
    if (static_cast<std::size_t>(id) <= reshapes.size()) {
      const ir::Node& q = gr.node(reshapes.at(static_cast<std::size_t>(id - 1)));
      ContextOf(r, q);
      r.Set(q.out[0], bl.Reshape(r.Map(q.src[0]), gr.tensor(q.out[0]).shape()));
      return;
    }
    const ir::Node& q = gr.node(mm_id);
    ContextOf(r, q);
    const std::array<TensorId, 2> src = {r.Map(q.src[0]), r.Map(q.src[1])};
    const std::array<ir::TensorDesc, 1> req = {gr.tensor(q.out[0])};
    r.Set(q.out[0], bl.Emit(q.key, ir::ToBytes(mm_params), src, req)[0]);
  };
  return b.Finish(places, std::move(emit), {}, /*allow_bf16_seal=*/true, /*in_place=*/true);
}

namespace {

// Parses one Mamba2 segment anchored on its kSsmScan node (components/mamba2.cc).
struct Mamba2Segment {
  NodeId scan{};
  NodeId c_cont{}, b_cont{}, x_cont{};
  NodeId c_view{}, b_view{}, x_view{};
  NodeId silu{}, conv_add{}, conv_bias_r{}, ssm_conv{};
  NodeId concat{}, hist_r{}, cols_cont{}, xbc_tr{};
  NodeId hist_tail{}, hist_tail_cont{}, hist_kept{}, hist_store{};
  NodeId state_r{}, state_widen{}, rec_r{}, rec_store{};
  NodeId d_r{}, mul_d{}, add_skip{};
  TensorId xbc_seg{}, hist_state{}, conv_w{}, conv_bias{};
  TensorId gate_seg{}, dt_seg{}, rec_state{}, d_w{}, idx{};
  std::uint64_t heads = 0, head_dim = 0, state_size = 0, groups = 0, conv = 0, rows = 0;
};

std::optional<Mamba2Segment> ParseMamba2Segment(const MatchContext& c, NodeId scan, Building& b) {
  if (!scan.valid() || c.node(scan).key != ir::Fused(FusedKind::kSsmScan) || c.taken(scan)) {
    return std::nullopt;
  }
  const auto only = [&](TensorId t) -> NodeId {
    const auto r = Only(c, t);
    return r ? *r : NodeId{};
  };
  const ir::Node& sn = c.node(scan);
  if (sn.nsrc != 6 || sn.nout != 2) return std::nullopt;
  Mamba2Segment m{};
  m.scan = scan;
  m.c_cont = Made(c, sn.src[0]);
  m.b_cont = Made(c, sn.src[1]);
  m.x_cont = Made(c, sn.src[2]);
  if (!Is(c, m.c_cont, Op::kCont) || !Is(c, m.b_cont, Op::kCont) || !Is(c, m.x_cont, Op::kCont) ||
      only(sn.src[0]) != scan || only(sn.src[1]) != scan || only(sn.src[2]) != scan) {
    return std::nullopt;
  }
  m.c_view = Made(c, c.node(m.c_cont).src[0]);
  m.b_view = Made(c, c.node(m.b_cont).src[0]);
  m.x_view = Made(c, c.node(m.x_cont).src[0]);
  if (!Is(c, m.c_view, Op::kView) || !Is(c, m.b_view, Op::kView) || !Is(c, m.x_view, Op::kView) ||
      only(c.node(m.c_view).out[0]) != m.c_cont || only(c.node(m.b_view).out[0]) != m.b_cont) {
    return std::nullopt;
  }
  const TensorId conv_out = c.node(m.x_view).src[0];
  if (c.node(m.b_view).src[0] != conv_out || c.node(m.c_view).src[0] != conv_out) {
    return std::nullopt;
  }
  m.silu = Made(c, conv_out);
  if (!IsUnary(c, m.silu, ir::UnaryFn::kSilu) || c.readers(conv_out).size() != 3) {
    return std::nullopt;
  }
  const TensorId xd_t = c.node(m.x_view).out[0];
  const TensorId bd_t = c.node(m.b_view).out[0];
  const TensorId cd_t = c.node(m.c_view).out[0];
  const ir::TensorDesc& xd = c.tensor(xd_t);
  const ir::TensorDesc& bd = c.tensor(bd_t);
  const ir::TensorDesc& cd = c.tensor(cd_t);
  m.head_dim = xd.ne(0);
  m.heads = xd.ne(1);
  m.rows = xd.ne(2);
  m.state_size = bd.ne(0);
  m.groups = bd.ne(1);
  const std::uint64_t d_inner = m.heads * m.head_dim;
  const std::uint64_t conv_ch = d_inner + (2 * m.groups * m.state_size);
  constexpr std::uint64_t el = 4;
  if (m.head_dim == 0 || m.heads == 0 || m.rows == 0 || m.state_size == 0 || m.groups == 0 ||
      m.heads % m.groups != 0 || xd.ne(3) != 1 || bd.ne(2) != m.rows || bd.ne(3) != 1 ||
      cd.shape().ne != bd.shape().ne || xd.view_offset != 0 || bd.view_offset != d_inner * el ||
      cd.view_offset != (d_inner + (m.groups * m.state_size)) * el ||
      xd.nb !=
          std::array<std::uint64_t, 4>{el, m.head_dim * el, conv_ch * el, conv_ch * m.rows * el} ||
      bd.nb != std::array<std::uint64_t, 4>{el, m.state_size * el, conv_ch * el,
                                            conv_ch * m.rows * el} ||
      cd.nb != bd.nb) {
    return std::nullopt;
  }
  // Conv + optional bias.
  const TensorId silu_in = c.node(m.silu).src[0];
  const NodeId raw_prod = Made(c, silu_in);
  if (Is(c, raw_prod, Op::kAdd)) {
    if (only(silu_in) != m.silu) return std::nullopt;
    m.conv_add = raw_prod;
    m.ssm_conv = Made(c, c.node(raw_prod).src[0]);
    m.conv_bias_r = Made(c, c.node(raw_prod).src[1]);
    if (!Is(c, m.ssm_conv, Op::kSsmConv) || !Is(c, m.conv_bias_r, Op::kReshape) ||
        only(c.node(m.ssm_conv).out[0]) != m.conv_add ||
        only(c.node(m.conv_bias_r).out[0]) != m.conv_add ||
        c.tensor(c.node(m.conv_bias_r).out[0]).shape().ne != ir::ShapeOf({conv_ch, 1, 1, 1}).ne) {
      return std::nullopt;
    }
    m.conv_bias = c.node(m.conv_bias_r).src[0];
    if (c.tensor(m.conv_bias).shape().ne != ir::ShapeOf({conv_ch}).ne) return std::nullopt;
  } else if (Is(c, raw_prod, Op::kSsmConv)) {
    if (only(silu_in) != m.silu) return std::nullopt;
    m.ssm_conv = raw_prod;
  } else {
    return std::nullopt;
  }
  m.conv_w = c.node(m.ssm_conv).src[1];
  m.conv = c.tensor(m.conv_w).ne(0);
  if (m.conv != 4 || c.tensor(m.conv_w).shape().ne != ir::ShapeOf({4, conv_ch}).ne) {
    return std::nullopt;
  }
  const std::uint64_t hist = m.conv - 1;
  const TensorId inp = c.node(m.ssm_conv).src[0];
  m.concat = Made(c, inp);
  if (!Is(c, m.concat, Op::kConcat) || c.node(m.concat).Params<ir::ConcatParams>().dim != 0) {
    return std::nullopt;
  }
  m.hist_r = Made(c, c.node(m.concat).src[0]);
  m.cols_cont = Made(c, c.node(m.concat).src[1]);
  if (!Is(c, m.hist_r, Op::kReshape) || !Is(c, m.cols_cont, Op::kCont) ||
      only(c.node(m.hist_r).out[0]) != m.concat || only(c.node(m.cols_cont).out[0]) != m.concat) {
    return std::nullopt;
  }
  m.hist_state = c.node(m.hist_r).src[0];
  if (c.producer(m.hist_state).key != Prim(Op::kState)) return std::nullopt;
  m.xbc_tr = Made(c, c.node(m.cols_cont).src[0]);
  if (!Is(c, m.xbc_tr, Op::kPermute) ||
      c.node(m.xbc_tr).Params<ir::PermuteParams>().axes !=
          std::array<std::uint8_t, 4>{1, 0, 2, 3} ||
      only(c.node(m.xbc_tr).out[0]) != m.cols_cont) {
    return std::nullopt;
  }
  m.xbc_seg = c.node(m.xbc_tr).src[0];
  if (c.tensor(m.xbc_seg).ne(0) != conv_ch || c.tensor(m.xbc_seg).ne(1) != m.rows ||
      c.tensor(m.xbc_seg).ne(2) != 1 || c.tensor(m.xbc_seg).ne(3) != 1) {
    return std::nullopt;
  }
  // History CacheStore chain reading inp.
  if (c.readers(inp).size() != 2) return std::nullopt;
  for (const NodeId r : c.readers(inp)) {
    if (r == m.ssm_conv) continue;
    m.hist_tail = r;
  }
  if (!Is(c, m.hist_tail, Op::kView)) return std::nullopt;
  const ir::TensorDesc& td = c.tensor(c.node(m.hist_tail).out[0]);
  const ir::TensorDesc& id_d = c.tensor(inp);
  if (td.shape().ne != ir::ShapeOf({hist, conv_ch, 1}).ne ||
      td.view_offset != (id_d.ne(0) - hist) * id_d.nb[0]) {
    return std::nullopt;
  }
  m.hist_tail_cont = only(c.node(m.hist_tail).out[0]);
  m.hist_kept =
      Is(c, m.hist_tail_cont, Op::kCont) ? only(c.node(m.hist_tail_cont).out[0]) : NodeId{};
  m.hist_store = Is(c, m.hist_kept, Op::kReshape) ? only(c.node(m.hist_kept).out[0]) : NodeId{};
  if (!Is(c, m.hist_store, Op::kCacheStore) || c.node(m.hist_store).src[0] != m.hist_state ||
      c.node(m.hist_store).src[1] != c.node(m.hist_kept).out[0]) {
    return std::nullopt;
  }
  m.idx = c.node(m.hist_store).src[2];
  // Recurrent state reshape + optional widening conversion (F16/Q16_0 -> F32) + CacheStore.
  const NodeId state_src = Made(c, sn.src[5]);
  if (Is(c, state_src, Op::kConvert) && only(sn.src[5]) == scan) {
    m.state_widen = state_src;
    const TensorId shaped = c.node(m.state_widen).src[0];
    m.state_r = Made(c, shaped);
    if (!Is(c, m.state_r, Op::kReshape) || only(shaped) != m.state_widen) return std::nullopt;
  } else {
    m.state_r = state_src;
    if (!Is(c, m.state_r, Op::kReshape) || only(sn.src[5]) != scan) return std::nullopt;
  }
  m.rec_state = c.node(m.state_r).src[0];
  const Encoding state_enc = c.tensor(m.rec_state).format.encoding;
  const bool widened_ok = m.state_widen.valid()
                              ? (state_enc == Encoding::kF16 || state_enc == Encoding::kQ16_0)
                              : (state_enc == Encoding::kF32);
  if (c.producer(m.rec_state).key != Prim(Op::kState) || !widened_ok) return std::nullopt;
  m.rec_r = only(sn.out[1]);
  m.rec_store = Is(c, m.rec_r, Op::kReshape) ? only(c.node(m.rec_r).out[0]) : NodeId{};
  if (!Is(c, m.rec_store, Op::kCacheStore) || c.node(m.rec_store).src[0] != m.rec_state ||
      c.node(m.rec_store).src[1] != c.node(m.rec_r).out[0] || c.node(m.rec_store).src[2] != m.idx) {
    return std::nullopt;
  }
  // Skip connection: Add(scan.out[0], Mul(x_view, Reshape(d_w))).
  m.add_skip = only(sn.out[0]);
  if (!Is(c, m.add_skip, Op::kAdd) || c.node(m.add_skip).src[0] != sn.out[0]) {
    return std::nullopt;
  }
  m.mul_d = Made(c, c.node(m.add_skip).src[1]);
  if (!Is(c, m.mul_d, Op::kMul) || only(c.node(m.mul_d).out[0]) != m.add_skip ||
      c.node(m.mul_d).src[0] != xd_t || c.readers(xd_t).size() != 2) {
    return std::nullopt;
  }
  m.d_r = Made(c, c.node(m.mul_d).src[1]);
  if (!Is(c, m.d_r, Op::kReshape) || only(c.node(m.d_r).out[0]) != m.mul_d ||
      c.tensor(c.node(m.d_r).out[0]).shape().ne != ir::ShapeOf({1, m.heads, 1, 1}).ne) {
    return std::nullopt;
  }
  m.d_w = c.node(m.d_r).src[0];
  if (c.tensor(m.d_w).shape().ne != ir::ShapeOf({m.heads}).ne) return std::nullopt;
  m.gate_seg = sn.src[3];
  m.dt_seg = sn.src[4];

  if (!b.Add({m.xbc_tr,    m.cols_cont,  m.hist_r,   m.concat, m.hist_tail, m.hist_tail_cont,
              m.hist_kept, m.hist_store, m.ssm_conv, m.silu,   m.x_view,    m.b_view,
              m.c_view,    m.x_cont,     m.b_cont,   m.c_cont, m.state_r,   m.scan,
              m.rec_r,     m.rec_store,  m.d_r,      m.mul_d,  m.add_skip})) {
    return std::nullopt;
  }
  if (m.state_widen.valid() && !b.Add(m.state_widen)) {
    return std::nullopt;
  }
  if (m.conv_add.valid() && !b.Add({m.conv_bias_r, m.conv_add})) {
    return std::nullopt;
  }
  return m;
}

// Parses the Mamba2 dt-gate chain (components/mamba2.cc):
//   dt_add   = Add(dt_raw [H, T, 1], dt_bias [H])
//   dt_sp    = Unary(dt_add, kSoftplus)
//   dt_cl    = optional Clamp(dt_sp, dt_min, dt_max)
//   dt_root  = Reshape(dt_cl_or_sp, [1, H, T, 1])
//   a_head_r = Reshape(a_head [H], [1, H, 1, 1])
//   gate_root = Mul(dt_root, a_head_r)
struct Mamba2DtGate {
  NodeId add{}, softplus{}, clamp{}, dt_reshape{}, a_reshape{}, mul_gate{};
  TensorId dt_raw{}, dt_bias{}, a_head{};
  bool has_clamp = false;
  float dt_min = 0.0f;
  float dt_max = 0.0f;
};

std::optional<Mamba2DtGate> ParseMamba2DtGate(const MatchContext& c, TensorId gate_root,
                                              TensorId dt_root, std::uint64_t heads,
                                              std::uint64_t rows, std::size_t expected_gate_readers,
                                              std::size_t expected_dt_readers) {
  if (c.kept(gate_root) || c.kept(dt_root) ||
      c.readers(gate_root).size() != expected_gate_readers ||
      c.readers(dt_root).size() != expected_dt_readers) {
    return std::nullopt;
  }
  const auto only = [&](TensorId t) -> NodeId {
    const auto r = Only(c, t);
    return r ? *r : NodeId{};
  };
  Mamba2DtGate g{};
  g.mul_gate = Made(c, gate_root);
  if (!Is(c, g.mul_gate, Op::kMul) || c.taken(g.mul_gate)) return std::nullopt;
  TensorId a_r_t{};
  if (c.node(g.mul_gate).src[0] == dt_root) {
    a_r_t = c.node(g.mul_gate).src[1];
  } else if (c.node(g.mul_gate).src[1] == dt_root) {
    a_r_t = c.node(g.mul_gate).src[0];
  } else {
    return std::nullopt;
  }
  g.a_reshape = Made(c, a_r_t);
  if (!Is(c, g.a_reshape, Op::kReshape) || c.taken(g.a_reshape) || only(a_r_t) != g.mul_gate ||
      c.tensor(a_r_t).shape().ne != ir::ShapeOf({1, heads, 1, 1}).ne) {
    return std::nullopt;
  }
  g.a_head = c.node(g.a_reshape).src[0];
  if (c.tensor(g.a_head).format.encoding != Encoding::kF32 ||
      c.tensor(g.a_head).shape().ne != ir::ShapeOf({heads}).ne) {
    return std::nullopt;
  }
  g.dt_reshape = Made(c, dt_root);
  if (!Is(c, g.dt_reshape, Op::kReshape) || c.taken(g.dt_reshape)) return std::nullopt;
  const TensorId dt_pre = c.node(g.dt_reshape).src[0];
  if (only(dt_pre) != g.dt_reshape) return std::nullopt;

  NodeId cur = Made(c, dt_pre);
  if (Is(c, cur, Op::kClamp) && !c.taken(cur)) {
    g.clamp = cur;
    const auto cp = c.node(g.clamp).Params<ir::ClampParams>();
    g.has_clamp = true;
    g.dt_min = cp.min;
    g.dt_max = cp.max;
    const TensorId sp_t = c.node(g.clamp).src[0];
    if (only(sp_t) != g.clamp) return std::nullopt;
    cur = Made(c, sp_t);
  }
  g.softplus = cur;
  if (!IsUnary(c, g.softplus, ir::UnaryFn::kSoftplus) || c.taken(g.softplus)) return std::nullopt;
  const TensorId add_t = c.node(g.softplus).src[0];
  if (only(add_t) != g.softplus) return std::nullopt;

  g.add = Made(c, add_t);
  if (!Is(c, g.add, Op::kAdd) || c.taken(g.add)) return std::nullopt;
  const TensorId s0 = c.node(g.add).src[0];
  const TensorId s1 = c.node(g.add).src[1];
  const auto is_raw = [&](TensorId t) {
    const ir::TensorDesc& td = c.tensor(t);
    return td.format.encoding == Encoding::kF32 && td.ne(0) == heads && td.ne(1) == rows &&
           td.ne(2) == 1 && td.ne(3) == 1 && td.nb[0] == 4 && td.nb[1] >= heads * 4 &&
           td.nb[1] % 4 == 0;
  };
  const auto is_bias = [&](TensorId t) {
    const ir::TensorDesc& td = c.tensor(t);
    return td.format.encoding == Encoding::kF32 && td.shape().ne == ir::ShapeOf({heads}).ne;
  };
  if (is_raw(s0) && is_bias(s1)) {
    g.dt_raw = s0;
    g.dt_bias = s1;
  } else if (is_raw(s1) && is_bias(s0)) {
    g.dt_raw = s1;
    g.dt_bias = s0;
  } else {
    return std::nullopt;
  }
  return g;
}

}  // namespace

std::optional<Match> SsmChunkMatch(const MatchContext& c, NodeId anchor) {
  Building b(c);
  auto seg = ParseMamba2Segment(c, anchor, b);
  if (!seg) return std::nullopt;
  const Mamba2Segment& m = *seg;
  if (m.rows < 64 || m.state_size != 128 || m.head_dim % 64 != 0) return std::nullopt;
  if (!c.readers(c.node(m.hist_store).out[0]).empty() ||
      !c.readers(c.node(m.rec_store).out[0]).empty()) {
    return std::nullopt;
  }
  if (!Undisturbed(c, b, m.concat, m.add_skip, c.graph().root(m.hist_state)) ||
      !Undisturbed(c, b, m.scan, m.add_skip, c.graph().root(m.rec_state)) ||
      !Unwritten(c, Made(c, m.xbc_seg), m.add_skip, m.xbc_seg)) {
    return std::nullopt;
  }

  auto dt_gate = ParseMamba2DtGate(c, m.gate_seg, m.dt_seg, m.heads, m.rows, 1, 2);
  if (dt_gate && (!Unwritten(c, Made(c, dt_gate->dt_raw), m.add_skip, dt_gate->dt_raw) ||
                  !Unwritten(c, Made(c, dt_gate->dt_bias), m.add_skip, dt_gate->dt_bias) ||
                  !Unwritten(c, Made(c, dt_gate->a_head), m.add_skip, dt_gate->a_head))) {
    dt_gate.reset();
  }

  const ir::TensorDesc& state_in_d = c.tensor(c.node(m.state_r).out[0]);
  const ir::TensorDesc state_out_d =
      DenseDesc(Encoding::kF32, {m.state_size, m.head_dim, m.heads, 1});
  const auto check_cap = [&](const ir::SsmChunkParams& p, TensorId s3, TensorId s4,
                             TensorId a_head) {
    std::array<const ir::TensorDesc*, 9> s = {
        &c.tensor(m.xbc_seg),
        &c.tensor(m.hist_state),
        &c.tensor(m.conv_w),
        &c.tensor(s3),
        &c.tensor(s4),
        &state_in_d,
        &c.tensor(m.d_w),
        m.conv_bias.valid() ? &c.tensor(m.conv_bias) : nullptr,
        a_head.valid() ? &c.tensor(a_head) : nullptr};
    const std::array<const ir::TensorDesc*, 2> o = {&c.tensor(c.node(m.add_skip).out[0]),
                                                    &state_out_d};
    const std::size_t nsrc = p.fused_dt ? 9 : (m.conv_bias.valid() ? 8 : 7);
    return Has(c, ir::Fused(FusedKind::kSsmChunk), std::span(s).first(nsrc), o, ir::ToBytes(p));
  };

  ir::SsmChunkParams params{
      .heads = static_cast<std::uint32_t>(m.heads),
      .head_dim = static_cast<std::uint32_t>(m.head_dim),
      .state_size = static_cast<std::uint32_t>(m.state_size),
      .groups = static_cast<std::uint32_t>(m.groups),
      .conv = static_cast<std::uint32_t>(m.conv),
      .has_bias = m.conv_bias.valid(),
  };
  bool use_fused_dt = false;
  if (dt_gate) {
    ir::SsmChunkParams fp = params;
    fp.fused_dt = true;
    fp.has_dt_clamp = dt_gate->has_clamp;
    fp.dt_min = dt_gate->dt_min;
    fp.dt_max = dt_gate->dt_max;
    if (check_cap(fp, dt_gate->dt_raw, dt_gate->dt_bias, dt_gate->a_head)) {
      if (b.Add({dt_gate->add, dt_gate->softplus, dt_gate->dt_reshape, dt_gate->a_reshape,
                 dt_gate->mul_gate}) &&
          (!dt_gate->clamp.valid() || b.Add(dt_gate->clamp))) {
        params = fp;
        use_fused_dt = true;
      } else {
        return std::nullopt;
      }
    }
  }
  if (!use_fused_dt && !check_cap(params, m.gate_seg, m.dt_seg, TensorId{})) {
    return std::nullopt;
  }

  const std::array<TensorId, 3> outs{c.node(m.add_skip).out[0], c.node(m.hist_store).out[0],
                                     c.node(m.rec_store).out[0]};
  if (!b.Closed(outs)) return std::nullopt;

  const TensorId src3 = use_fused_dt ? dt_gate->dt_raw : m.gate_seg;
  const TensorId src4 = use_fused_dt ? dt_gate->dt_bias : m.dt_seg;
  const TensorId a_head = use_fused_dt ? dt_gate->a_head : TensorId{};

  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(m.add_skip));
    ir::Builder& bb = r.builder();
    const TensorId xbc_m = r.Map(m.xbc_seg);
    const TensorId hist_m = r.Map(m.hist_state);
    const TensorId rec_m = r.Map(m.rec_state);
    const TensorId idx_m = r.Map(m.idx);
    const TensorId state_4d =
        bb.Reshape(rec_m, ir::ShapeOf({m.state_size, m.head_dim, m.heads, 1}));
    std::array<TensorId, 9> src = {xbc_m,
                                   hist_m,
                                   r.Map(m.conv_w),
                                   r.Map(src3),
                                   r.Map(src4),
                                   state_4d,
                                   r.Map(m.d_w),
                                   m.conv_bias.valid() ? r.Map(m.conv_bias) : TensorId{},
                                   a_head.valid() ? r.Map(a_head) : TensorId{}};
    const std::size_t nsrc = params.fused_dt ? 9 : (m.conv_bias.valid() ? 8 : 7);
    const ir::Outputs out = bb.Fused(FusedKind::kSsmChunk, std::span(src).first(nsrc), params);
    r.Set(gr.node(m.add_skip).out[0], out[0]);
    const TensorId rec_flat =
        bb.Reshape(out[1], ir::ShapeOf({m.state_size * m.head_dim * m.heads, 1}));
    r.Set(gr.node(m.rec_store).out[0], bb.CacheStore(rec_m, rec_flat, idx_m));
    // Update conv history from the last (conv - 1) rows of xbc only.
    const std::uint64_t hist = m.conv - 1;
    const ir::TensorDesc xbd = gr.tensor(m.xbc_seg);
    const std::uint64_t conv_ch = xbd.ne(0);
    const TensorId tail_xbc = bb.View(xbc_m, ir::ShapeOf({conv_ch, hist, 1}),
                                      {xbd.nb[0], xbd.nb[1], xbd.nb[1] * hist, xbd.nb[1] * hist},
                                      (m.rows - hist) * xbd.nb[1]);
    const TensorId kept =
        bb.Reshape(bb.Cont(bb.Transpose(tail_xbc)), ir::ShapeOf({hist * conv_ch, 1}));
    r.Set(gr.node(m.hist_store).out[0], bb.CacheStore(hist_m, kept, idx_m));
  };
  return b.Finish({{m.add_skip, 0}}, std::move(emit));
}

std::optional<Match> SsmOwnersMatch(const MatchContext& c, NodeId anchor) {
  if (!anchor.valid() || c.node(anchor).key != ir::Fused(FusedKind::kSsmScan) || c.taken(anchor)) {
    return std::nullopt;
  }
  Building b(c);
  auto seg0 = ParseMamba2Segment(c, anchor, b);
  if (!seg0 || seg0->rows != 1) return std::nullopt;

  // Determine whether this is a lone owner or a multi-owner cohort sharing xbc/gate/dt.
  const NodeId xbc_view0 = Made(c, seg0->xbc_seg);
  const bool multi =
      Is(c, xbc_view0, Op::kView) && c.tensor(c.node(xbc_view0).src[0]).ne(1) > 1 &&
      c.tensor(c.node(xbc_view0).src[0]).ne(0) == c.tensor(seg0->xbc_seg).ne(0) &&
      c.tensor(seg0->xbc_seg).view_offset == c.tensor(c.node(xbc_view0).src[0]).view_offset;
  const TensorId xbc_root = multi ? c.node(xbc_view0).src[0] : seg0->xbc_seg;
  const std::uint64_t owners = multi ? c.tensor(xbc_root).ne(1) : 1;
  if (owners == 0) return std::nullopt;

  std::vector<Mamba2Segment> segs;
  segs.reserve(owners);
  segs.push_back(*seg0);
  std::vector<NodeId> extra_nodes;

  TensorId gate_root = seg0->gate_seg;
  TensorId dt_root = seg0->dt_seg;
  if (multi) {
    const NodeId gv0 = Made(c, seg0->gate_seg);
    const NodeId dv0 = Made(c, seg0->dt_seg);
    if (!Is(c, gv0, Op::kView) || !Is(c, dv0, Op::kView)) {
      return std::nullopt;
    }
    gate_root = c.node(gv0).src[0];
    dt_root = c.node(dv0).src[0];
    const ir::TensorDesc& grd = c.tensor(gate_root);
    const ir::TensorDesc& drd = c.tensor(dt_root);
    const ir::TensorDesc& g0d = c.tensor(seg0->gate_seg);
    const ir::TensorDesc& d0d = c.tensor(seg0->dt_seg);
    const std::uint64_t g_base = grd.is_view() ? grd.view_offset : 0;
    const std::uint64_t d_base = drd.is_view() ? drd.view_offset : 0;
    if (grd.ne(2) != owners || drd.ne(2) != owners || grd.ne(3) != 1 || drd.ne(3) != 1 ||
        g0d.ne(0) != grd.ne(0) || g0d.ne(1) != grd.ne(1) || g0d.ne(2) != 1 || g0d.ne(3) != 1 ||
        d0d.ne(0) != drd.ne(0) || d0d.ne(1) != drd.ne(1) || d0d.ne(2) != 1 || d0d.ne(3) != 1 ||
        g0d.nb[0] != grd.nb[0] || g0d.nb[1] != grd.nb[1] || g0d.nb[2] != grd.nb[2] ||
        d0d.nb[0] != drd.nb[0] || d0d.nb[1] != drd.nb[1] || d0d.nb[2] != drd.nb[2] ||
        g0d.view_offset != g_base || d0d.view_offset != d_base) {
      return std::nullopt;
    }
    if (!b.Add({xbc_view0, gv0, dv0})) return std::nullopt;
    // Find the remaining owners' xbc views in order o = 1..owners-1.
    std::vector<NodeId> xbc_views(owners);
    xbc_views[0] = xbc_view0;
    const ir::TensorDesc& xrd = c.tensor(xbc_root);
    for (const NodeId r : c.readers(xbc_root)) {
      if (!Is(c, r, Op::kView)) return std::nullopt;
      const ir::TensorDesc& vd = c.tensor(c.node(r).out[0]);
      if (vd.ne(0) != xrd.ne(0) || vd.ne(1) != 1 || vd.ne(2) != 1 || vd.ne(3) != 1 ||
          vd.nb[0] != xrd.nb[0] || xrd.nb[1] == 0 || vd.nb[1] != xrd.nb[1] ||
          vd.view_offset < xrd.view_offset || (vd.view_offset - xrd.view_offset) % xrd.nb[1] != 0) {
        return std::nullopt;
      }
      const std::uint64_t o = (vd.view_offset - xrd.view_offset) / xrd.nb[1];
      if (o >= owners || (o == 0 && r != xbc_view0) || (o > 0 && xbc_views[o].valid())) {
        return std::nullopt;
      }
      xbc_views[o] = r;
    }
    for (std::uint64_t o = 1; o < owners; ++o) {
      if (!xbc_views[o].valid() || !b.Add(xbc_views[o])) return std::nullopt;
      // Walk forward from xbc_views[o] -> Transpose -> Cont -> Concat -> SsmConv -> ... ->
      // kSsmScan.
      const auto tr = Only(c, c.node(xbc_views[o]).out[0]);
      const auto cc = tr && Is(c, *tr, Op::kPermute) ? Only(c, c.node(*tr).out[0]) : std::nullopt;
      const auto cat = cc && Is(c, *cc, Op::kCont) ? Only(c, c.node(*cc).out[0]) : std::nullopt;
      if (!cat || !Is(c, *cat, Op::kConcat)) return std::nullopt;
      NodeId conv_n{};
      for (const NodeId r : c.readers(c.node(*cat).out[0])) {
        if (Is(c, r, Op::kSsmConv)) conv_n = r;
      }
      if (!conv_n.valid()) return std::nullopt;
      auto next = Only(c, c.node(conv_n).out[0]);
      if (next && Is(c, *next, Op::kAdd)) next = Only(c, c.node(*next).out[0]);
      if (!next || !IsUnary(c, *next, ir::UnaryFn::kSilu)) return std::nullopt;
      NodeId scan_n{};
      for (const NodeId v : c.readers(c.node(*next).out[0])) {
        if (!Is(c, v, Op::kView)) continue;
        for (const NodeId vc : c.readers(c.node(v).out[0])) {
          if (!Is(c, vc, Op::kCont)) continue;
          const auto sc = Only(c, c.node(vc).out[0]);
          if (sc && c.node(*sc).key == ir::Fused(FusedKind::kSsmScan)) {
            scan_n = *sc;
            break;
          }
        }
        if (scan_n.valid()) break;
      }
      auto seg_o = ParseMamba2Segment(c, scan_n, b);
      if (!seg_o || seg_o->rows != 1 || seg_o->heads != seg0->heads ||
          seg_o->head_dim != seg0->head_dim || seg_o->state_size != seg0->state_size ||
          seg_o->groups != seg0->groups || seg_o->conv != seg0->conv ||
          seg_o->conv_w != seg0->conv_w || seg_o->conv_bias != seg0->conv_bias ||
          seg_o->d_w != seg0->d_w || seg_o->idx != seg0->idx ||
          seg_o->xbc_seg != c.node(xbc_views[o]).out[0]) {
        return std::nullopt;
      }
      const NodeId gvo = Made(c, seg_o->gate_seg);
      const NodeId dvo = Made(c, seg_o->dt_seg);
      if (!Is(c, gvo, Op::kView) || !Is(c, dvo, Op::kView) || c.node(gvo).src[0] != gate_root ||
          c.node(dvo).src[0] != dt_root) {
        return std::nullopt;
      }
      const ir::TensorDesc& god = c.tensor(seg_o->gate_seg);
      const ir::TensorDesc& dod = c.tensor(seg_o->dt_seg);
      if (god.ne(0) != grd.ne(0) || god.ne(1) != grd.ne(1) || god.ne(2) != 1 || god.ne(3) != 1 ||
          dod.ne(0) != drd.ne(0) || dod.ne(1) != drd.ne(1) || dod.ne(2) != 1 || dod.ne(3) != 1 ||
          god.nb[0] != grd.nb[0] || god.nb[1] != grd.nb[1] || god.nb[2] != grd.nb[2] ||
          dod.nb[0] != drd.nb[0] || dod.nb[1] != drd.nb[1] || dod.nb[2] != drd.nb[2] ||
          god.view_offset != g_base + (o * grd.nb[2]) ||
          dod.view_offset != d_base + (o * drd.nb[2]) || !b.Add({gvo, dvo})) {
        return std::nullopt;
      }
      segs.push_back(*seg_o);
    }
  }

  // Verify distinct history/state leaves and no readers of store outputs.
  for (std::size_t i = 0; i < segs.size(); ++i) {
    if (!c.readers(c.node(segs[i].hist_store).out[0]).empty() ||
        !c.readers(c.node(segs[i].rec_store).out[0]).empty()) {
      return std::nullopt;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (c.graph().root(segs[i].hist_state) == c.graph().root(segs[j].hist_state) ||
          c.graph().root(segs[i].rec_state) == c.graph().root(segs[j].rec_state)) {
        return std::nullopt;
      }
    }
  }

  // Collect the trailing Concat tree (linear or balanced binary) across owners
  // (if owners > 1).
  NodeId final_node = segs[0].add_skip;
  if (owners > 1) {
    std::vector<TensorId> level;
    level.reserve(owners);
    for (std::uint64_t o = 0; o < owners; ++o) {
      level.push_back(c.node(segs[o].add_skip).out[0]);
    }
    while (level.size() > 1) {
      std::vector<TensorId> next_level;
      next_level.reserve((level.size() + 1) / 2);
      bool progressed = false;
      for (std::size_t i = 0; i < level.size();) {
        if (i + 1 < level.size()) {
          const auto cat = Only(c, level[i]);
          if (cat && Is(c, *cat, Op::kConcat) && c.node(*cat).Params<ir::ConcatParams>().dim == 2 &&
              c.node(*cat).src[0] == level[i] && c.node(*cat).src[1] == level[i + 1]) {
            if (!b.Add(*cat)) return std::nullopt;
            final_node = *cat;
            next_level.push_back(c.node(*cat).out[0]);
            i += 2;
            progressed = true;
            continue;
          }
        }
        next_level.push_back(level[i]);
        ++i;
      }
      if (!progressed) return std::nullopt;
      level = std::move(next_level);
    }
  }

  // Ordering checks.
  for (const auto& seg : segs) {
    if (!Undisturbed(c, b, seg.concat, final_node, c.graph().root(seg.hist_state)) ||
        !Undisturbed(c, b, seg.scan, final_node, c.graph().root(seg.rec_state))) {
      return std::nullopt;
    }
  }
  if (!Unwritten(c, Made(c, xbc_root), final_node, xbc_root) ||
      !Unwritten(c, Made(c, gate_root), final_node, gate_root) ||
      !Unwritten(c, Made(c, dt_root), final_node, dt_root)) {
    return std::nullopt;
  }

  auto dt_gate = ParseMamba2DtGate(c, gate_root, dt_root, seg0->heads, owners, owners, owners + 1);
  if (dt_gate && (!Unwritten(c, Made(c, dt_gate->dt_raw), final_node, dt_gate->dt_raw) ||
                  !Unwritten(c, Made(c, dt_gate->dt_bias), final_node, dt_gate->dt_bias) ||
                  !Unwritten(c, Made(c, dt_gate->a_head), final_node, dt_gate->a_head))) {
    dt_gate.reset();
  }

  // Chunk owners into groups of ir::kSsmOwnersMax (5, the kMaxSources = 11
  // arity limit for kSsmOwnersScan's 6 fixed sources + 5 owner states), so any
  // cohort size gets fused owner conv + scan nodes.
  constexpr std::uint64_t kGroup = ir::kSsmOwnersMax;
  const std::uint64_t conv_ch = c.tensor(xbc_root).ne(0);
  const auto slice_desc = [](const ir::TensorDesc& td, std::size_t dim, std::uint64_t count) {
    ir::TensorDesc out = td;
    out.format.shape.ne.at(dim) = count;
    for (std::size_t d = dim + 1; d < out.nb.size(); ++d) {
      out.nb.at(d) = out.nb.at(d - 1) * out.format.shape.ne.at(d - 1);
    }
    return out;
  };
  for (std::uint64_t first = 0; first < owners; first += kGroup) {
    const std::uint64_t count = std::min(kGroup, owners - first);
    const ir::SsmOwnersConvParams conv_p{
        .owners = static_cast<std::uint32_t>(count),
        .has_bias = seg0->conv_bias.valid(),
    };
    const ir::TensorDesc xbc_chunk = slice_desc(c.tensor(xbc_root), 1, count);
    const ir::TensorDesc conv_out_d = DenseDesc(Encoding::kF32, {conv_ch, count});
    std::array<const ir::TensorDesc*, 4 + ir::kSsmOwnersMax> cs{};
    cs[0] = count == owners ? &c.tensor(xbc_root) : &xbc_chunk;
    cs[1] = &c.tensor(seg0->conv_w);
    cs[2] = &c.tensor(seg0->idx);
    cs[3] = seg0->conv_bias.valid() ? &c.tensor(seg0->conv_bias) : nullptr;
    for (std::uint64_t o = 0; o < count; ++o) cs[4 + o] = &c.tensor(segs[first + o].hist_state);
    const std::array<const ir::TensorDesc*, 1> co{&conv_out_d};
    if (!Has(c, ir::Fused(FusedKind::kSsmOwnersConv), std::span(cs).first(4 + count), co,
             ir::ToBytes(conv_p))) {
      return std::nullopt;
    }
  }
  const auto check_scan_cap = [&](const ir::SsmOwnersScanParams& base_sp, TensorId s1, TensorId s2,
                                  TensorId a_head) {
    for (std::uint64_t first = 0; first < owners; first += kGroup) {
      const std::uint64_t count = std::min(kGroup, owners - first);
      ir::SsmOwnersScanParams sp = base_sp;
      sp.owners = static_cast<std::uint32_t>(count);
      const ir::TensorDesc conv_out_d = DenseDesc(Encoding::kF32, {conv_ch, count});
      const ir::TensorDesc s1_chunk = slice_desc(c.tensor(s1), sp.fused_dt ? 1 : 2, count);
      const ir::TensorDesc s2_chunk =
          sp.fused_dt ? c.tensor(s2) : slice_desc(c.tensor(s2), 2, count);
      const ir::TensorDesc scan_out_d =
          DenseDesc(Encoding::kF32, {seg0->head_dim, seg0->heads, count, 1});
      std::array<const ir::TensorDesc*, 6 + ir::kSsmOwnersMax> ss{};
      ss[0] = &conv_out_d;
      ss[1] = count == owners ? &c.tensor(s1) : &s1_chunk;
      ss[2] = (count == owners || sp.fused_dt) ? &c.tensor(s2) : &s2_chunk;
      ss[3] = &c.tensor(seg0->d_w);
      ss[4] = &c.tensor(seg0->idx);
      ss[5] = a_head.valid() ? &c.tensor(a_head) : nullptr;
      for (std::uint64_t o = 0; o < count; ++o) ss[6 + o] = &c.tensor(segs[first + o].rec_state);
      const std::array<const ir::TensorDesc*, 1> so{
          count == owners ? &c.tensor(c.node(final_node).out[0]) : &scan_out_d};
      if (!Has(c, ir::Fused(FusedKind::kSsmOwnersScan), std::span(ss).first(6 + count), so,
               ir::ToBytes(sp))) {
        return false;
      }
    }
    return true;
  };
  ir::SsmOwnersScanParams scan_p{
      .owners = 0,
      .heads = static_cast<std::uint32_t>(seg0->heads),
      .head_dim = static_cast<std::uint32_t>(seg0->head_dim),
      .state_size = static_cast<std::uint32_t>(seg0->state_size),
      .groups = static_cast<std::uint32_t>(seg0->groups),
  };
  bool use_fused_dt = false;
  if (dt_gate) {
    ir::SsmOwnersScanParams fp = scan_p;
    fp.fused_dt = true;
    fp.has_dt_clamp = dt_gate->has_clamp;
    fp.dt_min = dt_gate->dt_min;
    fp.dt_max = dt_gate->dt_max;
    if (check_scan_cap(fp, dt_gate->dt_raw, dt_gate->dt_bias, dt_gate->a_head)) {
      if (b.Add({dt_gate->add, dt_gate->softplus, dt_gate->dt_reshape, dt_gate->a_reshape,
                 dt_gate->mul_gate}) &&
          (!dt_gate->clamp.valid() || b.Add(dt_gate->clamp))) {
        scan_p = fp;
        use_fused_dt = true;
      } else {
        return std::nullopt;
      }
    }
  }
  if (!use_fused_dt && !check_scan_cap(scan_p, gate_root, dt_root, TensorId{})) {
    return std::nullopt;
  }

  std::vector<TensorId> outs;
  outs.reserve(1 + (2 * owners));
  outs.push_back(c.node(final_node).out[0]);
  for (const auto& s : segs) {
    outs.push_back(c.node(s.hist_store).out[0]);
    outs.push_back(c.node(s.rec_store).out[0]);
  }
  if (!b.Closed(outs)) return std::nullopt;

  std::vector<TensorId> hist_states(owners);
  std::vector<TensorId> rec_states(owners);
  std::vector<NodeId> hist_stores(owners);
  std::vector<NodeId> rec_stores(owners);
  for (std::uint64_t o = 0; o < owners; ++o) {
    hist_states[o] = segs[o].hist_state;
    rec_states[o] = segs[o].rec_state;
    hist_stores[o] = segs[o].hist_store;
    rec_stores[o] = segs[o].rec_store;
  }
  const TensorId conv_w = seg0->conv_w;
  const TensorId conv_bias = seg0->conv_bias;
  const TensorId d_w = seg0->d_w;
  const TensorId idx = seg0->idx;
  const TensorId scan_s1 = use_fused_dt ? dt_gate->dt_raw : gate_root;
  const TensorId scan_s2 = use_fused_dt ? dt_gate->dt_bias : dt_root;
  const TensorId scan_a_head = use_fused_dt ? dt_gate->a_head : TensorId{};

  auto emit = [final_node, xbc_root, conv_w, conv_bias, d_w, idx, scan_s1, scan_s2, scan_a_head,
               scan_p, use_fused_dt, owners, hist_states = std::move(hist_states),
               rec_states = std::move(rec_states), hist_stores = std::move(hist_stores),
               rec_stores = std::move(rec_stores)](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(final_node));
    ir::Builder& bb = r.builder();
    const TensorId xbc_all = r.Map(xbc_root);
    const TensorId cw_m = r.Map(conv_w);
    const TensorId idx_m = r.Map(idx);
    const TensorId cb_m = conv_bias.valid() ? r.Map(conv_bias) : TensorId{};
    const TensorId s1_all = r.Map(scan_s1);
    const TensorId s2_all = r.Map(scan_s2);
    const TensorId dw_m = r.Map(d_w);
    const TensorId ah_m = scan_a_head.valid() ? r.Map(scan_a_head) : TensorId{};
    TensorId joined{};
    for (std::uint64_t first = 0; first < owners; first += ir::kSsmOwnersMax) {
      const std::uint64_t count = std::min<std::uint64_t>(ir::kSsmOwnersMax, owners - first);
      const auto slice = [&](TensorId t, std::size_t dim) {
        if (count == owners) return t;
        const ir::TensorDesc td = bb.tensor(t);
        format::Shape shape = td.shape();
        shape.ne.at(dim) = count;
        auto nb = td.nb;
        for (std::size_t d = dim + 1; d < nb.size(); ++d) {
          nb.at(d) = nb.at(d - 1) * shape.ne.at(d - 1);
        }
        return bb.View(t, shape, nb, first * td.nb.at(dim));
      };
      const ir::SsmOwnersConvParams cp{
          .owners = static_cast<std::uint32_t>(count),
          .has_bias = conv_bias.valid(),
      };
      std::array<TensorId, 4 + ir::kSsmOwnersMax> csrc{};
      csrc[0] = slice(xbc_all, 1);
      csrc[1] = cw_m;
      csrc[2] = idx_m;
      csrc[3] = cb_m;
      for (std::uint64_t o = 0; o < count; ++o) csrc[4 + o] = r.Map(hist_states[first + o]);
      const TensorId conv_out =
          bb.Fused(FusedKind::kSsmOwnersConv, std::span(csrc).first(4 + count), cp)[0];

      ir::SsmOwnersScanParams sp = scan_p;
      sp.owners = static_cast<std::uint32_t>(count);
      std::array<TensorId, 6 + ir::kSsmOwnersMax> ssrc{};
      ssrc[0] = conv_out;
      ssrc[1] = slice(s1_all, use_fused_dt ? 1 : 2);
      ssrc[2] = use_fused_dt ? s2_all : slice(s2_all, 2);
      ssrc[3] = dw_m;
      ssrc[4] = idx_m;
      ssrc[5] = ah_m;
      for (std::uint64_t o = 0; o < count; ++o) ssrc[6 + o] = r.Map(rec_states[first + o]);
      const TensorId scan_out =
          bb.Fused(FusedKind::kSsmOwnersScan, std::span(ssrc).first(6 + count), sp)[0];
      joined = joined.valid() ? bb.Concat(joined, scan_out, 2) : scan_out;
    }

    r.Set(gr.node(final_node).out[0], joined);
    for (std::uint64_t o = 0; o < owners; ++o) {
      r.Set(gr.node(hist_stores[o]).out[0], r.Map(hist_states[o]));
      r.Set(gr.node(rec_stores[o]).out[0], r.Map(rec_states[o]));
    }
  };
  return b.Finish({{final_node, 0}}, std::move(emit));
}

// Round 2: fold a single-reader F16/Q16_0 -> F32 state widening Convert into
// kSsmScan so verify/commit scans read packed F16/Q16_0 state directly in
// registers without running Q16_0DecodeKernel into global memory.
std::optional<Match> SsmScanStateMatch(const MatchContext& c, NodeId anchor) {
  if (!anchor.valid() || c.node(anchor).key != ir::Fused(FusedKind::kSsmScan) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& sn = c.node(anchor);
  if (sn.nsrc != 6 || sn.nout != 2) return std::nullopt;
  // Keep tokens >= 64 on F32 state so TryLaunchSsmScanChunked is not bypassed.
  if (c.tensor(sn.src[0]).ne(2) >= 64) return std::nullopt;
  const NodeId widen = Made(c, sn.src[5]);
  if (!Is(c, widen, Op::kConvert) || c.taken(widen) || Only(c, sn.src[5]) != anchor) {
    return std::nullopt;
  }
  const TensorId packed_state = c.node(widen).src[0];
  const Encoding state_enc = c.tensor(packed_state).format.encoding;
  if (state_enc != Encoding::kF16 && state_enc != Encoding::kQ16_0) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({widen, anchor})) return std::nullopt;
  std::array<TensorId, 6> srcs{sn.src[0], sn.src[1], sn.src[2], sn.src[3], sn.src[4], packed_state};
  std::array<const ir::TensorDesc*, 6> src_descs{};
  for (std::size_t i = 0; i < 6; ++i) src_descs[i] = &c.tensor(srcs[i]);
  const std::array<const ir::TensorDesc*, 2> out_descs{&c.tensor(sn.out[0]), &c.tensor(sn.out[1])};
  const auto scan_params = sn.Params<ir::SsmScanParams>();
  if (!c.view().HasCandidate(ir::Fused(FusedKind::kSsmScan), src_descs, out_descs,
                             ir::ToBytes(scan_params))) {
    return std::nullopt;
  }
  const std::array<TensorId, 2> outs{sn.out[0], sn.out[1]};
  if (!b.Closed(outs)) return std::nullopt;
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(anchor));
    std::array<TensorId, 6> mapped{};
    for (std::size_t i = 0; i < 6; ++i) mapped[i] = r.Map(srcs[i]);
    const ir::Outputs ran = r.builder().Fused(FusedKind::kSsmScan, mapped, scan_params);
    r.Set(gr.node(anchor).out[0], ran[0]);
    r.Set(gr.node(anchor).out[1], ran[1]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// Round 2: fuse Mamba2 Add(dt_raw, dt_bias) -> Softplus -> [Clamp] into
// kSsmDt (runs after Round 1 SsmChunkMatch/SsmOwnersMatch).
std::optional<Match> SsmDtMatch(const MatchContext& c, NodeId anchor) {
  if (!anchor.valid() || c.taken(anchor)) return std::nullopt;
  NodeId clamp{};
  NodeId softplus{};
  bool has_clamp = false;
  float dt_min = 0.0f;
  float dt_max = 0.0f;
  if (Is(c, anchor, Op::kClamp)) {
    clamp = anchor;
    const auto cp = c.node(clamp).Params<ir::ClampParams>();
    has_clamp = true;
    dt_min = cp.min;
    dt_max = cp.max;
    const TensorId sp_t = c.node(clamp).src[0];
    softplus = Made(c, sp_t);
    if (!IsUnary(c, softplus, ir::UnaryFn::kSoftplus) || c.taken(softplus) ||
        Only(c, sp_t) != clamp) {
      return std::nullopt;
    }
  } else if (IsUnary(c, anchor, ir::UnaryFn::kSoftplus)) {
    if (const auto only = Only(c, c.node(anchor).out[0]);
        only && Is(c, *only, Op::kClamp) && !c.taken(*only)) {
      return std::nullopt;
    }
    softplus = anchor;
  } else {
    return std::nullopt;
  }
  const TensorId add_t = c.node(softplus).src[0];
  const NodeId add = Made(c, add_t);
  if (!Is(c, add, Op::kAdd) || c.taken(add) || Only(c, add_t) != softplus) {
    return std::nullopt;
  }
  const TensorId s0 = c.node(add).src[0];
  const TensorId s1 = c.node(add).src[1];
  const auto is_raw = [&](TensorId t) {
    const ir::TensorDesc& td = c.tensor(t);
    return td.format.encoding == Encoding::kF32 && td.ne(0) > 0 && td.ne(1) > 0 && td.ne(2) == 1 &&
           td.ne(3) == 1 && td.nb[0] == 4 && td.nb[1] >= td.ne(0) * 4 && td.nb[1] % 4 == 0;
  };
  const auto is_bias = [&](TensorId t, std::uint64_t heads) {
    const ir::TensorDesc& td = c.tensor(t);
    return td.format.encoding == Encoding::kF32 && td.shape().ne == ir::ShapeOf({heads}).ne;
  };
  TensorId dt_raw{};
  TensorId dt_bias{};
  const bool fwd = is_raw(s0) && is_bias(s1, c.tensor(s0).ne(0));
  const bool rev = is_raw(s1) && is_bias(s0, c.tensor(s1).ne(0));
  if (fwd && (!rev || Weight(c, s1) || !Weight(c, s0))) {
    dt_raw = s0;
    dt_bias = s1;
  } else if (rev) {
    dt_raw = s1;
    dt_bias = s0;
  } else {
    return std::nullopt;
  }
  const TensorId out = c.node(anchor).out[0];
  const ir::SsmDtParams params{.dt_min = dt_min, .dt_max = dt_max, .has_clamp = has_clamp};
  const std::array<const ir::TensorDesc*, 2> src_descs{&c.tensor(dt_raw), &c.tensor(dt_bias)};
  const std::array<const ir::TensorDesc*, 1> out_descs{&c.tensor(out)};
  if (!Has(c, ir::Fused(FusedKind::kSsmDt), src_descs, out_descs, ir::ToBytes(params))) {
    return std::nullopt;
  }
  Building b(c);
  const std::array<TensorId, 1> outs{out};
  if (!b.Add({add, softplus}) || (clamp.valid() && !b.Add(clamp)) || !b.Closed(outs)) {
    return std::nullopt;
  }
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(anchor));
    const TensorId fused =
        r.builder().Fused(FusedKind::kSsmDt, std::array{r.Map(dt_raw), r.Map(dt_bias)}, params)[0];
    r.Set(gr.node(anchor).out[0], fused);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

// Round 3: fold single-reader Mul(dt_heads, a_head) into kSsmScan (mul_a=true)
// for verify/commit scans (tokens < 64) after Round 2 SsmScanStateMatch.
std::optional<Match> SsmScanMulAMatch(const MatchContext& c, NodeId anchor) {
  if (!anchor.valid() || c.node(anchor).key != ir::Fused(FusedKind::kSsmScan) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& sn = c.node(anchor);
  if (sn.nsrc != 6 || sn.nout != 2 || sn.Params<ir::SsmScanParams>().mul_a) return std::nullopt;
  // Keep tokens >= 64 on precomputed gate so TryLaunchSsmScanChunked is not bypassed.
  if (c.tensor(sn.src[0]).ne(2) >= 64) return std::nullopt;
  const TensorId gate = sn.src[3];
  const TensorId dt_heads = sn.src[4];
  const NodeId mul = Made(c, gate);
  if (!Is(c, mul, Op::kMul) || c.taken(mul) || Only(c, gate) != anchor) {
    return std::nullopt;
  }
  TensorId a_r{};
  if (c.node(mul).src[0] == dt_heads) {
    a_r = c.node(mul).src[1];
  } else if (c.node(mul).src[1] == dt_heads) {
    a_r = c.node(mul).src[0];
  } else {
    return std::nullopt;
  }
  const std::uint64_t heads = c.tensor(sn.src[2]).ne(1);
  const ir::TensorDesc& ad = c.tensor(a_r);
  if (ad.format.encoding != Encoding::kF32 || ad.shape().ne != ir::ShapeOf({1, heads, 1, 1}).ne) {
    return std::nullopt;
  }
  Building b(c);
  if (!b.Add({mul, anchor})) return std::nullopt;
  const ir::SsmScanParams params{.mul_a = true};
  std::array<TensorId, 6> srcs{sn.src[0], sn.src[1], sn.src[2], a_r, dt_heads, sn.src[5]};
  std::array<const ir::TensorDesc*, 6> src_descs{};
  for (std::size_t i = 0; i < 6; ++i) src_descs[i] = &c.tensor(srcs[i]);
  const std::array<const ir::TensorDesc*, 2> out_descs{&c.tensor(sn.out[0]), &c.tensor(sn.out[1])};
  if (!c.view().HasCandidate(ir::Fused(FusedKind::kSsmScan), src_descs, out_descs,
                             ir::ToBytes(params))) {
    return std::nullopt;
  }
  const std::array<TensorId, 2> outs{sn.out[0], sn.out[1]};
  if (!b.Closed(outs)) return std::nullopt;
  auto emit = [=](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(anchor));
    std::array<TensorId, 6> mapped{};
    for (std::size_t i = 0; i < 6; ++i) mapped[i] = r.Map(srcs[i]);
    const ir::Outputs ran = r.builder().Fused(FusedKind::kSsmScan, mapped, params);
    r.Set(gr.node(anchor).out[0], ran[0]);
    r.Set(gr.node(anchor).out[1], ran[1]);
  };
  return b.Finish({{anchor, 0}}, std::move(emit));
}

std::optional<Match> OwnerBiasedAttentionMatch(const MatchContext& c, NodeId anchor) {
  if (!anchor.valid() || c.node(anchor).key != ir::Fused(FusedKind::kBiasedAttention) ||
      c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::Node& a0 = c.node(anchor);
  const auto p0 = a0.Params<ir::BiasedAttnParams>();
  const ir::TensorDesc& q0d = c.tensor(a0.src[0]);
  const ir::TensorDesc& k0d = c.tensor(a0.src[1]);
  const ir::TensorDesc& v0d = c.tensor(a0.src[2]);
  const ir::TensorDesc& m0d = c.tensor(a0.src[3]);
  const std::uint64_t dim = q0d.ne(0);
  const std::uint64_t seg_rows = q0d.ne(1);
  const std::uint64_t heads = q0d.ne(2);
  const std::uint64_t kv_heads = k0d.ne(2);
  const std::uint64_t vdim = v0d.ne(0);
  if (dim != 128 || vdim != 128 || seg_rows == 0 || seg_rows > 8 || heads == 0 || kv_heads == 0 ||
      heads % kv_heads != 0) {
    return std::nullopt;
  }
  const bool has_rel = a0.source(4).valid();
  const bool has_sinks = a0.source(7).valid();
  const bool has_rel_proj = a0.source(8).valid();
  const TensorId rel_proj = a0.source(8);

  const auto res0 = Only(c, a0.out[0]);
  if (!res0 || !Is(c, *res0, Op::kReshape)) return std::nullopt;
  const ir::TensorDesc& r0d = c.tensor(c.node(*res0).out[0]);
  if (r0d.ne(0) != vdim * heads || r0d.ne(1) != seg_rows || r0d.ne(2) != 1 || r0d.ne(3) != 1) {
    return std::nullopt;
  }
  const auto cat0 = Only(c, c.node(*res0).out[0]);
  if (!cat0 || !Is(c, *cat0, Op::kConcat) || c.node(*cat0).Params<ir::ConcatParams>().dim != 1 ||
      c.node(*cat0).src[0] != c.node(*res0).out[0]) {
    return std::nullopt;
  }

  struct OwnerSeg {
    NodeId attn{};
    NodeId reshape{};
    NodeId q_perm{};
    NodeId q_view{};
    NodeId rel_view{};
    NodeId qpos_view{};
    NodeId sinks_view{};
    TensorId k{};
    TensorId v{};
    TensorId mask{};
    TensorId cell_pos{};
  };

  std::array<OwnerSeg, ir::kOwnerBiasedAttnMax> segs{};
  std::array<NodeId, ir::kOwnerBiasedAttnMax - 1> cats{};
  std::uint32_t owners = 0;

  auto parse_attn = [&](NodeId attn_id, NodeId res_id, OwnerSeg& out) -> bool {
    if (!attn_id.valid() || c.node(attn_id).key != ir::Fused(FusedKind::kBiasedAttention) ||
        c.taken(attn_id)) {
      return false;
    }
    const ir::Node& an = c.node(attn_id);
    const auto ap = an.Params<ir::BiasedAttnParams>();
    if (ap.scale != p0.scale) return false;
    const ir::TensorDesc& qd = c.tensor(an.src[0]);
    const ir::TensorDesc& kd = c.tensor(an.src[1]);
    const ir::TensorDesc& vd = c.tensor(an.src[2]);
    const ir::TensorDesc& md = c.tensor(an.src[3]);
    if (qd.ne(0) != dim || qd.ne(1) != seg_rows || qd.ne(2) != heads || qd.ne(3) != 1 ||
        kd.ne(0) != dim || kd.ne(2) != kv_heads || kd.ne(3) != 1 ||
        kd.format.encoding != k0d.format.encoding || vd.ne(0) != vdim || vd.ne(1) != kd.ne(1) ||
        vd.ne(2) != kv_heads || vd.ne(3) != 1 || vd.format.encoding != v0d.format.encoding ||
        md.format.encoding != m0d.format.encoding || an.source(4).valid() != has_rel ||
        an.source(7).valid() != has_sinks || an.source(8).valid() != has_rel_proj ||
        an.source(8) != rel_proj) {
      return false;
    }
    const ir::TensorDesc& rd = c.tensor(c.node(res_id).out[0]);
    if (rd.ne(0) != vdim * heads || rd.ne(1) != seg_rows || rd.ne(2) != 1 || rd.ne(3) != 1) {
      return false;
    }
    const NodeId qp = Made(c, an.src[0]);
    if (!Is(c, qp, Op::kPermute) || Only(c, c.node(qp).out[0]) != attn_id) return false;
    const auto perm = c.node(qp).Params<ir::PermuteParams>().axes;
    if (perm != std::array<std::uint8_t, 4>{0, 2, 1, 3}) return false;
    const NodeId qv = Made(c, c.node(qp).src[0]);
    if (!Is(c, qv, Op::kView) || Only(c, c.node(qv).out[0]) != qp) return false;

    out.attn = attn_id;
    out.reshape = res_id;
    out.q_perm = qp;
    out.q_view = qv;
    out.k = an.src[1];
    out.v = an.src[2];
    out.mask = an.src[3];
    if (has_rel) {
      const NodeId rv = Made(c, an.source(4));
      const NodeId pv = Made(c, an.source(5));
      if (!Is(c, rv, Op::kView) || Only(c, c.node(rv).out[0]) != attn_id || !Is(c, pv, Op::kView) ||
          Only(c, c.node(pv).out[0]) != attn_id) {
        return false;
      }
      out.rel_view = rv;
      out.qpos_view = pv;
      out.cell_pos = an.source(6);
    }
    if (has_sinks) {
      const NodeId sv = Made(c, an.source(7));
      if (!Is(c, sv, Op::kView) || Only(c, c.node(sv).out[0]) != attn_id) return false;
      out.sinks_view = sv;
    }
    return true;
  };

  if (!parse_attn(anchor, *res0, segs[0])) return std::nullopt;
  owners = 1;

  NodeId cur_cat = *cat0;
  while (owners < ir::kOwnerBiasedAttnMax) {
    const NodeId rhs_res = Made(c, c.node(cur_cat).src[1]);
    if (!Is(c, rhs_res, Op::kReshape) || Only(c, c.node(rhs_res).out[0]) != cur_cat) break;
    const NodeId rhs_attn = Made(c, c.node(rhs_res).src[0]);
    if (Only(c, c.node(rhs_attn).out[0]) != rhs_res) break;
    if (!parse_attn(rhs_attn, rhs_res, segs[owners])) break;
    cats[owners - 1] = cur_cat;
    ++owners;
    if (owners == ir::kOwnerBiasedAttnMax) break;
    const auto next_cat = Only(c, c.node(cur_cat).out[0]);
    if (!next_cat || !Is(c, *next_cat, Op::kConcat) ||
        c.node(*next_cat).Params<ir::ConcatParams>().dim != 1 ||
        c.node(*next_cat).src[0] != c.node(cur_cat).out[0]) {
      break;
    }
    cur_cat = *next_cat;
  }
  if (owners < 2 || seg_rows * owners > 16) return std::nullopt;
  const NodeId final_cat = cats[owners - 2];

  const TensorId q_root = c.node(segs[0].q_view).src[0];
  const ir::TensorDesc& qrd = c.tensor(q_root);
  const std::uint64_t total_rows = seg_rows * owners;
  if (qrd.ne(0) != dim || qrd.ne(1) != heads || qrd.ne(2) != total_rows || qrd.ne(3) != 1) {
    return std::nullopt;
  }
  const TensorId rel_root = has_rel ? c.node(segs[0].rel_view).src[0] : TensorId{};
  const TensorId qpos_root = has_rel ? c.node(segs[0].qpos_view).src[0] : TensorId{};
  const TensorId sinks_root = has_sinks ? c.node(segs[0].sinks_view).src[0] : TensorId{};
  if (has_rel) {
    const ir::TensorDesc& rrd = c.tensor(rel_root);
    const ir::TensorDesc& prd = c.tensor(qpos_root);
    if (rrd.ne(1) != heads || rrd.ne(2) != total_rows || rrd.ne(3) != 1 ||
        prd.ne(0) != total_rows || prd.ne(1) != 1 || prd.ne(2) != 1 || prd.ne(3) != 1) {
      return std::nullopt;
    }
  }
  if (has_sinks) {
    const ir::TensorDesc& srd = c.tensor(sinks_root);
    if (srd.ne(0) != heads || srd.ne(1) != total_rows || srd.ne(2) != 1 || srd.ne(3) != 1) {
      return std::nullopt;
    }
  }

  Building b(c);
  for (std::uint32_t o = 0; o < owners; ++o) {
    const OwnerSeg& s = segs[o];
    const ir::TensorDesc& qvd = c.tensor(c.node(s.q_view).out[0]);
    if (c.node(s.q_view).src[0] != q_root || qvd.ne(0) != dim || qvd.ne(1) != heads ||
        qvd.ne(2) != seg_rows || qvd.ne(3) != 1 || qvd.nb[0] != qrd.nb[0] ||
        qvd.nb[1] != qrd.nb[1] || qvd.nb[2] != qrd.nb[2] ||
        qvd.view_offset != qrd.view_offset + std::uint64_t{o} * seg_rows * qrd.nb[2]) {
      return std::nullopt;
    }
    if (!b.Add({s.q_view, s.q_perm, s.attn, s.reshape})) return std::nullopt;
    if (has_rel) {
      const ir::TensorDesc& rrd = c.tensor(rel_root);
      const ir::TensorDesc& rvd = c.tensor(c.node(s.rel_view).out[0]);
      const ir::TensorDesc& prd = c.tensor(qpos_root);
      const ir::TensorDesc& pvd = c.tensor(c.node(s.qpos_view).out[0]);
      if (c.node(s.rel_view).src[0] != rel_root || rvd.ne(0) != rrd.ne(0) || rvd.ne(1) != heads ||
          rvd.ne(2) != seg_rows || rvd.ne(3) != 1 || rvd.nb[0] != rrd.nb[0] ||
          rvd.nb[1] != rrd.nb[1] || rvd.nb[2] != rrd.nb[2] ||
          rvd.view_offset != rrd.view_offset + std::uint64_t{o} * seg_rows * rrd.nb[2] ||
          c.node(s.qpos_view).src[0] != qpos_root || pvd.ne(0) != seg_rows || pvd.ne(1) != 1 ||
          pvd.ne(2) != 1 || pvd.ne(3) != 1 || pvd.nb[0] != prd.nb[0] ||
          pvd.view_offset != prd.view_offset + std::uint64_t{o} * seg_rows * prd.nb[0]) {
        return std::nullopt;
      }
      if (!b.Add({s.rel_view, s.qpos_view})) return std::nullopt;
    }
    if (has_sinks) {
      const ir::TensorDesc& srd = c.tensor(sinks_root);
      const ir::TensorDesc& svd = c.tensor(c.node(s.sinks_view).out[0]);
      if (c.node(s.sinks_view).src[0] != sinks_root || svd.ne(0) != heads ||
          svd.ne(1) != seg_rows || svd.ne(2) != 1 || svd.ne(3) != 1 || svd.nb[0] != srd.nb[0] ||
          svd.nb[1] != srd.nb[1] ||
          svd.view_offset != srd.view_offset + std::uint64_t{o} * seg_rows * srd.nb[1]) {
        return std::nullopt;
      }
      if (!b.Add(s.sinks_view)) return std::nullopt;
    }
    if (!Unwritten(c, s.attn, final_cat, s.k) || !Unwritten(c, s.attn, final_cat, s.v) ||
        !Unwritten(c, s.attn, final_cat, s.mask) ||
        (has_rel && !Unwritten(c, s.attn, final_cat, s.cell_pos))) {
      return std::nullopt;
    }
  }
  for (std::uint32_t i = 0; i + 1 < owners; ++i) {
    if (!b.Add(cats[i])) return std::nullopt;
  }
  if (!Unwritten(c, Made(c, q_root), final_cat, q_root) ||
      (has_rel && (!Unwritten(c, Made(c, rel_root), final_cat, rel_root) ||
                   !Unwritten(c, Made(c, qpos_root), final_cat, qpos_root))) ||
      (has_sinks && !Unwritten(c, Made(c, sinks_root), final_cat, sinks_root)) ||
      (has_rel_proj && !Unwritten(c, Made(c, rel_proj), final_cat, rel_proj))) {
    return std::nullopt;
  }

  const ir::OwnerBiasedAttnParams params{.scale = p0.scale, .owners = owners};
  const std::size_t nsrc = 5 + (has_rel ? 4 : 3) * static_cast<std::size_t>(owners);
  std::array<const ir::TensorDesc*, ir::kMaxSources> sd{};
  sd[0] = &c.tensor(q_root);
  sd[1] = has_rel ? &c.tensor(rel_root) : nullptr;
  sd[2] = has_rel ? &c.tensor(qpos_root) : nullptr;
  sd[3] = has_sinks ? &c.tensor(sinks_root) : nullptr;
  sd[4] = has_rel_proj ? &c.tensor(rel_proj) : nullptr;
  for (std::uint32_t o = 0; o < owners; ++o) {
    sd[5 + o] = &c.tensor(segs[o].k);
    sd[5 + owners + o] = &c.tensor(segs[o].v);
    sd[5 + 2 * owners + o] = &c.tensor(segs[o].mask);
    if (has_rel) sd[5 + 3 * owners + o] = &c.tensor(segs[o].cell_pos);
  }
  const std::array<const ir::TensorDesc*, 1> od{&c.tensor(c.node(final_cat).out[0])};
  if (!Has(c, ir::Fused(FusedKind::kOwnerBiasedAttention), std::span(sd).first(nsrc), od,
           ir::ToBytes(params))) {
    return std::nullopt;
  }
  if (!b.Closed(std::array{c.node(final_cat).out[0]})) return std::nullopt;

  std::array<TensorId, ir::kOwnerBiasedAttnMax> ks{};
  std::array<TensorId, ir::kOwnerBiasedAttnMax> vs{};
  std::array<TensorId, ir::kOwnerBiasedAttnMax> masks{};
  std::array<TensorId, ir::kOwnerBiasedAttnMax> cpos{};
  for (std::uint32_t o = 0; o < owners; ++o) {
    ks[o] = segs[o].k;
    vs[o] = segs[o].v;
    masks[o] = segs[o].mask;
    cpos[o] = segs[o].cell_pos;
  }
  auto emit = [final_cat, q_root, rel_root, qpos_root, sinks_root, rel_proj, ks, vs, masks, cpos,
               has_rel, has_sinks, has_rel_proj, params, nsrc](RewriteContext& r, int) {
    const ir::Graph& gr = r.original();
    ContextOf(r, gr.node(final_cat));
    ir::Builder& bb = r.builder();
    std::array<TensorId, ir::kMaxSources> srcs{};
    srcs[0] = r.Map(q_root);
    srcs[1] = has_rel ? r.Map(rel_root) : TensorId{};
    srcs[2] = has_rel ? r.Map(qpos_root) : TensorId{};
    srcs[3] = has_sinks ? r.Map(sinks_root) : TensorId{};
    srcs[4] = has_rel_proj ? r.Map(rel_proj) : TensorId{};
    for (std::uint32_t o = 0; o < params.owners; ++o) {
      srcs[5 + o] = r.Map(ks[o]);
      srcs[5 + params.owners + o] = r.Map(vs[o]);
      srcs[5 + 2 * params.owners + o] = r.Map(masks[o]);
      if (has_rel) srcs[5 + 3 * params.owners + o] = r.Map(cpos[o]);
    }
    const TensorId out =
        bb.Fused(FusedKind::kOwnerBiasedAttention, std::span(srcs).first(nsrc), params)[0];
    r.Set(gr.node(final_cat).out[0], out);
  };
  return b.Finish({{final_cat, 0}}, std::move(emit));
}

// ---------------------------------------------------------------- rewrite

void Rewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& e = static_cast<const Emissions&>(*m.detail);
  const int id = e.at.at(index);
  if (id >= 0) {
    e.emit(c, id);
  }
}

}  // namespace llmp::planner::fusions
