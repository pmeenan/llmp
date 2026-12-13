// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "ir/builder.h"
#include "ir/verify.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/validate_util.h"

namespace llmp::kernels::ggml {
namespace {
using format::Encoding;
using ir::Op;
using ir::TensorId;
constexpr auto kHistory = ir::Fused(ir::FusedKind::kGdnHistory);

// Original descriptors still authenticate extent, layout and owner. Only the
// execution index domain of an independently recognized erased history chain
// changes. No plan.applied label or mere membership grants an exemption.
struct HistoryProof {
  const LowerInput& in;
  const ir::Graph& g = in.io.graph;
  const ir::Graph& p = in.plan.graph;
  std::vector<std::uint8_t> original = std::vector<std::uint8_t>(g.nodes().size());
  std::vector<std::uint8_t> materialized = std::vector<std::uint8_t>(p.nodes().size());

  TensorId Map(TensorId t) const {
    if (!t.valid() || t.v >= in.plan.tensors.size()) return {};
    const auto mapped = in.plan.tensors[t.v];
    return mapped.valid() && mapped.v < p.tensor_count() ? mapped : TensorId{};
  }
  bool Same(TensorId old, TensorId now) const {
    // A view's recorded root ID is insufficient: authenticate each actual
    // View/Reshape edge through the corresponding original/planned leaf.
    // These graph-sized bounds also keep malformed ancestry from recursing.
    const auto depth_limit = std::min(g.nodes().size(), p.nodes().size());
    for (std::size_t depth = 0; depth < depth_limit; ++depth) {
      if (!old.valid() || old.v >= g.tensor_count() || !now.valid() || now.v >= p.tensor_count() ||
          Map(old) != now)
        return false;
      const auto& a = g.tensor(old);
      const auto& b = p.tensor(now);
      if (a.role != b.role || a.format != b.format || a.nb != b.nb ||
          a.view_offset != b.view_offset || a.binding != b.binding || a.segment != b.segment ||
          (a.view_of.valid() ? Map(a.view_of) != b.view_of : b.view_of.valid()))
        return false;
      const auto old_producer = g.producer(old);
      const auto new_producer = p.producer(now);
      const auto& before = g.node(old_producer);
      const auto& after = p.node(new_producer);
      const bool leaf =
          before.key == ir::Primitive(Op::kInput) || before.key == ir::Primitive(Op::kState);
      const bool view =
          before.key == ir::Primitive(Op::kView) || before.key == ir::Primitive(Op::kReshape);
      if (!leaf && !view) return true;  // History/store output comparison, not a source walk.
      if (new_producer.v >= in.plan.from.size() || in.plan.from[new_producer.v] != old_producer ||
          after.key != before.key || after.params != before.params)
        return false;
      if (leaf) return true;
      if (before.nsrc != 1 || after.nsrc != 1) return false;
      old = before.src[0];
      now = after.src[0];
    }
    return false;
  }
  bool ThroughReshape(TensorId old, TensorId now) const {
    // Commit introduces a materialized reshape outside the paired ancestry.
    // Once it reaches the mapped original operand, Same authenticates every
    // original view/reshape and the actual Input/State leaf beneath it.
    for (std::size_t depth = 0; depth < p.nodes().size(); ++depth) {
      if (!now.valid() || now.v >= p.tensor_count()) return false;
      if (now == Map(old)) return Same(old, now);
      const auto& n = p.node(p.producer(now));
      if (n.key != ir::Primitive(Op::kReshape) || n.nsrc != 1) return false;
      now = n.src[0];
    }
    return false;
  }
  static const ir::Node* At(const ir::Graph& graph, TensorId t, Op op) {
    if (!t.valid()) return nullptr;
    const auto& n = graph.node(graph.producer(t));
    return n.key == ir::Primitive(op) && n.nout == 1 ? &n : nullptr;
  }
  static bool ContiguousSource(const ir::Graph& graph, TensorId t) {
    const auto& d = graph.tensor(t);
    const auto bytes = ir::StorageBytes(d);
    return d.format.layout == format::Layout::kDense && ir::IsContiguous(d) &&
           std::ranges::all_of(d.nb, [](std::uint64_t stride) { return stride <= INT64_MAX; }) &&
           bytes && *bytes > 0 && *bytes <= INT64_MAX;
  }
  static bool Packed(const ir::Graph& graph, TensorId t) {
    return ContiguousSource(graph, t) &&
           graph.tensor(t).nb == ir::NaturalStrides(graph.tensor(t).format);
  }
  static bool Sources(const ir::Graph& graph, TensorId t, std::vector<std::uint8_t>& allowed) {
    const auto first = t;
    for (std::size_t depth = 0; depth < graph.nodes().size() && t.valid(); ++depth) {
      const auto id = graph.producer(t);
      const auto& n = graph.node(id);
      if (!ContiguousSource(graph, t)) return false;
      if (n.key == ir::Primitive(Op::kInput) || n.key == ir::Primitive(Op::kState)) {
        if (!Packed(graph, t)) return false;
        for (auto at = first;;) {
          const auto producer = graph.producer(at);
          allowed[producer.v] = 1;
          if (at == t) break;
          at = graph.node(producer).src[0];
        }
        return true;
      }
      if (n.key != ir::Primitive(Op::kView) && n.key != ir::Primitive(Op::kReshape)) return false;
      t = n.src[0];
    }
    return false;
  }
  bool Geometry(const ir::Node& h) const {
    const auto& x = p.tensor(h.src[0]);
    const auto& out = p.tensor(h.out[0]);
    const auto taps = h.Params<ir::GdnHistoryParams>().taps;
    const bool old = h.src[1].valid();
    if ((x.format.encoding != Encoding::kF32 && x.format.encoding != Encoding::kBF16 &&
         x.format.encoding != Encoding::kF16) ||
        x.ne(2) != 1 || x.ne(3) != 1 ||
        !GdnHistoryShapeFits(x.ne(0), x.ne(1), taps, x.format.encoding == Encoding::kF32 ? 4 : 2,
                             old) ||
        !Packed(p, h.src[0]) || !Packed(p, h.out[0]) || out.format.encoding != Encoding::kF32 ||
        out.ne(0) != x.ne(0) * taps || out.ne(1) != 1 || out.ne(2) != 1 || out.ne(3) != 1)
      return false;
    if (!old) return true;
    const auto bytes = ir::StorageBytes(p.tensor(h.src[1]));
    return Packed(p, h.src[1]) && p.tensor(h.src[1]).format.encoding == Encoding::kF32 && bytes &&
           *bytes == x.ne(0) * taps * sizeof(float);
  }
  bool Direct(const ir::Node& h) {
    for (std::uint32_t id = 0; id < g.nodes().size(); ++id) {
      const auto& n = g.nodes()[id];
      if (n.key != kHistory || Map(n.out[0]) != h.out[0] || n.params != h.params ||
          !Same(n.out[0], h.out[0]) || !Same(n.src[0], h.src[0]) ||
          (n.src[1].valid() != h.src[1].valid()) || (n.src[1].valid() && !Same(n.src[1], h.src[1])))
        continue;
      if (!Sources(g, n.src[0], original) || (n.src[1].valid() && !Sources(g, n.src[1], original)))
        return false;
      original[id] = 1;
      return true;
    }
    return false;
  }
  bool Commit(const ir::Node& h) {
    const auto& rows = p.tensor(h.src[0]);
    const auto taps = h.Params<ir::GdnHistoryParams>().taps;
    for (const auto& store : g.nodes()) {
      if (store.key != ir::Primitive(Op::kCacheStore) || !At(g, store.src[0], Op::kState)) continue;
      const auto* r = At(g, store.src[1], Op::kReshape);
      const auto* cont = r ? At(g, r->src[0], Op::kCont) : nullptr;
      const auto* tail = cont ? At(g, cont->src[0], Op::kView) : nullptr;
      const auto* cat = tail ? At(g, tail->src[0], Op::kConcat) : nullptr;
      const auto* history = cat ? At(g, cat->src[0], Op::kReshape) : nullptr;
      const auto* copy = cat ? At(g, cat->src[1], Op::kCont) : nullptr;
      const auto* transpose = copy ? At(g, copy->src[0], Op::kPermute) : nullptr;
      if (!transpose || !history || history->src[0] != store.src[0] ||
          cat->Params<ir::ConcatParams>().dim != 0 ||
          transpose->Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{1, 0, 2, 3} ||
          !ThroughReshape(transpose->src[0], h.src[0]) ||
          g.tensor(transpose->src[0]).shape().ne != rows.shape().ne ||
          g.tensor(history->out[0]).shape().ne != ir::ShapeOf({taps, rows.ne(0), 1}).ne ||
          g.tensor(store.src[0]).shape().ne != ir::ShapeOf({rows.ne(0) * taps, 1}).ne ||
          !Same(store.src[0], Map(store.src[0])) || !Same(store.src[2], Map(store.src[2])))
        continue;
      const auto& td = g.tensor(tail->out[0]);
      const auto& cd = g.tensor(cat->out[0]);
      if (td.shape().ne != ir::ShapeOf({taps, rows.ne(0), 1}).ne ||
          td.view_offset != rows.ne(1) * cd.nb[0] || td.nb != cd.nb ||
          g.tensor(r->out[0]).shape().ne != p.tensor(h.out[0]).shape().ne ||
          (rows.ne(1) < taps ? h.src[1] != Map(store.src[0]) : h.src[1].valid()))
        continue;
      const auto mapped_store = Map(store.out[0]);
      const auto* written = At(p, mapped_store, Op::kCacheStore);
      if (!written || written->src[0] != Map(store.src[0]) || written->src[1] != h.out[0] ||
          written->src[2] != Map(store.src[2]) || !Same(store.out[0], mapped_store))
        continue;
      const std::array chain{r, cont, tail, cat, history, copy, transpose};
      bool closed = true;
      for (const auto* n : chain) {
        const auto out = n->out[0];
        std::size_t readers = 0;
        for (const auto& user : g.nodes())
          for (const auto source : user.sources()) readers += source == out ? 1U : 0U;
        closed &= readers == 1 && !std::ranges::contains(g.outputs(), out) &&
                  !std::ranges::contains(g.keep(), out);
      }
      if (!closed || !Sources(g, transpose->src[0], original) ||
          !Sources(g, store.src[0], original))
        continue;
      for (const auto* n : chain) original[g.producer(n->out[0]).v] = 1;
      return true;
    }
    return false;
  }
  static bool WideNode(const ir::Graph& graph, const ir::Node& n) {
    constexpr auto limit = static_cast<std::uint64_t>(INT32_MAX);
    const auto wide = [&](TensorId t) {
      if (!t.valid()) return false;
      const auto& d = graph.tensor(t);
      for (std::size_t i = 0; i < 4; ++i)
        if (d.ne(i) > limit || d.nb[i] > limit) return true;
      return false;
    };
    return std::ranges::any_of(n.outputs(), wide) || std::ranges::any_of(n.sources(), wide);
  }
  static bool NarrowTensor(const ir::Graph& graph, TensorId t) {
    if (!t.valid()) return true;
    constexpr auto limit = static_cast<std::uint64_t>(INT32_MAX);
    const auto& d = graph.tensor(t);
    for (std::size_t i = 0; i < d.shape().rank; ++i)
      if (d.ne(i) > limit || d.nb[i] > limit) return false;
    return true;
  }
  static std::expected<void, KernelFailure> Check(const ir::Graph& graph,
                                                  const std::vector<std::uint8_t>& allowed) {
    constexpr auto limit = static_cast<std::uint64_t>(INT32_MAX);
    for (std::size_t i = 0; i < graph.nodes().size(); ++i) {
      const auto& n = graph.nodes()[i];
      if (allowed[i]) continue;
      for (const auto out : n.outputs())
        if (!NarrowTensor(graph, out))
          return detail::Rejected("non-history output exceeds int32 indexing");
      // A wide input must not escape into another materialized recipe, even if
      // that consumer's output is small. CacheStore retains this test too.
      for (const auto source : n.sources()) {
        if (!source.valid()) continue;
        if (!NarrowTensor(graph, source))
          return detail::Rejected("non-history consumer exceeds int32 indexing");
        if (n.key == ir::Primitive(Op::kPermute) || n.key == ir::Primitive(Op::kAttention)) {
          const auto first = n.key.op == Op::kPermute ? 0U : 1U;
          const auto end = n.key.op == Op::kPermute ? 4U : 3U;
          for (auto dim = first; dim < end; ++dim)
            if (graph.tensor(source).nb[dim] > limit)
              return detail::Rejected("non-history source stride exceeds int32 indexing");
        }
      }
    }
    return {};
  }
};
}  // namespace

std::expected<void, KernelFailure> CheckSelectedIrIndexBounds(const LowerInput& input,
                                                              const execution::Registry& registry) {
  const auto original = CheckIrIndexBounds(input.io.graph);
  const auto planned = CheckIrIndexBounds(input.plan.graph);
  if (original && planned) return {};
  const auto failure = original ? planned : original;
  bool selected_history = false;
  for (const auto& selected : input.plan.steps) {
    if (selected.implementation >= registry.size()) return failure;
    selected_history |= registry.at(selected.implementation).name == kGdnHistoryName;
  }
  if (!selected_history) return failure;
  if (!ir::Verify(input.io.graph) || !ir::Verify(input.plan.graph))
    return detail::Rejected("wide history requires valid original and planned geometry/ownership");
  HistoryProof proof{input};
  bool any_wide_authenticated = false;
  for (const auto& selected : input.plan.steps) {
    if (registry.at(selected.implementation).name != kGdnHistoryName) continue;
    const auto& implementation = registry.at(selected.implementation);
    if (selected.nodes.size() != 1 || !selected.nodes[0].valid() ||
        selected.nodes[0].v >= proof.p.nodes().size() || !selected.group.empty() ||
        implementation.operation != kHistory)
      return detail::Rejected("wide history selection is not the exact history recipe");
    const auto id = selected.nodes[0];
    const auto& h = proof.p.node(id);
    const bool wide_node = h.key != kHistory || HistoryProof::WideNode(proof.p, h);
    const bool authenticated =
        h.key == kHistory && proof.Geometry(h) && (proof.Direct(h) || proof.Commit(h)) &&
        HistoryProof::Sources(proof.p, h.src[0], proof.materialized) &&
        (!h.src[1].valid() || HistoryProof::Sources(proof.p, h.src[1], proof.materialized));
    if (authenticated) {
      proof.materialized[id.v] = 1;
      any_wide_authenticated = true;
    } else if (wide_node) {
      return detail::Rejected("wide history lacks an authenticated original/materialized closure");
    }
  }
  if (!any_wide_authenticated) return failure;
  if (auto checked = HistoryProof::Check(proof.g, proof.original); !checked) return checked;
  return HistoryProof::Check(proof.p, proof.materialized);
}
}  // namespace llmp::kernels::ggml
