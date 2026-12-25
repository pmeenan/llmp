// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "planner/pattern.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "ir/verify.h"
#include "planner/fusions.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "planner/step_shape.h"

namespace llmp::planner {
namespace {

using ir::FusedKind;
using ir::NodeId;
using ir::Op;
using ir::TensorId;

constexpr ir::OpKey Prim(Op op) { return ir::Primitive(op); }

bool HasCandidateNoAllocation(const MatchContext& c, ir::OpKey key,
                              std::span<const ir::TensorDesc* const> sources,
                              std::span<const ir::TensorDesc* const> outputs,
                              std::span<const std::byte> params = {}) {
  // This matcher only asks whether any implementation exists. Keep the
  // capability/tuning/fusion filters, but avoid temporary candidate lists;
  // SelectionView builds operand facts on the stack and execution scans the
  // registry without constructing a ranked list.
  return c.view().HasCandidate(key, sources, outputs, params);
}

bool SameShape(const ir::TensorDesc& a, const ir::TensorDesc& b) {
  return a.shape().ne == b.shape().ne;
}

bool DefaultProduct(const ir::Node& n) {
  const auto p = n.Params<ir::ProductParams>();
  return p.accumulate == ir::Accumulate::kDefault && p.hint == ir::ProductHint::kNone &&
         p.arithmetic == ir::ProductArithmetic::kImplementation;
}

// Round-1 precision rewrites keep an earlier preparation's explicit BF16
// arithmetic seal. Only the same already-BF16 operands and authenticated F32
// accumulation contract may carry it through; emitters preserve ProductParams.
// The changed output storage still requires the pattern's numerical authority.
bool Bf16Round1Product(const MatchContext& c, const ir::Node& node) {
  if (DefaultProduct(node)) return true;
  const auto params = node.Params<ir::ProductParams>();
  return params.accumulate == ir::Accumulate::kDefault && params.hint == ir::ProductHint::kNone &&
         params.arithmetic == ir::ProductArithmetic::kBf16F32 &&
         c.tensor(node.src[0]).format.encoding == format::Encoding::kBF16 &&
         c.tensor(node.src[1]).format.encoding == format::Encoding::kBF16 &&
         c.view().IncumbentArithmetic(c.graph(), node) == ir::ProductArithmetic::kBf16F32;
}

// The candidates for a result of `key` over `sources` (absent ones
// included as null), shaped as `outputs`, with the match's parameters.
bool Implemented(const MatchContext& c, ir::OpKey key, std::span<const TensorId> sources,
                 std::span<const TensorId> outputs, const ir::ParamBytes& params) {
  if (sources.size() > ir::kMaxSources || outputs.size() > ir::kMaxOutputs) return false;
  std::array<const ir::TensorDesc*, ir::kMaxSources> s{};
  std::array<const ir::TensorDesc*, ir::kMaxOutputs> o{};
  for (std::size_t i = 0; i < sources.size(); ++i)
    s[i] = sources[i].valid() ? &c.tensor(sources[i]) : nullptr;
  for (std::size_t i = 0; i < outputs.size(); ++i) o[i] = &c.tensor(outputs[i]);
  return HasCandidateNoAllocation(c, key, std::span(s).first(sources.size()),
                                  std::span(o).first(outputs.size()), params);
}

// A fused kind's meaning is its decomposition, whose intermediates are
// F32: a match elides only intermediates the graph computed in F32 (or
// views of them), so fusing never drops a rounding the graph had.
bool ElidesF32(const MatchContext& c, const Match& m) {
  for (std::size_t i = 0; i + 1 < m.nodes.size(); ++i) {
    for (const TensorId o : c.node(m.nodes[i]).outputs()) {
      const ir::TensorDesc& t = c.tensor(o);
      if (!t.is_view() && t.format.encoding != format::Encoding::kF32) {
        return false;
      }
    }
  }
  return true;
}

// Whether the rewrite keeps every read of state ordered against every
// write to it. Its replacement reads what a match node read at the match's
// last node (prepared_inputs: the input at its first product), so no other
// node between a match node and the last may write a root the match node
// reads, nor read or write a root it writes (a store a cache store or an
// activation it targets; ir/graph.h orders writes by node order).
bool KeepsOrder(const MatchContext& c, const Match& m) {
  const ir::Graph& g = c.graph();
  const NodeId last = m.nodes.back();
  for (std::size_t i = 0; i + 1 < m.nodes.size(); ++i) {
    const ir::Node& node = g.node(m.nodes[i]);
    std::vector<TensorId> reads;
    for (const TensorId s : node.sources()) {
      if (s.valid()) {
        reads.push_back(g.root(s));
      }
    }
    std::vector<TensorId> writes;
    ir::ForEachWrite(g, node, [&](TensorId r) { writes.push_back(r); });
    for (std::uint32_t k = m.nodes[i].v + 1; k < last.v; ++k) {
      if (std::ranges::contains(m.nodes, NodeId{k})) {
        continue;
      }
      const ir::Node& other = g.node(NodeId{k});
      bool hazard = false;
      ir::ForEachWrite(g, other, [&](TensorId r) {
        hazard = hazard || std::ranges::contains(reads, r) || std::ranges::contains(writes, r);
      });
      for (const TensorId s : other.sources()) {
        hazard = hazard || (s.valid() && std::ranges::contains(writes, g.root(s)));
      }
      if (hazard) {
        return false;
      }
    }
  }
  return true;
}

// Sources without trailing absent optional ones.
std::vector<TensorId> Trimmed(std::vector<TensorId> sources) {
  while (!sources.empty() && !sources.back().valid()) {
    sources.pop_back();
  }
  return sources;
}

// The next node's free reader of `t` when it is the only one.
std::optional<NodeId> Next(const MatchContext& c, TensorId t) {
  const auto r = c.OnlyReader(t);
  if (!r || c.taken(*r)) {
    return std::nullopt;
  }
  return r;
}

// An RMS norm and the mul by its weight.
struct NormMul {
  NodeId norm{};
  NodeId mul{};
  TensorId x{};
  TensorId w{};
  float eps = 0.0f;
};

std::optional<NormMul> NormMulAt(const MatchContext& c, NodeId anchor) {
  const ir::Node& n = c.node(anchor);
  if (n.key != Prim(Op::kRmsNorm) || c.taken(anchor)) {
    return std::nullopt;
  }
  const TensorId normed = n.out[0];
  const auto mul = Next(c, normed);
  if (!mul) {
    return std::nullopt;
  }
  const ir::Node& m = c.node(*mul);
  if (m.key != Prim(Op::kMul)) {
    return std::nullopt;
  }
  TensorId w{};
  if (m.src[0] == normed) {
    w = m.src[1];
  } else if (m.src[1] == normed && SameShape(c.tensor(m.src[0]), c.tensor(normed))) {
    w = m.src[0];
  } else {
    return std::nullopt;
  }
  if (!SameShape(c.tensor(m.out[0]), c.tensor(normed))) {
    return std::nullopt;
  }
  return NormMul{
      .norm = anchor, .mul = *mul, .x = n.src[0], .w = w, .eps = n.Params<ir::NormParams>().eps};
}

template <typename P>
Match Fusion(std::vector<NodeId> nodes,  // NOLINT(performance-unnecessary-value-param)
             std::vector<TensorId> sources, const P& params) {
  return Match{.nodes = std::move(nodes),
               .sources = Trimmed(std::move(sources)),
               .params = ir::ToBytes(params)};
}

// Fixed-arity matchers pass stack-backed descriptors here; trailing absent
// sources are trimmed as Fusion's.
template <typename P>
std::optional<Match> Fusion(const MatchContext& /*context*/, std::span<const NodeId> nodes,
                            std::span<const TensorId> sources, const P& params) {
  std::vector<NodeId> owned_nodes;
  std::vector<TensorId> owned_sources;
  std::size_t source_count = sources.size();
  while (source_count != 0 && !sources[source_count - 1].valid()) --source_count;
  const auto retained_sources = sources.first(source_count);
  owned_nodes.assign(nodes.begin(), nodes.end());
  owned_sources.assign(retained_sources.begin(), retained_sources.end());
  Match match{.nodes = std::move(owned_nodes),
              .sources = std::move(owned_sources),
              .params = ir::ToBytes(params)};
  return match;
}

std::optional<Match> NormMulRopeMatch(const MatchContext& c, NodeId anchor) {
  const auto nm = NormMulAt(c, anchor);
  if (!nm) {
    return std::nullopt;
  }
  const TensorId product = c.node(nm->mul).out[0];
  const auto rope = Next(c, product);
  if (!rope) {
    return std::nullopt;
  }
  const ir::Node& r = c.node(*rope);
  if (r.key != Prim(Op::kRope) || r.src[0] != product ||
      !SameShape(c.tensor(r.out[0]), c.tensor(product))) {
    return std::nullopt;
  }
  const std::array nodes{nm->norm, nm->mul, *rope};
  const std::array sources{nm->x, nm->w, r.src[1], r.source(2)};
  auto fused = Fusion(c, nodes, sources,
                      ir::NormRopeParams{.eps = nm->eps, .rope = r.Params<ir::RopeParams>()});
  if (!fused) return std::nullopt;
  Match m = std::move(*fused);
  if (!Implemented(c, ir::Fused(FusedKind::kRmsNormMulRope), m.sources, r.outputs(), m.params)) {
    return std::nullopt;
  }
  return m;
}

// A head's RMS norm times its weight, then one to three plain rotations of
// consecutive sections covering the head, each by its own I32 positions:
// the multi-axis rotation (components/conditioning_blocks.cc RopeEmit).
// It also takes a widening Convert of the weight and a Cont of each
// section's packed positions where only the match reads them: neither
// rounds (own_checks: an I32 copy is not an F32 intermediate).
std::optional<Match> NormRopeSectionsMatch(const MatchContext& c, NodeId anchor) {
  const auto nm = NormMulAt(c, anchor);
  if (!nm) return std::nullopt;
  const ir::Graph& g = c.graph();
  const ir::TensorDesc& xd = c.tensor(nm->x);
  if (xd.format.encoding != format::Encoding::kF32) return std::nullopt;
  const std::uint64_t dim = xd.ne(0);
  const std::uint64_t rows = xd.ne(2);
  // The fused parameter holds four sections. Each can add one Rope and one
  // packed-position Cont, with an optional weight Convert.
  std::vector<NodeId> nodes;
  std::vector<TensorId> sources;
  nodes.push_back(nm->norm);
  nodes.push_back(nm->mul);
  TensorId w = nm->w;
  if (c.tensor(w).shape().ne != ir::ShapeOf({dim}).ne) return std::nullopt;
  if (const NodeId convert = g.producer(w); convert.valid() &&
                                            c.node(convert).key == Prim(Op::kConvert) &&
                                            !c.taken(convert) && c.OnlyReader(w) == nm->mul) {
    const TensorId wide = c.node(convert).src[0];
    if (c.tensor(wide).format.encoding == format::Encoding::kBF16 &&
        c.tensor(w).format.encoding == format::Encoding::kF32 &&
        SameShape(c.tensor(wide), c.tensor(w))) {
      nodes.push_back(convert);
      w = wide;
    }
  }
  sources.push_back(nm->x);
  sources.push_back(w);
  ir::RopeSectionsParams params{.eps = nm->eps};
  TensorId last = c.node(nm->mul).out[0];
  std::uint64_t covered = 0;
  while (covered < dim && params.sections < params.dims.size()) {
    const auto rope = Next(c, last);
    if (!rope) return std::nullopt;
    const ir::Node& r = c.node(*rope);
    if (r.key != Prim(Op::kRope) || r.src[0] != last || r.source(2).valid() ||
        !SameShape(c.tensor(r.out[0]), xd))
      return std::nullopt;
    const auto p = r.Params<ir::RopeParams>();
    // RopeSectionsParams rotate every pair of a section: a proportional
    // rotation (rotated_dims, Gemma 4's global layers from a transformers
    // config) or a Llama 3 or unrounded-YaRN one is not that fusion's.
    if ((p.mode != ir::RopeMode::kNormal && p.mode != ir::RopeMode::kNeox) || p.inverse ||
        p.rotated_dims != UINT32_MAX || p.llama3 || p.yarn_unrounded || p.table ||
        p.llama4_scaling_beta != 0.0F || p.offset != covered || p.dims == 0 || p.scale != 1.0F ||
        p.ext_factor != 0.0F || p.attn_factor != 1.0F ||
        p.sections != std::array<std::uint32_t, 4>{} ||
        (params.sections != 0 && (p.mode != params.mode || p.base != params.base)))
      return std::nullopt;
    params.mode = p.mode;
    params.base = p.base;
    params.dims.at(params.sections++) = p.dims;
    covered += p.dims;
    TensorId pos = r.src[1];
    if (c.tensor(pos).format.encoding != format::Encoding::kI32 ||
        c.tensor(pos).shape().ne != ir::ShapeOf({rows}).ne)
      return std::nullopt;
    if (const NodeId cont = g.producer(pos);
        cont.valid() && c.node(cont).key == Prim(Op::kCont) && !c.taken(cont) &&
        c.OnlyReader(pos) == *rope &&
        c.tensor(c.node(cont).src[0]).shape().ne == c.tensor(pos).shape().ne &&
        c.tensor(c.node(cont).src[0]).format.encoding == format::Encoding::kI32) {
      nodes.push_back(cont);
      pos = c.node(cont).src[0];
    }
    sources.push_back(pos);
    nodes.push_back(*rope);
    last = r.out[0];
  }
  if (covered != dim) return std::nullopt;
  std::ranges::sort(nodes);
  Match match = Fusion(std::move(nodes), std::move(sources), params);
  // Every elided intermediate but the positions' copies F32 (the
  // decomposition's), and no read moved past a write.
  for (std::size_t i = 0; i + 1 < match.nodes.size(); ++i) {
    const ir::Node& n = c.node(match.nodes[i]);
    if (n.key == Prim(Op::kCont) && c.tensor(n.out[0]).format.encoding == format::Encoding::kI32)
      continue;
    if (c.tensor(n.out[0]).format.encoding != format::Encoding::kF32) return std::nullopt;
  }
  if (!KeepsOrder(c, match) ||
      !Implemented(c, ir::Fused(FusedKind::kRmsNormMulRopeSections), match.sources,
                   c.node(match.nodes.back()).outputs(), match.params))
    return std::nullopt;
  return match;
}

std::uint64_t Bf16VectorRows(const MatchContext& c) {
  return !c.view().row_invariant() && (c.view().features() & execution::kBf16Mma) != 0U ? 8U : 16U;
}

// bf16_glu: a split SwiGLU of two products of BF16 weights (each read by
// it alone, through reshapes), whose result only products of BF16 weights
// read (through reshapes): each products' input converted to BF16 once,
// the gate and up products and the GLU recorded in BF16, its readers'
// products reading that (BF16 gate and up, SwiGluToBf16, a BF16 down
// product). The result rounds the gate, the up
// and the GLU to BF16 where the graph kept F32: a policy enables it (the
// image's).
void ContextOf(RewriteContext& c, const ir::Node& node);

struct Bf16GluPlan final : MatchDetail {
  std::array<TensorId, 2> inputs{};  // the products' distinct F32 inputs
  std::size_t input_count = 0;
};

std::optional<Match> Bf16GluMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& glu = c.node(anchor);
  if (glu.key != Prim(Op::kGlu) || c.taken(anchor) || glu.nsrc != 2 || !glu.src[1].valid())
    return std::nullopt;
  const auto gp = glu.Params<ir::GluParams>();
  if (gp.kind != ir::GluKind::kSwiGlu || gp.swapped ||
      c.tensor(glu.out[0]).format.encoding != format::Encoding::kF32)
    return std::nullopt;
  const ir::Graph& g = c.graph();
  const auto bf16_weight = [&](TensorId w) {
    const ir::TensorDesc& d = c.tensor(w);
    return d.format.encoding == format::Encoding::kBF16 &&
           d.format.layout == format::Layout::kDense && !d.is_view() &&
           c.producer(w).key == Prim(Op::kWeight);
  };
  std::vector<NodeId> nodes;
  nodes.push_back(anchor);
  auto plan = std::make_shared<Bf16GluPlan>();
  // The gate and up: reshapes back to a product, each read once.
  for (std::size_t i = 0; i < 2; ++i) {
    TensorId t = glu.src[i];
    NodeId reader = anchor;
    for (;;) {
      const NodeId at = g.producer(t);
      const ir::Node& n = c.node(at);
      if (c.taken(at) || c.OnlyReader(t) != reader) return std::nullopt;
      nodes.push_back(at);
      if (n.key == Prim(Op::kReshape)) {
        reader = at;
        t = n.src[0];
        continue;
      }
      if (n.key != Prim(Op::kMatMul) || !DefaultProduct(n) || !bf16_weight(n.src[0]) ||
          c.tensor(n.out[0]).format.encoding != format::Encoding::kF32)
        return std::nullopt;
      const TensorId x = n.src[1];
      const ir::TensorDesc& xd = c.tensor(x);
      if (xd.format.encoding != format::Encoding::kF32 || !ir::IsContiguous(xd) ||
          xd.ne(1) <= Bf16VectorRows(c))
        return std::nullopt;
      if (!std::ranges::contains(std::span(plan->inputs).first(plan->input_count), x)) {
        if (plan->input_count == plan->inputs.size()) return std::nullopt;
        plan->inputs[plan->input_count++] = x;
      }
      break;
    }
  }
  // Its readers: reshapes, then products of BF16 weights reading the
  // result as their input.
  std::vector<TensorId> frontier;
  frontier.push_back(glu.out[0]);
  std::vector<NodeId> readers;
  while (!frontier.empty()) {
    const TensorId t = frontier.back();
    frontier.pop_back();
    if (c.external(t) || c.readers(t).empty()) return std::nullopt;
    for (const NodeId r : c.readers(t)) {
      const ir::Node& n = c.node(r);
      if (c.taken(r)) return std::nullopt;
      if (n.key == Prim(Op::kReshape)) {
        nodes.push_back(r);
        frontier.push_back(n.out[0]);
      } else if (n.key == Prim(Op::kMatMul) && n.src[1] == t && n.src[0] != t &&
                 DefaultProduct(n) && bf16_weight(n.src[0])) {
        readers.push_back(r);
      } else {
        return std::nullopt;
      }
    }
  }
  // Implemented as rewritten: the products into BF16 from BF16 inputs, the
  // GLU, the readers from a BF16 input.
  const auto bf16 = [](const ir::TensorDesc& d) {
    ir::TensorDesc r = d;
    r.format.encoding = format::Encoding::kBF16;
    r.nb = ir::NaturalStrides(r.format);
    r.view_of = {};
    r.view_offset = 0;
    return r;
  };
  for (const NodeId n : nodes) {
    const ir::Node& q = c.node(n);
    if (q.key != Prim(Op::kMatMul)) continue;
    const ir::TensorDesc x = bf16(c.tensor(q.src[1]));
    const ir::TensorDesc out = bf16(c.tensor(q.out[0]));
    const std::array<const ir::TensorDesc*, 2> src{&c.tensor(q.src[0]), &x};
    const std::array<const ir::TensorDesc*, 1> o{&out};
    if (!HasCandidateNoAllocation(c, q.key, src, o, q.params)) return std::nullopt;
    const std::array<const ir::TensorDesc*, 1> xs{&c.tensor(q.src[1])};
    const std::array<const ir::TensorDesc*, 1> xo{&x};
    if (!HasCandidateNoAllocation(c, Prim(Op::kConvert), xs, xo)) return std::nullopt;
  }
  {
    const ir::TensorDesc gate = bf16(c.tensor(glu.src[0]));
    const ir::TensorDesc up = bf16(c.tensor(glu.src[1]));
    const ir::TensorDesc out = bf16(c.tensor(glu.out[0]));
    const std::array<const ir::TensorDesc*, 2> src{&gate, &up};
    const std::array<const ir::TensorDesc*, 1> o{&out};
    if (!HasCandidateNoAllocation(c, glu.key, src, o, glu.params)) return std::nullopt;
  }
  for (const NodeId r : readers) {
    const ir::Node& q = c.node(r);
    const ir::TensorDesc x = bf16(c.tensor(q.src[1]));
    const std::array<const ir::TensorDesc*, 2> src{&c.tensor(q.src[0]), &x};
    const std::array<const ir::TensorDesc*, 1> o{&c.tensor(q.out[0])};
    if (!HasCandidateNoAllocation(c, q.key, src, o, q.params)) return std::nullopt;
  }
  std::ranges::sort(nodes);
  Match m{
      .nodes = std::move(nodes), .sources = {}, .params = {}, .implementation = 0, .detail = plan};
  if (!KeepsOrder(c, m)) return std::nullopt;
  return m;
}

// `x` in BF16: converted, unless an earlier match made it so
// (split_modulate).
TensorId InBf16(ir::Builder& b, TensorId x) {
  if (b.tensor(x).format.encoding == format::Encoding::kBF16) return x;
  return b.Convert(x, format::Encoding::kBF16);
}

// Each node of a bf16_glu match made again at its own place, in BF16.
void Bf16GluRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& plan = static_cast<const Bf16GluPlan&>(*m.detail);
  const ir::Graph& g = c.original();
  const ir::Node& n = g.node(m.nodes.at(index));
  ContextOf(c, n);
  ir::Builder& b = c.builder();
  if (c.local().empty()) c.local().assign(plan.input_count, TensorId{});
  const auto in_bf16 = [](const ir::TensorDesc& d) {
    ir::TensorDesc r = d;
    r.format.encoding = format::Encoding::kBF16;
    r.nb = ir::NaturalStrides(r.format);
    r.view_of = {};
    r.view_offset = 0;
    return r;
  };
  if (n.key == Prim(Op::kReshape)) {
    c.Set(n.out[0], b.Reshape(c.Map(n.src[0]), g.tensor(n.out[0]).shape()));
    return;
  }
  if (n.key == Prim(Op::kMatMul)) {
    const auto inputs = std::span(plan.inputs).first(plan.input_count);
    const auto at = static_cast<std::size_t>(std::ranges::find(inputs, n.src[1]) - inputs.begin());
    TensorId& x = c.local().at(at);
    if (!x.valid()) x = InBf16(b, c.Map(n.src[1]));
    const std::array<TensorId, 2> src{c.Map(n.src[0]), x};
    const std::array requested{in_bf16(g.tensor(n.out[0]))};
    c.Set(n.out[0], b.Emit(n.key, n.params, src, requested)[0]);
    return;
  }
  // The GLU.
  const std::array<TensorId, 2> src{c.Map(n.src[0]), c.Map(n.src[1])};
  const std::array requested{in_bf16(g.tensor(n.out[0]))};
  c.Set(n.out[0], b.Emit(n.key, n.params, src, requested)[0]);
}

// qk_attention: the image's attention over its products (round 1): the
// query, key and value products of BF16 weights, the query's and key's
// sectioned norms and rotations (rms_norm_mul_rope_sections), their heads
// transposed for an attention of head 128 with a mask. Made: the products
// in BF16 from their input converted once, the key's norm and rotation in
// BF16, a packed mask and a rotation table shared by every attention of the
// step that reads them (RewriteContext::shared), and the attention with
// the query's norm and rotation in it (kQkAttention), recorded in BF16
// where only products of BF16 weights read it. The result rounds the
// heads to BF16: a policy enables it (the image's).
struct QkAttentionPlan final : MatchDetail {
  std::array<TensorId, 3> inputs{};  // the products' distinct F32 inputs
  std::size_t input_count = 0;
  NodeId q_rot{}, k_rot{}, attention{};
  std::array<NodeId, 3> products{};  // q, k, v
  bool bf16_out = false;
};

// `t`, read by `reader` alone, through views that are reshapes of their
// whole source (a packed view of all of a tensor's bytes) and reshapes,
// each read by the next alone: the nodes and the tensor they reshape.
std::optional<TensorId> Unreshaped(const MatchContext& c, TensorId t, NodeId reader,
                                   std::vector<NodeId>& nodes) {
  for (;;) {
    if (c.OnlyReader(t) != reader) return std::nullopt;
    const NodeId at = c.graph().producer(t);
    const ir::Node& n = c.node(at);
    const bool whole_view = n.key == Prim(Op::kView) && ir::IsContiguous(c.tensor(t)) &&
                            c.tensor(t).view_offset == 0 &&
                            ir::Elements(c.tensor(t).shape()) ==
                                ir::Elements(c.tensor(c.graph().root(n.src[0])).shape()) &&
                            !c.tensor(n.src[0]).is_view();
    if ((n.key != Prim(Op::kReshape) && !whole_view) || c.taken(at)) return t;
    nodes.push_back(at);
    reader = at;
    t = n.src[0];
  }
}

bool OnlyBf16Products(const MatchContext& c, TensorId t);

std::optional<Match> QkAttentionMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& a = c.node(anchor);
  if (a.key != Prim(Op::kAttention) || c.taken(anchor) || a.nsrc < 4 || !a.src[3].valid() ||
      a.source(4).valid())
    return std::nullopt;
  const auto ap = a.Params<ir::AttnParams>();
  if (ap.softcap != 0.0F || ap.max_bias != 0.0F || ap.window != 0 || ap.sinks || ap.sparse_any ||
      ap.n_kv_max != 0 || ap.accumulate != ir::Accumulate::kDefault)
    return std::nullopt;
  const ir::Graph& g = c.graph();
  auto plan = std::make_shared<QkAttentionPlan>();
  plan->attention = anchor;
  std::vector<NodeId> nodes;
  nodes.push_back(anchor);
  const auto bf16_weight = [&](TensorId w) {
    const ir::TensorDesc& d = c.tensor(w);
    return d.format.encoding == format::Encoding::kBF16 &&
           d.format.layout == format::Layout::kDense && !d.is_view() &&
           c.producer(w).key == Prim(Op::kWeight);
  };
  // A product of a BF16 weight whose result only `reader` reads.
  const auto product = [&](TensorId t, NodeId reader) -> std::optional<NodeId> {
    const NodeId at = g.producer(t);
    const ir::Node& n = c.node(at);
    if (c.taken(at) || c.OnlyReader(t) != reader || n.key != Prim(Op::kMatMul) ||
        !Bf16Round1Product(c, n) || !bf16_weight(n.src[0]) ||
        c.tensor(n.out[0]).format.encoding != format::Encoding::kF32)
      return std::nullopt;
    const ir::TensorDesc& x = c.tensor(n.src[1]);
    if ((x.format.encoding != format::Encoding::kF32 &&
         x.format.encoding != format::Encoding::kBF16) ||
        !ir::IsContiguous(x) || x.ne(1) <= Bf16VectorRows(c))
      return std::nullopt;
    if (!std::ranges::contains(std::span(plan->inputs).first(plan->input_count), n.src[1])) {
      if (plan->input_count == plan->inputs.size()) return std::nullopt;
      plan->inputs[plan->input_count++] = n.src[1];
    }
    return at;
  };
  // A head operand: Cont (for q and k) of the heads [D, R, H] transposed
  // from [D, H, R].
  const auto heads = [&](TensorId t, bool cont) -> std::optional<TensorId> {
    NodeId reader = anchor;
    if (cont) {
      const NodeId at = g.producer(t);
      if (c.node(at).key != Prim(Op::kCont) || c.taken(at) || c.OnlyReader(t) != reader)
        return std::nullopt;
      nodes.push_back(at);
      reader = at;
      t = c.node(at).src[0];
    }
    const NodeId perm = g.producer(t);
    const ir::Node& pn = c.node(perm);
    if (pn.key != Prim(Op::kPermute) || c.taken(perm) || c.OnlyReader(t) != reader ||
        pn.Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{0, 2, 1, 3})
      return std::nullopt;
    nodes.push_back(perm);
    auto under = Unreshaped(c, pn.src[0], perm, nodes);
    return under;
  };
  const std::uint64_t head_dim = c.tensor(a.src[0]).ne(0);
  if (head_dim == 0 || head_dim % 2 != 0 || c.tensor(a.src[1]).ne(0) != head_dim ||
      c.tensor(a.src[2]).ne(0) != head_dim) {
    return std::nullopt;
  }
  // q and k: their sectioned norms and rotations of products' heads.
  const auto rotated = [&](TensorId t, NodeId& rot, NodeId& prod) -> bool {
    const auto heads_of = heads(t, true);
    if (!heads_of) return false;
    rot = g.producer(*heads_of);
    const ir::Node& r = c.node(rot);
    if (r.key != ir::Fused(FusedKind::kRmsNormMulRopeSections) || c.taken(rot) ||
        c.tensor(*heads_of).ne(0) != head_dim)
      return false;
    const auto rp = r.Params<ir::RopeSectionsParams>();
    if (rp.mode != ir::RopeMode::kNormal) return false;
    nodes.push_back(rot);
    auto under = Unreshaped(c, r.src[0], rot, nodes);
    if (!under) return false;
    const NodeId product_reader = nodes.back() == rot ? rot : nodes.back();
    const auto p = product(*under, product_reader);
    if (!p) return false;
    prod = *p;
    nodes.push_back(prod);
    return true;
  };
  if (!rotated(a.src[0], plan->q_rot, plan->products[0]) ||
      !rotated(a.src[1], plan->k_rot, plan->products[1]))
    return std::nullopt;
  {
    const auto v = heads(a.src[2], false);
    if (!v) return std::nullopt;
    const NodeId last = nodes.back();
    const auto p = product(*v, last);
    if (!p) return std::nullopt;
    plan->products[2] = *p;
    nodes.push_back(*p);
  }
  // Its readers: products of BF16 weights through reshapes, each with a
  // candidate from a BF16 input (then BF16).
  plan->bf16_out = OnlyBf16Products(c, a.out[0]);
  std::ranges::sort(nodes);
  if (std::ranges::adjacent_find(nodes) != nodes.end()) return std::nullopt;
  // Implemented as made.
  const auto bf16 = [](ir::TensorDesc d) {
    d.format.encoding = format::Encoding::kBF16;
    d.nb = ir::NaturalStrides(d.format);
    d.view_of = {};
    d.view_offset = 0;
    return d;
  };
  for (const NodeId n : plan->products) {
    const ir::Node& q = c.node(n);
    const ir::TensorDesc x = bf16(c.tensor(q.src[1]));
    const ir::TensorDesc out = bf16(c.tensor(q.out[0]));
    const std::array<const ir::TensorDesc*, 2> src{&c.tensor(q.src[0]), &x};
    const std::array<const ir::TensorDesc*, 1> o{&out};
    if (!HasCandidateNoAllocation(c, q.key, src, o, q.params)) return std::nullopt;
  }
  const ir::Node& kr = c.node(plan->k_rot);
  {
    const ir::TensorDesc x = bf16(c.tensor(kr.src[0]));
    const ir::TensorDesc out = bf16(c.tensor(kr.out[0]));
    std::array<const ir::TensorDesc*, ir::kMaxSources> src{};
    src[0] = &x;
    for (std::size_t i = 1; i < kr.nsrc; ++i) src[i] = &c.tensor(kr.src[i]);
    const std::array<const ir::TensorDesc*, 1> o{&out};
    if (!HasCandidateNoAllocation(c, kr.key, std::span(src).first(kr.nsrc), o, kr.params))
      return std::nullopt;
  }
  const ir::Node& qr = c.node(plan->q_rot);
  const auto rope = qr.Params<ir::RopeSectionsParams>();
  // Several images (q [D, R, H, N], an image batch's): each image's rows
  // its own attention under its own mask plane ([R, R, 1, N]), the heads'
  // rows [N · R] image after image (the products' and positions' rows).
  const ir::TensorDesc& mask = c.tensor(a.src[3]);
  const ir::TensorDesc& qd = c.tensor(a.src[0]);
  const std::uint64_t rows = qd.ne(1);
  const std::uint64_t images = qd.ne(3);
  if (mask.format.encoding != format::Encoding::kF32 || mask.ne(0) != rows || mask.ne(1) != rows ||
      mask.ne(2) != 1 || mask.ne(3) != images || c.tensor(a.src[1]).ne(3) != images ||
      c.tensor(a.src[2]).ne(3) != images || c.tensor(a.src[1]).ne(1) != rows ||
      std::ranges::any_of(plan->products, [&](NodeId p) {
        return c.tensor(c.node(p).out[0]).ne(1) != rows * images;
      }))
    return std::nullopt;
  const ir::MaskPackParams mp{.cells = static_cast<std::uint32_t>((rows + 255) / 256 * 256),
                              .rows = static_cast<std::uint32_t>(rows)};
  ir::TensorDesc packed;
  packed.format =
      ir::Dense(format::Encoding::kF16, images == 1 ? ir::ShapeOf({mp.cells, mp.rows})
                                                    : ir::ShapeOf({mp.cells, mp.rows, 1, images}));
  packed.nb = ir::NaturalStrides(packed.format);
  ir::TensorDesc table;
  table.format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({2, head_dim / 2, rows * images}));
  table.nb = ir::NaturalStrides(table.format);
  {
    const std::array<const ir::TensorDesc*, 1> src{&mask};
    const std::array<const ir::TensorDesc*, 1> o{&packed};
    if (!HasCandidateNoAllocation(c, ir::Fused(FusedKind::kAttentionMaskPack), src, o,
                                  ir::ToBytes(mp)))
      return std::nullopt;
  }
  {
    std::array<const ir::TensorDesc*, ir::kMaxSources> src{};
    for (std::size_t i = 2; i < qr.nsrc; ++i) src[i - 2] = &c.tensor(qr.src[i]);
    const std::array<const ir::TensorDesc*, 1> o{&table};
    ir::RopeSectionsParams table_rope = rope;
    table_rope.eps = 0.0F;
    if (!HasCandidateNoAllocation(c, ir::Fused(FusedKind::kRopeTable),
                                  std::span(src).first(qr.nsrc - 2), o, ir::ToBytes(table_rope)))
      return std::nullopt;
  }
  {
    const ir::TensorDesc q = bf16(c.tensor(c.node(plan->products[0]).out[0]));
    const ir::TensorDesc k = bf16(c.tensor(c.node(plan->products[1]).out[0]));
    const ir::TensorDesc v = bf16(c.tensor(c.node(plan->products[2]).out[0]));
    ir::TensorDesc out = c.tensor(c.node(plan->products[0]).out[0]);
    if (plan->bf16_out) out = bf16(out);
    const std::array<const ir::TensorDesc*, 6> src{&q,    &c.tensor(qr.src[1]), &k, &v, &packed,
                                                   &table};
    const std::array<const ir::TensorDesc*, 1> o{&out};
    const ir::QkAttentionParams qp{.eps = rope.eps, .scale = ap.scale};
    if (!HasCandidateNoAllocation(c, ir::Fused(FusedKind::kQkAttention), src, o, ir::ToBytes(qp)))
      return std::nullopt;
  }
  Match m{
      .nodes = std::move(nodes), .sources = {}, .params = {}, .implementation = 0, .detail = plan};
  if (!KeepsOrder(c, m)) return std::nullopt;
  return m;
}

void QkAttentionRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& plan = static_cast<const QkAttentionPlan&>(*m.detail);
  const ir::Graph& g = c.original();
  const NodeId id = m.nodes.at(index);
  const ir::Node& n = g.node(id);
  ir::Builder& b = c.builder();
  // local: the converted inputs, then the made q, k (rotated), v.
  const std::size_t inputs = plan.input_count;
  if (c.local().empty()) c.local().assign(inputs + 3, TensorId{});
  const auto in_bf16 = [](ir::TensorDesc d) {
    d.format.encoding = format::Encoding::kBF16;
    d.nb = ir::NaturalStrides(d.format);
    d.view_of = {};
    d.view_offset = 0;
    return d;
  };
  for (std::size_t i = 0; i < 3; ++i) {
    if (id != plan.products[i]) continue;
    ContextOf(c, n);
    const auto at = static_cast<std::size_t>(
        std::ranges::find(std::span(plan.inputs).first(plan.input_count), n.src[1]) -
        std::span(plan.inputs).first(plan.input_count).begin());
    TensorId& x = c.local().at(at);
    if (!x.valid()) x = InBf16(b, c.Map(n.src[1]));
    const std::array<TensorId, 2> src{c.Map(n.src[0]), x};
    const std::array requested{in_bf16(g.tensor(n.out[0]))};
    c.local().at(inputs + i) = b.Emit(n.key, n.params, src, requested)[0];
    return;
  }
  if (id == plan.k_rot) {
    // The key's norm and rotation in BF16, over its product's heads.
    ContextOf(c, n);
    const TensorId k = c.local().at(inputs + 1);
    std::array<TensorId, ir::kMaxSources> src{};
    src[0] = b.Reshape(k, g.tensor(n.src[0]).shape());
    for (std::size_t i = 1; i < n.nsrc; ++i) src[i] = c.Map(n.src[i]);
    const std::array requested{in_bf16(g.tensor(n.out[0]))};
    c.local().at(inputs + 1) = b.Emit(n.key, n.params, std::span(src).first(n.nsrc), requested)[0];
    return;
  }
  if (id != plan.attention) return;  // an elided intermediate
  ContextOf(c, n);
  const ir::Node& qr = g.node(plan.q_rot);
  const auto rope = qr.Params<ir::RopeSectionsParams>();
  const auto rows = static_cast<std::uint32_t>(g.tensor(n.src[0]).ne(1));
  // The packed mask and the table, once for every attention reading them.
  SharedTensorKey mask_key{.kind = 0, .mask = n.src[3]};
  auto& packed = c.shared()[mask_key];
  if (!packed.valid()) {
    const ir::MaskPackParams mp{.cells = (rows + 255) / 256 * 256, .rows = rows};
    const std::array<TensorId, 1> src{c.Map(n.src[3])};
    packed = b.Fused(FusedKind::kAttentionMaskPack, src, mp)[0];
  }
  SharedTensorKey table_key{.kind = 1,
                            .base_bits = std::bit_cast<std::uint32_t>(rope.base),
                            .sections = rope.sections,
                            .mode = static_cast<std::uint8_t>(rope.mode)};
  std::array<TensorId, ir::kMaxSources - 2> positions{};
  table_key.position_count = static_cast<std::uint8_t>(qr.nsrc - 2);
  for (std::size_t i = 2; i < qr.nsrc; ++i) {
    const std::size_t active = i - 2;
    positions[active] = c.Map(qr.src[i]);
    table_key.positions[active] = qr.src[i];
    table_key.dims[active] = rope.dims.at(active);
  }
  auto& table = c.shared()[table_key];
  if (!table.valid()) {
    ir::RopeSectionsParams table_rope = rope;
    table_rope.eps = 0.0F;
    table = b.Fused(FusedKind::kRopeTable,
                    std::span<const TensorId>(positions).first(table_key.position_count),
                    table_rope)[0];
  }
  const TensorId q = c.local().at(inputs + 0);
  const TensorId k = c.local().at(inputs + 1);
  const TensorId v = c.local().at(inputs + 2);
  const auto& kd = b.tensor(k);
  const TensorId k_rows = b.Reshape(k, ir::ShapeOf({kd.ne(0) * kd.ne(1), kd.ne(2)}));
  const std::array<TensorId, 6> sources{q, c.Map(qr.src[1]), k_rows, v, packed, table};
  ir::TensorDesc out = g.tensor(g.node(plan.products[0]).out[0]);
  if (plan.bf16_out) out = in_bf16(out);
  const std::array<format::Encoding, 1> encodings{out.format.encoding};
  const ir::QkAttentionParams qp{.eps = rope.eps, .scale = n.Params<ir::AttnParams>().scale};
  const TensorId made = b.Fused(FusedKind::kQkAttention, sources, qp, encodings)[0];
  c.Set(n.out[0], b.Reshape(made, g.tensor(n.out[0]).shape()));
}

// A conditioning split between two row ranges, as the layout pass makes a
// modulation's conditioning rows (ir/layout.h): over rows [C, R], a [C]
// vector repeated over the first `split` rows, another over the rest (or
// one over all). The image's blocks share their conditioning rows: the
// match takes the rows' nodes only where `reader` alone reads them (else
// they stay for their other readers, and the fused node reads the vectors).
//
// Several images (an image batch): the rows [C, R · N] of N images, each
// image's R rows split alike, are a reshape of the split [C, R] repeated
// over the images ([C, R, N]); or the [C, R, N] repeat itself. The fused
// nodes then read rows [C, R, N] (`period` R, `images` N).
struct SplitSide {
  std::vector<NodeId> nodes;
  TensorId a{}, b{};
  std::uint32_t split = 0;
  std::uint64_t period = 0, images = 1;  // rows per image, images
};
std::optional<SplitSide> SplitRowsOf(const MatchContext& c, TensorId v, NodeId reader);
std::optional<SplitSide> SplitSideOf(const MatchContext& c, TensorId v, NodeId reader) {
  const ir::Graph& g = c.graph();
  const ir::TensorDesc& vd = c.tensor(v);
  if (c.external(v)) return std::nullopt;
  // [C, R, N]: the repeat over the images of a split [C, R].
  const auto images = [&](TensorId u, NodeId u_reader) -> std::optional<SplitSide> {
    const ir::TensorDesc& ud = c.tensor(u);
    const NodeId at = g.producer(u);
    const ir::Node& r = c.node(at);
    if (c.external(u) || ud.shape().rank != 3 || ud.ne(2) < 2 || r.key != Prim(Op::kRepeat) ||
        c.tensor(r.src[0]).shape().ne != ir::ShapeOf({ud.ne(0), ud.ne(1)}).ne)
      return std::nullopt;
    auto side = SplitRowsOf(c, r.src[0], at);
    if (!side) return std::nullopt;
    side->period = ud.ne(1);
    side->images = ud.ne(2);
    // Taken whole where nothing else reads the repeat.
    if (c.OnlyReader(u) == u_reader && !c.taken(at)) {
      side->nodes.push_back(at);
    } else {
      side->nodes.clear();
    }
    return side;
  };
  if (vd.shape().rank == 3) return images(v, reader);
  const NodeId at = g.producer(v);
  const ir::Node& n = c.node(at);
  if (vd.shape().rank <= 2 && n.key == Prim(Op::kReshape)) {
    const ir::TensorDesc& ud = c.tensor(n.src[0]);
    if (ud.shape().rank == 3 && ud.ne(0) == vd.ne(0) && ud.ne(1) * ud.ne(2) == vd.ne(1)) {
      auto side = images(n.src[0], at);
      if (!side) return std::nullopt;
      if (!side->nodes.empty() && c.OnlyReader(v) == reader && !c.taken(at)) {
        side->nodes.push_back(at);
      } else {
        side->nodes.clear();
      }
      return side;
    }
  }
  return SplitRowsOf(c, v, reader);
}
// One image's: rows [C, R].
std::optional<SplitSide> SplitRowsOf(const MatchContext& c, TensorId v, NodeId reader) {
  const ir::Graph& g = c.graph();
  const ir::TensorDesc& vd = c.tensor(v);
  if (vd.shape().rank > 2 || c.external(v)) return std::nullopt;
  const std::uint64_t cols = vd.ne(0);
  const std::uint64_t rows = vd.ne(1);
  // A [C] vector (or [C, 1]) repeated over n rows: its source. Layout
  // sinking removes an identity repeat for a one-row side; that vector
  // is already the complete side and its producer must remain intact.
  const auto repeated = [&](TensorId t, std::uint64_t n) -> std::optional<TensorId> {
    if (n == 1 && c.tensor(t).format.encoding == format::Encoding::kF32 &&
        c.tensor(t).shape().ne == ir::ShapeOf({cols}).ne)
      return t;
    const ir::Node& r = c.producer(t);
    if (r.key != Prim(Op::kRepeat) || c.tensor(t).shape().ne != ir::ShapeOf({cols, n}).ne)
      return std::nullopt;
    const ir::TensorDesc& src = c.tensor(r.src[0]);
    if (src.format.encoding != format::Encoding::kF32 || src.shape().ne != ir::ShapeOf({cols}).ne)
      return std::nullopt;
    return r.src[0];
  };
  const NodeId at = g.producer(v);
  const ir::Node& n = c.node(at);
  SplitSide side;
  std::array<std::pair<NodeId, TensorId>, 3> chain{};
  std::size_t chain_size = 0;
  if (n.key == Prim(Op::kConcat) && n.Params<ir::ConcatParams>().dim == 1) {
    const std::uint64_t first = c.tensor(n.src[0]).ne(1);
    const auto a = repeated(n.src[0], first);
    const auto b = repeated(n.src[1], rows - first);
    if (!a || !b) return std::nullopt;
    side = {.nodes = {}, .a = *a, .b = *b, .split = static_cast<std::uint32_t>(first)};
    chain[chain_size++] = {at, v};
    if (*a != n.src[0]) chain[chain_size++] = {g.producer(n.src[0]), n.src[0]};
    if (*b != n.src[1]) chain[chain_size++] = {g.producer(n.src[1]), n.src[1]};
  } else if (const auto a = repeated(v, rows)) {
    side = {.nodes = {}, .a = *a, .b = *a, .split = static_cast<std::uint32_t>(rows)};
    if (*a != v) chain[chain_size++] = {at, v};
  } else {
    return std::nullopt;
  }
  side.period = rows;
  // Taken whole where nothing else reads them.
  bool owned = c.OnlyReader(v) == reader;
  for (std::size_t k = 1; k < chain_size && owned; ++k) owned = c.OnlyReader(chain[k].second) == at;
  for (std::size_t k = 0; k < chain_size; ++k) owned = owned && !c.taken(chain[k].first);
  if (owned) {
    for (std::size_t k = 0; k < chain_size; ++k) side.nodes.push_back(chain[k].first);
  }
  return side;
}

// Every observer must already round this input to BF16 under its selected
// numerical recipe. A possible BF16 consumer alone is not authority.
// Copy() transfers the fact to each changed product's final selection.
bool OnlyBf16Products(const MatchContext& c, TensorId t) {
  std::vector<TensorId> frontier;
  frontier.push_back(t);
  while (!frontier.empty()) {
    const TensorId u = frontier.back();
    frontier.pop_back();
    if (c.external(u) || c.readers(u).empty()) return false;
    for (const NodeId r : c.readers(u)) {
      const ir::Node& n = c.node(r);
      if (n.key == Prim(Op::kReshape)) {
        frontier.push_back(n.out[0]);
        continue;
      }
      const ir::TensorDesc& w = c.tensor(n.src[0]);
      if (c.taken(r) || n.key != Prim(Op::kMatMul) || n.src[1] != u || n.src[0] == u ||
          !DefaultProduct(n) || w.format.encoding != format::Encoding::kBF16 || w.is_view() ||
          c.producer(n.src[0]).key != Prim(Op::kWeight))
        return false;
      ir::TensorDesc x = c.tensor(u);
      x.format.encoding = format::Encoding::kBF16;
      x.nb = ir::NaturalStrides(x.format);
      x.view_of = {};
      x.view_offset = 0;
      if (c.view().IncumbentArithmetic(c.graph(), n) != ir::ProductArithmetic::kBf16F32)
        return false;
      auto params = n.Params<ir::ProductParams>();
      params.arithmetic = ir::ProductArithmetic::kBf16F32;
      const std::array<const ir::TensorDesc*, 2> src{&w, &x};
      const std::array<const ir::TensorDesc*, 1> o{&c.tensor(n.out[0])};
      if (!HasCandidateNoAllocation(c, n.key, src, o, ir::ToBytes(params))) return false;
    }
  }
  return true;
}

struct SplitModulatePlan final : MatchDetail {
  bool bf16 = false;  // recorded in BF16 (OnlyBf16Products)
  // Several images' rows [C, R · N] modulated as [C, R, N] (SplitSide):
  // the input reshaped to them where it is not already (a reshape of them
  // the match takes reads them), the result reshaped back.
  std::optional<format::Shape> images;
  bool reshape_input = false;
};

// split_modulate: a layer norm times one plus a conditioning split between
// two row ranges (SplitSideOf): fused.layer_norm_modulate_split. BF16
// output is legal only when all selected consumers already perform that
// same conversion; otherwise the exact F32 result remains.
std::optional<Match> SplitModulateMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& m = c.node(anchor);
  if (m.key != Prim(Op::kMul) || c.taken(anchor)) return std::nullopt;
  for (std::size_t i = 0; i < 2; ++i) {
    const TensorId l = m.src[i];
    const TensorId sv = m.src[1 - i];
    const NodeId ln = c.graph().producer(l);
    const NodeId sc = c.graph().producer(sv);
    const ir::Node& norm = c.node(ln);
    const ir::Node& scale = c.node(sc);
    if (norm.key != Prim(Op::kLayerNorm) || scale.key != Prim(Op::kScale) || c.taken(ln) ||
        c.taken(sc) || c.OnlyReader(l) != anchor || c.OnlyReader(sv) != anchor)
      continue;
    const auto sp = scale.Params<ir::ScaleParams>();
    if (sp.scale != 1.0F || sp.bias != 1.0F) continue;
    const ir::TensorDesc& x = c.tensor(norm.src[0]);
    if (x.format.encoding != format::Encoding::kF32 || !ir::IsContiguous(x) || x.shape().rank > 3 ||
        c.tensor(m.out[0]).shape().ne != x.shape().ne)
      continue;
    const auto side = SplitSideOf(c, scale.src[0], sc);
    if (!side) continue;
    std::vector<NodeId> nodes;
    nodes.push_back(anchor);
    nodes.push_back(ln);
    nodes.push_back(sc);
    nodes.insert(nodes.end(), side->nodes.begin(), side->nodes.end());
    auto plan = std::make_shared<SplitModulatePlan>();
    TensorId input = norm.src[0];
    ir::TensorDesc rows = x;
    if (side->images > 1) {
      // Several images: the norm's rows as [C, R, N].
      const format::Shape shape = ir::ShapeOf({x.ne(0), side->period, side->images});
      if (x.ne(0) * x.ne(1) * x.ne(2) != x.ne(0) * side->period * side->images) continue;
      if (x.shape().ne != shape.ne) {
        plan->images = shape;
        const NodeId reshape_node = c.graph().producer(input);
        const ir::Node& r = c.node(reshape_node);
        if (r.key == Prim(Op::kReshape) && c.tensor(r.src[0]).shape().ne == shape.ne &&
            c.tensor(r.src[0]).format.encoding == format::Encoding::kF32 &&
            ir::IsContiguous(c.tensor(r.src[0]))) {
          input = r.src[0];
          if (c.OnlyReader(norm.src[0]) == ln && !c.taken(reshape_node) && !c.external(norm.src[0]))
            nodes.push_back(reshape_node);
        } else {
          plan->reshape_input = true;
        }
        rows.format.shape = shape;
        rows.nb = ir::NaturalStrides(rows.format);
        rows.view_of = {};
        rows.view_offset = 0;
      }
    } else if (x.shape().rank > 2 || side->period != x.ne(1)) {
      continue;
    }
    std::ranges::sort(nodes);
    const ir::SplitModulateParams params{.eps = norm.Params<ir::NormParams>().eps,
                                         .split = side->split};
    Match match;
    match.nodes = std::move(nodes);
    match.sources.push_back(input);
    match.sources.push_back(side->a);
    match.sources.push_back(side->b);
    match.params = ir::ToBytes(params);
    ir::TensorDesc out = c.tensor(m.out[0]);
    if (OnlyBf16Products(c, m.out[0])) {
      plan->bf16 = true;
      out.format.encoding = format::Encoding::kBF16;
      out.nb = ir::NaturalStrides(out.format);
    }
    if (plan->images) {
      out.format.shape = *plan->images;
      out.nb = ir::NaturalStrides(out.format);
      out.view_of = {};
      out.view_offset = 0;
    }
    std::array<const ir::TensorDesc*, 3> src{&rows, &c.tensor(side->a), &c.tensor(side->b)};
    const std::array<const ir::TensorDesc*, 1> o{&out};
    if (!HasCandidateNoAllocation(c, ir::Fused(FusedKind::kLayerNormModulateSplit), src, o,
                                  match.params))
      continue;
    if (!ElidesF32(c, match) || !KeepsOrder(c, match)) continue;
    match.detail = std::move(plan);
    return match;
  }
  return std::nullopt;
}

// The modulation recorded in BF16 where only BF16 products read it.
void SplitModulateRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  const auto& plan = static_cast<const SplitModulatePlan&>(*m.detail);
  const ir::Node& last = c.original().node(m.nodes.back());
  ContextOf(c, last);
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  if (plan.reshape_input && plan.images) sources[0] = c.builder().Reshape(sources[0], *plan.images);
  const std::array encodings{plan.bf16 ? format::Encoding::kBF16 : format::Encoding::kF32};
  const ir::Outputs outs =
      c.builder().FusedBytes(FusedKind::kLayerNormModulateSplit,
                             std::span(sources).first(m.sources.size()), m.params, encodings);
  c.Set(last.out[0], plan.images
                         ? c.builder().Reshape(outs[0], c.original().tensor(last.out[0]).shape())
                         : outs[0]);
}

// split_gated_residual: carry + branch · tanh of a conditioning split
// between two row ranges: fused.gated_residual_split.
std::optional<Match> SplitGatedResidualMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& add = c.node(anchor);
  if (add.key != Prim(Op::kAdd) || c.taken(anchor)) return std::nullopt;
  const ir::Graph& g = c.graph();
  for (std::size_t i = 0; i < 2; ++i) {
    const TensorId carry = add.src[i];
    const TensorId mt = add.src[1 - i];
    const NodeId mn = g.producer(mt);
    const ir::Node& mul = c.node(mn);
    if (mul.key != Prim(Op::kMul) || c.taken(mn) || c.OnlyReader(mt) != anchor) continue;
    for (std::size_t j = 0; j < 2; ++j) {
      const TensorId branch = mul.src[j];
      const TensorId tt = mul.src[1 - j];
      const NodeId tn = g.producer(tt);
      const ir::Node& tanh = c.node(tn);
      if (tanh.key != Prim(Op::kUnary) || c.taken(tn) || c.OnlyReader(tt) != mn ||
          tanh.Params<ir::UnaryParams>().fn != ir::UnaryFn::kTanh)
        continue;
      const ir::TensorDesc& cd = c.tensor(carry);
      const ir::TensorDesc& bd = c.tensor(branch);
      if (cd.format.encoding != format::Encoding::kF32 || cd.shape().rank > 3 ||
          !ir::IsContiguous(cd) || !ir::IsContiguous(bd) || bd.shape().ne != cd.shape().ne ||
          c.tensor(add.out[0]).shape().ne != cd.shape().ne)
        continue;
      const auto side = SplitSideOf(c, tanh.src[0], tn);
      // Several images' rows: [C, R, N], as the side's.
      if (!side ||
          (cd.shape().rank == 3 &&
           cd.shape().ne != ir::ShapeOf({cd.ne(0), side->period, side->images}).ne) ||
          (cd.shape().rank <= 2 && (side->images != 1 || side->period != cd.ne(1))))
        continue;
      std::vector<NodeId> nodes;
      nodes.push_back(anchor);
      nodes.push_back(mn);
      nodes.push_back(tn);
      nodes.insert(nodes.end(), side->nodes.begin(), side->nodes.end());
      std::ranges::sort(nodes);
      Match match;
      match.nodes = std::move(nodes);
      match.sources.insert(match.sources.end(), {carry, branch, side->a, side->b});
      match.params = ir::ToBytes(ir::SplitModulateParams{.eps = 0.0F, .split = side->split});
      if (!Implemented(c, ir::Fused(FusedKind::kGatedResidualSplit), match.sources, add.outputs(),
                       match.params) ||
          !ElidesF32(c, match) || !KeepsOrder(c, match))
        continue;
      return match;
    }
  }
  return std::nullopt;
}

// split_gated_residual_modulate (round 1): a split gated residual and the
// split modulation of its sum, one split: fused.gated_residual_modulate_split,
// the sum still an output (the next residual's carry reads it). With the
// option bf16_residual (a policy's, the image's: rounding there), the sum
// in BF16 where only later residuals read it, as their carry.
//
// Version 2: the modulation may read a range of the sum's rows (a view of
// whole rows, copied or not: the image's output norm over its latent rows,
// the text rows before them dropped). Norm and modulation are row-wise, so
// the fused node modulates every row and its readers read the range of
// them; its split is the residual's, where the modulation's (counted from
// the range's first row) selects the same vectors. The sum nothing else
// reads is then recorded in BF16 (never read, its rounding is none).
struct SplitResidualPlan final : MatchDetail {
  bool bf16_sum = false;
  // A range: its first row and row count (rows == 0: the whole sum).
  std::uint64_t first = 0;
  std::uint64_t rows = 0;
};
// The descriptor of rows [first, first + rows) of the contiguous [C, R]
// `whole`, as a view.
ir::TensorDesc RowRange(const ir::TensorDesc& whole, std::uint64_t first, std::uint64_t rows) {
  ir::TensorDesc d = whole;
  d.format.shape.ne[1] = rows;
  d.nb = ir::NaturalStrides(d.format);
  d.view_offset = first * d.nb[1];
  return d;
}
std::optional<Match> SplitGatedResidualModulateMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& m = c.node(anchor);
  if (m.key != ir::Fused(FusedKind::kLayerNormModulateSplit) || c.taken(anchor))
    return std::nullopt;
  // The modulation's input: the sum, or a range of its rows (a view, then
  // perhaps a copy of it, each read by the next alone).
  std::array<NodeId, 2> between{};
  std::size_t between_count = 0;
  TensorId x = m.src[0];
  for (int link = 0; link < 2; ++link) {
    const NodeId p = c.graph().producer(x);
    const ir::Node& n = c.node(p);
    if ((n.key != Prim(Op::kView) && n.key != Prim(Op::kCont)) || c.taken(p) ||
        c.external(n.out[0]) ||
        c.OnlyReader(n.out[0]) != (between_count == 0 ? anchor : between[0]))
      break;
    if (between_count == between.size()) return std::nullopt;
    for (std::size_t i = between_count; i > 0; --i) between[i] = between[i - 1];
    between[0] = p;
    ++between_count;
    x = n.src[0];
  }
  const NodeId at = c.graph().producer(x);
  const ir::Node& g = c.node(at);
  if (g.key != ir::Fused(FusedKind::kGatedResidualSplit) || c.taken(at)) return std::nullopt;
  const auto gp = g.Params<ir::SplitModulateParams>();
  const auto mp = m.Params<ir::SplitModulateParams>();
  const ir::TensorDesc& sum = c.tensor(g.out[0]);
  std::uint64_t first = 0;
  std::uint64_t rows = 0;
  if (between_count != 0) {
    // One view of whole rows of the packed sum; a copy only of all of it.
    // The modulation of the range alone is the step's (a view of every
    // row's then stands for it): never one the step returns or keeps.
    if (c.external(m.out[0])) return std::nullopt;
    const ir::Node& v = c.node(between[0]);
    const ir::TensorDesc& vd = c.tensor(v.out[0]);
    if (v.key != Prim(Op::kView) || vd.view_of != c.graph().root(g.out[0]) ||
        !ir::IsContiguous(sum) || sum.is_view() || sum.ne(2) != 1 || sum.ne(3) != 1 ||
        vd.ne(0) != sum.ne(0) || vd.ne(2) != 1 || vd.ne(3) != 1 ||
        vd.format !=
            [&] {
              auto f = sum.format;
              f.shape = vd.format.shape;
              return f;
            }() ||
        vd.nb[1] != sum.nb[1] || vd.view_offset % sum.nb[1] != 0)
      return std::nullopt;
    first = vd.view_offset / sum.nb[1];
    rows = vd.ne(1);
    if (rows == 0 || first + rows > sum.ne(1) || !ir::IsContiguous(vd)) return std::nullopt;
    if (between_count == 2) {
      const ir::TensorDesc& copy = c.tensor(c.node(between[1]).out[0]);
      if (copy.format != vd.format || copy.is_view()) return std::nullopt;
    }
    // The modulation's rows below its split take a: those below the
    // residual's split counted from the range's first row, or one vector.
    const auto clamp = [&](std::int64_t v) {
      return std::clamp<std::int64_t>(v, 0, static_cast<std::int64_t>(rows));
    };
    if (m.src[1] != m.src[2] && clamp(mp.split) != clamp(static_cast<std::int64_t>(gp.split) -
                                                         static_cast<std::int64_t>(first)))
      return std::nullopt;
  } else if (gp.split != mp.split) {
    return std::nullopt;
  }
  // Made at the modulation's place: nothing between reads the sum.
  for (const NodeId r : c.readers(g.out[0]))
    if (r.v < anchor.v && (between_count == 0 || r != between[0])) return std::nullopt;
  ir::SplitModulateParams params = mp;
  params.split = gp.split;
  Match match;
  match.nodes.push_back(at);
  for (std::size_t i = 0; i < between_count; ++i) match.nodes.push_back(between[i]);
  match.nodes.push_back(anchor);
  match.sources.insert(match.sources.end(),
                       {g.src[0], g.src[1], g.src[2], g.src[3], m.src[1], m.src[2]});
  match.params = ir::ToBytes(params);
  // The modulation of every row (the range's readers read a view of it).
  ir::TensorDesc modulated = c.tensor(m.out[0]);
  if (between_count != 0) {
    modulated.format.shape.ne[1] = sum.ne(1);
    modulated.nb = ir::NaturalStrides(modulated.format);
    for (const NodeId r : c.readers(m.out[0])) {
      const ir::Node& n = c.node(r);
      const ir::TensorDesc range = RowRange(modulated, first, rows);
      std::array<const ir::TensorDesc*, ir::kMaxSources> src{};
      std::array<const ir::TensorDesc*, ir::kMaxOutputs> out{};
      for (std::size_t i = 0; i < n.nsrc; ++i) {
        const TensorId t = n.src[i];
        if (!t.valid()) {
          src[i] = nullptr;
        } else if (t == m.out[0]) {
          src[i] = &range;
        } else {
          src[i] = &c.tensor(t);
        }
      }
      for (std::size_t i = 0; i < n.nout; ++i) out[i] = &c.tensor(n.out[i]);
      if (!HasCandidateNoAllocation(c, n.key, std::span(src).first(n.nsrc),
                                    std::span(out).first(n.nout), n.params))
        return std::nullopt;
    }
  }
  std::array<const ir::TensorDesc*, 6> src{};
  for (std::size_t i = 0; i < match.sources.size(); ++i) src[i] = &c.tensor(match.sources[i]);
  if (!HasCandidateNoAllocation(c, ir::Fused(FusedKind::kGatedResidualModulateSplit), src,
                                std::array<const ir::TensorDesc*, 2>{&sum, &modulated},
                                match.params) ||
      !KeepsOrder(c, match))
    return std::nullopt;
  auto plan = std::make_shared<SplitResidualPlan>();
  plan->first = first;
  plan->rows = between.empty() ? 0 : rows;
  if (!Disabled(c.view().policy(), "bf16_residual") && !c.external(g.out[0])) {
    ir::TensorDesc bf16 = sum;
    bf16.format.encoding = format::Encoding::kBF16;
    bf16.nb = ir::NaturalStrides(bf16.format);
    bf16.view_of = {};
    bf16.view_offset = 0;
    bool readers = true;
    for (const NodeId r : c.readers(g.out[0])) {
      if (r == anchor || std::ranges::contains(std::span(between).first(between_count), r))
        continue;
      const ir::Node& n = c.node(r);
      if (n.key != ir::Fused(FusedKind::kGatedResidualSplit) || n.src[0] != g.out[0] ||
          n.src[1] == g.out[0]) {
        readers = false;
        break;
      }
      std::array<const ir::TensorDesc*, ir::kMaxSources> rs{};
      rs[0] = &bf16;
      for (std::size_t i = 1; i < n.nsrc; ++i) rs[i] = &c.tensor(n.src[i]);
      const std::array<const ir::TensorDesc*, 1> o{&c.tensor(n.out[0])};
      readers = HasCandidateNoAllocation(c, n.key, std::span(rs).first(n.nsrc), o, n.params);
      if (!readers) break;
    }
    if (readers) {
      const std::array<const ir::TensorDesc*, 2> o{&bf16, &modulated};
      const bool supported = HasCandidateNoAllocation(
          c, ir::Fused(FusedKind::kGatedResidualModulateSplit), src, o, match.params);
      if (supported) {
        if (c.view().Qualification(NumericalChange::kBf16ResidualCarry, c.graph(), m) ||
            std::ranges::contains(c.view().policy().numerical_candidates,
                                  NumericalChange::kBf16ResidualCarry)) {
          plan->bf16_sum = true;
          match.numerical_change = NumericalChange::kBf16ResidualCarry;
        } else {
          match.unqualified_numerical = NumericalChange::kBf16ResidualCarry;
        }
      }
    }
  }
  match.detail = std::move(plan);
  return match;
}

// Both outputs at the modulation's place, the modulation in its encoding
// (and a range of its rows a view of them).
void SplitGatedResidualModulateRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  const ir::Graph& g = c.original();
  const ir::Node& gated = g.node(m.nodes.front());
  const ir::Node& last = g.node(m.nodes.back());
  ContextOf(c, last);
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  const auto& plan = static_cast<const SplitResidualPlan&>(*m.detail);
  const std::array encodings{plan.bf16_sum ? format::Encoding::kBF16 : format::Encoding::kF32,
                             g.tensor(last.out[0]).format.encoding};
  const ir::Outputs outs =
      c.builder().FusedBytes(FusedKind::kGatedResidualModulateSplit,
                             std::span(sources).first(m.sources.size()), m.params, encodings);
  c.Set(gated.out[0], outs[0]);
  if (plan.rows == 0) {
    c.Set(last.out[0], outs[1]);
    return;
  }
  const ir::TensorDesc range = RowRange(c.builder().tensor(outs[1]), plan.first, plan.rows);
  c.Set(last.out[0], c.builder().View(outs[1], range.format.shape, range.nb, range.view_offset));
}

// An ordinary dense product only. Numerical authority is checked by the
// common matcher boundary; diagnostic candidate policy remains unqualified.
std::optional<Match> I16ProductMatch(const MatchContext& c, NodeId anchor) {
  const auto& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor) || !DefaultProduct(p)) return std::nullopt;
  const auto& w = c.tensor(p.src[0]);
  const auto& x = c.tensor(p.src[1]);
  const auto& y = c.tensor(p.out[0]);
  // Keep I16 activations for 1..4 rows of Q8_0 products (and 1..8 rows in
  // Phase::kScore: the v0.9.0 Q8_1 activation-requantized dense path fails
  // Gemma 4 26B likelihood scoring at 6 rows, while for decode/verify past
  // 4 rows tensor-core ggml.mul_mat.mmq is 2.98x faster on GB10).
  // Row-invariant plans (D-092 exact verify) must match the one-row decode's
  // arithmetic through 16 rows.
  const bool score = c.shape() != nullptr && c.shape()->phase == Phase::kScore;
  const std::uint64_t max_rows = c.view().row_invariant() ? 16U : (score ? 8U : 4U);
  if (w.format.encoding != format::Encoding::kQ8_0 ||
      w.format.layout != format::Layout::kGgmlBlocks ||
      x.format.encoding != format::Encoding::kF32 || y.format.encoding != format::Encoding::kF32 ||
      x.ne(1) == 0 || x.ne(1) > max_rows || w.ne(0) == 0 || w.ne(0) % 32 || w.ne(2) != 1 ||
      w.ne(3) != 1 || x.ne(2) != 1 || x.ne(3) != 1)
    return std::nullopt;
  auto params = p.Params<ir::ProductParams>();
  params.arithmetic = ir::ProductArithmetic::kBlock32I16F32;
  const std::array<const ir::TensorDesc*, 2> src{&w, &x};
  const std::array<const ir::TensorDesc*, 1> out{&y};
  if (!HasCandidateNoAllocation(c, p.key, src, out, std::as_bytes(std::span(&params, 1))))
    return std::nullopt;
  Match match;
  match.nodes.push_back(anchor);
  return match;
}
void I16ProductRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& p = c.original().node(m.nodes.front());
  ContextOf(c, p);
  auto params = p.Params<ir::ProductParams>();
  params.arithmetic = ir::ProductArithmetic::kBlock32I16F32;
  const std::array src{c.Map(p.src[0]), c.Map(p.src[1])};
  const std::array out{c.original().tensor(p.out[0])};
  c.Set(p.out[0], c.builder().Emit(p.key, ir::ToBytes(params), src, out)[0]);
}

// G5: a float product the graph computes in F32 on cuBLAS (F32 weights, or
// F16/BF16 weights under F32 accumulation) with TF32 multiplicands, where its
// component, role and device are qualified (kTf32ProductInput). The rewrite
// changes only the product's arithmetic; its operands and output stay.
std::optional<Match> Tf32ProductMatch(const MatchContext& c, NodeId anchor) {
  const auto& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor)) return std::nullopt;
  // A row-invariant step (an exact verify) and a step of several one-row
  // owners under owner_row_invariant (each owner's row its solo arithmetic,
  // which for these products is MMVF's exact F32) keep their products.
  // Without this, Qwen3.8's joined C4 decode waves lost their owner products
  // and ran as four separate steps (3.1x slower; docs/experiments/m35-g5-tf32).
  if (c.view().row_invariant()) return std::nullopt;
  if (const auto* shape = c.shape();
      shape != nullptr && shape->segments.size() > 1 &&
      !Disabled(c.view().policy(), "owner_row_invariant") &&
      std::ranges::all_of(shape->segments, [](const auto& s) { return s.rows == 1; }))
    return std::nullopt;
  auto params = p.Params<ir::ProductParams>();
  if (params.arithmetic != ir::ProductArithmetic::kImplementation ||
      params.hint != ir::ProductHint::kNone)
    return std::nullopt;
  // Only qualified sites (or an explicit candidate policy) are offered, so an
  // ungranted F32 product (every other model's routers and gates) adds no
  // missing-qualification report: those sites declare no product.tf32 need.
  if (!c.view().Qualification(NumericalChange::kTf32ProductInput, c.graph(), p) &&
      !std::ranges::contains(c.view().policy().numerical_candidates,
                             NumericalChange::kTf32ProductInput))
    return std::nullopt;
  const auto& w = c.tensor(p.src[0]);
  const auto& x = c.tensor(p.src[1]);
  const auto& y = c.tensor(p.out[0]);
  const bool f32 = w.format.encoding == format::Encoding::kF32;
  const bool widened = (w.format.encoding == format::Encoding::kF16 ||
                        w.format.encoding == format::Encoding::kBF16) &&
                       params.accumulate == ir::Accumulate::kF32;
  if ((!f32 && !widened) || w.format.layout != format::Layout::kDense ||
      x.format.encoding != format::Encoding::kF32 || x.format.layout != format::Layout::kDense ||
      y.format.encoding != format::Encoding::kF32)
    return std::nullopt;
  params.arithmetic = ir::ProductArithmetic::kTf32F32;
  const std::array<const ir::TensorDesc*, 2> src{&w, &x};
  const std::array<const ir::TensorDesc*, 1> out{&y};
  if (!HasCandidateNoAllocation(c, p.key, src, out, std::as_bytes(std::span(&params, 1))))
    return std::nullopt;
  Match match;
  match.nodes.push_back(anchor);
  return match;
}
void Tf32ProductRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& p = c.original().node(m.nodes.front());
  ContextOf(c, p);
  auto params = p.Params<ir::ProductParams>();
  params.arithmetic = ir::ProductArithmetic::kTf32F32;
  const std::array src{c.Map(p.src[0]), c.Map(p.src[1])};
  const std::array out{c.original().tensor(p.out[0])};
  c.Set(p.out[0], c.builder().Emit(p.key, ir::ToBytes(params), src, out)[0]);
}

// F12-MLX-SPEED: 4-bit bias-mode BF16 affine decode products (1..16 rows) with
// single-part BF16 input rounding (AffineVectorKernel<__nv_bfloat16>), gated by
// D-126 NumericalChange::kBf16VectorProductInput. Never runs on row_invariant
// verify plans.
bool AffineBf16VectorWeight(const ir::TensorDesc& w) {
  return w.format.encoding == format::Encoding::kAffine &&
         w.format.layout == format::Layout::kSplit && !w.format.params.f16_activations &&
         !w.format.params.zero_point && w.format.params.bits == 4;
}
std::optional<Match> Bf16VectorProductMatch(const MatchContext& c, NodeId anchor) {
  const auto& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || p.nsrc != 2 || p.nout != 1 || c.taken(anchor))
    return std::nullopt;
  if (c.view().row_invariant()) return std::nullopt;
  auto params = p.Params<ir::ProductParams>();
  if (params.arithmetic != ir::ProductArithmetic::kImplementation ||
      params.hint != ir::ProductHint::kNone)
    return std::nullopt;
  const auto& w = c.tensor(p.src[0]);
  const auto& x = c.tensor(p.src[1]);
  const auto& y = c.tensor(p.out[0]);
  if (!AffineBf16VectorWeight(w) || x.format.encoding != format::Encoding::kF32 ||
      x.format.layout != format::Layout::kDense || y.format.encoding != format::Encoding::kF32 ||
      x.ne(1) < 1 || x.ne(1) > 16)
    return std::nullopt;
  if (!c.view().Qualification(NumericalChange::kBf16VectorProductInput, c.graph(), p) &&
      !std::ranges::contains(c.view().policy().numerical_candidates,
                             NumericalChange::kBf16VectorProductInput))
    return std::nullopt;
  params.arithmetic = ir::ProductArithmetic::kBf16F32;
  const std::array<const ir::TensorDesc*, 2> src{&w, &x};
  const std::array<const ir::TensorDesc*, 1> out{&y};
  if (!HasCandidateNoAllocation(c, p.key, src, out, std::as_bytes(std::span(&params, 1))))
    return std::nullopt;
  Match match;
  match.nodes.push_back(anchor);
  return match;
}
void Bf16VectorProductRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& p = c.original().node(m.nodes.front());
  ContextOf(c, p);
  auto params = p.Params<ir::ProductParams>();
  params.arithmetic = ir::ProductArithmetic::kBf16F32;
  const std::array src{c.Map(p.src[0]), c.Map(p.src[1])};
  const std::array out{c.original().tensor(p.out[0])};
  c.Set(p.out[0], c.builder().Emit(p.key, ir::ToBytes(params), src, out)[0]);
}

std::optional<Match> Bf16VectorGluMatch(const MatchContext& c, NodeId anchor) {
  const auto& p = c.node(anchor);
  if (p.key != ir::Fused(FusedKind::kMatMulGlu) || p.nsrc != 3 || p.nout != 1 || c.taken(anchor))
    return std::nullopt;
  if (c.view().row_invariant()) return std::nullopt;
  auto params = p.Params<ir::GluParams>();
  if (params.arithmetic != ir::ProductArithmetic::kImplementation) return std::nullopt;
  const auto& gate = c.tensor(p.src[0]);
  const auto& up = c.tensor(p.src[1]);
  const auto& x = c.tensor(p.src[2]);
  const auto& y = c.tensor(p.out[0]);
  if (!AffineBf16VectorWeight(gate) || !AffineBf16VectorWeight(up) ||
      x.format.encoding != format::Encoding::kF32 || x.format.layout != format::Layout::kDense ||
      y.format.encoding != format::Encoding::kF32 || x.ne(1) < 1 || x.ne(1) > 16)
    return std::nullopt;
  const bool candidate = std::ranges::contains(c.view().policy().numerical_candidates,
                                               NumericalChange::kBf16VectorProductInput);
  if (!candidate &&
      (!c.view().Qualification(NumericalChange::kBf16VectorProductInput, c.graph(), p, 0) ||
       !c.view().Qualification(NumericalChange::kBf16VectorProductInput, c.graph(), p, 1)))
    return std::nullopt;
  params.arithmetic = ir::ProductArithmetic::kBf16F32;
  const std::array<const ir::TensorDesc*, 3> src{&gate, &up, &x};
  const std::array<const ir::TensorDesc*, 1> out{&y};
  if (!HasCandidateNoAllocation(c, p.key, src, out, std::as_bytes(std::span(&params, 1))))
    return std::nullopt;
  Match match;
  match.nodes.push_back(anchor);
  return match;
}
void Bf16VectorGluRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& p = c.original().node(m.nodes.front());
  ContextOf(c, p);
  auto params = p.Params<ir::GluParams>();
  params.arithmetic = ir::ProductArithmetic::kBf16F32;
  const std::array src{c.Map(p.src[0]), c.Map(p.src[1]), c.Map(p.src[2])};
  const std::array out{c.original().tensor(p.out[0])};
  c.Set(p.out[0], c.builder().Emit(p.key, ir::ToBytes(params), src, out)[0]);
}

// INK-8: MXFP8 routed-expert products (Op::kMatMulId) on sm_121 quantize their
// F32 activations to MXFP8 E4M3 (W8A8) only when D-126 product.selected_mxfp8_input
// is qualified and D-130 declared_fp8_inputs is active (honoring the alias's
// fp8_activation_encoding = "bf16" opt-out).
std::optional<Match> SelectedMxfp8ProductMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMulId) || p.nsrc != 3 || p.nout != 1 || c.taken(anchor)) {
    return std::nullopt;
  }
  if (!c.view().policy().products.declared_fp8_inputs) return std::nullopt;
  auto params = p.Params<ir::ProductParams>();
  if (params.arithmetic != ir::ProductArithmetic::kImplementation ||
      params.hint != ir::ProductHint::kNone) {
    return std::nullopt;
  }
  if (!c.view().Qualification(NumericalChange::kMxfp8ProductInput, c.graph(), p) &&
      !std::ranges::contains(c.view().policy().numerical_candidates,
                             NumericalChange::kMxfp8ProductInput)) {
    return std::nullopt;
  }
  const auto& w = c.tensor(p.src[0]);
  const auto& x = c.tensor(p.src[1]);
  const auto& ids = c.tensor(p.src[2]);
  const auto& y = c.tensor(p.out[0]);
  const auto* ref = std::get_if<ir::WeightRef>(&w.binding);
  if (!ref || !ref->expert_array || w.format.encoding != format::Encoding::kMxfp8 ||
      x.format.encoding != format::Encoding::kF32 ||
      ids.format.encoding != format::Encoding::kI32 ||
      y.format.encoding != format::Encoding::kF32) {
    return std::nullopt;
  }
  params.arithmetic = ir::ProductArithmetic::kMxfp8F32;
  const std::array<const ir::TensorDesc*, 3> src{&w, &x, &ids};
  const std::array<const ir::TensorDesc*, 1> out{&y};
  if (!HasCandidateNoAllocation(c, p.key, src, out, std::as_bytes(std::span(&params, 1)))) {
    return std::nullopt;
  }
  Match match;
  match.nodes.push_back(anchor);
  return match;
}
void SelectedMxfp8ProductRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& p = c.original().node(m.nodes.front());
  ContextOf(c, p);
  auto params = p.Params<ir::ProductParams>();
  params.arithmetic = ir::ProductArithmetic::kMxfp8F32;
  const std::array src{c.Map(p.src[0]), c.Map(p.src[1]), c.Map(p.src[2])};
  const std::array out{c.original().tensor(p.out[0])};
  c.Set(p.out[0], c.builder().Emit(p.key, ir::ToBytes(params), src, out)[0]);
}

// W75-Glue: Dense trellis products (Op::kMatMul) quantize activations and
// reconstructed tiles to MXFP8 E4M3 when D-126 product.mxfp8_input is qualified
// (or candidate_numerics mxfp8_product_input) and a capable backend
// (kHwFp8 | kBlockScaledMma, m >= 128, 128-aligned) exists.
std::optional<Match> TrellisMxfp8ProductMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || p.nsrc != 2 || p.nout != 1 || c.taken(anchor)) {
    return std::nullopt;
  }
  auto params = p.Params<ir::ProductParams>();
  if (params.accumulate != ir::Accumulate::kDefault ||
      params.arithmetic != ir::ProductArithmetic::kImplementation ||
      params.hint != ir::ProductHint::kNone) {
    return std::nullopt;
  }
  if (!c.view().Qualification(NumericalChange::kMxfp8ProductInput, c.graph(), p) &&
      !std::ranges::contains(c.view().policy().numerical_candidates,
                             NumericalChange::kMxfp8ProductInput)) {
    return std::nullopt;
  }
  const auto& w = c.tensor(p.src[0]);
  const auto& x = c.tensor(p.src[1]);
  const auto& y = c.tensor(p.out[0]);
  if (!std::holds_alternative<ir::WeightRef>(w.binding) ||
      w.format.encoding != format::Encoding::kExl3Trellis ||
      w.format.layout != format::Layout::kExl3Tiles ||
      (x.format.encoding != format::Encoding::kF32 &&
       x.format.encoding != format::Encoding::kF16) ||
      (y.format.encoding != format::Encoding::kF32 &&
       y.format.encoding != format::Encoding::kF16)) {
    return std::nullopt;
  }
  params.arithmetic = ir::ProductArithmetic::kMxfp8F32;
  const std::array<const ir::TensorDesc*, 2> src{&w, &x};
  const std::array<const ir::TensorDesc*, 1> out{&y};
  if (!HasCandidateNoAllocation(c, p.key, src, out, std::as_bytes(std::span(&params, 1)))) {
    return std::nullopt;
  }
  Match match;
  match.nodes.push_back(anchor);
  return match;
}
void TrellisMxfp8ProductRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& p = c.original().node(m.nodes.front());
  ContextOf(c, p);
  auto params = p.Params<ir::ProductParams>();
  params.arithmetic = ir::ProductArithmetic::kMxfp8F32;
  const std::array src{c.Map(p.src[0]), c.Map(p.src[1])};
  const std::array out{c.original().tensor(p.out[0])};
  c.Set(p.out[0], c.builder().Emit(p.key, ir::ToBytes(params), src, out)[0]);
}

// VEncFA: a maskless F32 attention (the encoder towers' bidirectional
// attention.spatial) reads its K and V rounded to F16, so a flash kernel
// (F32 query, F16 K/V, F32 result) computes it instead of the quadratic
// product/softmax decomposition, where its component, head size and device
// are qualified (kF16AttentionOperands). Without a grant (or a candidate for
// the rewritten attention and both conversions) the exact path stays.
struct F16AttentionDetail final : MatchDetail {
  TensorId q_src{};
  TensorId k_src{};
  TensorId v_src{};
};
ir::TensorDesc F16Operand(const ir::TensorDesc& source) {
  ir::TensorDesc rounded;
  rounded.format = ir::Dense(format::Encoding::kF16, source.shape());
  rounded.nb = ir::NaturalStrides(rounded.format);
  return rounded;
}
ir::TensorDesc PermuteHeadDesc(const ir::TensorDesc& src, TensorId view_of) {
  ir::TensorDesc out = src;
  out.format.shape.ne = {src.ne(0), src.ne(2), src.ne(1), src.ne(3)};
  out.nb = {src.nb[0], src.nb[2], src.nb[1], src.nb[3]};
  out.view_of = view_of;
  return out;
}
std::optional<Match> F16AttentionMatchImpl(const MatchContext& c, NodeId anchor,
                                           NumericalChange change, std::uint64_t min_q_rows) {
  const auto& a = c.node(anchor);
  if (a.key != Prim(Op::kAttention) || c.taken(anchor) || a.nsrc != 3 || a.source(3).valid() ||
      a.source(4).valid())
    return std::nullopt;
  auto params = a.Params<ir::AttnParams>();
  if (params.softcap != 0.0F || params.max_bias != 0.0F || params.window != 0 || params.sinks ||
      params.sparse_any || params.n_kv_max != 0)
    return std::nullopt;
  if (!c.view().NumericallyQualified(change, c.graph(), a) &&
      !std::ranges::contains(c.view().policy().numerical_candidates, change))
    return std::nullopt;
  const auto& q = c.tensor(a.src[0]);
  const auto& k = c.tensor(a.src[1]);
  const auto& v = c.tensor(a.src[2]);
  const auto& y = c.tensor(a.out[0]);
  if (q.ne(1) < min_q_rows) return std::nullopt;
  const auto f32 = [](const ir::TensorDesc& t) {
    return t.format.encoding == format::Encoding::kF32 && t.format.layout == format::Layout::kDense;
  };
  if (!f32(q) || !f32(k) || !f32(v) || !f32(y)) return std::nullopt;
  // The flash kernels accumulate in F32; the primitive's default leaves the
  // accumulation to its implementation, so F32 is the stricter contract.
  params.accumulate = ir::Accumulate::kF32;

  const bool allow_strided_fa2 =
      q.ne(1) >= 128 && v.ne(0) == q.ne(0) &&
      (q.ne(0) == 64 || q.ne(0) == 96 || q.ne(0) == 128 || q.ne(0) == 256);
  // When FA2 prefill handles arbitrary 16-byte-aligned head/row strides
  // natively, unwrap Cont(Permute(src, {0, 2, 1, 3})) on Q (eliminating the
  // F32 permute copy) and hoist Convert(F32 -> F16) before Permute on K/V
  // (turning strided 4D scatter-gather converts into flat contiguous F32->F16).
  const auto unwrap_head_permute = [&](TensorId t, std::uint64_t min_dim_mult,
                                       bool check_q_align) -> TensorId {
    if (!allow_strided_fa2) return TensorId{};
    const NodeId cn_id = c.graph().producer(t);
    if (!cn_id.valid() || c.taken(cn_id)) return TensorId{};
    const auto& cn = c.node(cn_id);
    if (cn.key != Prim(Op::kCont) || cn.nsrc != 1) return TensorId{};
    const NodeId pn_id = c.graph().producer(cn.src[0]);
    if (!pn_id.valid() || c.taken(pn_id)) return TensorId{};
    const auto& pn = c.node(pn_id);
    if (pn.key != Prim(Op::kPermute) || pn.nsrc != 1 ||
        pn.Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{0, 2, 1, 3})
      return TensorId{};
    const TensorId src_id = pn.src[0];
    const auto& sd = c.tensor(src_id);
    if (!ir::IsContiguous(sd) || !f32(sd) || (sd.ne(0) % min_dim_mult) != 0) return TensorId{};
    if (check_q_align && sd.is_view() && (sd.view_offset % 16) != 0) return TensorId{};
    const TensorId root = c.graph().root(src_id);
    for (std::uint32_t i = pn_id.v + 1; i < anchor.v; ++i) {
      const auto& mid = c.node(NodeId{i});
      if (!ir::WritesInPlace(mid)) continue;
      for (std::size_t s = 0; s < mid.nsrc; ++s) {
        if (mid.src[s].valid() && c.graph().root(mid.src[s]) == root) return TensorId{};
      }
    }
    return src_id;
  };
  const auto check_variant = [&](TensorId q_u, TensorId k_u, TensorId v_u) -> bool {
    const ir::TensorDesc* k_from = k_u.valid() ? &c.tensor(k_u) : &k;
    const ir::TensorDesc* v_from = v_u.valid() ? &c.tensor(v_u) : &v;
    const ir::TensorDesc k_conv = F16Operand(*k_from);
    const ir::TensorDesc v_conv = F16Operand(*v_from);
    for (const auto& [from, to] : {std::pair{k_from, &k_conv}, std::pair{v_from, &v_conv}}) {
      const std::array<const ir::TensorDesc*, 1> src{from};
      const std::array<const ir::TensorDesc*, 1> out{to};
      if (!HasCandidateNoAllocation(c, Prim(Op::kConvert), src, out)) return false;
    }
    const ir::TensorDesc q_attn =
        q_u.valid() ? PermuteHeadDesc(c.tensor(q_u), c.graph().root(q_u)) : q;
    const ir::TensorDesc k_attn = k_u.valid() ? PermuteHeadDesc(k_conv, TensorId{0}) : k_conv;
    const ir::TensorDesc v_attn = v_u.valid() ? PermuteHeadDesc(v_conv, TensorId{0}) : v_conv;
    const std::array<const ir::TensorDesc*, 3> src{&q_attn, &k_attn, &v_attn};
    const std::array<const ir::TensorDesc*, 1> out{&y};
    return HasCandidateNoAllocation(c, a.key, src, out, std::as_bytes(std::span(&params, 1)));
  };

  TensorId q_src = unwrap_head_permute(a.src[0], 4, /*check_q_align=*/true);
  TensorId k_src = unwrap_head_permute(a.src[1], 8, /*check_q_align=*/false);
  TensorId v_src = unwrap_head_permute(a.src[2], 8, /*check_q_align=*/false);
  const bool any_unwrapped = q_src.valid() || k_src.valid() || v_src.valid();
  if (!any_unwrapped || !check_variant(q_src, k_src, v_src)) {
    q_src = {};
    k_src = {};
    v_src = {};
    if (!check_variant(q_src, k_src, v_src)) return std::nullopt;
  }

  auto detail = std::make_shared<F16AttentionDetail>();
  detail->q_src = q_src;
  detail->k_src = k_src;
  detail->v_src = v_src;
  Match match;
  match.nodes.push_back(anchor);
  match.detail = std::move(detail);
  return match;
}
std::optional<Match> F16AttentionOperandsMatch(const MatchContext& c, NodeId anchor) {
  return F16AttentionMatchImpl(c, anchor, NumericalChange::kF16AttentionOperands, 1);
}
std::optional<Match> F16AttentionIntermediatesMatch(const MatchContext& c, NodeId anchor) {
  return F16AttentionMatchImpl(c, anchor, NumericalChange::kF16AttentionIntermediates, 16);
}
std::optional<Match> Tf32AttentionMatch(const MatchContext& c, NodeId anchor) {
  const auto& a = c.node(anchor);
  if (a.key != Prim(Op::kAttention) || c.taken(anchor) || (a.nsrc != 3 && a.nsrc != 4) ||
      a.source(4).valid())
    return std::nullopt;
  auto params = a.Params<ir::AttnParams>();
  if (params.tf32 || params.softcap != 0.0F || params.max_bias != 0.0F || params.window != 0 ||
      params.sinks || params.sparse_any || params.n_kv_max != 0)
    return std::nullopt;
  constexpr auto kChange = NumericalChange::kTf32Attention;
  if (!c.view().NumericallyQualified(kChange, c.graph(), a) &&
      !std::ranges::contains(c.view().policy().numerical_candidates, kChange))
    return std::nullopt;
  const auto& q = c.tensor(a.src[0]);
  const auto& k = c.tensor(a.src[1]);
  const auto& v = c.tensor(a.src[2]);
  const auto& y = c.tensor(a.out[0]);
  const auto f32 = [](const ir::TensorDesc& t) {
    return t.format.encoding == format::Encoding::kF32 && t.format.layout == format::Layout::kDense;
  };
  if (!f32(q) || !f32(k) || !f32(v) || !f32(y)) return std::nullopt;
  const bool has_mask = a.nsrc == 4 && a.source(3).valid();
  if (has_mask && !f32(c.tensor(a.src[3]))) return std::nullopt;
  params.tf32 = true;
  params.accumulate = ir::Accumulate::kF32;
  std::array<const ir::TensorDesc*, 4> src{&q, &k, &v, has_mask ? &c.tensor(a.src[3]) : nullptr};
  const std::array<const ir::TensorDesc*, 1> out{&y};
  if (!HasCandidateNoAllocation(c, a.key, std::span(src.data(), has_mask ? 4 : 3), out,
                                std::as_bytes(std::span(&params, 1))))
    return std::nullopt;
  Match match;
  match.nodes.push_back(anchor);
  return match;
}
void Tf32AttentionRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& a = c.original().node(m.nodes.front());
  ContextOf(c, a);
  auto params = a.Params<ir::AttnParams>();
  params.tf32 = true;
  params.accumulate = ir::Accumulate::kF32;
  const bool has_mask = a.nsrc == 4 && a.source(3).valid();
  std::array<ir::TensorId, 4> src{c.Map(a.src[0]), c.Map(a.src[1]), c.Map(a.src[2]),
                                  has_mask ? c.Map(a.src[3]) : ir::TensorId{}};
  const std::array out{c.original().tensor(a.out[0])};
  c.Set(a.out[0], c.builder().Emit(a.key, ir::ToBytes(params),
                                   std::span(src.data(), has_mask ? 4 : 3), out)[0]);
}
std::optional<Match> GeluTanhApproxMatch(const MatchContext& c, NodeId anchor) {
  const auto& n = c.node(anchor);
  if (n.key != Prim(Op::kUnary) || c.taken(anchor) || n.nsrc != 1 || n.nout != 1)
    return std::nullopt;
  if (n.Params<ir::UnaryParams>().fn != ir::UnaryFn::kGeluErf) return std::nullopt;
  constexpr auto kChange = NumericalChange::kGeluTanhApprox;
  if (!c.view().NumericallyQualified(kChange, c.graph(), n) &&
      !std::ranges::contains(c.view().policy().numerical_candidates, kChange))
    return std::nullopt;
  const auto& in = c.tensor(n.src[0]);
  const auto& out = c.tensor(n.out[0]);
  if (in.format.encoding != format::Encoding::kF32 || out.format.encoding != format::Encoding::kF32)
    return std::nullopt;
  return Match{.nodes = {anchor}};
}
void GeluTanhApproxRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& n = c.original().node(m.nodes.front());
  ContextOf(c, n);
  c.Set(n.out[0], c.builder().Unary(c.Map(n.src[0]), ir::UnaryFn::kGeluTanh));
}
void F16AttentionOperandsRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& a = c.original().node(m.nodes.front());
  const auto& d = static_cast<const F16AttentionDetail&>(*m.detail);
  ContextOf(c, a);
  auto params = a.Params<ir::AttnParams>();
  params.accumulate = ir::Accumulate::kF32;
  auto& b = c.builder();
  const TensorId q = d.q_src.valid() ? b.Permute(c.Map(d.q_src), {0, 2, 1, 3}) : c.Map(a.src[0]);
  const auto convert_kv = [&](TensorId orig, TensorId unwrapped) -> TensorId {
    if (unwrapped.valid()) {
      return b.Permute(b.Convert(c.Map(unwrapped), format::Encoding::kF16), {0, 2, 1, 3});
    }
    return b.Convert(c.Map(orig), format::Encoding::kF16);
  };
  const auto k = convert_kv(a.src[1], d.k_src);
  const auto v = convert_kv(a.src[2], d.v_src);
  c.Set(a.out[0], b.Attention(q, k, v, TensorId{}, TensorId{}, params));
}

// Eliminate redundant spatial Q/K/V transposes and channel concats feeding
// attention.spatial:
//   Attention(Cont(Transpose(View(src, Q))), Cont(Transpose(View(src, K))),
//             Transpose(View(src, V)), ...)
// where src = Reshape(Cont?(Concat(Concat(FromChannelRows(q_r), FromChannelRows(k_r), 2),
//                                  FromChannelRows(v_r), 2)))
// -> Attention(Cont(Permute(Reshape(q_r, [D, H, W]), {0,2,1,3})),
//              Cont(Permute(Reshape(k_r, [D, K, W]), {0,2,1,3})),
//              Cont(Permute(Reshape(v_r, [D, K, W]), {0,2,1,3})), ...)
// Bit-for-bit identical; removes 3 FromChannelRows transposes, 2 giant channel
// concats, and 2D transposes per spatial transformer layer.
struct CancelQkvConcatDetail final : MatchDetail {
  TensorId q_rows{};
  TensorId k_rows{};
  TensorId v_rows{};
  std::uint64_t dim = 0;
  std::uint64_t pixels = 0;
  std::uint64_t heads = 0;
  std::uint64_t kv_heads = 0;
  std::uint64_t images = 1;
};
std::optional<TensorId> UnwrapFromChannelRows(const MatchContext& c, TensorId spatial,
                                              std::uint64_t pixels, std::uint64_t channels,
                                              std::uint64_t images) {
  const auto& sd = c.tensor(spatial);
  if (sd.format.encoding != format::Encoding::kF32 || sd.format.layout != format::Layout::kDense ||
      sd.ne(0) * sd.ne(1) != pixels || sd.ne(2) != channels || sd.ne(3) != images)
    return std::nullopt;
  TensorId cur = spatial;
  for (int depth = 0; depth < 2; ++depth) {
    const NodeId rid = c.graph().producer(cur);
    const auto& rn = c.node(rid);
    if (rn.key == Prim(Op::kReshape) && rn.nsrc == 1) {
      cur = rn.src[0];
      continue;
    }
    break;
  }
  const NodeId c1_id = c.graph().producer(cur);
  const auto& c1 = c.node(c1_id);
  if (c1.key != Prim(Op::kCont) || c1.nsrc != 1) return std::nullopt;
  const NodeId p1_id = c.graph().producer(c1.src[0]);
  const auto& p1 = c.node(p1_id);
  if (p1.key != Prim(Op::kPermute) || p1.nsrc != 1) return std::nullopt;
  const auto axes = p1.Params<ir::PermuteParams>().axes;
  TensorId y = p1.src[0];
  if (axes == std::array<std::uint8_t, 4>{2, 0, 1, 3}) {
    if (c.tensor(y).shape() != ir::ShapeOf({channels, sd.ne(0), sd.ne(1), images}))
      return std::nullopt;
    const NodeId r0_id = c.graph().producer(y);
    if (c.node(r0_id).key == Prim(Op::kReshape) && c.node(r0_id).nsrc == 1) {
      const TensorId base = c.node(r0_id).src[0];
      if (ir::IsContiguous(c.tensor(base)) &&
          c.tensor(base).format.encoding == format::Encoding::kF32 &&
          c.tensor(base).ne(0) * c.tensor(base).ne(1) * c.tensor(base).ne(2) *
                  c.tensor(base).ne(3) ==
              channels * pixels * images)
        y = base;
    }
  } else if (axes == std::array<std::uint8_t, 4>{1, 2, 0, 3} && images == 1) {
    // RopeEmit output: Cont(Permute(x [D, H, pixels, 1], {1, 2, 0, 3})) -> [pixels, D, H, 1].
    // x's bytes are already [D * H, pixels] == [channels, pixels] row-major.
    const auto& yd = c.tensor(y);
    if (yd.ne(0) * yd.ne(1) != channels || yd.ne(2) != pixels || yd.ne(3) != 1) return std::nullopt;
  } else {
    return std::nullopt;
  }
  if (!ir::IsContiguous(c.tensor(y)) || c.tensor(y).format.encoding != format::Encoding::kF32)
    return std::nullopt;
  return y;
}
std::optional<Match> CancelQkvConcatMatch(const MatchContext& c, NodeId anchor) {
  const auto& a = c.node(anchor);
  if (a.key != Prim(Op::kAttention) || c.taken(anchor) || a.nsrc < 3) return std::nullopt;
  const auto& qd = c.tensor(a.src[0]);
  const auto& kd = c.tensor(a.src[1]);
  const auto& vd = c.tensor(a.src[2]);
  const std::uint64_t images = qd.ne(3);
  if (qd.format.encoding != format::Encoding::kF32 ||
      kd.format.encoding != format::Encoding::kF32 ||
      vd.format.encoding != format::Encoding::kF32 || images == 0 || kd.ne(3) != images ||
      vd.ne(3) != images)
    return std::nullopt;
  const std::uint64_t dim = qd.ne(0);
  const std::uint64_t pixels = qd.ne(1);
  const std::uint64_t heads = qd.ne(2);
  const std::uint64_t kv_heads = kd.ne(2);
  if (dim == 0 || pixels <= 1 || heads == 0 || kv_heads == 0 || kd.ne(0) != dim ||
      kd.ne(1) != pixels || vd.ne(0) != dim || vd.ne(1) != pixels || vd.ne(2) != kv_heads)
    return std::nullopt;
  const std::uint64_t q_ch = heads * dim;
  const std::uint64_t kv_ch = kv_heads * dim;
  const std::uint64_t total_ch = q_ch + (2 * kv_ch);

  // Unwrap Cont?(Permute({1,0,2,3}, View(src, [pixels, dim, H, images], strides, offset))).
  const auto unwrap_view = [&](TensorId t, bool allow_cont, std::uint64_t h,
                               std::uint64_t expected_off) -> std::optional<TensorId> {
    TensorId cur = t;
    if (allow_cont && c.node(c.graph().producer(cur)).key == Prim(Op::kCont))
      cur = c.node(c.graph().producer(cur)).src[0];
    const auto& tr = c.node(c.graph().producer(cur));
    if (tr.key != Prim(Op::kPermute) || tr.nsrc != 1 ||
        tr.Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{1, 0, 2, 3})
      return std::nullopt;
    const auto& vw = c.node(c.graph().producer(tr.src[0]));
    if (vw.key != Prim(Op::kView) || vw.nsrc != 1) return std::nullopt;
    const auto& vd_t = c.tensor(vw.out[0]);
    if (vd_t.shape() != ir::ShapeOf({pixels, dim, h, images}) ||
        vd_t.view_offset != c.tensor(vw.src[0]).view_offset + expected_off ||
        vd_t.nb !=
            std::array<std::uint64_t, 4>{4, pixels * 4, pixels * dim * 4, pixels * total_ch * 4})
      return std::nullopt;
    return vw.src[0];
  };
  const auto src_q = unwrap_view(a.src[0], true, heads, 0);
  const auto src_k = unwrap_view(a.src[1], true, kv_heads, pixels * q_ch * 4);
  const auto src_v = unwrap_view(a.src[2], false, kv_heads, pixels * (q_ch + kv_ch) * 4);
  if (!src_q || !src_k || !src_v || *src_q != *src_k || *src_q != *src_v) return std::nullopt;

  // Unwrap Reshape(Cont?(Concat(Concat(q_sp, k_sp, 2), v_sp, 2))).
  TensorId cur = *src_q;
  if (c.node(c.graph().producer(cur)).key == Prim(Op::kReshape))
    cur = c.node(c.graph().producer(cur)).src[0];
  if (c.node(c.graph().producer(cur)).key == Prim(Op::kCont))
    cur = c.node(c.graph().producer(cur)).src[0];
  const auto& cat2 = c.node(c.graph().producer(cur));
  if (cat2.key != Prim(Op::kConcat) || cat2.nsrc != 2 || cat2.Params<ir::ConcatParams>().dim != 2)
    return std::nullopt;
  const auto& cat1 = c.node(c.graph().producer(cat2.src[0]));
  if (cat1.key != Prim(Op::kConcat) || cat1.nsrc != 2 || cat1.Params<ir::ConcatParams>().dim != 2)
    return std::nullopt;

  const auto q_rows = UnwrapFromChannelRows(c, cat1.src[0], pixels, q_ch, images);
  const auto k_rows = UnwrapFromChannelRows(c, cat1.src[1], pixels, kv_ch, images);
  const auto v_rows = UnwrapFromChannelRows(c, cat2.src[1], pixels, kv_ch, images);
  if (!q_rows || !k_rows || !v_rows) return std::nullopt;

  // Reject if any in-place write mutates q_rows, k_rows, or v_rows before anchor.
  for (const TensorId r : {*q_rows, *k_rows, *v_rows}) {
    const TensorId root = c.graph().root(r);
    const std::uint32_t prod = c.graph().producer(r).v;
    for (std::uint32_t i = prod + 1; i < anchor.v; ++i) {
      const auto& mid = c.node(NodeId{i});
      if (!ir::WritesInPlace(mid)) continue;
      for (std::size_t s = 0; s < mid.nsrc; ++s) {
        if (mid.src[s].valid() && c.graph().root(mid.src[s]) == root) return std::nullopt;
      }
    }
  }

  auto detail = std::make_shared<CancelQkvConcatDetail>();
  detail->q_rows = *q_rows;
  detail->k_rows = *k_rows;
  detail->v_rows = *v_rows;
  detail->dim = dim;
  detail->pixels = pixels;
  detail->heads = heads;
  detail->kv_heads = kv_heads;
  detail->images = images;
  Match match;
  match.nodes.push_back(anchor);
  match.detail = std::move(detail);
  return match;
}
void CancelQkvConcatRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& a = c.original().node(m.nodes.front());
  const auto& d = static_cast<const CancelQkvConcatDetail&>(*m.detail);
  ContextOf(c, a);
  auto& b = c.builder();
  const auto to_head_major = [&](TensorId rows, std::uint64_t h) {
    const auto want_shape = ir::ShapeOf({d.dim, h, d.pixels, d.images});
    const TensorId mapped = c.Map(rows);
    const TensorId r =
        c.original().tensor(rows).shape() == want_shape ? mapped : b.Reshape(mapped, want_shape);
    return b.Cont(b.Permute(r, {0, 2, 1, 3}));
  };
  const auto q = to_head_major(d.q_rows, d.heads);
  const auto k = to_head_major(d.k_rows, d.kv_heads);
  const auto v = to_head_major(d.v_rows, d.kv_heads);
  const TensorId mask = a.source(3).valid() ? c.Map(a.src[3]) : TensorId{};
  const TensorId sinks = a.source(4).valid() ? c.Map(a.src[4]) : TensorId{};
  c.Set(a.out[0], b.Attention(q, k, v, mask, sinks, a.Params<ir::AttnParams>()));
}

// Cancel back-to-back spatial channel-major <-> row-major transposes:
//   ChannelRows(Clamp?(Unary?(Clamp?(FromChannelRows(y))))) ->
//     Clamp?(Unary?(Clamp?(Reshape(y))))
// and for split GLU:
//   ChannelRows(Clamp?(Glu(Cont?(Clamp?(FromChannelRows(y0))),
//                          Cont?(Clamp?(FromChannelRows(y1)))))) ->
//     Clamp?(Glu(Clamp?(Reshape(y0)), Clamp?(Reshape(y1))))
// Bit-for-bit identical; eliminates redundant Transpose2dKernel copies between
// consecutive spatial transformer components and exposes GLU/Clamp directly to
// BF16 output fusions.
struct CancelTransposeDetail final : MatchDetail {
  TensorId source{};
  TensorId source1{};
  std::optional<ir::ClampParams> pre_clamp0;
  std::optional<ir::ClampParams> pre_clamp1;
  std::optional<ir::UnaryFn> unary;
  std::optional<ir::GluParams> glu;
  std::optional<ir::ClampParams> post_clamp;
};
std::optional<Match> CancelTransposeMatch(const MatchContext& c, NodeId anchor) {
  const auto& c2 = c.node(anchor);
  if (c2.key != Prim(Op::kCont) || c.taken(anchor) || c2.nsrc != 1) return std::nullopt;
  const TensorId out_t = c2.out[0];
  if (std::ranges::contains(c.graph().outputs(), out_t)) return std::nullopt;
  const auto& od = c.tensor(out_t);
  if (od.ne(0) == 0 || od.ne(1) == 0) return std::nullopt;

  const NodeId p2_id = c.graph().producer(c2.src[0]);
  const auto& p2 = c.node(p2_id);
  if (p2.key != Prim(Op::kPermute) || c.taken(p2_id) || p2.nsrc != 1) return std::nullopt;
  const auto p2_axes = p2.Params<ir::PermuteParams>().axes;

  TensorId cur = p2.src[0];
  NodeId cur_reader = p2_id;
  if (p2_axes == std::array<std::uint8_t, 4>{1, 2, 0, 3}) {
    const auto& cur_d = c.tensor(cur);
    // cur is [W, H, C, N]; Permute({1, 2, 0, 3}) -> [C, W, H, N] == od.shape().
    if (od.shape() != ir::ShapeOf({cur_d.ne(2), cur_d.ne(0), cur_d.ne(1), cur_d.ne(3)}))
      return std::nullopt;
  } else if (p2_axes == std::array<std::uint8_t, 4>{2, 0, 1, 3}) {
    // RopeEmit input: View(cur [W, H, C, 1], [N, D, H_heads, 1]) -> Permute({2, 0, 1, 3}) ->
    // Cont([D, H_heads, N, 1]), where N = W * H and C = D * H_heads.
    const NodeId vw_id = c.graph().producer(cur);
    const auto& vw = c.node(vw_id);
    if (vw.key != Prim(Op::kView) || c.taken(vw_id) || vw.nsrc != 1) return std::nullopt;
    const auto& vd = c.tensor(cur);
    if (vd.view_offset != 0 || vd.ne(3) != 1 || !ir::IsContiguous(vd) ||
        od.shape() != ir::ShapeOf({vd.ne(1), vd.ne(2), vd.ne(0), 1}))
      return std::nullopt;
    cur = vw.src[0];
    cur_reader = vw_id;
    const auto& cur_d = c.tensor(cur);
    if (cur_d.ne(3) != 1 || cur_d.ne(0) * cur_d.ne(1) != vd.ne(0) ||
        cur_d.ne(2) != vd.ne(1) * vd.ne(2))
      return std::nullopt;
  } else {
    return std::nullopt;
  }
  const auto& cur_d = c.tensor(cur);
  const format::Shape expected_row_shape =
      ir::ShapeOf({cur_d.ne(2), cur_d.ne(0), cur_d.ne(1), cur_d.ne(3)});

  const auto elems = [](const format::Shape& s) { return s.ne[0] * s.ne[1] * s.ne[2] * s.ne[3]; };

  // Helper: unwrap Cont?(Clamp?(Cont(Permute(Reshape?(y))))) -> (y, clamp?, p1_id).
  struct UnwrappedBranch {
    TensorId y{};
    std::optional<ir::ClampParams> clamp;
    NodeId p1_id{};
  };
  const auto unwrap_branch = [&](TensorId start, NodeId start_reader,
                                 bool allow_outer_cont) -> std::optional<UnwrappedBranch> {
    TensorId t = start;
    NodeId reader = start_reader;
    if (allow_outer_cont) {
      const NodeId maybe_c = c.graph().producer(t);
      if (c.node(maybe_c).key == Prim(Op::kCont) && !c.taken(maybe_c) &&
          c.node(maybe_c).nsrc == 1 && c.OnlyReader(t) == reader &&
          ir::IsContiguous(c.tensor(c.node(maybe_c).src[0]))) {
        reader = maybe_c;
        t = c.node(maybe_c).src[0];
      }
    }
    std::optional<ir::ClampParams> cl;
    const NodeId maybe_cl = c.graph().producer(t);
    if (c.node(maybe_cl).key == Prim(Op::kClamp) && !c.taken(maybe_cl) &&
        c.node(maybe_cl).nsrc == 1 && c.OnlyReader(t) == reader) {
      cl = c.node(maybe_cl).Params<ir::ClampParams>();
      reader = maybe_cl;
      t = c.node(maybe_cl).src[0];
    }
    const NodeId c1_id = c.graph().producer(t);
    const auto& c1 = c.node(c1_id);
    if (c1.key != Prim(Op::kCont) || c.taken(c1_id) || c1.nsrc != 1) return std::nullopt;
    const NodeId p1_id = c.graph().producer(c1.src[0]);
    const auto& p1 = c.node(p1_id);
    if (p1.key != Prim(Op::kPermute) || c.taken(p1_id) || p1.nsrc != 1) return std::nullopt;
    const auto axes1 = p1.Params<ir::PermuteParams>().axes;
    const auto& td = c.tensor(t);
    TensorId y{};
    if (axes1 == std::array<std::uint8_t, 4>{2, 0, 1, 3}) {
      y = p1.src[0];
      if (c.tensor(y).shape() != expected_row_shape) return std::nullopt;
      const NodeId maybe_r0 = c.graph().producer(y);
      if (c.node(maybe_r0).key == Prim(Op::kReshape) && c.node(maybe_r0).nsrc == 1) {
        const TensorId base = c.node(maybe_r0).src[0];
        if (ir::IsContiguous(c.tensor(base)) && elems(c.tensor(base).shape()) == elems(od.shape()))
          y = base;
      }
    } else if (axes1 == std::array<std::uint8_t, 4>{1, 0, 2, 3} && td.ne(1) == 1) {
      y = p1.src[0];
      if (c.tensor(y).shape() != ir::ShapeOf({td.ne(2), td.ne(0), td.ne(3)})) return std::nullopt;
    } else if (axes1 == std::array<std::uint8_t, 4>{1, 0, 2, 3} && td.ne(3) == 1) {
      y = p1.src[0];
      if (c.tensor(y).shape() != ir::ShapeOf({td.ne(2), td.ne(0) * td.ne(1)})) return std::nullopt;
    } else {
      return std::nullopt;
    }
    const auto& yd = c.tensor(y);
    if (!ir::IsContiguous(yd) || (yd.is_view() && yd.view_offset != 0) ||
        yd.format.encoding != od.format.encoding || elems(yd.shape()) != elems(od.shape()))
      return std::nullopt;
    return UnwrappedBranch{.y = y, .clamp = cl, .p1_id = p1_id};
  };

  // Optional trailing Clamp before p2.
  std::optional<ir::ClampParams> post_clamp;
  {
    const NodeId maybe_cl = c.graph().producer(cur);
    if (c.node(maybe_cl).key == Prim(Op::kClamp) && !c.taken(maybe_cl) &&
        c.node(maybe_cl).nsrc == 1 && c.OnlyReader(cur) == cur_reader) {
      post_clamp = c.node(maybe_cl).Params<ir::ClampParams>();
      cur_reader = maybe_cl;
      cur = c.node(maybe_cl).src[0];
    }
  }

  std::optional<ir::UnaryFn> unary;
  std::optional<ir::GluParams> glu;
  UnwrappedBranch b0{};
  std::optional<UnwrappedBranch> b1;

  const NodeId prod_id = c.graph().producer(cur);
  const auto& prod = c.node(prod_id);
  if (prod.key == Prim(Op::kGlu) && !c.taken(prod_id) && prod.nsrc == 2 && prod.src[1].valid() &&
      c.OnlyReader(cur) == cur_reader) {
    const auto gp = prod.Params<ir::GluParams>();
    auto ub0 = unwrap_branch(prod.src[0], prod_id, true);
    auto ub1 = unwrap_branch(prod.src[1], prod_id, true);
    if (!ub0 || !ub1) return std::nullopt;
    glu = gp;
    b0 = *ub0;
    b1 = *ub1;
  } else {
    if (prod.key == Prim(Op::kUnary) && !c.taken(prod_id) && prod.nsrc == 1 &&
        c.OnlyReader(cur) == cur_reader) {
      unary = prod.Params<ir::UnaryParams>().fn;
      cur_reader = prod_id;
      cur = prod.src[0];
    }
    auto ub0 = unwrap_branch(cur, cur_reader, false);
    if (!ub0) return std::nullopt;
    b0 = *ub0;
  }

  // Reject if an in-place op mutates any source's root storage between `p1` and `c2`
  // (or anywhere after `p1` when no new tensor is allocated, since replacing `c2` with
  // an alias of `y` exposes post-`anchor` writes to downstream readers).
  const bool produces_new_tensor =
      post_clamp.has_value() || unary.has_value() || glu.has_value() || b0.clamp.has_value();
  const std::uint32_t write_limit =
      produces_new_tensor ? anchor.v : static_cast<std::uint32_t>(c.graph().nodes().size());
  const auto check_safe = [&](const UnwrappedBranch& br) {
    const TensorId y_root = c.graph().root(br.y);
    for (std::uint32_t i = br.p1_id.v + 1; i < write_limit; ++i) {
      const auto& mid = c.node(NodeId{i});
      if (!ir::WritesInPlace(mid)) continue;
      for (std::size_t s = 0; s < mid.nsrc; ++s) {
        if (mid.src[s].valid() && c.graph().root(mid.src[s]) == y_root) return false;
      }
    }
    return true;
  };
  if (!check_safe(b0)) return std::nullopt;
  if (b1 && !check_safe(*b1)) return std::nullopt;
  if (!produces_new_tensor) {
    const TensorId out_root = c.graph().root(c2.out[0]);
    for (std::uint32_t i = anchor.v + 1; i < static_cast<std::uint32_t>(c.graph().nodes().size());
         ++i) {
      const auto& mid = c.node(NodeId{i});
      if (!ir::WritesInPlace(mid)) continue;
      for (std::size_t s = 0; s < mid.nsrc; ++s) {
        if (mid.src[s].valid() && c.graph().root(mid.src[s]) == out_root) return std::nullopt;
      }
    }
  }

  const auto check_clamp = [&](const std::optional<ir::ClampParams>& cl) {
    if (!cl) return true;
    const std::array<const ir::TensorDesc*, 1> src{&od};
    const std::array<const ir::TensorDesc*, 1> out{&od};
    return HasCandidateNoAllocation(c, Prim(Op::kClamp), src, out,
                                    std::as_bytes(std::span(&*cl, 1)));
  };
  if (!check_clamp(b0.clamp) || (b1 && !check_clamp(b1->clamp)) || !check_clamp(post_clamp))
    return std::nullopt;
  if (unary) {
    const ir::UnaryParams up{.fn = *unary};
    const std::array<const ir::TensorDesc*, 1> src{&od};
    const std::array<const ir::TensorDesc*, 1> out{&od};
    if (!HasCandidateNoAllocation(c, Prim(Op::kUnary), src, out, std::as_bytes(std::span(&up, 1))))
      return std::nullopt;
  }
  if (glu) {
    const std::array<const ir::TensorDesc*, 2> src{&od, &od};
    const std::array<const ir::TensorDesc*, 1> out{&od};
    if (!HasCandidateNoAllocation(c, Prim(Op::kGlu), src, out, std::as_bytes(std::span(&*glu, 1))))
      return std::nullopt;
  }

  auto detail = std::make_shared<CancelTransposeDetail>();
  detail->source = b0.y;
  detail->pre_clamp0 = b0.clamp;
  if (b1) {
    detail->source1 = b1->y;
    detail->pre_clamp1 = b1->clamp;
  }
  detail->unary = unary;
  detail->glu = glu;
  detail->post_clamp = post_clamp;
  Match match;
  match.nodes.push_back(anchor);
  match.detail = std::move(detail);
  return match;
}
void CancelTransposeRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const auto& c2 = c.original().node(m.nodes.front());
  const auto& od = c.original().tensor(c2.out[0]);
  const auto& d = static_cast<const CancelTransposeDetail&>(*m.detail);
  ContextOf(c, c2);
  const auto prep = [&](TensorId raw, const std::optional<ir::ClampParams>& cl) {
    TensorId t = c.Map(raw);
    if (c.builder().tensor(t).shape() != od.shape()) t = c.builder().Reshape(t, od.shape());
    if (cl) t = c.builder().Clamp(t, cl->min, cl->max);
    return t;
  };
  TensorId out = prep(d.source, d.pre_clamp0);
  if (d.glu) {
    const TensorId out1 = prep(d.source1, d.pre_clamp1);
    out = c.builder().Glu(out, out1, *d.glu);
  } else if (d.unary) {
    out = c.builder().Unary(out, *d.unary);
  }
  if (d.post_clamp) {
    out = c.builder().Clamp(out, d.post_clamp->min, d.post_clamp->max);
  }
  c.Set(c2.out[0], out);
}

// Share only already explicit, individually authorized I16 products. Every
// product remains at its original node/context; no weight readiness is moved.
std::optional<Match> SharedI16Match(const MatchContext& c, NodeId anchor) {
  const auto& first = c.node(anchor);
  if (first.key != Prim(Op::kMatMul) || c.taken(anchor) ||
      first.Params<ir::ProductParams>().arithmetic != ir::ProductArithmetic::kBlock32I16F32)
    return std::nullopt;
  const auto x = first.src[1];
  const auto& xd = c.tensor(x);
  const bool score = c.shape() != nullptr && c.shape()->phase == Phase::kScore;
  const std::uint64_t max_rows = c.view().row_invariant() ? 16U : (score ? 8U : 4U);
  if (xd.ne(0) == 0 || xd.ne(0) % 32 || xd.ne(1) == 0 || xd.ne(1) > max_rows || xd.ne(2) != 1 ||
      xd.ne(3) != 1)
    return std::nullopt;
  ir::TensorDesc payload;
  payload.format = ir::Dense(format::Encoding::kU8,
                             ir::ShapeOf({(xd.ne(0) / 32) * ir::kI16PreparedBlockBytes, xd.ne(1)}));
  payload.nb = ir::NaturalStrides(payload.format);
  const std::array<const ir::TensorDesc*, 1> xs{&xd};
  const std::array<const ir::TensorDesc*, 1> po{&payload};
  if (!HasCandidateNoAllocation(c, ir::Fused(FusedKind::kPrepareI16), xs, po)) return std::nullopt;
  Match match;
  for (const auto reader : c.readers(x)) {
    const auto& product = c.node(reader);
    if (reader < anchor || c.taken(reader) || product.key != Prim(Op::kMatMul) ||
        product.src[1] != x ||
        product.Params<ir::ProductParams>().arithmetic != ir::ProductArithmetic::kBlock32I16F32 ||
        std::ranges::contains(match.nodes, reader))
      continue;
    bool unwritten = true;
    for (std::uint32_t i = anchor.v + 1; i < reader.v; ++i)
      ir::ForEachWrite(c.graph(), c.node(NodeId{i}),
                       [&](TensorId root) { unwritten = unwritten && root != c.graph().root(x); });
    if (!unwritten) continue;
    const std::array<const ir::TensorDesc*, 3> src{&c.tensor(product.src[0]), &xd, &payload};
    const std::array<const ir::TensorDesc*, 1> out{&c.tensor(product.out[0])};
    if (HasCandidateNoAllocation(c, ir::Fused(FusedKind::kPreparedI16Product), src, out,
                                 product.params))
      match.nodes.push_back(reader);
  }
  if (match.nodes.size() < 2 || match.nodes.front() != anchor) return std::nullopt;
  match.sources.push_back(x);
  match.numerical_sites = match.nodes;  // authenticate every original component/weight role
  return match;
}
void SharedI16Rewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& product = c.original().node(m.nodes.at(index));
  ContextOf(c, product);
  if (index == 0) {
    c.local().assign(1, TensorId{});
    const std::array source{c.Map(m.sources.front())};
    c.local()[0] = c.builder().Fused(FusedKind::kPrepareI16, source)[0];
  }
  const std::array source{c.Map(product.src[0]), c.Map(product.src[1]), c.local()[0]};
  c.Set(product.out[0],
        c.builder().FusedBytes(FusedKind::kPreparedI16Product, source, product.params, {})[0]);
}

// Round 3 (after shared_i16_inputs): fuse sibling prepared_i16_product
// gate + up + kGlu into one prepared_i16_product_glu launch, preserving
// exact MultiDot reduction order and sharing prepared/raw-X loads.
std::optional<Match> PreparedI16GluMatch(const MatchContext& c, NodeId anchor) {
  const auto& g = c.node(anchor);
  if (c.taken(anchor) || g.key != Prim(Op::kGlu) || g.nsrc != 2 || g.nout != 1) return std::nullopt;
  auto glu = g.Params<ir::GluParams>();
  if (glu.swapped ||
      (glu.kind != ir::GluKind::kSwiGlu && glu.kind != ir::GluKind::kGeGluErf &&
       glu.kind != ir::GluKind::kGeGluTanh && glu.kind != ir::GluKind::kSwiGluClamp &&
       glu.kind != ir::GluKind::kSwiGluSoftcap))
    return std::nullopt;
  const NodeId gate = c.graph().producer(g.src[0]);
  const NodeId up = c.graph().producer(g.src[1]);
  if (!gate.valid() || !up.valid() || gate == up || c.taken(gate) || c.taken(up))
    return std::nullopt;
  const auto& gn = c.node(gate);
  const auto& un = c.node(up);
  if (gn.key != ir::Fused(FusedKind::kPreparedI16Product) ||
      un.key != ir::Fused(FusedKind::kPreparedI16Product) || gn.nsrc != 3 || un.nsrc != 3 ||
      gn.src[1] != un.src[1] || gn.src[2] != un.src[2])
    return std::nullopt;
  if (c.OnlyReader(g.src[0]) != anchor || c.OnlyReader(g.src[1]) != anchor) return std::nullopt;
  glu.arithmetic = ir::ProductArithmetic::kBlock32I16F32;
  std::vector<NodeId> nodes{gate, up, anchor};
  std::ranges::sort(nodes);
  const std::array sources{gn.src[0], un.src[0], gn.src[1], gn.src[2]};
  auto fused = Fusion(c, nodes, sources, glu);
  if (!fused) return std::nullopt;
  Match m = std::move(*fused);
  const std::array<const ir::TensorDesc*, 4> src_descs{
      &c.tensor(sources[0]), &c.tensor(sources[1]), &c.tensor(sources[2]), &c.tensor(sources[3])};
  const std::array<const ir::TensorDesc*, 1> out_descs{&c.tensor(g.out[0])};
  if (!HasCandidateNoAllocation(c, ir::Fused(FusedKind::kPreparedI16ProductGlu), src_descs,
                                out_descs, m.params))
    return std::nullopt;
  return m;
}

// XM1 (round 2, after every fusion that takes a product): the products of
// one F32 input that a block-FP8 GEMM computes over that input's own
// per-row quantization (a weight declaring FP8 inputs) share one: one
// prepare_fp8_rows at the first product's place, each product a
// prepared_fp8_product of it at its own. The same kernels on the same
// values, so no numerical change: the candidates' own gates (rows, device,
// the stage's declared_fp8_inputs) decide, and a decode or row-invariant
// plan, which has no candidate, keeps its products. A product a round-0
// fusion took (kMatMulAdd, kGluMatMul) quantizes its own input still.
// NV4P: the same for declared-W4A4 NVFP4 products (prepare_fp4_rows,
// prepared_fp4_product): one template over the prepared kind.
struct SharedRowsKind {
  FusedKind prepare;
  FusedKind prepared;
  std::uint64_t (*bytes)(std::uint64_t, std::uint64_t);
};
constexpr std::uint64_t Fp8RowsBytes(std::uint64_t k, std::uint64_t rows) {
  return ir::Fp8PreparedBytes(k, rows);
}
constexpr std::uint64_t Fp4RowsBytes(std::uint64_t k, std::uint64_t rows) {
  return ir::Fp4PreparedBytes(k, rows);
}
constexpr std::uint64_t Q8RowsBytes(std::uint64_t k, std::uint64_t rows) {
  return ir::Q8PreparedBytes(k, rows);
}
constexpr SharedRowsKind kSharedFp8{FusedKind::kPrepareFp8Rows, FusedKind::kPreparedFp8Product,
                                    &Fp8RowsBytes};
constexpr SharedRowsKind kSharedFp4{FusedKind::kPrepareFp4Rows, FusedKind::kPreparedFp4Product,
                                    &Fp4RowsBytes};
constexpr SharedRowsKind kSharedQ8{FusedKind::kPrepareQ8Rows, FusedKind::kPreparedQ8Product,
                                   &Q8RowsBytes};
template <const SharedRowsKind& K>
std::optional<Match> SharedRowsMatch(const MatchContext& c, NodeId anchor) {
  const auto& first = c.node(anchor);
  if (first.key != Prim(Op::kMatMul) || c.taken(anchor) || !DefaultProduct(first))
    return std::nullopt;
  const auto x = first.src[1];
  const auto& xd = c.tensor(x);
  const std::uint64_t bytes = K.bytes(xd.ne(0), xd.ne(1));
  if (xd.format.encoding != format::Encoding::kF32 || xd.format.layout != format::Layout::kDense ||
      bytes == 0 || xd.ne(2) != 1 || xd.ne(3) != 1)
    return std::nullopt;
  ir::ParamBytes prep_params{};
  const auto anchor_encoding = c.tensor(first.src[0]).format.encoding;
  if constexpr (K.prepare == FusedKind::kPrepareQ8Rows) {
    ir::Q8PrepareParams qp{};
    if (anchor_encoding == format::Encoding::kQ1_0) {
      qp.layout = ir::Q8PrepareLayout::kQ1BitTransposed;
    } else if (anchor_encoding == format::Encoding::kPq2_0) {
      qp.layout = ir::Q8PrepareLayout::kPq2Stride4;
    } else {
      return std::nullopt;
    }
    prep_params = ir::ToBytes(qp);
  }
  ir::TensorDesc payload;
  payload.format = ir::Dense(format::Encoding::kU8, ir::ShapeOf({bytes}));
  payload.nb = ir::NaturalStrides(payload.format);
  const auto products = [&](NodeId reader) {
    const auto& product = c.node(reader);
    if (c.taken(reader) || product.key != Prim(Op::kMatMul) || product.src[1] != x ||
        !DefaultProduct(product))
      return false;
    if constexpr (K.prepare == FusedKind::kPrepareQ8Rows) {
      if (c.tensor(product.src[0]).format.encoding != anchor_encoding) return false;
    }
    const std::array<const ir::TensorDesc*, 3> src{&c.tensor(product.src[0]), &xd, &payload};
    const std::array<const ir::TensorDesc*, 1> out{&c.tensor(product.out[0])};
    const auto prepared =
        c.view().NextCandidate(ir::Fused(K.prepared), src, out, product.params, std::nullopt);
    // Only where the product would have taken that GEMM with its own
    // quantization: its first candidate (including any measured winner) must be
    // the exact implementation `prepared` splits, same build and device needs.
    const auto incumbent = c.view().NextCandidate(c.graph(), product, product.key, std::nullopt);
    if (!prepared || !incumbent) return false;
    const auto& a = c.view().registry().at(*prepared);
    const auto& b = c.view().registry().at(*incumbent);
    return a.capability && b.capability && !a.capability->splits.empty() &&
           a.capability->splits == b.name && a.source == b.source && a.revision == b.revision &&
           a.build == b.build && a.capability->device.needs == b.capability->device.needs &&
           a.capability->device.min_arch == b.capability->device.min_arch;
  };
  const std::array<const ir::TensorDesc*, 1> xs{&xd};
  const std::array<const ir::TensorDesc*, 1> po{&payload};
  if (!HasCandidateNoAllocation(c, ir::Fused(K.prepare), xs, po, prep_params)) return std::nullopt;
  if (!products(anchor)) return std::nullopt;
  Match match;
  match.nodes.push_back(anchor);
  for (const auto reader : c.readers(x)) {
    if (reader <= anchor || std::ranges::contains(match.nodes, reader)) continue;
    bool unwritten = true;
    for (std::uint32_t i = anchor.v + 1; i < reader.v; ++i)
      ir::ForEachWrite(c.graph(), c.node(NodeId{i}),
                       [&](TensorId root) { unwritten = unwritten && root != c.graph().root(x); });
    if (unwritten && products(reader)) match.nodes.push_back(reader);
  }
  if (match.nodes.size() < 2) return std::nullopt;
  match.sources.push_back(x);
  match.params = prep_params;
  return match;
}
template <const SharedRowsKind& K>
void SharedRowsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& product = c.original().node(m.nodes.at(index));
  ContextOf(c, product);
  if (index == 0) {
    c.local().assign(1, TensorId{});
    const std::array source{c.Map(m.sources.front())};
    c.local()[0] = c.builder().FusedBytes(K.prepare, source, m.params, {})[0];
  }
  const std::array source{c.Map(product.src[0]), c.Map(product.src[1]), c.local()[0]};
  c.Set(product.out[0], c.builder().FusedBytes(K.prepared, source, product.params, {})[0]);
}

// Two or three 4-bit split affine sibling decode projections sharing one F32
// input (e.g. Q/K/V or GDN QKV/Z) merged into one FusedKind::kPreparedProducts
// launch (shares input preparation and eliminates per-projection wave tails).
std::optional<Match> AffineSiblingProductsMatch(const MatchContext& c, NodeId anchor) {
  const auto& first = c.node(anchor);
  if (first.key != Prim(Op::kMatMul) || c.taken(anchor) || c.view().row_invariant())
    return std::nullopt;
  const auto p0 = first.Params<ir::ProductParams>();
  if (p0.hint != ir::ProductHint::kNone ||
      (p0.arithmetic != ir::ProductArithmetic::kImplementation &&
       p0.arithmetic != ir::ProductArithmetic::kBf16F32))
    return std::nullopt;
  const auto x = first.src[1];
  const auto& xd = c.tensor(x);
  const auto& w0 = c.tensor(first.src[0]);
  const std::uint64_t max_sib_rows = w0.format.params.fractional_offset ? 16U : 4U;
  if (xd.format.encoding != format::Encoding::kF32 || xd.format.layout != format::Layout::kDense ||
      xd.ne(0) == 0 || (xd.ne(0) % 512U) != 0U || xd.ne(1) < 1 || xd.ne(1) > max_sib_rows ||
      xd.ne(2) != 1 || xd.ne(3) != 1)
    return std::nullopt;
  const bool ok_group =
      ((w0.format.params.group == 32 || w0.format.params.group == 64) &&
       !w0.format.params.zero_point && !w0.format.params.f16_activations &&
       !w0.format.params.fractional_offset && p0.arithmetic == ir::ProductArithmetic::kBf16F32) ||
      (w0.format.params.group >= 128 && (w0.format.params.group % 128) == 0);
  if (w0.format.encoding != format::Encoding::kAffine ||
      (w0.format.layout != format::Layout::kSplit &&
       w0.format.layout != format::Layout::kPermutedSplit) ||
      w0.format.params.bits != 4 || !ok_group || w0.ne(2) != 1 || w0.ne(3) != 1 ||
      c.tensor(first.out[0]).format.encoding != format::Encoding::kF32)
    return std::nullopt;
  Match match;
  match.nodes.push_back(anchor);
  match.sources.push_back(first.src[0]);
  match.params = ir::ToBytes(p0);
  std::vector<TensorId> outs{first.out[0]};
  for (const auto reader : c.readers(x)) {
    if (reader <= anchor || std::ranges::contains(match.nodes, reader)) continue;
    if (match.nodes.size() >= 4) break;
    const auto& prod = c.node(reader);
    if (c.taken(reader) || prod.key != Prim(Op::kMatMul) || prod.src[1] != x ||
        c.tensor(prod.out[0]).format.encoding != format::Encoding::kF32)
      continue;
    const auto pi = prod.Params<ir::ProductParams>();
    if (pi.hint != p0.hint || pi.arithmetic != p0.arithmetic || pi.accumulate != p0.accumulate)
      continue;
    const auto& wi = c.tensor(prod.src[0]);
    if (wi.format.encoding != format::Encoding::kAffine || wi.format.layout != w0.format.layout ||
        wi.format.params.bits != 4 || wi.format.params.group != w0.format.params.group ||
        wi.format.params.zero_point != w0.format.params.zero_point ||
        wi.format.params.fractional_offset != w0.format.params.fractional_offset ||
        wi.format.params.i8_inputs != w0.format.params.i8_inputs ||
        wi.format.params.f16_activations != w0.format.params.f16_activations ||
        wi.format.params.scale != w0.format.params.scale || wi.ne(0) != w0.ne(0) || wi.ne(2) != 1 ||
        wi.ne(3) != 1)
      continue;
    bool unwritten = true;
    for (std::uint32_t i = anchor.v + 1; i < reader.v; ++i)
      ir::ForEachWrite(c.graph(), c.node(NodeId{i}),
                       [&](TensorId root) { unwritten = unwritten && root != c.graph().root(x); });
    if (!unwritten) continue;
    bool blocked_by_consumer = false;
    for (const TensorId out : outs) {
      if (std::ranges::any_of(c.readers(out), [&](NodeId r) { return r < reader; })) {
        blocked_by_consumer = true;
        break;
      }
    }
    if (blocked_by_consumer) break;
    match.nodes.push_back(reader);
    match.sources.push_back(prod.src[0]);
    outs.push_back(prod.out[0]);
  }
  if (match.nodes.size() < 2) return std::nullopt;
  match.sources.push_back(x);
  if (!KeepsOrder(c, match) ||
      !Implemented(c, ir::Fused(FusedKind::kPreparedProducts), match.sources, outs, match.params))
    return std::nullopt;
  return match;
}
void AffineSiblingProductsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  ContextOf(c, c.original().node(m.nodes.back()));
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  std::array<format::Encoding, 4> encodings{format::Encoding::kF32, format::Encoding::kF32,
                                            format::Encoding::kF32, format::Encoding::kF32};
  const auto outputs = c.builder().FusedBytes(FusedKind::kPreparedProducts,
                                              std::span(sources).first(m.sources.size()), m.params,
                                              std::span(encodings).first(m.nodes.size()));
  for (std::size_t i = 0; i < m.nodes.size(); ++i)
    c.Set(c.original().node(m.nodes[i]).out[0], outputs[i]);
}

// Two to eight BF16/F16 sibling decode projections sharing one dense F32 input
// (e.g. attention Q/V/K/Rel/Sink/Gate or FFN gate/up) merged into one
// FusedKind::kBf16SiblingProducts launch (bit-identical to standalone
// llmp.mul_mat.bf16_vec, eliminating per-projection launches and wave tails).
std::optional<Match> Bf16SiblingProductsMatch(const MatchContext& c, NodeId anchor) {
  const auto& first = c.node(anchor);
  if (first.key != Prim(Op::kMatMul) || c.taken(anchor) || c.view().row_invariant()) {
    return std::nullopt;
  }
  const auto p0 = first.Params<ir::ProductParams>();
  if ((p0.accumulate != ir::Accumulate::kDefault && p0.accumulate != ir::Accumulate::kF32) ||
      p0.hint != ir::ProductHint::kNone || p0.arithmetic == ir::ProductArithmetic::kTf32F32 ||
      p0.reserved != decltype(p0.reserved){} ||
      p0.arithmetic_reserved != decltype(p0.arithmetic_reserved){}) {
    return std::nullopt;
  }
  const auto x = first.src[1];
  const auto& xd = c.tensor(x);
  if (xd.format.encoding != format::Encoding::kF32 || xd.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(xd) || xd.ne(0) < 256 || (xd.ne(0) % 16U) != 0U || xd.ne(1) < 1 ||
      xd.ne(1) > 8 || xd.ne(2) != 1 || xd.ne(3) != 1) {
    return std::nullopt;
  }
  const auto& w0 = c.tensor(first.src[0]);
  const auto w_enc = w0.format.encoding;
  if ((w_enc != format::Encoding::kBF16 && w_enc != format::Encoding::kF16) ||
      w0.format.layout != format::Layout::kDense || !ir::IsContiguous(w0) || w0.ne(0) != xd.ne(0) ||
      w0.ne(1) == 0 || w0.ne(2) != 1 || w0.ne(3) != 1) {
    return std::nullopt;
  }
  const auto& out0 = c.tensor(first.out[0]);
  if (out0.format.encoding != format::Encoding::kF32 ||
      out0.format.layout != format::Layout::kDense || !ir::IsContiguous(out0)) {
    return std::nullopt;
  }
  Match match;
  match.nodes.push_back(anchor);
  match.sources.push_back(first.src[0]);
  ir::ProductParams merged_params = p0;
  std::vector<TensorId> outs{first.out[0]};
  for (const auto reader : c.readers(x)) {
    if (reader <= anchor || std::ranges::contains(match.nodes, reader)) continue;
    if (match.nodes.size() >= ir::kMaxOutputs) break;
    const auto& prod = c.node(reader);
    if (c.taken(reader) || prod.key != Prim(Op::kMatMul) || prod.src[1] != x) continue;
    const auto& outi = c.tensor(prod.out[0]);
    if (outi.format.encoding != format::Encoding::kF32 ||
        outi.format.layout != format::Layout::kDense || !ir::IsContiguous(outi)) {
      continue;
    }
    const auto pi = prod.Params<ir::ProductParams>();
    if ((pi.accumulate != ir::Accumulate::kDefault && pi.accumulate != ir::Accumulate::kF32) ||
        pi.hint != p0.hint || pi.arithmetic != p0.arithmetic || pi.reserved != p0.reserved ||
        pi.arithmetic_reserved != p0.arithmetic_reserved) {
      continue;
    }
    const auto& wi = c.tensor(prod.src[0]);
    if (wi.format.encoding != w_enc || wi.format.layout != format::Layout::kDense ||
        !ir::IsContiguous(wi) || wi.ne(0) != w0.ne(0) || wi.ne(1) == 0 || wi.ne(2) != 1 ||
        wi.ne(3) != 1) {
      continue;
    }
    bool unwritten = true;
    const TensorId x_root = c.graph().root(x);
    const TensorId w_root = c.graph().root(prod.src[0]);
    for (std::uint32_t i = anchor.v + 1; i < reader.v; ++i) {
      ir::ForEachWrite(c.graph(), c.node(NodeId{i}), [&](TensorId root) {
        unwritten = unwritten && root != x_root && root != w_root;
      });
    }
    if (!unwritten) continue;
    bool blocked_by_consumer = false;
    for (const TensorId out : outs) {
      if (std::ranges::any_of(c.readers(out), [&](NodeId r) { return r < reader; })) {
        blocked_by_consumer = true;
        break;
      }
    }
    if (blocked_by_consumer) break;
    match.nodes.push_back(reader);
    if (!KeepsOrder(c, match)) {
      match.nodes.pop_back();
      break;
    }
    if (pi.accumulate == ir::Accumulate::kF32) merged_params.accumulate = ir::Accumulate::kF32;
    match.sources.push_back(prod.src[0]);
    outs.push_back(prod.out[0]);
  }
  if (match.nodes.size() < 2) return std::nullopt;
  match.params = ir::ToBytes(merged_params);
  match.sources.push_back(x);
  if (!KeepsOrder(c, match) || !Implemented(c, ir::Fused(FusedKind::kBf16SiblingProducts),
                                            match.sources, outs, match.params)) {
    return std::nullopt;
  }
  return match;
}

void Bf16SiblingProductsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  ContextOf(c, c.original().node(m.nodes.back()));
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  std::array<format::Encoding, ir::kMaxOutputs> encodings{};
  encodings.fill(format::Encoding::kF32);
  const auto outputs = c.builder().FusedBytes(FusedKind::kBf16SiblingProducts,
                                              std::span(sources).first(m.sources.size()), m.params,
                                              std::span(encodings).first(m.nodes.size()));
  for (std::size_t i = 0; i < m.nodes.size(); ++i) {
    c.Set(c.original().node(m.nodes[i]).out[0], outputs[i]);
  }
}

// Two to five MXFP8 sibling decode projections sharing one dense F32 input
// (e.g. attention Q/K/V, GDN in_proj_qkv/in_proj_z, or FFN/shared_expert
// gate/up) merged into one FusedKind::kMxfp8SiblingProducts launch
// (bit-identical to standalone llmp.mxfp8.mul_mat_vec, eliminating
// per-projection launches and wave tails).
std::optional<Match> Mxfp8SiblingProductsMatch(const MatchContext& c, NodeId anchor) {
  constexpr std::size_t kMaxMxfp8Siblings = 5;
  const auto& first = c.node(anchor);
  if (first.key != Prim(Op::kMatMul) || c.taken(anchor) || c.view().row_invariant()) {
    return std::nullopt;
  }
  const auto p0 = first.Params<ir::ProductParams>();
  if ((p0.accumulate != ir::Accumulate::kDefault && p0.accumulate != ir::Accumulate::kF32) ||
      p0.hint != ir::ProductHint::kNone || p0.reserved != decltype(p0.reserved){} ||
      p0.arithmetic_reserved != decltype(p0.arithmetic_reserved){}) {
    return std::nullopt;
  }
  const auto x = first.src[1];
  const auto& xd = c.tensor(x);
  if (xd.format.encoding != format::Encoding::kF32 || xd.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(xd) || xd.ne(0) == 0 || (xd.ne(0) % 32U) != 0U || xd.ne(1) < 1 ||
      xd.ne(1) > 16 || xd.ne(2) != 1 || xd.ne(3) != 1) {
    return std::nullopt;
  }
  const auto prefers_native_gemm = [&](const ir::Node& prod) {
    if (xd.ne(1) <= 4) return false;
    const auto incumbent = c.view().NextCandidate(c.graph(), prod, prod.key, std::nullopt);
    if (!incumbent) return false;
    const auto& impl = c.view().registry().at(*incumbent);
    constexpr std::uint32_t kMxfp8MmaNeeds = execution::kFp8Mma | execution::kBlockScaledMma;
    return impl.capability && impl.capability->rung == execution::Rung::kNative &&
           (impl.capability->device.needs & kMxfp8MmaNeeds) == kMxfp8MmaNeeds;
  };
  const auto valid_mxfp8_weight = [&](const ir::TensorDesc& w) {
    if (w.format.encoding != format::Encoding::kMxfp8 || w.is_view() || w.ne(0) != xd.ne(0) ||
        w.ne(1) == 0 || w.ne(2) != 1 || w.ne(3) != 1) {
      return false;
    }
    if (w.format.layout == format::Layout::kScaleAtoms) {
      return (w.ne(0) % 128U) == 0U;
    }
    return w.format.layout == format::Layout::kSplit;
  };
  const auto& w0 = c.tensor(first.src[0]);
  if (!valid_mxfp8_weight(w0) || prefers_native_gemm(first)) return std::nullopt;
  const auto& out0 = c.tensor(first.out[0]);
  if (out0.format.encoding != format::Encoding::kF32 ||
      out0.format.layout != format::Layout::kDense || !ir::IsContiguous(out0)) {
    return std::nullopt;
  }
  Match match;
  match.nodes.push_back(anchor);
  match.sources.push_back(first.src[0]);
  match.params = ir::ToBytes(p0);
  std::vector<TensorId> outs{first.out[0]};
  for (const auto reader : c.readers(x)) {
    if (reader <= anchor || std::ranges::contains(match.nodes, reader)) continue;
    if (match.nodes.size() >= kMaxMxfp8Siblings) break;
    const auto& prod = c.node(reader);
    if (c.taken(reader) || prod.key != Prim(Op::kMatMul) || prod.src[1] != x) continue;
    const auto& outi = c.tensor(prod.out[0]);
    if (outi.format.encoding != format::Encoding::kF32 ||
        outi.format.layout != format::Layout::kDense || !ir::IsContiguous(outi)) {
      continue;
    }
    const auto pi = prod.Params<ir::ProductParams>();
    if (pi.hint != p0.hint || pi.arithmetic != p0.arithmetic || pi.accumulate != p0.accumulate ||
        pi.reserved != p0.reserved || pi.arithmetic_reserved != p0.arithmetic_reserved) {
      continue;
    }
    const auto& wi = c.tensor(prod.src[0]);
    if (!valid_mxfp8_weight(wi) || prefers_native_gemm(prod)) continue;
    bool unwritten = true;
    const TensorId x_root = c.graph().root(x);
    const TensorId w_root = c.graph().root(prod.src[0]);
    for (std::uint32_t i = anchor.v + 1; i < reader.v; ++i) {
      ir::ForEachWrite(c.graph(), c.node(NodeId{i}), [&](TensorId root) {
        unwritten = unwritten && root != x_root && root != w_root;
      });
    }
    if (!unwritten) continue;
    bool blocked_by_consumer = false;
    for (const TensorId out : outs) {
      if (std::ranges::any_of(c.readers(out), [&](NodeId r) { return r < reader; })) {
        blocked_by_consumer = true;
        break;
      }
    }
    if (blocked_by_consumer) break;
    match.nodes.push_back(reader);
    if (!KeepsOrder(c, match)) {
      match.nodes.pop_back();
      break;
    }
    match.sources.push_back(prod.src[0]);
    outs.push_back(prod.out[0]);
  }
  if (match.nodes.size() < 2) return std::nullopt;
  match.sources.push_back(x);
  if (!KeepsOrder(c, match) || !Implemented(c, ir::Fused(FusedKind::kMxfp8SiblingProducts),
                                            match.sources, outs, match.params)) {
    return std::nullopt;
  }
  return match;
}

void Mxfp8SiblingProductsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  ContextOf(c, c.original().node(m.nodes.back()));
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  std::array<format::Encoding, ir::kMaxOutputs> encodings{};
  encodings.fill(format::Encoding::kF32);
  const auto outputs = c.builder().FusedBytes(FusedKind::kMxfp8SiblingProducts,
                                              std::span(sources).first(m.sources.size()), m.params,
                                              std::span(encodings).first(m.nodes.size()));
  for (std::size_t i = 0; i < m.nodes.size(); ++i) {
    c.Set(c.original().node(m.nodes[i]).out[0], outputs[i]);
  }
}

// Two small BF16/F16 sibling prefill projections sharing one large dense
// BF16/F16 input (e.g. GDN alpha and beta reading a 40 MB normed activation)
// stacked into one Concat(w0, w1, dim=1) + MatMul + two Cont(View) outputs so
// the large input is read from DRAM once instead of twice.
std::optional<Match> Bf16StackedSiblingsMatch(const MatchContext& c, NodeId anchor) {
  const auto& first = c.node(anchor);
  if (first.key != Prim(Op::kMatMul) || c.taken(anchor) || c.view().row_invariant() ||
      first.nsrc != 2 || first.nout != 1) {
    return std::nullopt;
  }
  const auto p0 = first.Params<ir::ProductParams>();
  if ((p0.accumulate != ir::Accumulate::kDefault && p0.accumulate != ir::Accumulate::kF32) ||
      p0.hint != ir::ProductHint::kNone || p0.arithmetic == ir::ProductArithmetic::kTf32F32 ||
      p0.reserved != decltype(p0.reserved){} ||
      p0.arithmetic_reserved != decltype(p0.arithmetic_reserved){}) {
    return std::nullopt;
  }
  const TensorId x = first.src[1];
  const auto& xd = c.tensor(x);
  const auto enc = xd.format.encoding;
  if ((enc != format::Encoding::kBF16 && enc != format::Encoding::kF16) ||
      xd.format.layout != format::Layout::kDense || !ir::IsContiguous(xd) || xd.ne(0) == 0 ||
      xd.ne(1) < 256 || xd.ne(2) != 1 || xd.ne(3) != 1) {
    return std::nullopt;
  }
  const TensorId w0 = first.src[0];
  const auto& w0d = c.tensor(w0);
  if (w0d.format.encoding != enc || w0d.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(w0d) || w0d.ne(0) != xd.ne(0) || w0d.ne(1) == 0 || w0d.ne(2) != 1 ||
      w0d.ne(3) != 1) {
    return std::nullopt;
  }
  const auto& out0d = c.tensor(first.out[0]);
  if (out0d.format.encoding != format::Encoding::kF32 ||
      out0d.format.layout != format::Layout::kDense || !ir::IsContiguous(out0d)) {
    return std::nullopt;
  }
  const std::uint64_t k = xd.ne(0);
  const std::uint64_t rows = xd.ne(1);
  const TensorId x_root = c.graph().root(x);
  const TensorId w0_root = c.graph().root(w0);
  for (const NodeId reader : c.readers(x)) {
    if (reader <= anchor || c.taken(reader)) continue;
    const auto& second = c.node(reader);
    if (second.key != Prim(Op::kMatMul) || second.nsrc != 2 || second.nout != 1 ||
        second.src[1] != x) {
      continue;
    }
    const auto p1 = second.Params<ir::ProductParams>();
    if (p1.hint != p0.hint || p1.arithmetic != p0.arithmetic || p1.accumulate != p0.accumulate ||
        p1.reserved != p0.reserved || p1.arithmetic_reserved != p0.arithmetic_reserved) {
      continue;
    }
    const TensorId w1 = second.src[0];
    const auto& w1d = c.tensor(w1);
    const auto& out1d = c.tensor(second.out[0]);
    if (w1d.format.encoding != enc || w1d.format.layout != format::Layout::kDense ||
        !ir::IsContiguous(w1d) || w1d.ne(0) != k || w1d.ne(1) == 0 || w1d.ne(2) != 1 ||
        w1d.ne(3) != 1 || out1d.format.encoding != format::Encoding::kF32 ||
        out1d.format.layout != format::Layout::kDense || !ir::IsContiguous(out1d)) {
      continue;
    }
    const std::uint64_t n_tot = w0d.ne(1) + w1d.ne(1);
    // Bandwidth crossover: saving one read of x (2*K*rows bytes) must exceed
    // 2x the weight Concat (4*K*N_tot bytes) + output Cont (8*N_tot*rows bytes)
    // traffic, i.e. K*rows >= 2*N_tot*(K + 2*rows).
    if (n_tot > 256 || k * rows < 2U * n_tot * (k + 2U * rows)) {
      continue;
    }
    const TensorId w1_root = c.graph().root(w1);
    bool write_clash = false;
    for (std::uint32_t i = anchor.v + 1; i < reader.v; ++i) {
      ir::ForEachWrite(c.graph(), c.node(NodeId{i}), [&](TensorId root) {
        if (root == x_root || root == w0_root || root == w1_root) write_clash = true;
      });
      if (write_clash) break;
    }
    if (write_clash) continue;
    if (std::ranges::any_of(c.readers(first.out[0]), [&](NodeId r) { return r < reader; })) {
      continue;
    }
    Match match;
    match.nodes = {anchor, reader};
    if (!KeepsOrder(c, match)) continue;
    ir::TensorDesc w01d;
    w01d.format.encoding = enc;
    w01d.format.layout = format::Layout::kDense;
    w01d.format.shape = ir::ShapeOf({k, n_tot});
    w01d.nb = ir::NaturalStrides(w01d.format);
    ir::TensorDesc y01d;
    y01d.format.encoding = format::Encoding::kF32;
    y01d.format.layout = format::Layout::kDense;
    y01d.format.shape = ir::ShapeOf({n_tot, rows});
    y01d.nb = ir::NaturalStrides(y01d.format);
    ir::TensorDesc v0d;
    v0d.format.encoding = format::Encoding::kF32;
    v0d.format.layout = format::Layout::kDense;
    v0d.format.shape = ir::ShapeOf({w0d.ne(1), rows});
    v0d.nb = {4U, n_tot * 4U, n_tot * rows * 4U, n_tot * rows * 4U};
    ir::TensorDesc v1d = v0d;
    v1d.format.shape = ir::ShapeOf({w1d.ne(1), rows});
    const std::array<const ir::TensorDesc*, 2> cat_src{&w0d, &w1d};
    const std::array<const ir::TensorDesc*, 1> cat_out{&w01d};
    const std::array<const ir::TensorDesc*, 2> mm_src{&w01d, &xd};
    const std::array<const ir::TensorDesc*, 1> mm_out{&y01d};
    const std::array<const ir::TensorDesc*, 1> c0_src{&v0d};
    const std::array<const ir::TensorDesc*, 1> c0_out{&out0d};
    const std::array<const ir::TensorDesc*, 1> c1_src{&v1d};
    const std::array<const ir::TensorDesc*, 1> c1_out{&out1d};
    if (!c.view().NextCandidate(Prim(Op::kConcat), cat_src, cat_out,
                                ir::ToBytes(ir::ConcatParams{.dim = 1}), std::nullopt) ||
        !c.view().NextCandidate(Prim(Op::kMatMul), mm_src, mm_out, ir::ToBytes(p0), std::nullopt) ||
        !c.view().NextCandidate(Prim(Op::kCont), c0_src, c0_out, {}, std::nullopt) ||
        !c.view().NextCandidate(Prim(Op::kCont), c1_src, c1_out, {}, std::nullopt)) {
      continue;
    }
    match.sources = {w0, w1, x};
    match.params = ir::ToBytes(p0);
    return match;
  }
  return std::nullopt;
}

void Bf16StackedSiblingsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  const auto& first = c.original().node(m.nodes[0]);
  const auto& second = c.original().node(m.nodes[1]);
  ContextOf(c, second);
  ir::ProductParams p0{};
  std::memcpy(&p0, m.params.data(), sizeof(p0));
  const TensorId w0 = c.Map(m.sources[0]);
  const TensorId w1 = c.Map(m.sources[1]);
  const TensorId x = c.Map(m.sources[2]);
  const std::uint64_t n0 = c.original().tensor(first.src[0]).ne(1);
  const std::uint64_t n1 = c.original().tensor(second.src[0]).ne(1);
  const std::uint64_t n_tot = n0 + n1;
  const std::uint64_t rows = c.original().tensor(first.src[1]).ne(1);
  const TensorId w01 = c.builder().Concat(w0, w1, 1);
  const TensorId y01 = c.builder().MatMul(w01, x, p0);
  const std::array<std::uint64_t, 4> strides{4U, n_tot * 4U, n_tot * rows * 4U, n_tot * rows * 4U};
  const TensorId o0 = c.builder().Cont(c.builder().View(y01, ir::ShapeOf({n0, rows}), strides, 0U));
  const TensorId o1 =
      c.builder().Cont(c.builder().View(y01, ir::ShapeOf({n1, rows}), strides, n0 * 4U));
  c.Set(first.out[0], o0);
  c.Set(second.out[0], o1);
}

// Two or three trellis sibling decode projections sharing one F16 input
// (e.g. Q/K/V or small/mid gate/up) merged into one FusedKind::kPreparedProducts
// launch (column-sliced multi-GEMM).
std::optional<Match> TrellisSiblingProductsMatch(const MatchContext& c, NodeId anchor) {
  const auto& first = c.node(anchor);
  if (first.key != Prim(Op::kMatMul) || c.taken(anchor)) return std::nullopt;
  const auto p0 = first.Params<ir::ProductParams>();
  if (p0.accumulate != ir::Accumulate::kDefault || p0.hint != ir::ProductHint::kNone ||
      p0.arithmetic != ir::ProductArithmetic::kImplementation ||
      p0.reserved != decltype(p0.reserved){} ||
      p0.arithmetic_reserved != decltype(p0.arithmetic_reserved){}) {
    return std::nullopt;
  }
  const auto x = first.src[1];
  const auto& xd = c.tensor(x);
  if (xd.format.encoding != format::Encoding::kF16 || xd.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(xd) || xd.ne(0) < 128 || (xd.ne(0) % 128U) != 0U || xd.ne(1) < 1 ||
      xd.ne(1) > 16 || xd.ne(2) != 1 || xd.ne(3) != 1) {
    return std::nullopt;
  }
  const auto& w0 = c.tensor(first.src[0]);
  const auto out_enc = c.tensor(first.out[0]).format.encoding;
  if (w0.format.encoding != format::Encoding::kExl3Trellis ||
      w0.format.layout != format::Layout::kExl3Tiles || w0.is_view() || w0.view_offset != 0 ||
      w0.ne(2) != 1 || w0.ne(3) != 1 ||
      (out_enc != format::Encoding::kF16 && out_enc != format::Encoding::kF32) ||
      !ir::IsContiguous(c.tensor(first.out[0]))) {
    return std::nullopt;
  }
  Match match;
  match.nodes.push_back(anchor);
  match.sources.push_back(first.src[0]);
  match.params = ir::ToBytes(p0);
  std::vector<TensorId> outs{first.out[0]};
  for (const auto reader : c.readers(x)) {
    if (reader <= anchor || std::ranges::contains(match.nodes, reader)) continue;
    if (match.nodes.size() >= 3) break;
    const auto& prod = c.node(reader);
    if (c.taken(reader) || prod.key != Prim(Op::kMatMul) || prod.src[1] != x ||
        c.tensor(prod.out[0]).format.encoding != out_enc ||
        !ir::IsContiguous(c.tensor(prod.out[0]))) {
      continue;
    }
    const auto pi = prod.Params<ir::ProductParams>();
    if (pi.hint != p0.hint || pi.arithmetic != p0.arithmetic || pi.accumulate != p0.accumulate ||
        pi.reserved != p0.reserved || pi.arithmetic_reserved != p0.arithmetic_reserved) {
      continue;
    }
    const auto& wi = c.tensor(prod.src[0]);
    if (wi.format.encoding != format::Encoding::kExl3Trellis ||
        wi.format.layout != format::Layout::kExl3Tiles || wi.is_view() || wi.view_offset != 0 ||
        wi.format.params != w0.format.params || wi.ne(0) != w0.ne(0) || wi.ne(2) != 1 ||
        wi.ne(3) != 1) {
      continue;
    }
    bool unwritten = true;
    for (std::uint32_t i = anchor.v + 1; i < reader.v; ++i)
      ir::ForEachWrite(c.graph(), c.node(NodeId{i}),
                       [&](TensorId root) { unwritten = unwritten && root != c.graph().root(x); });
    if (!unwritten) continue;
    bool blocked_by_consumer = false;
    for (const TensorId out : outs) {
      if (std::ranges::any_of(c.readers(out), [&](NodeId r) { return r < reader; })) {
        blocked_by_consumer = true;
        break;
      }
    }
    if (blocked_by_consumer) break;
    match.nodes.push_back(reader);
    match.sources.push_back(prod.src[0]);
    outs.push_back(prod.out[0]);
  }
  if (match.nodes.size() < 2) return std::nullopt;
  match.sources.push_back(x);
  if (!KeepsOrder(c, match) ||
      !Implemented(c, ir::Fused(FusedKind::kPreparedProducts), match.sources, outs, match.params)) {
    return std::nullopt;
  }
  return match;
}
void TrellisSiblingProductsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  ContextOf(c, c.original().node(m.nodes.back()));
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  const auto out_enc = c.original().tensor(c.original().node(m.nodes[0]).out[0]).format.encoding;
  std::array<format::Encoding, 3> encodings{out_enc, out_enc, out_enc};
  const auto outputs = c.builder().FusedBytes(FusedKind::kPreparedProducts,
                                              std::span(sources).first(m.sources.size()), m.params,
                                              std::span(encodings).first(m.nodes.size()));
  for (std::size_t i = 0; i < m.nodes.size(); ++i)
    c.Set(c.original().node(m.nodes[i]).out[0], outputs[i]);
}

// Two to four dense EXL3 MXFP8 prefill projections sharing one F16/F32 input
// (e.g. gate/up, Q/K/V, MLA q_a/kv_a/idx_q) merged into one
// FusedKind::kPreparedProducts launch so `x_mxfp8` is quantized once and
// reused across all sibling projections (100% CUDA-graph safe, zero runtime
// pointer cache).
std::optional<Match> TrellisMxfp8SiblingProductsMatch(const MatchContext& c, NodeId anchor) {
  constexpr std::size_t kMaxTrellisMxfp8Siblings = 4;
  const auto& first = c.node(anchor);
  if (first.key != Prim(Op::kMatMul) || first.nsrc != 2 || first.nout != 1 || c.taken(anchor)) {
    return std::nullopt;
  }
  const auto p0 = first.Params<ir::ProductParams>();
  if (p0.accumulate != ir::Accumulate::kDefault || p0.hint != ir::ProductHint::kNone ||
      p0.arithmetic != ir::ProductArithmetic::kMxfp8F32 || p0.reserved != decltype(p0.reserved){} ||
      p0.arithmetic_reserved != decltype(p0.arithmetic_reserved){}) {
    return std::nullopt;
  }
  const auto x = first.src[1];
  const auto& xd = c.tensor(x);
  if ((xd.format.encoding != format::Encoding::kF16 &&
       xd.format.encoding != format::Encoding::kF32) ||
      xd.format.layout != format::Layout::kDense || !ir::IsContiguous(xd) || xd.ne(0) < 128 ||
      (xd.ne(0) % 128U) != 0U || xd.ne(1) < 128 || xd.ne(2) != 1 || xd.ne(3) != 1) {
    return std::nullopt;
  }
  const auto valid_trellis_weight = [&](const ir::TensorDesc& w) {
    return w.format.encoding == format::Encoding::kExl3Trellis &&
           w.format.layout == format::Layout::kExl3Tiles && !w.is_view() && w.view_offset == 0 &&
           w.ne(0) == xd.ne(0) && w.ne(1) >= 128 && (w.ne(1) % 128U) == 0U && w.ne(2) == 1 &&
           w.ne(3) == 1;
  };
  const auto valid_output = [](const ir::TensorDesc& o) {
    return (o.format.encoding == format::Encoding::kF16 ||
            o.format.encoding == format::Encoding::kF32) &&
           o.format.layout == format::Layout::kDense && ir::IsContiguous(o);
  };
  if (!valid_trellis_weight(c.tensor(first.src[0])) || !valid_output(c.tensor(first.out[0]))) {
    return std::nullopt;
  }
  Match match;
  match.nodes.push_back(anchor);
  match.sources.push_back(first.src[0]);
  match.params = ir::ToBytes(p0);
  std::vector<TensorId> outs{first.out[0]};
  for (const auto reader : c.readers(x)) {
    if (reader <= anchor || std::ranges::contains(match.nodes, reader)) continue;
    if (match.nodes.size() >= kMaxTrellisMxfp8Siblings) break;
    const auto& prod = c.node(reader);
    if (c.taken(reader) || prod.key != Prim(Op::kMatMul) || prod.nsrc != 2 || prod.nout != 1 ||
        prod.src[1] != x) {
      continue;
    }
    const auto pi = prod.Params<ir::ProductParams>();
    if (pi.accumulate != p0.accumulate || pi.hint != p0.hint || pi.arithmetic != p0.arithmetic ||
        pi.reserved != p0.reserved || pi.arithmetic_reserved != p0.arithmetic_reserved) {
      continue;
    }
    if (!valid_trellis_weight(c.tensor(prod.src[0])) || !valid_output(c.tensor(prod.out[0]))) {
      continue;
    }
    bool unwritten = true;
    const TensorId x_root = c.graph().root(x);
    const TensorId w_root = c.graph().root(prod.src[0]);
    for (std::uint32_t i = anchor.v + 1; i < reader.v; ++i) {
      ir::ForEachWrite(c.graph(), c.node(NodeId{i}), [&](TensorId root) {
        unwritten = unwritten && root != x_root && root != w_root;
      });
    }
    if (!unwritten) continue;
    bool blocked_by_consumer = false;
    for (const TensorId out : outs) {
      if (std::ranges::any_of(c.readers(out), [&](NodeId r) { return r < reader; })) {
        blocked_by_consumer = true;
        break;
      }
    }
    if (blocked_by_consumer) break;
    match.nodes.push_back(reader);
    if (!KeepsOrder(c, match)) {
      match.nodes.pop_back();
      break;
    }
    match.sources.push_back(prod.src[0]);
    outs.push_back(prod.out[0]);
  }
  if (match.nodes.size() < 2) return std::nullopt;
  match.sources.push_back(x);
  if (!KeepsOrder(c, match) ||
      !Implemented(c, ir::Fused(FusedKind::kPreparedProducts), match.sources, outs, match.params)) {
    return std::nullopt;
  }
  return match;
}

void TrellisMxfp8SiblingProductsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  ContextOf(c, c.original().node(m.nodes.back()));
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  std::array<format::Encoding, 4> encodings{};
  for (std::size_t i = 0; i < m.nodes.size(); ++i) {
    encodings[i] = c.original().tensor(c.original().node(m.nodes[i]).out[0]).format.encoding;
  }
  const auto outputs = c.builder().FusedBytes(FusedKind::kPreparedProducts,
                                              std::span(sources).first(m.sources.size()), m.params,
                                              std::span(encodings).first(m.nodes.size()));
  for (std::size_t i = 0; i < m.nodes.size(); ++i) {
    c.Set(c.original().node(m.nodes[i]).out[0], outputs[i]);
  }
}

// rms_norm_prepare_fp8 / rms_norm_prepare_fp4 (round 3): fuse
// fused.rms_norm_mul(x, w) + fused.prepare_fp{8,4}_rows(y) into one launch.
// When y has no reader besides prepare and prepared products (and is not a
// graph output, and x stays unwritten until the last product), elide y and
// point the products' raw-x dependency at x. When the only other readers are
// Convert(y -> BF16) nodes (and x stays unwritten until the last product),
// fold those Converts into the second output as BF16 (emit_norm=true,
// norm_bf16=true). Otherwise emit both payload and normed F32 rows.
struct RmsNormPrepareKind {
  FusedKind prepare;
  FusedKind prepared;
  FusedKind fused;
  std::uint64_t (*bytes)(std::uint64_t, std::uint64_t);
};
constexpr RmsNormPrepareKind kNormPrepFp8{FusedKind::kPrepareFp8Rows,
                                          FusedKind::kPreparedFp8Product,
                                          FusedKind::kRmsNormPrepareFp8, &Fp8RowsBytes};
constexpr RmsNormPrepareKind kNormPrepFp4{FusedKind::kPrepareFp4Rows,
                                          FusedKind::kPreparedFp4Product,
                                          FusedKind::kRmsNormPrepareFp4, &Fp4RowsBytes};

struct RmsNormPrepareDetail final : MatchDetail {
  NodeId norm_id{};
  NodeId prep_id{};
  std::vector<NodeId> bf16_convs;
};

template <const RmsNormPrepareKind& K>
std::optional<Match> RmsNormPrepareMatch(const MatchContext& c, NodeId anchor) {
  const auto& prep = c.node(anchor);
  if (prep.key != ir::Fused(K.prepare) || c.taken(anchor) || prep.nsrc != 1) return std::nullopt;
  const TensorId y = prep.src[0];
  const NodeId norm_id = c.graph().producer(y);
  if (!norm_id.valid() || c.taken(norm_id)) return std::nullopt;
  const auto& norm = c.node(norm_id);
  if (norm.key != ir::Fused(FusedKind::kRmsNormMul) || norm.nsrc != 2 || norm.out[0] != y)
    return std::nullopt;
  const TensorId x = norm.src[0];
  const TensorId w = norm.src[1];
  const auto& xd = c.tensor(x);
  const auto& wd = c.tensor(w);
  if (xd.format.encoding != format::Encoding::kF32 || xd.format.layout != format::Layout::kDense ||
      xd.ne(2) != 1 || xd.ne(3) != 1 || K.bytes(xd.ne(0), xd.ne(1)) == 0 ||
      wd.format.encoding != format::Encoding::kF32 || wd.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(wd) || wd.shape().ne != ir::ShapeOf({xd.ne(0)}).ne)
    return std::nullopt;
  for (std::uint32_t i = norm_id.v + 1; i < anchor.v; ++i) {
    bool clash = false;
    ir::ForEachWrite(c.graph(), c.node(NodeId{i}), [&](TensorId root) {
      if (root == c.graph().root(x) || root == c.graph().root(w) || root == c.graph().root(y))
        clash = true;
    });
    if (clash) return std::nullopt;
  }
  const TensorId payload = prep.out[0];
  bool emit_norm = c.external(y);
  NodeId last_reader = anchor;
  std::vector<NodeId> bf16_convs;
  bool other_non_conv = false;
  for (const auto reader : c.readers(y)) {
    if (reader > last_reader) last_reader = reader;
    if (reader == anchor) continue;
    const auto& reader_node = c.node(reader);
    if (reader_node.key == ir::Fused(K.prepared) && reader_node.nsrc == 3 &&
        reader_node.src[1] == y && reader_node.src[2] == payload)
      continue;
    emit_norm = true;
    if (!c.external(y) && !c.taken(reader) && reader_node.key == Prim(Op::kConvert) &&
        reader_node.nsrc == 1 && reader_node.nout == 1 &&
        c.tensor(reader_node.out[0]).format.encoding == format::Encoding::kBF16 &&
        c.tensor(reader_node.out[0]).format.layout == format::Layout::kDense &&
        ir::IsContiguous(c.tensor(reader_node.out[0])) &&
        c.tensor(reader_node.out[0]).shape().ne == xd.shape().ne) {
      bf16_convs.push_back(reader);
    } else {
      other_non_conv = true;
    }
  }
  bool x_written = false;
  for (std::uint32_t i = norm_id.v + 1; i < last_reader.v; ++i) {
    ir::ForEachWrite(c.graph(), c.node(NodeId{i}), [&](TensorId root) {
      if (root == c.graph().root(x)) x_written = true;
    });
    if (x_written) break;
  }
  if (!emit_norm && x_written) emit_norm = true;
  bool norm_bf16 = false;
  if (emit_norm && !bf16_convs.empty() && !other_non_conv && !x_written) {
    // Verify no write clash on x or w before bf16_convs (the norm runs at norm_id).
    norm_bf16 = true;
  }
  const ir::NormPrepareParams params{
      .eps = norm.Params<ir::NormParams>().eps, .emit_norm = emit_norm, .norm_bf16 = norm_bf16};
  ir::TensorDesc norm_out = c.tensor(y);
  if (norm_bf16) {
    norm_out.format.encoding = format::Encoding::kBF16;
    norm_out.nb = ir::NaturalStrides(norm_out.format);
  }
  const std::array<const ir::TensorDesc*, 2> src{&xd, &wd};
  const std::array<const ir::TensorDesc*, 2> out2{&c.tensor(payload), &norm_out};
  const auto out = std::span(out2).first(emit_norm ? 2U : 1U);
  if (!c.view().NextCandidate(ir::Fused(K.fused), src, out, ir::ToBytes(params), std::nullopt))
    return std::nullopt;
  auto detail = std::make_shared<RmsNormPrepareDetail>();
  detail->norm_id = norm_id;
  detail->prep_id = anchor;
  if (norm_bf16) detail->bf16_convs = bf16_convs;
  Match m;
  m.nodes = {norm_id, anchor};
  if (norm_bf16) {
    m.nodes.insert(m.nodes.end(), bf16_convs.begin(), bf16_convs.end());
    std::ranges::sort(m.nodes);
    if (!KeepsOrder(c, m)) {
      // Fall back to keeping bf16_convs separate.
      const ir::NormPrepareParams f32_params{
          .eps = norm.Params<ir::NormParams>().eps, .emit_norm = true, .norm_bf16 = false};
      const std::array<const ir::TensorDesc*, 2> f32_out{&c.tensor(payload), &c.tensor(y)};
      if (!c.view().NextCandidate(ir::Fused(K.fused), src, f32_out, ir::ToBytes(f32_params),
                                  std::nullopt))
        return std::nullopt;
      detail->bf16_convs.clear();
      m.nodes = {norm_id, anchor};
      m.sources = {x, w};
      m.params = ir::ToBytes(f32_params);
      m.detail = std::move(detail);
      return m;
    }
  }
  m.sources = {x, w};
  m.params = ir::ToBytes(params);
  m.detail = std::move(detail);
  return m;
}

template <const RmsNormPrepareKind& K>
void RmsNormPrepareRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index != 0) return;
  const auto& detail = static_cast<const RmsNormPrepareDetail&>(*m.detail);
  const auto& norm = c.original().node(detail.norm_id);
  const auto& prep = c.original().node(detail.prep_id);
  ContextOf(c, norm);
  ir::NormPrepareParams params{};
  std::memcpy(&params, m.params.data(), sizeof(params));
  const std::array source{c.Map(m.sources[0]), c.Map(m.sources[1])};
  const auto outs = c.builder().FusedBytes(K.fused, source, m.params, {});
  c.Set(prep.out[0], outs[0]);
  if (params.emit_norm && params.norm_bf16) {
    for (const NodeId conv_id : detail.bf16_convs) {
      const auto& conv = c.original().node(conv_id);
      c.Set(conv.out[0], outs[1]);
    }
    c.Set(norm.out[0], c.Map(m.sources[0]));
  } else {
    c.Set(norm.out[0], params.emit_norm ? outs[1] : c.Map(m.sources[0]));
  }
}

// glu_bf16_out (round 2): a split F32 SwiGLU or GeGLU-tanh whose only reader is
// Convert(F32 -> BF16) (typically inserted by round-1 bf16_inputs before a
// BF16-weight down projection) fuses into a direct BF16-output GLU, avoiding
// the F32 intermediate write and read while preserving exact RNE BF16 bits.
struct GluBf16OutDetail final : MatchDetail {
  NodeId glu_id{};
  std::vector<NodeId> reshapes;
  NodeId conv_id{};
};

std::optional<Match> GluBf16OutMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& glu = c.node(anchor);
  const bool fused_glu =
      glu.key == ir::Fused(FusedKind::kMatMulGlu) && glu.nsrc == 3 && glu.src[2].valid();
  if ((glu.key != Prim(Op::kGlu) && !fused_glu) || c.taken(anchor) ||
      (!fused_glu && (glu.nsrc != 2 || !glu.src[1].valid())) || c.external(glu.out[0]))
    return std::nullopt;
  const auto gp = glu.Params<ir::GluParams>();
  if ((gp.kind != ir::GluKind::kSwiGlu && gp.kind != ir::GluKind::kGeGluTanh) || gp.swapped)
    return std::nullopt;
  const ir::TensorDesc& go = c.tensor(glu.out[0]);
  if (go.format.encoding != format::Encoding::kF32 || !ir::IsContiguous(go)) return std::nullopt;
  if (!fused_glu) {
    const ir::TensorDesc& g0 = c.tensor(glu.src[0]);
    const ir::TensorDesc& g1 = c.tensor(glu.src[1]);
    if (g0.format.encoding != format::Encoding::kF32 ||
        g1.format.encoding != format::Encoding::kF32 || !ir::IsContiguous(g0) ||
        !ir::IsContiguous(g1))
      return std::nullopt;
  }
  // Walk through any single-reader Reshape chain between GLU and Convert(F32 -> BF16).
  std::vector<NodeId> reshapes;
  TensorId cur = glu.out[0];
  NodeId conv_id{};
  for (int depth = 0; depth < 4; ++depth) {
    const auto reader = c.OnlyReader(cur);
    if (!reader || !reader->valid() || c.taken(*reader)) return std::nullopt;
    const ir::Node& rn = c.node(*reader);
    if (rn.key == Prim(Op::kReshape) && rn.nsrc == 1 && rn.src[0] == cur &&
        !c.external(rn.out[0])) {
      reshapes.push_back(*reader);
      cur = rn.out[0];
      continue;
    }
    if (rn.key == Prim(Op::kConvert) && rn.nsrc == 1 && rn.src[0] == cur) {
      conv_id = *reader;
      break;
    }
    return std::nullopt;
  }
  if (!conv_id.valid()) return std::nullopt;
  const ir::Node& conv = c.node(conv_id);
  const ir::TensorDesc& co = c.tensor(conv.out[0]);
  if (co.format.encoding != format::Encoding::kBF16 || !ir::IsContiguous(co)) return std::nullopt;
  ir::TensorDesc glu_bf16 = go;
  glu_bf16.format.encoding = format::Encoding::kBF16;
  glu_bf16.nb = ir::NaturalStrides(glu_bf16.format);
  const std::array<const ir::TensorDesc*, 1> out{&glu_bf16};
  if (fused_glu) {
    const std::array<const ir::TensorDesc*, 3> src{&c.tensor(glu.src[0]), &c.tensor(glu.src[1]),
                                                   &c.tensor(glu.src[2])};
    if (!HasCandidateNoAllocation(c, glu.key, src, out, glu.params)) return std::nullopt;
  } else {
    const std::array<const ir::TensorDesc*, 2> src{&c.tensor(glu.src[0]), &c.tensor(glu.src[1])};
    if (!HasCandidateNoAllocation(c, glu.key, src, out, glu.params)) return std::nullopt;
  }
  auto detail = std::make_shared<GluBf16OutDetail>();
  detail->glu_id = anchor;
  detail->reshapes = reshapes;
  detail->conv_id = conv_id;
  Match m;
  m.nodes.push_back(anchor);
  for (NodeId r : reshapes) m.nodes.push_back(r);
  m.nodes.push_back(conv_id);
  std::ranges::sort(m.nodes);
  m.detail = std::move(detail);
  if (!KeepsOrder(c, m)) return std::nullopt;
  return m;
}

void GluBf16OutRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& detail = static_cast<const GluBf16OutDetail&>(*m.detail);
  const NodeId id = m.nodes.at(index);
  if (id != detail.glu_id) return;
  const ir::Graph& g = c.original();
  const ir::Node& glu = g.node(detail.glu_id);
  const ir::Node& conv = g.node(detail.conv_id);
  ContextOf(c, glu);
  ir::TensorDesc glu_out = g.tensor(glu.out[0]);
  glu_out.format.encoding = g.tensor(conv.out[0]).format.encoding;
  glu_out.nb = ir::NaturalStrides(glu_out.format);
  const std::array<ir::TensorDesc, 1> req{glu_out};
  TensorId out{};
  if (glu.key == ir::Fused(FusedKind::kMatMulGlu)) {
    const std::array<TensorId, 3> src{c.Map(glu.src[0]), c.Map(glu.src[1]), c.Map(glu.src[2])};
    out = c.builder().Emit(glu.key, glu.params, src, req)[0];
  } else {
    const std::array<TensorId, 2> src{c.Map(glu.src[0]), c.Map(glu.src[1])};
    out = c.builder().Emit(glu.key, glu.params, src, req)[0];
  }
  for (NodeId r : detail.reshapes) {
    const ir::Node& rn = g.node(r);
    out = c.builder().Reshape(out, g.tensor(rn.out[0]).shape());
  }
  c.Set(conv.out[0], out);
}

// bf16_dense_glu (round 3): when a BF16-output split SwiGLU/GeGLU-tanh (from
// round-2 glu_bf16_out) reads F32 dense outputs of BF16-weight MatMuls that
// only it reads, record gate and up directly in BF16 (halving MLP intermediate
// traffic and using BF16-output cuBLAS GEMM + vectorized BF16 GLU).
struct Bf16DenseGluDetail final : MatchDetail {
  NodeId gate_id{};
  NodeId up_id{};
  NodeId anchor{};
};

std::optional<Match> Bf16DenseGluMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& glu = c.node(anchor);
  if (glu.key != Prim(Op::kGlu) || c.taken(anchor) || glu.nsrc != 2 || !glu.src[1].valid())
    return std::nullopt;
  const auto gp = glu.Params<ir::GluParams>();
  if ((gp.kind != ir::GluKind::kSwiGlu && gp.kind != ir::GluKind::kGeGluTanh) || gp.swapped ||
      c.tensor(glu.out[0]).format.encoding != format::Encoding::kBF16)
    return std::nullopt;
  const TensorId gate = glu.src[0];
  const TensorId up = glu.src[1];
  if (gate == up || c.external(gate) || c.external(up) || c.OnlyReader(gate) != anchor ||
      c.OnlyReader(up) != anchor)
    return std::nullopt;
  const auto& gd = c.tensor(gate);
  const auto& ud = c.tensor(up);
  if (gd.format.encoding != format::Encoding::kF32 ||
      ud.format.encoding != format::Encoding::kF32 || gd.format.layout != format::Layout::kDense ||
      ud.format.layout != format::Layout::kDense || !ir::IsContiguous(gd) ||
      !ir::IsContiguous(ud) || gd.shape().ne != ud.shape().ne)
    return std::nullopt;
  const NodeId gate_id = c.graph().producer(gate);
  const NodeId up_id = c.graph().producer(up);
  if (!gate_id.valid() || !up_id.valid() || gate_id == up_id || c.taken(gate_id) || c.taken(up_id))
    return std::nullopt;
  const auto is_bf16_prod = [&](const ir::Node& n, TensorId out) {
    if (n.key != Prim(Op::kMatMul) || n.nout != 1 || n.out[0] != out) return false;
    const auto we = c.tensor(n.src[0]).format.encoding;
    return (we == format::Encoding::kBF16 || we == format::Encoding::kAffine ||
            we == format::Encoding::kNvfp4) &&
           c.tensor(n.src[1]).format.encoding == format::Encoding::kBF16 &&
           c.tensor(n.src[1]).ne(1) > (we == format::Encoding::kBF16 ? Bf16VectorRows(c) : 16U);
  };
  const ir::Node& gn = c.node(gate_id);
  const ir::Node& un = c.node(up_id);
  if (!is_bf16_prod(gn, gate) || !is_bf16_prod(un, up)) return std::nullopt;
  const auto as_bf16 = [](const ir::TensorDesc& d) {
    ir::TensorDesc r = d;
    r.format.encoding = format::Encoding::kBF16;
    r.nb = ir::NaturalStrides(r.format);
    r.view_of = {};
    r.view_offset = 0;
    return r;
  };
  const ir::TensorDesc g_bf16 = as_bf16(gd);
  const ir::TensorDesc u_bf16 = as_bf16(ud);
  const auto prod_ok = [&](const ir::Node& n, const ir::TensorDesc& out_bf16) {
    const std::array<const ir::TensorDesc*, 2> src{&c.tensor(n.src[0]), &c.tensor(n.src[1])};
    const std::array<const ir::TensorDesc*, 1> out{&out_bf16};
    return HasCandidateNoAllocation(c, n.key, src, out, n.params);
  };
  if (!prod_ok(gn, g_bf16) || !prod_ok(un, u_bf16)) return std::nullopt;
  const std::array<const ir::TensorDesc*, 2> gsrc{&g_bf16, &u_bf16};
  const std::array<const ir::TensorDesc*, 1> gout{&c.tensor(glu.out[0])};
  if (!HasCandidateNoAllocation(c, glu.key, gsrc, gout, glu.params)) return std::nullopt;
  auto detail = std::make_shared<Bf16DenseGluDetail>();
  detail->gate_id = gate_id;
  detail->up_id = up_id;
  detail->anchor = anchor;
  Match m;
  m.nodes = {gate_id, up_id, anchor};
  std::ranges::sort(m.nodes);
  m.numerical_sites = {gate_id, up_id};
  m.detail = std::move(detail);
  if (!KeepsOrder(c, m)) return std::nullopt;
  return m;
}

void Bf16DenseGluRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& detail = static_cast<const Bf16DenseGluDetail&>(*m.detail);
  const NodeId id = m.nodes.at(index);
  const ir::Node& n = c.original().node(id);
  ContextOf(c, n);
  const std::array<TensorId, 2> src{c.Map(n.src[0]), c.Map(n.src[1])};
  if (id == detail.gate_id || id == detail.up_id) {
    ir::TensorDesc out = c.original().tensor(n.out[0]);
    out.format.encoding = format::Encoding::kBF16;
    out.nb = ir::NaturalStrides(out.format);
    const std::array<ir::TensorDesc, 1> req{out};
    c.Set(n.out[0], c.builder().Emit(n.key, n.params, src, req)[0]);
  } else {
    const std::array<ir::TensorDesc, 1> req{c.original().tensor(n.out[0])};
    c.Set(n.out[0], c.builder().Emit(n.key, n.params, src, req)[0]);
  }
}

// glu_f16_out (round 2): a split F32 SwiGLU or GeGLU-tanh whose only reader is
// Convert(F32 -> F16) (typically inserted by round-1 trellis_products before an
// EXL3 down projection) fuses into a direct F16-output GLU, avoiding the F32
// intermediate write and read while preserving exact RNE F16 bits.
std::optional<Match> GluF16OutMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& glu = c.node(anchor);
  if (glu.key != Prim(Op::kGlu) || c.taken(anchor) || glu.nsrc != 2 || !glu.src[1].valid() ||
      c.external(glu.out[0]))
    return std::nullopt;
  const auto gp = glu.Params<ir::GluParams>();
  if ((gp.kind != ir::GluKind::kSwiGlu && gp.kind != ir::GluKind::kGeGluTanh) || gp.swapped)
    return std::nullopt;
  const ir::TensorDesc& go = c.tensor(glu.out[0]);
  const ir::TensorDesc& g0 = c.tensor(glu.src[0]);
  const ir::TensorDesc& g1 = c.tensor(glu.src[1]);
  if (go.format.encoding != format::Encoding::kF32 || !ir::IsContiguous(go) ||
      g0.format.encoding != format::Encoding::kF32 ||
      g1.format.encoding != format::Encoding::kF32 || !ir::IsContiguous(g0) ||
      !ir::IsContiguous(g1))
    return std::nullopt;
  const auto conv_opt = c.OnlyReader(glu.out[0]);
  if (!conv_opt || !conv_opt->valid() || c.taken(*conv_opt)) return std::nullopt;
  const NodeId conv_id = *conv_opt;
  const ir::Node& conv = c.node(conv_id);
  if (conv.key != Prim(Op::kConvert) || conv.nsrc != 1 || conv.src[0] != glu.out[0])
    return std::nullopt;
  const ir::TensorDesc& co = c.tensor(conv.out[0]);
  if (co.format.encoding != format::Encoding::kF16 || !ir::IsContiguous(co)) return std::nullopt;
  const std::array<const ir::TensorDesc*, 2> src{&g0, &g1};
  const std::array<const ir::TensorDesc*, 1> out{&co};
  if (!HasCandidateNoAllocation(c, glu.key, src, out, glu.params)) return std::nullopt;
  auto detail = std::make_shared<GluBf16OutDetail>();
  detail->glu_id = anchor;
  detail->conv_id = conv_id;
  Match m;
  m.nodes = {anchor, conv_id};
  std::ranges::sort(m.nodes);
  m.detail = std::move(detail);
  if (!KeepsOrder(c, m)) return std::nullopt;
  return m;
}

// norm_gate_f16_out (round 2): a gated RMSNorm (kNormGate) whose only reader
// chain (through dense contiguous Reshapes / zero-offset Views) is
// Convert(F32 -> F16) emits F16 directly, preserving exact RNE F16 bits while
// eliminating the F32->F16 intermediate buffer and Convert kernel.
struct NormGateOutDetail final : MatchDetail {
  NodeId ng_id{};
  std::vector<NodeId> reshapes;
  NodeId conv_id{};
};

std::optional<Match> NormGateF16OutMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& ng = c.node(anchor);
  if (ng.key != ir::Fused(FusedKind::kNormGate) || c.taken(anchor) || ng.nsrc != 3 ||
      ng.nout != 1 || c.external(ng.out[0])) {
    return std::nullopt;
  }
  const ir::TensorDesc& ngo = c.tensor(ng.out[0]);
  if (ngo.format.encoding != format::Encoding::kF32 || !ir::IsContiguous(ngo)) {
    return std::nullopt;
  }
  std::vector<NodeId> reshapes;
  TensorId cur = ng.out[0];
  NodeId conv_id{};
  for (int depth = 0; depth < 4; ++depth) {
    const auto reader = c.OnlyReader(cur);
    if (!reader || !reader->valid() || c.taken(*reader)) return std::nullopt;
    const ir::Node& node = c.node(*reader);
    if ((node.key == Prim(Op::kReshape) ||
         (node.key == Prim(Op::kView) && ir::IsContiguous(c.tensor(node.out[0])) &&
          c.tensor(node.out[0]).view_offset == 0 &&
          ir::Elements(c.tensor(node.out[0]).shape()) == ir::Elements(c.tensor(cur).shape()))) &&
        node.nsrc == 1 && node.src[0] == cur && !c.external(node.out[0])) {
      reshapes.push_back(*reader);
      cur = node.out[0];
      continue;
    }
    if (node.key == Prim(Op::kConvert) && node.nsrc == 1 && node.src[0] == cur) {
      conv_id = *reader;
      break;
    }
    return std::nullopt;
  }
  if (!conv_id.valid()) return std::nullopt;
  const ir::Node& conv = c.node(conv_id);
  const ir::TensorDesc& co = c.tensor(conv.out[0]);
  if (co.format.encoding != format::Encoding::kF16 || !ir::IsContiguous(co)) return std::nullopt;
  ir::TensorDesc ng_f16 = ngo;
  ng_f16.format.encoding = format::Encoding::kF16;
  ng_f16.nb = ir::NaturalStrides(ng_f16.format);
  const std::array<const ir::TensorDesc*, 3> src{&c.tensor(ng.src[0]), &c.tensor(ng.src[1]),
                                                 &c.tensor(ng.src[2])};
  const std::array<const ir::TensorDesc*, 1> out{&ng_f16};
  if (!HasCandidateNoAllocation(c, ng.key, src, out, ng.params)) return std::nullopt;
  auto detail = std::make_shared<NormGateOutDetail>();
  detail->ng_id = anchor;
  detail->reshapes = reshapes;
  detail->conv_id = conv_id;
  Match matched;
  matched.nodes.push_back(anchor);
  for (NodeId r : reshapes) matched.nodes.push_back(r);
  matched.nodes.push_back(conv_id);
  std::ranges::sort(matched.nodes);
  matched.detail = std::move(detail);
  if (!KeepsOrder(c, matched)) return std::nullopt;
  return matched;
}

void NormGateF16OutRewrite(RewriteContext& c, const Match& matched, std::size_t index) {
  const auto& detail = static_cast<const NormGateOutDetail&>(*matched.detail);
  if (matched.nodes.at(index) != detail.ng_id) return;
  const ir::Graph& g = c.original();
  const ir::Node& ng = g.node(detail.ng_id);
  const ir::Node& conv = g.node(detail.conv_id);
  ContextOf(c, ng);
  ir::TensorDesc ng_out = g.tensor(ng.out[0]);
  ng_out.format.encoding = g.tensor(conv.out[0]).format.encoding;
  ng_out.nb = ir::NaturalStrides(ng_out.format);
  const std::array<ir::TensorDesc, 1> req{ng_out};
  const std::array<TensorId, 3> src{c.Map(ng.src[0]), c.Map(ng.src[1]), c.Map(ng.src[2])};
  TensorId out = c.builder().Emit(ng.key, ng.params, src, req)[0];
  for (NodeId r : detail.reshapes) {
    const ir::Node& view_node = g.node(r);
    out = c.builder().Reshape(out, g.tensor(view_node.out[0]).shape());
  }
  c.Set(conv.out[0], out);
}

// f16_trellis_glu (round 3): when an F16-output split SwiGLU/GeGLU-tanh (from
// round-2 glu_f16_out) reads F32 dense outputs of EXL3-trellis MatMuls (decode
// or prefill) that only it reads, record gate and up directly in F16 (matching
// ExLlamaV3's F16 gate/up -> act_mul_kernel_h -> F16 down path and eliminating
// the F32 intermediate DRAM round-trip).
std::optional<Match> F16TrellisGluMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& glu = c.node(anchor);
  if (glu.key != Prim(Op::kGlu) || c.taken(anchor) || glu.nsrc != 2 || !glu.src[1].valid())
    return std::nullopt;
  const auto gp = glu.Params<ir::GluParams>();
  if ((gp.kind != ir::GluKind::kSwiGlu && gp.kind != ir::GluKind::kGeGluTanh) || gp.swapped ||
      c.tensor(glu.out[0]).format.encoding != format::Encoding::kF16)
    return std::nullopt;
  const TensorId gate = glu.src[0];
  const TensorId up = glu.src[1];
  if (gate == up || c.external(gate) || c.external(up) || c.OnlyReader(gate) != anchor ||
      c.OnlyReader(up) != anchor)
    return std::nullopt;
  const auto& gd = c.tensor(gate);
  const auto& ud = c.tensor(up);
  if (gd.format.encoding != format::Encoding::kF32 ||
      ud.format.encoding != format::Encoding::kF32 || gd.format.layout != format::Layout::kDense ||
      ud.format.layout != format::Layout::kDense || !ir::IsContiguous(gd) ||
      !ir::IsContiguous(ud) || gd.shape().ne != ud.shape().ne)
    return std::nullopt;
  const NodeId gate_id = c.graph().producer(gate);
  const NodeId up_id = c.graph().producer(up);
  if (!gate_id.valid() || !up_id.valid() || gate_id == up_id || c.taken(gate_id) || c.taken(up_id))
    return std::nullopt;
  const auto is_trellis_prod = [&](const ir::Node& n, TensorId out) {
    if (n.key != Prim(Op::kMatMul) || n.nout != 1 || n.out[0] != out) return false;
    return c.tensor(n.src[0]).format.encoding == format::Encoding::kExl3Trellis &&
           c.tensor(n.src[0]).format.layout == format::Layout::kExl3Tiles &&
           c.tensor(n.src[1]).format.encoding == format::Encoding::kF16;
  };
  const ir::Node& gn = c.node(gate_id);
  const ir::Node& un = c.node(up_id);
  if (!is_trellis_prod(gn, gate) || !is_trellis_prod(un, up)) return std::nullopt;
  const auto as_f16 = [](const ir::TensorDesc& d) {
    ir::TensorDesc r = d;
    r.format.encoding = format::Encoding::kF16;
    r.nb = ir::NaturalStrides(r.format);
    r.view_of = {};
    r.view_offset = 0;
    return r;
  };
  const ir::TensorDesc g_f16 = as_f16(gd);
  const ir::TensorDesc u_f16 = as_f16(ud);
  const auto prod_ok = [&](const ir::Node& n, const ir::TensorDesc& out_f16) {
    const std::array<const ir::TensorDesc*, 2> src{&c.tensor(n.src[0]), &c.tensor(n.src[1])};
    const std::array<const ir::TensorDesc*, 1> out{&out_f16};
    return HasCandidateNoAllocation(c, n.key, src, out, n.params);
  };
  if (!prod_ok(gn, g_f16) || !prod_ok(un, u_f16)) return std::nullopt;
  const std::array<const ir::TensorDesc*, 2> gsrc{&g_f16, &u_f16};
  const std::array<const ir::TensorDesc*, 1> gout{&c.tensor(glu.out[0])};
  if (!HasCandidateNoAllocation(c, glu.key, gsrc, gout, glu.params)) return std::nullopt;
  auto detail = std::make_shared<Bf16DenseGluDetail>();
  detail->gate_id = gate_id;
  detail->up_id = up_id;
  detail->anchor = anchor;
  Match m;
  m.nodes = {gate_id, up_id, anchor};
  std::ranges::sort(m.nodes);
  m.numerical_sites = {gate_id, up_id};
  m.detail = std::move(detail);
  if (!KeepsOrder(c, m)) return std::nullopt;
  return m;
}

void F16TrellisGluRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& detail = static_cast<const Bf16DenseGluDetail&>(*m.detail);
  const NodeId id = m.nodes.at(index);
  const ir::Node& n = c.original().node(id);
  ContextOf(c, n);
  const std::array<TensorId, 2> src{c.Map(n.src[0]), c.Map(n.src[1])};
  if (id == detail.gate_id || id == detail.up_id) {
    ir::TensorDesc out = c.original().tensor(n.out[0]);
    out.format.encoding = format::Encoding::kF16;
    out.nb = ir::NaturalStrides(out.format);
    const std::array<ir::TensorDesc, 1> req{out};
    c.Set(n.out[0], c.builder().Emit(n.key, n.params, src, req)[0]);
  } else {
    const std::array<ir::TensorDesc, 1> req{c.original().tensor(n.out[0])};
    c.Set(n.out[0], c.builder().Emit(n.key, n.params, src, req)[0]);
  }
}

// bf16_glu_inputs (round 3): when a fused.glu_mul_mat's gate and up are F32
// dense outputs of products (MatMul or prepared_fp4_product) read only by it,
// and both producers accept BF16 output while glu_mul_mat accepts BF16 gate
// and up, record gate and up in BF16 (halving MLP intermediate traffic).
struct Bf16GluInputsDetail final : MatchDetail {
  NodeId gate_id{};
  NodeId up_id{};
  NodeId anchor{};
};

std::optional<Match> Bf16GluInputsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& glu_mm = c.node(anchor);
  if (glu_mm.key != ir::Fused(FusedKind::kGluMatMul) || c.taken(anchor) ||
      (glu_mm.nsrc != 3 && glu_mm.nsrc != 4))
    return std::nullopt;
  const TensorId gate = glu_mm.src[1];
  const TensorId up = glu_mm.src[2];
  if (!gate.valid() || !up.valid() || gate == up || c.external(gate) || c.external(up) ||
      c.OnlyReader(gate) != anchor || c.OnlyReader(up) != anchor)
    return std::nullopt;
  const auto& gd = c.tensor(gate);
  const auto& ud = c.tensor(up);
  if (gd.format.encoding != format::Encoding::kF32 ||
      ud.format.encoding != format::Encoding::kF32 || gd.format.layout != format::Layout::kDense ||
      ud.format.layout != format::Layout::kDense || !ir::IsContiguous(gd) ||
      !ir::IsContiguous(ud) || gd.ne(0) % 8 != 0 || gd.shape().ne != ud.shape().ne)
    return std::nullopt;
  const NodeId gate_id = c.graph().producer(gate);
  const NodeId up_id = c.graph().producer(up);
  if (!gate_id.valid() || !up_id.valid() || gate_id == up_id || c.taken(gate_id) || c.taken(up_id))
    return std::nullopt;
  const auto is_prod = [](const ir::Node& n, TensorId out) {
    return (n.key == Prim(Op::kMatMul) || n.key == ir::Fused(FusedKind::kPreparedFp4Product) ||
            n.key == ir::Fused(FusedKind::kPreparedFp8Product)) &&
           n.nout == 1 && n.out[0] == out;
  };
  const ir::Node& gn = c.node(gate_id);
  const ir::Node& un = c.node(up_id);
  if (!is_prod(gn, gate) || !is_prod(un, up)) return std::nullopt;
  const auto as_bf16 = [](const ir::TensorDesc& d) {
    ir::TensorDesc r = d;
    r.format.encoding = format::Encoding::kBF16;
    r.nb = ir::NaturalStrides(r.format);
    r.view_of = {};
    r.view_offset = 0;
    return r;
  };
  const ir::TensorDesc g_bf16 = as_bf16(gd);
  const ir::TensorDesc u_bf16 = as_bf16(ud);
  const auto prod_ok = [&](const ir::Node& n, const ir::TensorDesc& out_bf16) {
    std::array<const ir::TensorDesc*, ir::kMaxSources> src{};
    for (std::size_t i = 0; i < n.nsrc; ++i) src[i] = &c.tensor(n.src[i]);
    const std::array<const ir::TensorDesc*, 1> out{&out_bf16};
    return HasCandidateNoAllocation(c, n.key, std::span(src).first(n.nsrc), out, n.params);
  };
  if (!prod_ok(gn, g_bf16) || !prod_ok(un, u_bf16)) return std::nullopt;
  std::array<const ir::TensorDesc*, 4> gsrc{};
  gsrc[0] = &c.tensor(glu_mm.src[0]);
  gsrc[1] = &g_bf16;
  gsrc[2] = &u_bf16;
  if (glu_mm.nsrc == 4) gsrc[3] = &c.tensor(glu_mm.src[3]);
  const std::array<const ir::TensorDesc*, 1> gout{&c.tensor(glu_mm.out[0])};
  if (!HasCandidateNoAllocation(c, glu_mm.key, std::span(gsrc).first(glu_mm.nsrc), gout,
                                glu_mm.params))
    return std::nullopt;
  auto detail = std::make_shared<Bf16GluInputsDetail>();
  detail->gate_id = gate_id;
  detail->up_id = up_id;
  detail->anchor = anchor;
  Match m;
  m.nodes = {gate_id, up_id, anchor};
  std::ranges::sort(m.nodes);
  m.numerical_sites = {gate_id, up_id};
  m.detail = std::move(detail);
  if (!KeepsOrder(c, m)) return std::nullopt;
  return m;
}

void Bf16GluInputsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& detail = static_cast<const Bf16GluInputsDetail&>(*m.detail);
  const NodeId id = m.nodes.at(index);
  const ir::Node& n = c.original().node(id);
  ContextOf(c, n);
  std::array<TensorId, ir::kMaxSources> src{};
  for (std::size_t i = 0; i < n.nsrc; ++i) src[i] = c.Map(n.src[i]);
  if (id == detail.gate_id || id == detail.up_id) {
    ir::TensorDesc out = c.original().tensor(n.out[0]);
    out.format.encoding = format::Encoding::kBF16;
    out.nb = ir::NaturalStrides(out.format);
    const std::array<ir::TensorDesc, 1> req{out};
    c.Set(n.out[0], c.builder().Emit(n.key, n.params, std::span(src).first(n.nsrc), req)[0]);
  } else {
    c.Set(n.out[0], c.builder().FusedBytes(FusedKind::kGluMatMul, std::span(src).first(n.nsrc),
                                           n.params, {})[0]);
  }
}

// bf16_fp8_rows (round 3): a declared-FP8 product (prepared_fp8_product or
// MatMul) whose F32 output is read only by GDN conv/history or norm_gate's
// gate (through reshapes/views) records its output in BF16 directly.
struct Bf16Fp8RowsDetail final : MatchDetail {
  NodeId anchor{};
  std::vector<NodeId> shaped;
};

std::optional<Match> Bf16Fp8RowsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if ((p.key != ir::Fused(FusedKind::kPreparedFp8Product) && p.key != Prim(Op::kMatMul)) ||
      c.taken(anchor) || p.nout != 1)
    return std::nullopt;
  const ir::TensorDesc& pd = c.tensor(p.out[0]);
  if (pd.format.encoding != format::Encoding::kF32 || pd.format.layout != format::Layout::kDense ||
      !ir::IsContiguous(pd) || pd.ne(0) % 8 != 0)
    return std::nullopt;
  const auto& wd = c.tensor(p.src[0]);
  if (wd.format.encoding != format::Encoding::kFp8Scaled || !wd.format.params.fp8_inputs)
    return std::nullopt;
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
      auto only_slots = [&](auto... allowed) {
        bool hit = false;
        for (std::size_t i = 0; i < q.nsrc; ++i) {
          if (q.src[i] != t) continue;
          if (((i != static_cast<std::size_t>(allowed)) && ...)) return false;
          hit = true;
        }
        return hit;
      };
      if (q.key == Prim(Op::kReshape) || q.key == Prim(Op::kView)) {
        if (c.taken(r)) return std::nullopt;
        shaped.push_back(r);
        frontier.push_back(q.out[0]);
      } else if (((q.key == ir::Fused(FusedKind::kGdnConv) ||
                   q.key == ir::Fused(FusedKind::kGdnHistory)) &&
                  only_slots(0)) ||
                 (q.key == ir::Fused(FusedKind::kNormGate) && only_slots(2)) ||
                 (q.key == ir::Fused(FusedKind::kGdnChunk) &&
                  (q.nsrc >= 7 ? only_slots(0, 6) : only_slots(0)))) {
        any = true;
      } else {
        return std::nullopt;
      }
    }
  }
  if (!any) return std::nullopt;
  ir::TensorDesc out = pd;
  out.format.encoding = format::Encoding::kBF16;
  out.nb = ir::NaturalStrides(out.format);
  std::array<const ir::TensorDesc*, ir::kMaxSources> src{};
  for (std::size_t i = 0; i < p.nsrc; ++i) src[i] = &c.tensor(p.src[i]);
  const std::array<const ir::TensorDesc*, 1> o{&out};
  if (!HasCandidateNoAllocation(c, p.key, std::span(src).first(p.nsrc), o, p.params))
    return std::nullopt;
  std::ranges::sort(shaped);
  auto detail = std::make_shared<Bf16Fp8RowsDetail>();
  detail->anchor = anchor;
  detail->shaped = shaped;
  Match m;
  m.nodes.push_back(anchor);
  m.nodes.insert(m.nodes.end(), shaped.begin(), shaped.end());
  std::ranges::sort(m.nodes);
  m.detail = std::move(detail);
  if (!KeepsOrder(c, m)) return std::nullopt;
  return m;
}

void Bf16Fp8RowsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& detail = static_cast<const Bf16Fp8RowsDetail&>(*m.detail);
  const NodeId id = m.nodes.at(index);
  const ir::Node& q = c.original().node(id);
  ContextOf(c, q);
  ir::Builder& bl = c.builder();
  if (id == detail.anchor) {
    std::array<TensorId, ir::kMaxSources> src{};
    for (std::size_t i = 0; i < q.nsrc; ++i) src[i] = c.Map(q.src[i]);
    ir::TensorDesc out = c.original().tensor(q.out[0]);
    out.format.encoding = format::Encoding::kBF16;
    out.nb = ir::NaturalStrides(out.format);
    const std::array<ir::TensorDesc, 1> req{out};
    c.Set(q.out[0], bl.Emit(q.key, q.params, std::span(src).first(q.nsrc), req)[0]);
    return;
  }
  const ir::TensorDesc& qd = c.original().tensor(q.out[0]);
  const TensorId src = c.Map(q.src[0]);
  if (q.key == Prim(Op::kReshape)) {
    c.Set(q.out[0], bl.Reshape(src, qd.shape()));
    return;
  }
  const ir::TensorDesc& sd = c.original().tensor(q.src[0]);
  const std::uint64_t base = sd.is_view() ? sd.view_offset : 0;
  std::array<std::uint64_t, 4> nb{};
  for (std::size_t d = 0; d < 4; ++d) nb.at(d) = qd.nb.at(d) / 2;
  const std::uint64_t offset = (qd.view_offset - base) / 2;
  c.Set(q.out[0], bl.View(src, qd.shape(), nb, offset));
}

// bf16_branch (round 1): the product of a BF16 weight whose result only a
// split gated residual reads, as its branch, records it in BF16 from a BF16
// input (rounding there: a policy enables it, the image's).
std::optional<Match> Bf16BranchMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor)) return std::nullopt;
  const TensorId branch = p.out[0];
  const auto reader = c.OnlyReader(branch);
  if (!reader || c.node(*reader).key != ir::Fused(FusedKind::kGatedResidualSplit) ||
      c.node(*reader).src[1] != branch ||
      c.tensor(branch).format.encoding != format::Encoding::kF32)
    return std::nullopt;
  const ir::TensorDesc& w = c.tensor(p.src[0]);
  const ir::TensorDesc& x = c.tensor(p.src[1]);
  if (w.format.encoding != format::Encoding::kBF16 || w.format.layout != format::Layout::kDense ||
      w.is_view() || c.producer(p.src[0]).key != Prim(Op::kWeight) || !ir::IsContiguous(x) ||
      (x.format.encoding != format::Encoding::kF32 && x.format.encoding != format::Encoding::kBF16))
    return std::nullopt;
  if (!Bf16Round1Product(c, p)) return std::nullopt;
  const auto in_bf16 = [](ir::TensorDesc d) {
    d.format.encoding = format::Encoding::kBF16;
    d.nb = ir::NaturalStrides(d.format);
    d.view_of = {};
    d.view_offset = 0;
    return d;
  };
  const ir::TensorDesc xb = in_bf16(x);
  const ir::TensorDesc out = in_bf16(c.tensor(branch));
  const std::array<const ir::TensorDesc*, 2> src{&w, &xb};
  const std::array<const ir::TensorDesc*, 1> o{&out};
  if (!HasCandidateNoAllocation(c, p.key, src, o, p.params)) return std::nullopt;
  if (x.format.encoding != format::Encoding::kBF16) {
    const std::array<const ir::TensorDesc*, 1> xs{&x};
    const std::array<const ir::TensorDesc*, 1> xo{&xb};
    if (!HasCandidateNoAllocation(c, Prim(Op::kConvert), xs, xo)) return std::nullopt;
  }
  // The residual keeps its own match (round 1 may join it with its
  // modulation): only the product is taken.
  Match match;
  match.nodes.push_back(anchor);
  return match;
}

// The product again, from its input in BF16, into BF16.
void Bf16BranchRewrite(RewriteContext& c, const Match& m, std::size_t /*index*/) {
  const ir::Node& p = c.original().node(m.nodes.front());
  ContextOf(c, p);
  ir::Builder& b = c.builder();
  const std::array<TensorId, 2> src{c.Map(p.src[0]), InBf16(b, c.Map(p.src[1]))};
  ir::TensorDesc out = c.original().tensor(p.out[0]);
  out.format.encoding = format::Encoding::kBF16;
  out.nb = ir::NaturalStrides(out.format);
  out.view_of = {};
  out.view_offset = 0;
  const std::array requested{out};
  c.Set(p.out[0], b.Emit(p.key, p.params, src, requested)[0]);
}

// The spatial channel norm as the spatial components emit it (components/
// image_blocks.cc SpatialNorm): x [W, H, C, N] to channel rows, L2-normed
// over C, scaled, times gamma [C], with or without SiLU, and back, each
// intermediate read by the next node only.
std::optional<Match> SpatialChannelNormMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& l2 = c.node(anchor);
  if (l2.key != Prim(Op::kL2Norm) || c.taken(anchor)) return std::nullopt;
  const auto permuted = [&](const ir::Node& n, std::array<std::uint8_t, 4> axes) {
    return n.key == Prim(Op::kPermute) && n.Params<ir::PermuteParams>().axes == axes;
  };
  // Back to the input: l2 <- cont <- permute(x, {1, 2, 0, 3}).
  const ir::Graph& g = c.graph();
  const NodeId cont_in = g.producer(l2.src[0]);
  const ir::Node& ci = c.node(cont_in);
  if (ci.key != Prim(Op::kCont) || c.taken(cont_in)) return std::nullopt;
  const NodeId permute_in = g.producer(ci.src[0]);
  const ir::Node& pi = c.node(permute_in);
  if (!permuted(pi, {1, 2, 0, 3}) || c.taken(permute_in) || c.OnlyReader(pi.out[0]) != cont_in ||
      c.OnlyReader(ci.out[0]) != anchor)
    return std::nullopt;
  const TensorId x = pi.src[0];
  const ir::TensorDesc& xd = c.tensor(x);
  if (xd.format.encoding != format::Encoding::kF32) return std::nullopt;
  // Forward: scale, mul by gamma, SiLU or not, permute(.., {2, 0, 1, 3}), cont.
  const auto scale = Next(c, l2.out[0]);
  if (!scale || c.node(*scale).key != Prim(Op::kScale) ||
      c.node(*scale).Params<ir::ScaleParams>().bias != 0.0f)
    return std::nullopt;
  const TensorId scaled = c.node(*scale).out[0];
  const auto mul = Next(c, scaled);
  if (!mul || c.node(*mul).key != Prim(Op::kMul)) return std::nullopt;
  const ir::Node& m = c.node(*mul);
  const TensorId gamma = [&] {
    if (m.src[0] == scaled) return m.src[1];
    if (m.src[1] == scaled) return m.src[0];
    return TensorId{};
  }();
  // Ranks are canonical (trailing ones drop): gamma is [C] by its extents.
  if (!gamma.valid() || c.tensor(gamma).shape().ne != ir::ShapeOf({xd.ne(2)}).ne ||
      !SameShape(c.tensor(m.out[0]), c.tensor(scaled)))
    return std::nullopt;
  std::array<NodeId, 8> nodes{permute_in, cont_in, anchor, *scale, *mul};
  std::size_t node_count = 5;
  TensorId last = m.out[0];
  bool silu = false;
  auto next = Next(c, last);
  if (next && c.node(*next).key == Prim(Op::kUnary) &&
      c.node(*next).Params<ir::UnaryParams>().fn == ir::UnaryFn::kSilu) {
    silu = true;
    nodes[node_count++] = *next;
    last = c.node(*next).out[0];
    next = Next(c, last);
  }
  if (!next || !permuted(c.node(*next), {2, 0, 1, 3})) return std::nullopt;
  nodes[node_count++] = *next;
  const auto cont_out = Next(c, c.node(*next).out[0]);
  if (!cont_out || c.node(*cont_out).key != Prim(Op::kCont)) return std::nullopt;
  nodes[node_count++] = *cont_out;
  const ir::Node& out = c.node(*cont_out);
  if (!SameShape(c.tensor(out.out[0]), xd) ||
      c.tensor(out.out[0]).format.encoding != format::Encoding::kF32)
    return std::nullopt;
  std::ranges::sort(nodes.begin(), nodes.begin() + node_count);
  const std::array sources{x, gamma};
  auto fused = Fusion(c, std::span(nodes).first(node_count), sources,
                      ir::SpatialNormParams{.eps = l2.Params<ir::NormParams>().eps,
                                            .scale = c.node(*scale).Params<ir::ScaleParams>().scale,
                                            .silu = silu});
  if (!fused) return std::nullopt;
  Match match = std::move(*fused);
  if (!Implemented(c, ir::Fused(FusedKind::kSpatialChannelNorm), match.sources, out.outputs(),
                   match.params))
    return std::nullopt;
  return match;
}

std::optional<Match> NormMulAddMatch(const MatchContext& c, NodeId anchor) {
  const auto nm = NormMulAt(c, anchor);
  if (!nm) {
    return std::nullopt;
  }
  const TensorId product = c.node(nm->mul).out[0];
  const auto add = Next(c, product);
  if (!add) {
    return std::nullopt;
  }
  const ir::Node& a = c.node(*add);
  if (a.key != Prim(Op::kAdd)) {
    return std::nullopt;
  }
  const TensorId residual = [&] {
    if (a.src[0] == product) return a.src[1];
    if (a.src[1] == product) return a.src[0];
    return TensorId{};
  }();
  if (!residual.valid() || residual == product ||
      !SameShape(c.tensor(residual), c.tensor(product)) ||
      !SameShape(c.tensor(a.out[0]), c.tensor(product))) {
    return std::nullopt;
  }
  // As today's plans take it (GGML's GemmaNormAddFusionAt and its gathered
  // form): the norm, its mul and the add one after another, or the
  // residual's gather between the mul and the add (the narrowed final
  // layer). Where two normed sums meet in one add (Gemma 4's routed and
  // dense branches), the later one's.
  // (Leaves come between nodes in the IR but in no GGML graph.)
  const auto leaves_between = [&](NodeId from, NodeId to, NodeId besides) {
    for (std::uint32_t k = from.v + 1; k < to.v; ++k) {
      const Op op = c.node(NodeId{k}).key.op;
      if (NodeId{k} != besides && op != Op::kInput && op != Op::kWeight && op != Op::kState) {
        return false;
      }
    }
    return true;
  };
  const NodeId gather = c.graph().producer(residual);
  const bool gathered = c.node(gather).key == Prim(Op::kGetRows) && gather > nm->mul;
  if (!leaves_between(nm->norm, nm->mul, NodeId{}) ||
      !leaves_between(nm->mul, *add, gathered ? gather : NodeId{})) {
    return std::nullopt;
  }
  const std::array nodes{nm->norm, nm->mul, *add};
  const std::array sources{nm->x, nm->w, residual};
  auto fused = Fusion(c, nodes, sources, ir::NormParams{.eps = nm->eps});
  if (!fused) return std::nullopt;
  Match m = std::move(*fused);
  if (!Implemented(c, ir::Fused(FusedKind::kRmsNormMulAdd), m.sources, a.outputs(), m.params)) {
    return std::nullopt;
  }
  return m;
}

std::optional<Match> NormMulMatch(const MatchContext& c, NodeId anchor) {
  const auto nm = NormMulAt(c, anchor);
  if (!nm) {
    return std::nullopt;
  }
  const std::array nodes{nm->norm, nm->mul};
  const std::array sources{nm->x, nm->w};
  auto fused = Fusion(c, nodes, sources, ir::NormParams{.eps = nm->eps});
  if (!fused) return std::nullopt;
  Match m = std::move(*fused);
  if (!Implemented(c, ir::Fused(FusedKind::kRmsNormMul), m.sources, c.node(nm->mul).outputs(),
                   m.params)) {
    return std::nullopt;
  }
  return m;
}

// Gate and up products of one input, read only by the GLU over them; the
// anchor is the earlier product.
std::optional<Match> ProductGluMatch(const MatchContext& c, NodeId anchor, bool floating) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor)) {
    return std::nullopt;
  }
  const auto glu = Next(c, p.out[0]);
  if (!glu) {
    return std::nullopt;
  }
  const ir::Node& g = c.node(*glu);
  if (g.key != Prim(Op::kGlu) || g.nsrc != 2 || !g.src[0].valid() || !g.src[1].valid() ||
      g.src[0] == g.src[1]) {
    return std::nullopt;
  }
  const NodeId gate = c.graph().producer(g.src[0]);
  const NodeId up = c.graph().producer(g.src[1]);
  if (std::min(gate, up) != anchor || c.taken(gate) || c.taken(up)) {
    return std::nullopt;
  }
  const ir::Node& gn = c.node(gate);
  const ir::Node& un = c.node(up);
  if (gn.key != Prim(Op::kMatMul) || un.key != Prim(Op::kMatMul) || gn.src[1] != un.src[1] ||
      !DefaultProduct(gn) || !DefaultProduct(un) || c.OnlyReader(gn.out[0]) != glu ||
      c.OnlyReader(un.out[0]) != glu) {
    return std::nullopt;
  }
  const ir::TensorDesc& wg = c.tensor(gn.src[0]);
  const ir::TensorDesc& wu = c.tensor(un.src[0]);
  if (wg.format != wu.format || (wg.format.encoding == format::Encoding::kF16) != floating) {
    return std::nullopt;
  }
  std::array nodes{gate, up, *glu};
  std::ranges::sort(nodes);
  const std::array sources{gn.src[0], un.src[0], gn.src[1]};
  auto fused = Fusion(c, nodes, sources, g.Params<ir::GluParams>());
  if (!fused) return std::nullopt;
  Match m = std::move(*fused);
  if (!Implemented(c, ir::Fused(FusedKind::kMatMulGlu), m.sources, g.outputs(), m.params)) {
    return std::nullopt;
  }
  // Keep individually admitted products available to the later I16 rewrite.
  // Candidate policy alone is not numerical authority, and disabling that
  // rewrite must leave this otherwise implemented fusion available.
  if (!Disabled(c.view().policy(), "block32_i16_product") && I16ProductMatch(c, gate) &&
      I16ProductMatch(c, up) &&
      c.view().Qualification(NumericalChange::kBlock32I16ProductInput, c.graph(), gn) &&
      c.view().Qualification(NumericalChange::kBlock32I16ProductInput, c.graph(), un)) {
    return std::nullopt;
  }
  return m;
}

std::optional<Match> MulMatGluMatch(const MatchContext& c, NodeId anchor) {
  return ProductGluMatch(c, anchor, false);
}
std::optional<Match> FloatMulMatGluMatch(const MatchContext& c, NodeId anchor) {
  auto m = ProductGluMatch(c, anchor, true);
  if (!m) return std::nullopt;
  // A dense two-dimensional matrix and one contiguous input column. These
  // are a sufficient host form of upstream's MMVF stride/shape conditions;
  // lowering still checks its actual device predicate and fusion window.
  for (const auto t : m->sources)
    if (!ir::IsContiguous(c.tensor(t)) || c.tensor(t).ne(2) != 1 || c.tensor(t).ne(3) != 1)
      return std::nullopt;
  return m;
}
std::optional<Match> FloatMulMatAddMatch(const MatchContext& c, NodeId anchor) {
  const auto& p = c.node(anchor);
  if (c.taken(anchor) || p.key != Prim(Op::kMatMul) || !DefaultProduct(p) ||
      c.tensor(p.src[0]).format.encoding != format::Encoding::kF16)
    return std::nullopt;
  const auto next = Next(c, p.out[0]);
  if (!next) return std::nullopt;
  const auto& a = c.node(*next);
  if (a.key != Prim(Op::kAdd) || a.nsrc != 2 || a.src[0] != p.out[0] ||
      !SameShape(c.tensor(a.src[0]), c.tensor(a.src[1])) || c.OnlyReader(p.out[0]) != next)
    return std::nullopt;
  // Upstream's window has no computed operation between product and add.
  // Leaves may appear in IR order, but do not appear in a GGML graph.
  for (std::uint32_t i = anchor.v + 1; i < next->v; ++i) {
    const auto op = c.node(NodeId{i}).key.op;
    if (op != Op::kInput && op != Op::kWeight && op != Op::kState) return std::nullopt;
  }
  const std::array sources{p.src[0], p.src[1], a.src[1]};
  for (const auto t : sources)
    if (!ir::IsContiguous(c.tensor(t)) || c.tensor(t).ne(2) != 1 || c.tensor(t).ne(3) != 1)
      return std::nullopt;
  const std::array nodes{anchor, *next};
  auto fused = Fusion(c, nodes, sources, ir::ProductParams{});
  if (!fused) return std::nullopt;
  Match m = std::move(*fused);
  if (!Implemented(c, ir::Fused(FusedKind::kMatMulAdd), m.sources, a.outputs(), m.params))
    return std::nullopt;
  return m;
}

// The sole same-shape add reading a product's output, and its other
// operand (either order): the product's residual.
struct ResidualAdd {
  NodeId add{};
  TensorId b{};
};
std::optional<ResidualAdd> ResidualOf(const MatchContext& c, TensorId product) {
  const auto next = Next(c, product);
  if (!next) return std::nullopt;
  const ir::Node& a = c.node(*next);
  if (a.key != Prim(Op::kAdd) || a.nsrc != 2 || !a.src[0].valid() || !a.src[1].valid() ||
      a.src[0] == a.src[1] || (a.src[0] != product && a.src[1] != product))
    return std::nullopt;
  const TensorId b = a.src[0] == product ? a.src[1] : a.src[0];
  if (!SameShape(c.tensor(b), c.tensor(product)) ||
      !SameShape(c.tensor(a.out[0]), c.tensor(product)))
    return std::nullopt;
  return ResidualAdd{.add = *next, .b = b};
}

// glu_product (XM4): a product whose input is a GLU of two sources (or
// mul(up, sigmoid(gate)), the gated output projection) read only by it,
// w · glu(gate, up), and the sole same-shape add after it when an
// implementation takes that too. The anchor is the product.
std::optional<Match> GluProductMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor) || !DefaultProduct(p) || !p.src[1].valid() ||
      c.tensor(p.src[0]).format.encoding == format::Encoding::kExl3Trellis)
    return std::nullopt;
  const NodeId glu = c.graph().producer(p.src[1]);
  if (!glu.valid() || c.taken(glu)) return std::nullopt;
  const ir::Node& g = c.node(glu);
  if (g.nsrc != 2 || !g.src[0].valid() || !g.src[1].valid() || g.src[0] == g.src[1] ||
      g.out[0] != p.src[1] || c.OnlyReader(g.out[0]) != anchor)
    return std::nullopt;
  TensorId gate{};
  TensorId up{};
  ir::GluParams params{};
  std::vector<NodeId> prefix;
  if (g.key == Prim(Op::kGlu)) {
    params = g.Params<ir::GluParams>();
    if (params.swapped) return std::nullopt;
    gate = g.src[0];
    up = g.src[1];
    prefix = {glu};
  } else if (g.key == Prim(Op::kMul)) {
    // Mul(up, Unary(gate, kSigmoid)) in either operand order.
    NodeId sig{};
    for (std::size_t side = 0; side < 2U; ++side) {
      const TensorId s = g.src[side];
      const NodeId prod = c.graph().producer(s);
      if (prod.valid() && !c.taken(prod) && c.node(prod).key == Prim(Op::kUnary) &&
          c.node(prod).Params<ir::UnaryParams>().fn == ir::UnaryFn::kSigmoid &&
          c.OnlyReader(s) == glu) {
        sig = prod;
        gate = c.node(prod).src[0];
        up = g.src[1U - side];
        break;
      }
    }
    if (!sig.valid() || !gate.valid() || !up.valid() || !SameShape(c.tensor(gate), c.tensor(up)) ||
        !SameShape(c.tensor(g.out[0]), c.tensor(up)))
      return std::nullopt;
    params = ir::GluParams{.kind = ir::GluKind::kSigmoidMul};
    prefix = {sig, glu};
    // If `gate` is a Cont of a 3D strided F32 head view [vd, heads, rows]
    // (e.g. interleaved Q+gate projection), try absorbing Cont directly so
    // fp8_glu_gemm reads the strided gate without a D2D copy.
    if (const NodeId cont_id = c.graph().producer(gate);
        cont_id.valid() && !c.taken(cont_id) && c.node(cont_id).key == Prim(Op::kCont) &&
        c.OnlyReader(gate) == sig && c.node(cont_id).nsrc == 1) {
      const TensorId raw_gate = c.node(cont_id).src[0];
      const auto& rgd = c.tensor(raw_gate);
      const auto& ud = c.tensor(up);
      if (rgd.format.encoding == format::Encoding::kF32 &&
          rgd.format.layout == format::Layout::kDense && !ir::IsContiguous(rgd) && rgd.ne(3) == 1 &&
          ud.ne(2) == 1 && ud.ne(3) == 1 && rgd.ne(0) > 0 && rgd.ne(0) * rgd.ne(1) == ud.ne(0) &&
          rgd.ne(2) == ud.ne(1) && rgd.nb[0] == sizeof(float) &&
          rgd.nb[1] >= rgd.ne(0) * sizeof(float) && rgd.nb[1] % 16 == 0 && rgd.nb[2] % 16 == 0 &&
          (rgd.ne(2) <= 1 || rgd.nb[2] >= rgd.ne(1) * rgd.nb[1]) &&
          c.graph().root(raw_gate) != c.graph().root(up)) {
        const auto residual = ResidualOf(c, p.out[0]);
        if (residual) {
          std::vector<NodeId> nodes{cont_id, sig, glu, anchor, residual->add};
          const std::array sources{p.src[0], raw_gate, up, residual->b};
          if (auto m = Fusion(c, nodes, sources, params);
              m && Implemented(c, ir::Fused(FusedKind::kGluMatMul), m->sources,
                               c.node(residual->add).outputs(), m->params))
            return m;
        }
        std::vector<NodeId> nodes{cont_id, sig, glu, anchor};
        const std::array sources{p.src[0], raw_gate, up};
        if (auto m = Fusion(c, nodes, sources, params);
            m &&
            Implemented(c, ir::Fused(FusedKind::kGluMatMul), m->sources, p.outputs(), m->params))
          return m;
      }
    }
  } else {
    return std::nullopt;
  }
  if (c.graph().root(gate) == c.graph().root(up))  // views of one buffer: overlap
    return std::nullopt;
  if (const auto residual = ResidualOf(c, p.out[0])) {
    auto nodes = prefix;
    nodes.push_back(anchor);
    nodes.push_back(residual->add);
    const std::array sources{p.src[0], gate, up, residual->b};
    if (auto m = Fusion(c, nodes, sources, params);
        m && Implemented(c, ir::Fused(FusedKind::kGluMatMul), m->sources,
                         c.node(residual->add).outputs(), m->params))
      return m;
  }
  auto nodes = prefix;
  nodes.push_back(anchor);
  const std::array sources{p.src[0], gate, up};
  auto m = Fusion(c, nodes, sources, params);
  if (!m || !Implemented(c, ir::Fused(FusedKind::kGluMatMul), m->sources, p.outputs(), m->params))
    return std::nullopt;
  return m;
}

// W12-A: A dense EXL3 MXFP8 product (already sealed with kMxfp8F32 by round 0's
// trellis_mxfp8_inputs under D-126 kMxfp8ProductInput) reading a private
// Op::kGlu(gate, up) fuses into FusedKind::kGluMatMul so GluToMxfp8Kernel
// quantizes GLU(gate, up) directly into MXFP8 scratch without materializing an
// intermediate activation buffer in DRAM.
std::optional<Match> TrellisMxfp8GluProductMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || p.nsrc != 2 || p.nout != 1 || c.taken(anchor) ||
      !p.src[1].valid()) {
    return std::nullopt;
  }
  const auto pp = p.Params<ir::ProductParams>();
  if (pp.accumulate != ir::Accumulate::kDefault || pp.hint != ir::ProductHint::kNone ||
      pp.arithmetic != ir::ProductArithmetic::kMxfp8F32 || pp.reserved != decltype(pp.reserved){} ||
      pp.arithmetic_reserved != decltype(pp.arithmetic_reserved){}) {
    return std::nullopt;
  }
  const auto& w = c.tensor(p.src[0]);
  const auto& y = c.tensor(p.out[0]);
  if (w.format.encoding != format::Encoding::kExl3Trellis ||
      w.format.layout != format::Layout::kExl3Tiles || w.is_view() || w.view_offset != 0 ||
      w.ne(0) < 128 || (w.ne(0) % 128U) != 0U || w.ne(1) < 128 || (w.ne(1) % 128U) != 0U ||
      w.ne(2) != 1 || w.ne(3) != 1 ||
      (y.format.encoding != format::Encoding::kF16 &&
       y.format.encoding != format::Encoding::kF32) ||
      y.format.layout != format::Layout::kDense || !ir::IsContiguous(y)) {
    return std::nullopt;
  }
  const NodeId glu = c.graph().producer(p.src[1]);
  if (!glu.valid() || c.taken(glu)) return std::nullopt;
  const ir::Node& g = c.node(glu);
  if (g.key != Prim(Op::kGlu) || g.nsrc != 2 || !g.src[0].valid() || !g.src[1].valid() ||
      g.src[0] == g.src[1] || g.out[0] != p.src[1] || c.OnlyReader(g.out[0]) != anchor) {
    return std::nullopt;
  }
  const auto gp = g.Params<ir::GluParams>();
  if (gp.swapped || gp.arithmetic != ir::ProductArithmetic::kImplementation || gp.reserved != 0U) {
    return std::nullopt;
  }
  const TensorId gate = g.src[0];
  const TensorId up = g.src[1];
  if (c.graph().root(gate) == c.graph().root(up)) return std::nullopt;
  const auto& gd = c.tensor(gate);
  const auto& ud = c.tensor(up);
  if ((gd.format.encoding != format::Encoding::kF16 &&
       gd.format.encoding != format::Encoding::kF32) ||
      gd.format.encoding != ud.format.encoding || gd.format.layout != format::Layout::kDense ||
      ud.format.layout != format::Layout::kDense || !ir::IsContiguous(gd) ||
      !ir::IsContiguous(ud) || gd.shape().ne != ud.shape().ne || gd.ne(0) != w.ne(0) ||
      gd.ne(1) < 128 || gd.ne(2) != 1 || gd.ne(3) != 1) {
    return std::nullopt;
  }
  const std::array nodes{glu, anchor};
  const std::array sources{p.src[0], gate, up};
  auto m = Fusion(c, nodes, sources, gp);
  if (!m || !Implemented(c, ir::Fused(FusedKind::kGluMatMul), m->sources, p.outputs(), m->params)) {
    return std::nullopt;
  }
  return m;
}

// product_add (XM4): a product and the sole same-shape add reading it, in
// either operand order, as w · x + b wherever an implementation takes it
// (a GEMM's epilogue). F16 weights are float_mul_mat_add's, whose GGML
// window has its own rules.
std::optional<Match> ProductAddMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor) || !DefaultProduct(p) ||
      c.tensor(p.src[0]).format.encoding == format::Encoding::kF16)
    return std::nullopt;
  const auto residual = ResidualOf(c, p.out[0]);
  if (!residual) return std::nullopt;
  const std::array nodes{anchor, residual->add};
  const std::array sources{p.src[0], p.src[1], residual->b};
  auto m = Fusion(c, nodes, sources, ir::ProductParams{});
  if (!m || !Implemented(c, ir::Fused(FusedKind::kMatMulAdd), m->sources,
                         c.node(residual->add).outputs(), m->params))
    return std::nullopt;
  return m;
}

// product_bias: a product and the sole broadcast [n, 1] bias add reading it
// at rows > 1, as w * x + bias when an implementation takes kMatMulAdd.
std::optional<Match> ProductBiasMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor) || !DefaultProduct(p)) return std::nullopt;
  const auto next = Next(c, p.out[0]);
  if (!next) return std::nullopt;
  const ir::Node& a = c.node(*next);
  if (a.key != Prim(Op::kAdd) || a.nsrc != 2 || a.src[0] != p.out[0] ||
      c.OnlyReader(p.out[0]) != next)
    return std::nullopt;
  const ir::TensorDesc& pd = c.tensor(p.out[0]);
  const ir::TensorDesc& bd = c.tensor(a.src[1]);
  const ir::TensorDesc& ad = c.tensor(a.out[0]);
  if (pd.ne(1) <= 1 || pd.ne(2) != 1 || pd.ne(3) != 1 || bd.ne(0) != pd.ne(0) || bd.ne(1) != 1 ||
      bd.ne(2) != 1 || bd.ne(3) != 1 || !SameShape(ad, pd))
    return std::nullopt;
  const std::array nodes{anchor, *next};
  const std::array sources{p.src[0], p.src[1], a.src[1]};
  auto m = Fusion(c, nodes, sources, ir::ProductParams{});
  if (!m || !Implemented(c, ir::Fused(FusedKind::kMatMulAdd), m->sources, a.outputs(), m->params))
    return std::nullopt;
  return m;
}

// A rotation [D, H, T] read only as its rows [D · H, T] (a reshape and a
// view of the whole, in either order or alone), which one cache store
// stores.
std::optional<Match> RopeStoreMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& r = c.node(anchor);
  if (r.key != Prim(Op::kRope) || c.taken(anchor)) {
    return std::nullopt;
  }
  const ir::TensorDesc& x = c.tensor(r.src[0]);
  if (x.ne(3) != 1) {
    return std::nullopt;
  }
  const std::uint64_t width = x.ne(0) * x.ne(1);
  const std::uint64_t rows = x.ne(2);
  std::array<NodeId, 4> nodes{anchor};
  std::size_t node_count = 1;
  TensorId t = r.out[0];
  std::optional<NodeId> next = Next(c, t);
  for (int link = 0; link < 2 && next && c.node(*next).key != Prim(Op::kCacheStore); ++link) {
    const ir::Node& v = c.node(*next);
    const ir::TensorDesc& out = c.tensor(v.out[0]);
    if ((v.key != Prim(Op::kReshape) && v.key != Prim(Op::kView)) || out.view_offset != 0 ||
        !ir::IsContiguous(out) || ir::Elements(out.shape()) != width * rows) {
      return std::nullopt;
    }
    nodes[node_count++] = *next;
    t = v.out[0];
    next = Next(c, t);
  }
  if (!next) {
    return std::nullopt;
  }
  const ir::Node& s = c.node(*next);
  const ir::TensorDesc& rows_desc = c.tensor(t);
  if (s.key != Prim(Op::kCacheStore) || s.src[1] != t || rows_desc.ne(0) != width ||
      rows_desc.ne(1) != rows) {
    return std::nullopt;
  }
  const ir::TensorDesc& cache = c.tensor(s.src[0]);
  const ir::TensorDesc& idx = c.tensor(s.src[2]);
  if (cache.ne(0) != width || cache.ne(2) != 1 || cache.ne(3) != 1 || idx.ne(0) != rows ||
      idx.ne(1) != 1 || idx.ne(2) != 1) {
    return std::nullopt;
  }
  nodes[node_count++] = *next;
  const std::array sources{r.src[0], r.src[1], s.src[0], s.src[2], r.source(2)};
  auto fused = Fusion(c, std::span(nodes).first(node_count), sources, r.Params<ir::RopeParams>());
  if (!fused) return std::nullopt;
  Match m = std::move(*fused);
  if (!Implemented(c, ir::Fused(FusedKind::kRopeStore), m.sources, s.outputs(), m.params)) {
    return std::nullopt;
  }
  return m;
}

// Two independent products consumed by one split GLU. The fused operation
// retains both F32 outputs; it does not fuse the GLU or change its rounding.
std::optional<Match> PairedGluProductsMatch(const MatchContext& c, NodeId anchor) {
  const auto& first = c.node(anchor);
  if (c.taken(anchor) || first.key != Prim(Op::kMatMul) || !DefaultProduct(first) ||
      c.tensor(first.out[0]).format.encoding != format::Encoding::kF32)
    return std::nullopt;
  const auto reader = c.OnlyReader(first.out[0]);
  if (!reader) return std::nullopt;
  const auto& glu = c.node(*reader);
  if (glu.key != Prim(Op::kGlu) || glu.nsrc != 2) return std::nullopt;
  const auto other = glu.src[0] == first.out[0] ? glu.src[1] : glu.src[0];
  const NodeId second_id = c.graph().producer(other);
  const auto& second = c.node(second_id);
  if (second_id <= anchor || c.taken(second_id) || second.key != Prim(Op::kMatMul) ||
      !DefaultProduct(second) || second.src[1] != first.src[1] ||
      c.OnlyReader(second.out[0]) != reader ||
      c.tensor(second.out[0]).format.encoding != format::Encoding::kF32 ||
      !SameShape(c.tensor(first.out[0]), c.tensor(second.out[0])))
    return std::nullopt;
  Match match;
  match.nodes = {anchor, second_id};
  match.sources = {first.src[0], second.src[0], first.src[1]};
  match.params = ir::ToBytes(ir::ProductParams{});
  const std::array outputs{first.out[0], second.out[0]};
  if (!Implemented(c, ir::Fused(FusedKind::kPreparedProducts), match.sources, outputs,
                   match.params))
    return std::nullopt;
  return match;
}

// The format of an input prepared for the products: Q8_1 blocks of its
// shape (what GGML's MMVQ quantizes its activations into).
std::optional<format::TensorFormat> PreparedFormat(const ir::TensorDesc& x) {
  format::TensorFormat f{.encoding = format::Encoding::kQ8_1,
                         .layout = format::Layout::kGgmlBlocks,
                         .shape = x.shape()};
  if (!format::Validate(f)) {
    return std::nullopt;
  }
  return f;
}

// Two or more products reading one contiguous F32 input, each with an
// implementation that takes the input prepared; the anchor is the first.
std::optional<Match> PreparedInputsMatch(const MatchContext& c, NodeId anchor) {
  const ir::Node& p = c.node(anchor);
  if (p.key != Prim(Op::kMatMul) || c.taken(anchor)) {
    return std::nullopt;
  }
  const TensorId x = p.src[1];
  const ir::TensorDesc& xd = c.tensor(x);
  if (xd.format.encoding != format::Encoding::kF32 || !ir::IsContiguous(xd)) {
    return std::nullopt;
  }
  const auto prepared = PreparedFormat(xd);
  if (!prepared) {
    return std::nullopt;
  }
  ir::TensorDesc pd;
  pd.format = *prepared;
  pd.nb = ir::NaturalStrides(*prepared);
  const std::array<const ir::TensorDesc*, 1> prep_src = {&xd};
  const std::array<const ir::TensorDesc*, 1> prep_out = {&pd};
  if (!c.view().HasCandidate(Prim(Op::kPrepare), prep_src, prep_out)) {
    return std::nullopt;
  }
  std::vector<NodeId> products;
  for (const NodeId r : c.readers(x)) {
    const ir::Node& q = c.node(r);
    if (r < anchor || c.taken(r) || q.key != Prim(Op::kMatMul) || q.src[1] != x ||
        !DefaultProduct(q) || c.producer(q.src[0]).key != Prim(Op::kWeight) ||
        c.tensor(q.out[0]).format.encoding != format::Encoding::kF32 ||
        std::ranges::contains(products, r)) {
      continue;
    }
    if (c.view().IncumbentArithmetic(c.graph(), q) != ir::ProductArithmetic::kBlock32Q8SumF32 ||
        c.view().Qualification(NumericalChange::kQ8VectorReduction, c.graph(), q) ||
        std::ranges::contains(c.view().policy().numerical_candidates,
                              NumericalChange::kQ8VectorReduction))
      continue;
    auto params = q.Params<ir::ProductParams>();
    params.arithmetic = ir::ProductArithmetic::kBlock32Q8SumF32;
    const std::array<const ir::TensorDesc*, 2> s = {&c.tensor(q.src[0]), &pd};
    const std::array<const ir::TensorDesc*, 1> o = {&c.tensor(q.out[0])};
    if (HasCandidateNoAllocation(c, Prim(Op::kMatMul), s, o, ir::ToBytes(params))) {
      products.push_back(r);
    }
  }
  if (products.size() < 2 || products.front() != anchor) {
    return std::nullopt;
  }
  Match match;
  match.nodes = std::move(products);
  match.sources.push_back(x);
  return match;
}

// Consecutive cache stores (only views and leaves between them), none
// read after the step, into distinct caches, none reading another's
// result, which one implementation of the batch key takes.
std::optional<Match> GroupedStoresMatch(const MatchContext& c, NodeId anchor) {
  const ir::Graph& g = c.graph();
  const auto member = [&](NodeId id) {
    const ir::Node& n = g.node(id);
    return n.key == Prim(Op::kCacheStore) && !c.taken(id) && !c.external(n.out[0]);
  };
  if (!member(anchor)) {
    return std::nullopt;
  }
  std::vector<NodeId> run;
  run.push_back(anchor);
  for (std::uint32_t i = anchor.v + 1; i < g.nodes().size(); ++i) {
    const NodeId id{i};
    const ir::Node& n = g.node(id);
    if (LaunchesNothing(n.key)) {
      continue;
    }
    if (!member(id)) {
      break;
    }
    const bool independent = std::ranges::none_of(run, [&](NodeId m) {
      const ir::Node& o = g.node(m);
      // Distinct caches, and no member reads what another writes.
      return g.root(o.src[0]) == g.root(n.src[0]) || g.root(n.src[1]) == g.root(o.out[0]) ||
             g.root(n.src[2]) == g.root(o.out[0]) || g.root(o.src[1]) == g.root(n.out[0]) ||
             g.root(o.src[2]) == g.root(n.out[0]);
    });
    if (!independent) {
      break;
    }
    run.push_back(id);
  }
  if (run.size() < 2) {
    return std::nullopt;
  }
  const ir::OpKey key = ir::Fused(FusedKind::kGroupedStores);
  std::optional<std::size_t> after;
  while (const auto candidate = c.view().NextCandidate(g, g.node(run.front()), key, after)) {
    after = candidate;
    const auto& capability = c.view().registry().at(*candidate).capability;
    const std::size_t most = std::min<std::size_t>(capability->batch, run.size());
    std::size_t count = 1;
    while (count < most && c.view().IsCandidate(g, g.node(run[count]), key, *candidate)) {
      ++count;
    }
    if (count >= 2) {
      run.resize(count);
      return Match{.nodes = std::move(run), .implementation = *candidate};
    }
  }
  return std::nullopt;
}

// ------------------------------------------------------- owner attention

// What owner_attention found: the step's joined owners in a form an
// owner-root implementation takes; every layer's per-owner attention (a
// group: each owner's query, cache views, attention and result rows, and
// the joins of their rows); the owners' masks by cell rule (a kind: each
// owner's mask over one kind of cache, joined once for every layer); and
// the zeros that pad a narrower owner's cache to its kind's width where
// the implementation needs equal widths.
struct OwnerPlan final : MatchDetail {
  struct Kind {
    std::vector<TensorId> masks;  // by owner
    std::uint64_t cells = 0;      // the joined mask's: the widest owner's
    std::uint64_t rows = 0;       // each mask's padded rows
    std::uint16_t component = 0;
  };
  struct Tail {
    std::uint32_t owner = 0;
    std::size_t kind = 0;
    std::array<std::uint64_t, 3> ne{};  // [head size, KV heads, cells]
  };
  struct Layer {
    TensorId q{};       // the joined queries [D, H, rows]
    TensorId q_base{};  // contiguous [D, total_rows, H, 1] when q_permuted_12
    TensorId out{};     // the joined rows its readers read [Dv · H, rows]
    std::size_t kind = 0;
    // Its head sizes and KV heads (layers differ: Gemma 4's local and
    // global ones).
    std::uint64_t kd = 0, vd = 0, kv_heads = 0;
    bool direct_kv = false;
    bool q_permuted_12 = false;
    std::vector<TensorId> k,
        v;  // each owner's cache view [D, Hk, C_o] (or [D, C_o, Hk] if direct_kv)
    std::vector<int> k_tail, v_tail;  // into tails, or -1
    TensorId sinks{};                 // the layer's per-head sinks [H] (F4a), or none
    ir::AttnParams attn{};  // the layer's attention params (layers may differ in window/sinks)
    std::uint16_t component = 0;
  };
  std::vector<Kind> kinds;
  std::vector<std::size_t> kind_order;  // the kinds by their masks' node order
  std::vector<Tail> tails;
  std::vector<Layer> layers;
  // By match node: kElided, kMask or kLastMask (a mask, kept; after the
  // last one the joins and the tails), else the layer whose join it is.
  static constexpr std::int32_t kElided = -1;
  static constexpr std::int32_t kMask = -2;
  static constexpr std::int32_t kLastMask = -3;
  std::vector<std::int32_t> at;
  std::uint32_t owners = 0;
  std::uint64_t rows = 0;  // each owner's
  std::uint64_t heads = 0;
  // The masks joined one after another (owner_chained_masks), else in
  // pairs (at most four owners).
  bool chained = true;
};

constexpr std::uint32_t kOwnerGroup = 4;  // the owners of one node at most (op.h)

// One owner's attention of a layer as the components emit it (attention.
// dense): its queries a view of the layer's joined queries, K and V views
// of the owner's cache leaves, each permuted and read once, its mask a
// kMaskBuild's, its sinks (where its parameters have them) a dense F32
// [H], and its result's rows reshaped.
struct OwnerAttention {
  NodeId attention{};
  std::array<NodeId, 6> views{};  // q view, q permute, k view, k permute, v view, v permute
  NodeId rows{};                  // the reshape of its result
  TensorId q{};                   // the joined queries
  TensorId q_base{};              // contiguous [D, total_rows, H, 1] when q_permuted_12
  TensorId k{}, v{};              // the cache views [D, Hk, C_o] (or [D, C_o, Hk] if direct_kv)
  bool direct_kv = false;
  bool q_permuted_12 = false;
  TensorId mask{};
  TensorId sinks{};
  std::uint8_t owner = 0;
  std::uint64_t first_row = 0, query_rows = 0;
};

std::optional<OwnerAttention> OwnerAttentionAt(const MatchContext& c, NodeId id) {
  const ir::Node& a = c.node(id);
  if (a.key != Prim(Op::kAttention) || c.taken(id) || a.batch != ir::Batch::kPerOwner ||
      a.nsrc < 4 || !a.src[3].valid() || a.source(4).valid() != a.Params<ir::AttnParams>().sinks) {
    return std::nullopt;
  }
  OwnerAttention o;
  o.sinks = a.source(4);
  o.attention = id;
  o.owner = c.tensor(a.out[0]).segment;
  // A permute (0, 2, 1, 3) of a view, each read once, by the next.
  const auto permuted_view = [&](TensorId t, NodeId reader, NodeId& view,
                                 NodeId& permute) -> std::optional<TensorId> {
    if (c.OnlyReader(t) != reader) {
      return std::nullopt;
    }
    permute = c.graph().producer(t);
    const ir::Node& p = c.node(permute);
    if (p.key != Prim(Op::kPermute) || c.taken(permute) ||
        p.Params<ir::PermuteParams>().axes != std::array<std::uint8_t, 4>{0, 2, 1, 3} ||
        c.OnlyReader(p.src[0]) != permute) {
      return std::nullopt;
    }
    view = c.graph().producer(p.src[0]);
    if (c.node(view).key != Prim(Op::kView) || c.taken(view)) {
      return std::nullopt;
    }
    return p.src[0];
  };
  const auto supported_kv_encoding = [](const ir::TensorDesc& d) {
    return d.format.encoding == format::Encoding::kF16 ||
           (d.format.encoding == format::Encoding::kF8E4M3 && d.format.params.mla_fp8_split);
  };
  const auto direct_cache_view = [&](TensorId t, NodeId reader,
                                     NodeId& view) -> std::optional<TensorId> {
    if (c.OnlyReader(t) != reader) {
      return std::nullopt;
    }
    view = c.graph().producer(t);
    if (c.node(view).key != Prim(Op::kView) || c.taken(view)) {
      return std::nullopt;
    }
    const ir::TensorDesc& d = c.tensor(t);
    if (!supported_kv_encoding(d) || d.format.layout != format::Layout::kDense || !d.is_view() ||
        d.view_offset != 0 || d.ne(3) != 1 || c.producer(d.view_of).key != Prim(Op::kState)) {
      return std::nullopt;
    }
    if (d.format.encoding == format::Encoding::kF16) {
      if (d.nb[0] != 2 || d.nb[2] != d.ne(0) * 2 || d.nb[1] != d.ne(0) * d.ne(2) * 2) {
        return std::nullopt;
      }
    } else if (d.nb[0] != 1 || d.ne(2) != 1 || d.nb[1] < d.ne(0) || d.nb[2] != d.nb[1] * d.ne(1)) {
      return std::nullopt;
    }
    return t;
  };
  const auto qv = permuted_view(a.src[0], id, o.views[0], o.views[1]);
  auto kv = permuted_view(a.src[1], id, o.views[2], o.views[3]);
  auto vv = permuted_view(a.src[2], id, o.views[4], o.views[5]);
  if (!kv && !vv) {
    o.views[3] = NodeId{};
    o.views[5] = NodeId{};
    kv = direct_cache_view(a.src[1], id, o.views[2]);
    vv = direct_cache_view(a.src[2], id, o.views[4]);
    o.direct_kv = kv.has_value() && vv.has_value();
  }
  if (!qv || !kv || !vv) {
    return std::nullopt;
  }
  o.k = *kv;
  o.v = *vv;
  // The queries: whole rows of the joined [D, H, rows], from first_row.
  const ir::TensorDesc& view = c.tensor(*qv);
  o.q = c.node(o.views[0]).src[0];
  const ir::TensorDesc& q = c.tensor(o.q);
  const bool whole_reshape =
      q.is_view() && c.producer(o.q).key == Prim(Op::kReshape) && q.view_offset == 0 &&
      ir::Elements(q.shape()) == ir::Elements(c.tensor(c.graph().root(o.q)).shape());
  const bool permuted_q_12 = [&] {
    if (!q.is_view() || c.producer(o.q).key != Prim(Op::kPermute) || q.view_offset != 0 ||
        c.producer(o.q).Params<ir::PermuteParams>().axes !=
            std::array<std::uint8_t, 4>{0, 2, 1, 3}) {
      return false;
    }
    const TensorId base = c.producer(o.q).src[0];
    const ir::TensorDesc& bq = c.tensor(base);
    const bool base_whole_reshape =
        bq.is_view() && c.producer(base).key == Prim(Op::kReshape) && bq.view_offset == 0 &&
        ir::Elements(bq.shape()) == ir::Elements(c.tensor(c.graph().root(base)).shape());
    return (!bq.is_view() || base_whole_reshape) && ir::IsContiguous(bq) &&
           bq.format.encoding == format::Encoding::kF32 && bq.ne(3) == 1;
  }();
  if (((q.is_view() && !whole_reshape) || !ir::IsContiguous(q)) && !permuted_q_12) {
    return std::nullopt;
  }
  if (q.format.encoding != format::Encoding::kF32 || q.ne(3) != 1 || view.ne(0) != q.ne(0) ||
      view.ne(1) != q.ne(1) || view.ne(3) != 1 || view.nb[0] != q.nb[0] || view.nb[1] != q.nb[1] ||
      view.nb[2] != q.nb[2] || q.nb[2] == 0 || view.view_offset % q.nb[2] != 0) {
    return std::nullopt;
  }
  if (permuted_q_12) {
    o.q_permuted_12 = true;
    o.q_base = c.producer(o.q).src[0];
  }
  o.first_row = view.view_offset / q.nb[2];
  o.query_rows = view.ne(2);
  // The caches: [D, Hk, C_o] from the start of a state leaf.
  for (const TensorId cache : {o.k, o.v}) {
    const ir::TensorDesc& d = c.tensor(cache);
    if (!supported_kv_encoding(d) || d.format.layout != format::Layout::kDense || !d.is_view() ||
        d.view_offset != 0 || d.ne(3) != 1 || c.producer(d.view_of).key != Prim(Op::kState)) {
      return std::nullopt;
    }
  }
  o.mask = a.src[3];
  if (c.producer(o.mask).key != Prim(Op::kMaskBuild)) {
    return std::nullopt;
  }
  if (o.sinks.valid()) {
    const ir::TensorDesc& s = c.tensor(o.sinks);
    if (s.format.encoding != format::Encoding::kF32 || s.format.layout != format::Layout::kDense ||
        !ir::IsContiguous(s) || s.ne(0) != q.ne(1) || ir::Elements(s.shape()) != s.ne(0)) {
      return std::nullopt;
    }
  }
  const auto rows = c.OnlyReader(a.out[0]);
  if (!rows || c.node(*rows).key != Prim(Op::kReshape) || c.taken(*rows)) {
    return std::nullopt;
  }
  o.rows = *rows;
  return o;
}

ir::TensorDesc DescOf(format::Encoding encoding, std::initializer_list<std::uint64_t> ne) {
  ir::TensorDesc d;
  d.format = ir::Dense(encoding, ir::ShapeOf(ne));
  d.nb = ir::NaturalStrides(d.format);
  return d;
}

// Whether every layer's owner-root nodes (groups of up to four owners)
// have an implementation, each owner's cache at its own width (`bounded`)
// or every cache at its kind's.
bool OwnerNodesImplemented(const MatchContext& c, const OwnerPlan& plan, bool bounded) {
  const std::uint32_t n = plan.owners;
  for (const OwnerPlan::Layer& layer : plan.layers) {
    const OwnerPlan::Kind& kind = plan.kinds.at(layer.kind);
    for (std::uint32_t first = 0; first < n; first += kOwnerGroup) {
      const std::uint32_t active = std::min(kOwnerGroup, n - first);
      std::array<ir::TensorDesc, ir::kMaxSources> descs{};
      std::array<const ir::TensorDesc*, ir::kMaxSources> sources{};
      std::size_t descriptor_count = 0;
      const auto add = [&](const ir::TensorDesc& desc) {
        descs[descriptor_count] = desc;
        sources[descriptor_count] = &descs[descriptor_count];
        ++descriptor_count;
      };
      ir::TensorDesc q_desc =
          DescOf(format::Encoding::kF32, {layer.kd, plan.rows, plan.heads, active});
      constexpr std::uint64_t kEl = 4;
      if (layer.q_permuted_12) {
        q_desc.nb = {kEl, kEl * layer.kd, kEl * layer.kd * plan.rows * n,
                     kEl * layer.kd * plan.rows};
      } else {
        const std::uint64_t qrow = kEl * layer.kd * plan.heads;
        q_desc.nb = {kEl, qrow, kEl * layer.kd, qrow * plan.rows};
      }
      add(q_desc);
      add(DescOf(format::Encoding::kF16, {kind.cells, kind.rows, 1, active}));
      for (const auto* caches : {&layer.k, &layer.v}) {
        for (std::uint32_t o = first; o < first + active; ++o) {
          const ir::TensorDesc& view = c.tensor(caches->at(o));
          if (!bounded && view.format.encoding == format::Encoding::kF8E4M3 &&
              view.format.params.mla_fp8_split) {
            return false;
          }
          const std::uint64_t kv_cells = layer.direct_kv ? view.ne(1) : view.ne(2);
          const std::uint64_t kv_heads = layer.direct_kv ? view.ne(2) : view.ne(1);
          ir::TensorDesc kv_desc = DescOf(
              view.format.encoding, {view.ne(0), bounded ? kv_cells : kind.cells, kv_heads, 1});
          kv_desc.format.params = view.format.params;
          add(kv_desc);
        }
      }
      if (layer.sinks.valid()) add(DescOf(format::Encoding::kF32, {plan.heads}));
      const ir::TensorDesc out =
          DescOf(format::Encoding::kF32, {layer.vd, plan.heads, plan.rows, active});
      const std::array<const ir::TensorDesc*, 1> outputs = {&out};
      const ir::ParamBytes params = ir::ToBytes(
          ir::OwnerAttnParams{.attn = layer.attn, .owners = active, .cohort = n, .offset = first});
      if (descriptor_count > sources.size() ||
          !c.view().HasCandidate(ir::Fused(FusedKind::kOwnerAttention),
                                 std::span(sources).first(descriptor_count), outputs, params)) {
        return false;
      }
    }
  }
  return true;
}

// The whole step's owner attention, anchored at its first attention (see
// OwnerPlan): every attention of the step in a layer's group of all the
// step's owners, one row each with every owner returning it (the builders'
// owner decode) or two owners of equal rows reading equal cells (owner
// prefill); every layer's owner-root nodes implemented with each cache at
// its own width, else with every cache padded to its mask's.
std::optional<Match> OwnerAttentionMatch(const MatchContext& c, NodeId anchor) {
  const ir::Graph& g = c.graph();
  for (std::uint32_t i = 0; i < anchor.v; ++i) {
    if (g.nodes()[i].key == Prim(Op::kAttention)) {
      return std::nullopt;  // not the first
    }
  }
  auto plan = std::make_shared<OwnerPlan>();
  std::vector<std::vector<NodeId>> groups;  // each layer's nodes, in order
  const auto count = static_cast<std::uint32_t>(g.nodes().size());
  for (std::uint32_t at = anchor.v; at < count;) {
    if (g.nodes()[at].key != Prim(Op::kAttention)) {
      ++at;
      continue;
    }
    // A layer's first owner, and each next one's rows joined to those
    // before it.
    const auto first = OwnerAttentionAt(c, NodeId{at});
    if (!first || first->owner != 0 || first->first_row != 0) {
      return std::nullopt;
    }
    std::vector<OwnerAttention> owners;
    owners.push_back(*first);
    TensorId joined = c.node(first->rows).out[0];
    std::vector<NodeId> joins;
    for (;;) {
      const auto next = c.OnlyReader(joined);
      if (!next || c.taken(*next)) {
        break;
      }
      const ir::Node& cat = c.node(*next);
      if (cat.key != Prim(Op::kConcat) || cat.Params<ir::ConcatParams>().dim != 1 ||
          cat.src[0] != joined) {
        break;
      }
      const NodeId rows = g.producer(cat.src[1]);
      if (c.node(rows).key != Prim(Op::kReshape) || c.OnlyReader(cat.src[1]) != *next) {
        return std::nullopt;
      }
      const auto o = OwnerAttentionAt(c, g.producer(c.node(rows).src[0]));
      const OwnerAttention& prev = owners.back();
      if (!o || o->rows != rows || o->owner != prev.owner + 1 || o->q != first->q ||
          o->sinks != first->sinks || o->first_row != prev.first_row + prev.query_rows) {
        return std::nullopt;
      }
      owners.push_back(*o);
      joins.push_back(*next);
      joined = cat.out[0];
    }
    const auto n = static_cast<std::uint32_t>(owners.size());
    const ir::TensorDesc& q = c.tensor(first->q);
    if (n < 2 || n > ir::kMaxOwnerCohort ||
        owners.back().first_row + owners.back().query_rows != q.ne(2)) {
      return std::nullopt;
    }
    // One form for every layer: the owners, their rows, the heads, the
    // attention's parameters (each layer its own head sizes).
    const ir::Node& a0 = c.node(first->attention);
    const auto attn = a0.Params<ir::AttnParams>();
    const auto same_attn = [](const ir::AttnParams& lhs, const ir::AttnParams& rhs) {
      return lhs.scale == rhs.scale && lhs.softcap == rhs.softcap && lhs.max_bias == rhs.max_bias &&
             lhs.window == rhs.window && lhs.sinks == rhs.sinks &&
             lhs.accumulate == rhs.accumulate && lhs.sparse_any == rhs.sparse_any &&
             lhs.tf32 == rhs.tf32 && lhs.n_kv_max == rhs.n_kv_max;
    };
    if (plan->owners == 0) {
      plan->owners = n;
      plan->rows = first->query_rows;
      plan->heads = q.ne(1);
    } else if (plan->owners != n || plan->heads != q.ne(1)) {
      return std::nullopt;
    }
    OwnerPlan::Layer layer;
    layer.q = first->q;
    layer.q_permuted_12 = first->q_permuted_12;
    layer.q_base = first->q_base;
    layer.out = joined;
    layer.component = a0.component;
    layer.kd = q.ne(0);
    layer.vd = c.tensor(first->v).ne(0);
    layer.direct_kv = first->direct_kv;
    layer.kv_heads = first->direct_kv ? c.tensor(first->k).ne(2) : c.tensor(first->k).ne(1);
    layer.sinks = first->sinks;
    layer.attn = attn;
    std::vector<TensorId> masks;
    std::vector<NodeId> group;
    for (const OwnerAttention& o : owners) {
      const ir::TensorDesc& k = c.tensor(o.k);
      const ir::TensorDesc& v = c.tensor(o.v);
      const ir::TensorDesc& mask = c.tensor(o.mask);
      const std::uint64_t k_heads = o.direct_kv ? k.ne(2) : k.ne(1);
      const std::uint64_t v_heads = o.direct_kv ? v.ne(2) : v.ne(1);
      const std::uint64_t k_cells = o.direct_kv ? k.ne(1) : k.ne(2);
      const std::uint64_t v_cells = o.direct_kv ? v.ne(1) : v.ne(2);
      if (o.direct_kv != layer.direct_kv || o.query_rows != plan->rows || k.ne(0) != layer.kd ||
          v.ne(0) != layer.vd || k_heads != layer.kv_heads || v_heads != layer.kv_heads ||
          k_cells != mask.ne(0) || v_cells != mask.ne(0) ||
          !same_attn(layer.attn, c.node(o.attention).Params<ir::AttnParams>())) {
        return std::nullopt;
      }
      layer.k.push_back(o.k);
      layer.v.push_back(o.v);
      masks.push_back(o.mask);
      for (const NodeId vid : o.views) {
        if (vid.valid()) group.push_back(vid);
      }
      group.push_back(o.attention);
      group.push_back(o.rows);
    }
    group.insert(group.end(), joins.begin(), joins.end());
    std::ranges::sort(group);
    // The layer's kind: its owners' masks.
    const auto kind = std::ranges::find(plan->kinds, masks, &OwnerPlan::Kind::masks);
    layer.kind = static_cast<std::size_t>(kind - plan->kinds.begin());
    if (kind == plan->kinds.end()) {
      OwnerPlan::Kind made;
      made.masks = masks;
      made.rows = c.tensor(masks.front()).ne(1);
      made.component = c.node(g.producer(masks.front())).component;
      for (const TensorId m : masks) {
        const ir::TensorDesc& d = c.tensor(m);
        if (d.ne(1) != made.rows || d.ne(2) != 1 || d.ne(3) != 1 ||
            d.format.encoding != format::Encoding::kF16 || c.taken(g.producer(m))) {
          return std::nullopt;
        }
        made.cells = std::max(made.cells, d.ne(0));
      }
      plan->kinds.push_back(std::move(made));
    }
    plan->layers.push_back(std::move(layer));
    groups.push_back(std::move(group));
    at = groups.back().back().v + 1;
  }
  if (plan->layers.empty()) {
    return std::nullopt;
  }
  // The form: one row an owner (decode), two owners of equal rows and reads
  // (prefill), or a multi-owner speculative verify cohort of 2..8 rows each.
  const std::uint32_t n = plan->owners;
  const StepShape* shape = c.shape();
  const bool decode = plan->rows == 1 && shape != nullptr && shape->segments.size() == n &&
                      std::ranges::all_of(shape->segments, [](const Segment& s) {
                        return s.rows == 1 && s.outputs == 1;
                      });
  const auto equal_reads = [&](const OwnerPlan::Kind& kind) {
    return std::ranges::all_of(kind.masks,
                               [&](TensorId m) { return c.tensor(m).ne(0) == kind.cells; });
  };
  // The prompt form yields to each owner's own attention under the opt-in
  // `owner_solo_prompts`: a policy that measured two owners' joined prompt
  // chunks faster that way enables it (Gemma 4's envelope rules, slice J2).
  const Policy& policy = c.view().policy();
  const bool prefill = n == 2 && plan->rows > 1 && Disabled(policy, "owner_solo_prompts") &&
                       std::ranges::all_of(plan->kinds, equal_reads);
  const bool mla_layers = std::ranges::all_of(plan->layers, [](const OwnerPlan::Layer& layer) {
    return layer.kv_heads == 1 &&
           ((layer.kd == 576 && layer.vd == 512) || (layer.kd == 512 && layer.vd == 512) ||
            (layer.kd == 320 && layer.vd == 256));
  });
  const bool grouped = std::ranges::all_of(plan->layers, [&](const OwnerPlan::Layer& layer) {
    return layer.kd == 128 && layer.vd == 128 && layer.kv_heads > 0 &&
           plan->heads % (8 * layer.kv_heads) == 0 && layer.attn.softcap == 0.0F &&
           !layer.attn.sinks;
  });
  const bool verify =
      ((mla_layers && plan->rows <= 8) ||
       (grouped && plan->rows <= 16 && shape != nullptr && shape->phase == Phase::kVerify)) &&
      plan->rows >= 2 && shape != nullptr && shape->segments.size() == n &&
      std::ranges::all_of(shape->segments, [&](const Segment& s) { return s.rows == plan->rows; });
  if (!decode && !prefill && !verify) {
    return std::nullopt;
  }
  // The policy's forms (the option patterns).
  plan->chained = !Disabled(policy, "owner_chained_masks");
  if (!plan->chained && n > kOwnerGroup) {
    return std::nullopt;  // masks in pairs: one node's owners
  }
  plan->kind_order.resize(plan->kinds.size());
  for (std::size_t k = 0; k < plan->kinds.size(); ++k) {
    plan->kind_order[k] = k;
  }
  std::ranges::sort(plan->kind_order, {},
                    [&](std::size_t k) { return g.producer(plan->kinds[k].masks.front()); });
  // Owners of equal reads in every kind; otherwise each cache at its own
  // width (bounded roots), else every cache at its kind's: the zeros an
  // owner's cache takes (K's, and V's where its head size differs, for
  // each head size and KV heads of the kind's layers), owner by owner,
  // kinds in mask order.
  bool padded = false;
  if (std::ranges::all_of(plan->kinds, equal_reads)) {
    if (!OwnerNodesImplemented(c, *plan, true)) {
      return std::nullopt;
    }
  } else if (Disabled(policy, "owner_bounded_roots") || !OwnerNodesImplemented(c, *plan, true)) {
    if (Disabled(policy, "owner_padded_reads") || !OwnerNodesImplemented(c, *plan, false)) {
      return std::nullopt;
    }
    padded = true;
  }
  using Dims = std::pair<std::uint64_t, std::uint64_t>;  // head size, KV heads
  if (!plan->kinds.empty() && n > std::numeric_limits<std::size_t>::max() / plan->kinds.size())
    return std::nullopt;
  const std::size_t tails_count = plan->kinds.size() * n;
  std::vector<std::vector<std::pair<Dims, int>>> tails;
  tails.resize(tails_count);
  if (padded) {
    for (std::uint32_t o = 0; o < n; ++o) {
      for (const std::size_t k : plan->kind_order) {
        const OwnerPlan::Kind& kind = plan->kinds[k];
        const std::uint64_t read = c.tensor(kind.masks[o]).ne(0);
        if (read == kind.cells) {
          continue;
        }
        auto& list = tails[(k * n) + o];
        for (const OwnerPlan::Layer& layer : plan->layers) {
          if (layer.kind != k) {
            continue;
          }
          for (const Dims d : {Dims{layer.kd, layer.kv_heads}, Dims{layer.vd, layer.kv_heads}}) {
            if (std::ranges::contains(list, d, &std::pair<Dims, int>::first)) {
              continue;
            }
            if (plan->tails.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
              return std::nullopt;
            list.emplace_back(d, static_cast<int>(plan->tails.size()));
            plan->tails.push_back(
                {.owner = o, .kind = k, .ne = {d.first, d.second, kind.cells - read}});
          }
        }
      }
    }
  }
  const auto tail = [&](std::size_t k, std::uint32_t o, Dims d) {
    const auto& list = tails[(k * n) + o];
    const auto it = std::ranges::find(list, d, &std::pair<Dims, int>::first);
    return it == list.end() ? -1 : it->second;
  };
  for (OwnerPlan::Layer& layer : plan->layers) {
    for (std::uint32_t o = 0; o < n; ++o) {
      layer.k_tail.push_back(tail(layer.kind, o, {layer.kd, layer.kv_heads}));
      layer.v_tail.push_back(tail(layer.kind, o, {layer.vd, layer.kv_heads}));
    }
  }
  // Each layer's intermediates the step neither returns nor keeps, and its
  // reads ordered against the writes between them and its join's place.
  for (std::size_t l = 0; l < groups.size(); ++l) {
    for (const NodeId id : groups[l]) {
      for (const TensorId o : c.node(id).outputs()) {
        if (o != plan->layers[l].out && c.external(o)) {
          return std::nullopt;
        }
      }
    }
    Match group;
    group.nodes = groups[l];
    if (!KeepsOrder(c, group)) {
      return std::nullopt;
    }
  }
  // The match: the masks (kept, before every layer: BuildStep makes them
  // first), then every layer's group, in node order.
  std::vector<std::pair<NodeId, std::int32_t>> all;
  NodeId last_mask{0};
  for (const OwnerPlan::Kind& kind : plan->kinds) {
    for (const TensorId m : kind.masks) {
      all.emplace_back(g.producer(m), OwnerPlan::kMask);
      last_mask = std::max(last_mask, g.producer(m));
    }
  }
  if (last_mask > groups.front().front()) {
    return std::nullopt;
  }
  for (std::size_t l = 0; l < groups.size(); ++l) {
    for (const NodeId id : groups[l]) {
      all.emplace_back(id,
                       id == groups[l].back() ? static_cast<std::int32_t>(l) : OwnerPlan::kElided);
    }
  }
  std::ranges::sort(all);
  Match m;
  for (const auto& [id, role] : all) {
    m.nodes.push_back(id);
    plan->at.push_back(id == last_mask ? OwnerPlan::kLastMask : role);
  }
  m.detail = std::move(plan);
  return m;
}

// --------------------------------------------------------------- rewrites

void ContextOf(RewriteContext& c, const ir::Node& node) {
  ir::Builder& b = c.builder();
  b.SetComponent(node.component);
  if (node.batch == ir::Batch::kPerOwner && node.nout > 0) {
    b.SetOwner(c.original().tensor(node.out[0]).segment);
  } else {
    b.SetJoined();
  }
}

// A fused result at the place of the match's last node, standing for its
// outputs.
void FusedRewrite(RewriteContext& c, const Match& m, std::size_t index, FusedKind kind) {
  if (index + 1 != m.nodes.size()) {
    return;  // an elided intermediate
  }
  const ir::Node& last = c.original().node(m.nodes.back());
  ContextOf(c, last);
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  std::array<format::Encoding, ir::kMaxOutputs> encodings{};
  for (std::size_t i = 0; i < last.nout; ++i)
    encodings[i] = c.original().tensor(last.out[i]).format.encoding;
  const ir::Outputs outs = c.builder().FusedBytes(kind, std::span(sources).first(m.sources.size()),
                                                  m.params, std::span(encodings).first(last.nout));
  for (std::size_t i = 0; i < last.nout && i < outs.n; ++i) {
    c.Set(last.out.at(i), outs[i]);
  }
}

template <FusedKind kKind>
void Fused(RewriteContext& c, const Match& m, std::size_t index) {
  FusedRewrite(c, m, index, kKind);
}

// Both product outputs are retained and mapped independently.
void PairedProductsRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  if (index + 1 != m.nodes.size()) return;
  ContextOf(c, c.original().node(m.nodes.back()));
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < m.sources.size(); ++i) sources[i] = c.Map(m.sources[i]);
  const std::array encodings{format::Encoding::kF32, format::Encoding::kF32};
  const auto outputs =
      c.builder().FusedBytes(FusedKind::kPreparedProducts,
                             std::span(sources).first(m.sources.size()), m.params, encodings);
  for (std::size_t i = 0; i < 2; ++i) c.Set(c.original().node(m.nodes[i]).out[0], outputs[i]);
}

// The input prepared once, at the first product's place; every product
// reading it.
void PreparedRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const ir::Node& product = c.original().node(m.nodes.at(index));
  ContextOf(c, product);
  ir::Builder& b = c.builder();
  if (index == 0) {
    c.local().assign(1, TensorId{});
    c.local()[0] =
        b.Prepare(c.Map(m.sources.front()), format::Encoding::kQ8_1, format::Layout::kGgmlBlocks);
  }
  auto params = product.Params<ir::ProductParams>();
  params.arithmetic = ir::ProductArithmetic::kBlock32Q8SumF32;
  c.Set(product.out[0], b.MatMul(c.Map(product.src[0]), c.local()[0], params));
}

// owner_attention (OwnerPlan): the masks kept, and after the last one each
// kind's owners' masks joined on dim 3 (each padded with -inf cells to the
// widest, as the builders' join_mask) and the zero tails; each layer's
// owner-root nodes at its join's place: the joined queries [D, R, H,
// owners], each group of up to four owners a node over its views of the
// queries and the joined mask, each owner's K and V views (padded to the
// mask's width with its tail), and the groups' rows joined.
void OwnerRewrite(RewriteContext& c, const Match& m, std::size_t index) {
  const auto& plan = static_cast<const OwnerPlan&>(*m.detail);
  const std::int32_t role = plan.at.at(index);
  if (role == OwnerPlan::kElided) {
    return;
  }
  ir::Builder& b = c.builder();
  const std::size_t kinds = plan.kinds.size();
  const format::Encoding f16 = format::Encoding::kF16;
  if (role == OwnerPlan::kMask || role == OwnerPlan::kLastMask) {
    c.Copy(c.original().node(m.nodes.at(index)));
    if (role == OwnerPlan::kMask) {
      return;
    }
    c.local().assign(kinds + plan.tails.size(), TensorId{});
    for (const std::size_t k : plan.kind_order) {
      const OwnerPlan::Kind& kind = plan.kinds[k];
      b.SetComponent(kind.component);
      b.SetJoined();
      // Each mask padded with -inf cells to the widest; chained, each joined
      // as it is made.
      std::array<TensorId, kOwnerGroup> masks{};
      std::size_t mask_count = 0;
      TensorId joined{};
      for (const TensorId original : kind.masks) {
        TensorId mask = c.Map(original);
        const std::uint64_t width = b.tensor(mask).ne(0);
        if (width != kind.cells) {
          const TensorId tail = b.Fill(ir::ShapeOf({kind.cells - width, kind.rows, 1, 1}),
                                       -std::numeric_limits<float>::infinity(), f16);
          mask = b.Concat(mask, tail, 0);
        }
        if (plan.chained) {
          mask = b.Reshape(mask, ir::ShapeOf({kind.cells, kind.rows, 1, 1}));
          joined = joined.valid() ? b.Concat(joined, mask, 3) : mask;
        }
        if (!plan.chained) masks.at(mask_count++) = mask;
      }
      if (!plan.chained) {
        // In pairs, the pairs joined: (0 1) (2 3), or (0 1) 2.
        joined = b.Concat(masks[0], masks[1], 3);
        if (mask_count == 3) joined = b.Concat(joined, masks[2], 3);
        if (mask_count == 4) joined = b.Concat(joined, b.Concat(masks[2], masks[3], 3), 3);
      }
      c.local()[k] = joined;
    }
    for (std::size_t t = 0; t < plan.tails.size(); ++t) {
      const OwnerPlan::Tail& tail = plan.tails[t];
      b.SetComponent(plan.kinds[tail.kind].component);
      b.SetJoined();
      c.local()[kinds + t] =
          b.Fill(ir::ShapeOf({tail.ne[0], tail.ne[1], tail.ne[2], 1}), 0.0F, f16);
    }
    return;
  }
  const OwnerPlan::Layer& layer = plan.layers.at(static_cast<std::size_t>(role));
  const OwnerPlan::Kind& kind = plan.kinds.at(layer.kind);
  const std::uint32_t n = plan.owners;
  b.SetComponent(layer.component);
  b.SetJoined();
  const TensorId packed =
      layer.q_permuted_12
          ? b.Permute(
                b.Reshape(c.Map(layer.q_base), ir::ShapeOf({layer.kd, plan.rows, n, plan.heads})),
                {0, 1, 3, 2})
          : b.Permute(b.Reshape(c.Map(layer.q), ir::ShapeOf({layer.kd, plan.heads, plan.rows, n})),
                      {0, 2, 1, 3});
  const TensorId mask = c.local().at(layer.kind);
  const bool groups = n > kOwnerGroup;
  TensorId joined{};
  for (std::uint32_t first = 0; first < n; first += kOwnerGroup) {
    const std::uint32_t active = std::min(kOwnerGroup, n - first);
    TensorId q = packed;
    TensorId masks = mask;
    if (groups) {
      const auto qn = b.tensor(packed).nb;
      q = b.View(packed, ir::ShapeOf({layer.kd, plan.rows, plan.heads, active}), qn, first * qn[3]);
      const auto mn = b.tensor(mask).nb;
      masks = b.View(mask, ir::ShapeOf({kind.cells, kind.rows, 1, active}), mn, first * mn[3]);
    }
    std::array<TensorId, ir::kMaxSources> sources{};
    std::size_t source_count = 0;
    sources[source_count++] = q;
    sources[source_count++] = masks;
    for (const bool values : {false, true}) {
      for (std::uint32_t o = first; o < first + active; ++o) {
        const ir::TensorDesc& view = c.original().tensor(values ? layer.v[o] : layer.k[o]);
        const int tail = values ? layer.v_tail[o] : layer.k_tail[o];
        b.SetOwner(static_cast<std::uint8_t>(o));
        TensorId cache{};
        if (layer.direct_kv) {
          const format::Shape cell_shape = ir::ShapeOf({view.ne(0), view.ne(2), view.ne(1)});
          const format::TensorFormat cell_fmt = ir::Dense(view.format.encoding, cell_shape);
          cache = b.View(c.Map(view.view_of), cell_shape, ir::NaturalStrides(cell_fmt),
                         view.view_offset);
        } else {
          cache = b.View(c.Map(view.view_of), view.shape(), view.nb, view.view_offset);
        }
        if (tail >= 0) {
          cache = b.Concat(cache, c.local().at(kinds + static_cast<std::size_t>(tail)), 2);
        }
        sources.at(source_count++) = b.Permute(cache, {0, 2, 1, 3});
        b.SetJoined();
      }
    }
    if (layer.sinks.valid()) sources.at(source_count++) = c.Map(layer.sinks);
    const TensorId attention = b.Fused(
        FusedKind::kOwnerAttention, std::span(sources).first(source_count),
        ir::OwnerAttnParams{.attn = layer.attn, .owners = active, .cohort = n, .offset = first})[0];
    const TensorId rows =
        b.Reshape(attention, ir::ShapeOf({layer.vd * plan.heads, active * plan.rows}));
    joined = joined.valid() ? b.Concat(joined, rows, 1) : rows;
  }
  c.Set(layer.out, joined);
}

constexpr std::array kGroupedProductAnchors{Op::kPermute};
constexpr std::array kNormAnchors = {Op::kRmsNorm};
constexpr std::array kL2NormAnchors = {Op::kL2Norm};
constexpr std::array kAddAnchors = {Op::kAdd};
constexpr std::array kGdnConvAnchors = {Op::kSsmConv, Op::kCacheStore};
constexpr std::array kDeltaAnchors = {Op::kGatedDeltaNet};
constexpr std::array kMulAnchors = {Op::kMul};
constexpr std::array kGluAnchors = {Op::kGlu};
constexpr std::array kGluOrMulAnchors = {Op::kGlu, Op::kMul};
constexpr std::array kFusedAndGluAnchors = {Op::kGlu, Op::kFused};
constexpr std::array kFusedAndMulAnchors = {Op::kFused, Op::kMul};
constexpr std::array kRouteAnchors = {Op::kRoute};
constexpr std::array kReduceAnchors = {Op::kExpertReduce};
constexpr std::array kFoldReaderAnchors = {Op::kPrepare, Op::kConvert, Op::kMatMul, Op::kFused};
constexpr std::array kQuantProductAnchors = {Op::kMatMul, Op::kMatMulId, Op::kFused};
constexpr std::array kAttentionAnchors = {Op::kAttention};
constexpr std::array kUnaryAnchors = {Op::kUnary};
constexpr std::array kClampOrUnaryAnchors = {Op::kClamp, Op::kUnary};
constexpr std::array kFusedAnchors = {Op::kFused};
constexpr std::array kFusedAndReduceAnchors = {Op::kFused, Op::kExpertReduce};
constexpr std::array kProductAnchors = {Op::kMatMul};
constexpr std::array kProductAndFusedAnchors = {Op::kMatMul, Op::kFused};
constexpr std::array kRopeAnchors = {Op::kRope};
constexpr std::array kPoolAnchors = {Op::kPool};
constexpr std::array kSelectedMaskAnchors = {Op::kSelectedMask};
constexpr std::array kStoreAnchors = {Op::kCacheStore};
constexpr std::array kContAnchors = {Op::kCont};
constexpr std::array kRouteReduce = {ir::Primitive(Op::kRoute), ir::Primitive(Op::kExpertReduce)};

// The table (see the header): its order is priority; where two patterns
// meet at a node (the RMS norm), the order the patterns are tried in.
constexpr std::array kPatterns = {
    // Closed structural fusions are available by default. Their own checks
    // and replacement capability queries preserve the numerical, state and
    // automatic-performance contracts before a graph is changed.
    Pattern{.name = "rounded_index_mask",
            .result = ir::Fused(FusedKind::kRoundedIndexMask),
            .anchors = kSelectedMaskAnchors,
            .match = &fusions::RoundedIndexMaskMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "state_bank_attention",
            .result = ir::Fused(FusedKind::kStateBankAttention),
            .anchors = kAttentionAnchors,
            .match = &fusions::StateBankAttentionMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "rms_norm_rope_tail",
            .result = ir::Fused(FusedKind::kRmsNormMulRope),
            .anchors = kRopeAnchors,
            .match = &fusions::RmsNormRopeTailMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "inverse_rope_grouped_mul_mat",
            .result = ir::Fused(FusedKind::kInverseRopeGroupedMatMul),
            .anchors = kContAnchors,
            .match = &fusions::InverseRopeGroupedMatMulMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "softmax_pool_compress",
            .result = ir::Fused(FusedKind::kSoftmaxPoolCompress),
            .anchors = kPoolAnchors,
            .match = &fusions::SoftmaxPoolCompressMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "sinkhorn_hc_pre",
            .version = 2,
            .result = ir::Fused(FusedKind::kSinkhornHcPre),
            .anchors = kMulAnchors,
            .match = &fusions::SinkhornHcPreMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "hc_post_flat_norm",
            .result = ir::Fused(FusedKind::kHcNormPost),
            .anchors = kNormAnchors,
            .match = &fusions::HcPostFlatNormMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "sinkhorn_hc_corridor",
            .version = 2,
            .result = ir::Fused(FusedKind::kSinkhornHcPostPre),
            .anchors = kFusedAndMulAnchors,
            .match = &fusions::SinkhornHcCorridorMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "sinkhorn_hc_init_corridor",
            .version = 2,
            .result = ir::Fused(FusedKind::kSinkhornHcInit),
            .anchors = kFusedAndMulAnchors,
            .match = &fusions::SinkhornHcInitCorridorMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "hc_prep",
            .version = 2,
            .result = ir::Fused(FusedKind::kHcPrep),
            .anchors = kNormAnchors,
            .match = &fusions::HcPrepMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .numerical_change = NumericalChange::kBf16HyperConnectionIntermediates},
    Pattern{.name = "hc_mix",
            .version = 2,
            .result = ir::Fused(FusedKind::kHcFold),
            .anchors = kNormAnchors,
            .match = &fusions::HcMixMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "hc_combine",
            .result = ir::Fused(FusedKind::kHcCombine),
            .anchors = kAddAnchors,
            .match = &fusions::HcCombineMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "ple_mix",
            .result = ir::Fused(FusedKind::kPleMix),
            .anchors = kAddAnchors,
            .match = &fusions::PleMixMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "gdn_conv",
            .result = ir::Fused(FusedKind::kGdnConv),
            .anchors = kGdnConvAnchors,
            .match = &fusions::GdnConvMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    // GDNP3: the gates with both of their products, where selected; before
    // gdn_gates so a verify the capability takes is one kernel too.
    Pattern{.name = "gdn_gate_products",
            .result = ir::Fused(FusedKind::kGdnGateProducts),
            .anchors = kAddAnchors,
            .match = &fusions::GdnGateProductsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "gdn_gates",
            .result = ir::Fused(FusedKind::kGdnGates),
            .anchors = kAddAnchors,
            .match = &fusions::GdnGatesMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "gdn_step",
            .result = ir::Fused(FusedKind::kGdnStep),
            .anchors = kDeltaAnchors,
            .match = &fusions::GdnStepMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "gdn_norm_gate",
            .result = ir::Fused(FusedKind::kNormGate),
            .anchors = kNormAnchors,
            .match = &fusions::GdnNormGateMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "kda_decay_gate",
            .result = ir::Fused(FusedKind::kKdaDecayGate),
            .anchors = kUnaryAnchors,
            .match = &fusions::KdaDecayGateMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    // Round 1: a Gated DeltaNet layer's per-owner decode chains (gdn_conv's
    // and gdn_step's) as the owner cohort's two kernels.
    Pattern{.name = "gdn_owners",
            .result = ir::Fused(FusedKind::kGdnOwnersStep),
            .anchors = kFusedAnchors,
            .match = &fusions::GdnOwnersMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    // Round 1: a Gated DeltaNet prefill's convolution (gdn_conv's) and
    // recurrence as one kernel, the convolution in its loads.
    Pattern{.name = "gdn_chunk",
            .result = ir::Fused(FusedKind::kGdnChunk),
            .anchors = kFusedAnchors,
            .match = &fusions::GdnChunkMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    // Round 2 (GDNP3): gdn_chunk's recurrence and gdn_norm_gate's gated
    // norm of its attention as one kernel, the norm in its epilogue.
    Pattern{.name = "gdn_chunk_gate",
            .result = ir::Fused(FusedKind::kGdnChunk),
            .anchors = kFusedAnchors,
            .match = &fusions::GdnChunkGateMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 2},
    // Round 3: a gated kGdnChunk feeding a BF16-rounding MatMul writes BF16
    // directly, eliminating the F32->BF16 ConvertInputKernel.
    Pattern{.name = "gdn_chunk_bf16_out",
            .result = ir::Fused(FusedKind::kGdnChunk),
            .anchors = kFusedAnchors,
            .match = &fusions::GdnChunkBf16OutMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 3},
    Pattern{.name = "gdn_chunk_bf16_out_fp8",
            .result = ir::Fused(FusedKind::kGdnChunk),
            .anchors = kFusedAnchors,
            .match = &fusions::GdnChunkBf16OutFp8Match,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .numerical_change = NumericalChange::kBf16ProductInputAndResult,
            .round = 3},
    Pattern{.name = "hc_bf16_residual",
            .result = ir::Fused(FusedKind::kHcPrep),
            .anchors = kFusedAnchors,
            .match = &fusions::HcBf16ResidualMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .numerical_change = NumericalChange::kBf16ResidualCarry,
            .round = 3},
    // Mamba2 SSM fusions: grouped gated RMSNorm, fused prefill chunk, and
    // multi-owner decode conv/scan cohorts.
    Pattern{.name = "ssm_gate_norm",
            .result = ir::Fused(FusedKind::kSsmGateNorm),
            .anchors = kNormAnchors,
            .match = &fusions::SsmGateNormMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "ssm_gate_norm_bf16_out",
            .result = ir::Fused(FusedKind::kSsmGateNorm),
            .anchors = kFusedAnchors,
            .match = &fusions::SsmGateNormBf16OutMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 3},
    Pattern{.name = "ssm_chunk",
            .result = ir::Fused(FusedKind::kSsmChunk),
            .anchors = kFusedAnchors,
            .match = &fusions::SsmChunkMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "ssm_owners",
            .result = ir::Fused(FusedKind::kSsmOwnersScan),
            .anchors = kFusedAnchors,
            .match = &fusions::SsmOwnersMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "ssm_scan_state",
            .result = ir::Fused(FusedKind::kSsmScan),
            .anchors = kFusedAnchors,
            .match = &fusions::SsmScanStateMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 2},
    Pattern{.name = "ssm_dt",
            .result = ir::Fused(FusedKind::kSsmDt),
            .anchors = kClampOrUnaryAnchors,
            .match = &fusions::SsmDtMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 2},
    Pattern{.name = "ssm_scan_mul_a",
            .result = ir::Fused(FusedKind::kSsmScan),
            .anchors = kFusedAnchors,
            .match = &fusions::SsmScanMulAMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 3},
    Pattern{.name = "owner_biased_attention",
            .result = ir::Fused(FusedKind::kOwnerBiasedAttention),
            .anchors = kFusedAnchors,
            .match = &fusions::OwnerBiasedAttentionMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    // Tanh-clamped squared ReLU: Scale(1/c) -> Tanh -> Scale(c) -> BF16 round ->
    // Unary(kRelu) -> Mul(r, r) in round 1 (before matmul_relu2 / relu2).
    Pattern{.name = "clamped_relu2",
            .result = ir::Fused(FusedKind::kClampedRelu2),
            .anchors = kMulAnchors,
            .match = &fusions::ClampedRelu2Match,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    // Fused MatMul + squared ReLU (decode vector epilogue, bit-exact with
    // VectorKernel / VectorOutsKernel / StagedAtomsKernel + Relu2Kernel).
    Pattern{.name = "matmul_relu2",
            .result = ir::Fused(FusedKind::kMatMulRelu2),
            .anchors = kMulAnchors,
            .match = &fusions::MatMulRelu2Match,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    // Squared ReLU: Unary(kRelu) -> Mul(r, r) in round 1 (after moe_experts).
    Pattern{.name = "relu2",
            .result = ir::Fused(FusedKind::kRelu2),
            .anchors = kMulAnchors,
            .match = &fusions::Relu2Match,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "dual_gate_proj_tanh_mix",
            .result = ir::Fused(FusedKind::kDualGateProjTanhMix),
            .anchors = kFusedAnchors,
            .match = &fusions::DualGateProjTanhMixMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "short_conv_add",
            .result = ir::Fused(FusedKind::kShortConv),
            .anchors = kFusedAnchors,
            .match = &fusions::ShortConvAddMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "interleaved_norm_rope",
            .result = ir::Fused(FusedKind::kRmsNormMulRope),
            .anchors = kRopeAnchors,
            .match = &fusions::InterleavedNormRopeMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "mean_pool_norm_rope_store",
            .result = ir::Fused(FusedKind::kMeanPoolNormRopeStore),
            .anchors = kStoreAnchors,
            .match = &fusions::MeanPoolNormRopeStoreMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "block_sparse_attention",
            .result = ir::Fused(FusedKind::kBlockSparseAttention),
            .anchors = kAttentionAnchors,
            .match = &fusions::BlockSparseAttentionMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "prepared_head_gate",
            .result = ir::Fused(FusedKind::kHeadGate),
            .anchors = kMulAnchors,
            .match = &fusions::PreparedHeadGateMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "moe_router",
            .result = ir::Fused(FusedKind::kMoeRouter),
            .anchors = kRouteAnchors,
            .match = &fusions::MoeRouterMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "moe_experts",
            .result = ir::Fused(FusedKind::kMoeExperts),
            .anchors = kReduceAnchors,
            .match = &fusions::MoeExpertsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .numerical_change = NumericalChange::kNvfp4ExpertIntermediates},
    Pattern{.name = "routed_experts",
            .result = ir::Fused(FusedKind::kRoutedExperts),
            .anchors = kReduceAnchors,
            .match = &fusions::RoutedExpertsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "moe_combine",
            .result = ir::Fused(FusedKind::kMoeCombine),
            .anchors = kReduceAnchors,
            .match = &fusions::MoeCombineMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "vecq_glu",
            .version = 3,
            .result = ir::Fused(FusedKind::kMatMulGlu),
            .anchors = kGluAnchors,
            .match = &fusions::VecQGluMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .numerical_change = NumericalChange::kQ8VectorReduction},
    Pattern{.name = "grouped_glu",
            .result = ir::Fused(FusedKind::kMatMulIdGlu),
            .anchors = kGluOrMulAnchors,
            .match = &fusions::GroupedGluMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "moe_glu",
            .result = ir::Fused(FusedKind::kMoeGlu),
            .anchors = kGluOrMulAnchors,
            .match = &fusions::MoeGluMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "mul_mat_id_glu",
            .result = ir::Fused(FusedKind::kMatMulIdGlu),
            .anchors = kGluAnchors,
            .match = &fusions::MulMatIdGluMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 2},
    Pattern{.name = "mul_mat_id_add",
            .result = ir::Fused(FusedKind::kMatMulIdAdd),
            .anchors = kQuantProductAnchors,
            .match = &fusions::MulMatIdAddMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 2},
    Pattern{.name = "mxfp8_inputs",
            .version = 2,
            .result = ir::Primitive(Op::kPrepare),
            .anchors = kProductAnchors,
            .match = &fusions::Mxfp8InputsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .numerical_change = NumericalChange::kMxfp8ProductInput},
    Pattern{.name = "selected_mxfp8_inputs",
            .result = ir::Primitive(Op::kMatMulId),
            .anchors = kQuantProductAnchors,
            .match = &SelectedMxfp8ProductMatch,
            .own_checks = true,
            .rewrite = &SelectedMxfp8ProductRewrite,
            .numerical_change = NumericalChange::kMxfp8ProductInput},
    Pattern{.name = "trellis_mxfp8_inputs",
            .result = ir::Primitive(Op::kMatMul),
            .anchors = kProductAnchors,
            .match = &TrellisMxfp8ProductMatch,
            .own_checks = true,
            .rewrite = &TrellisMxfp8ProductRewrite,
            .numerical_change = NumericalChange::kMxfp8ProductInput},
    // Round 1: over round 0's fused nodes.
    Pattern{.name = "hc_fold_inputs",
            .version = 2,
            .result = ir::Fused(FusedKind::kHcFold),
            .anchors = kFoldReaderAnchors,
            .match = &fusions::HcFoldInputsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "hc_up_fold",
            .result = ir::Fused(FusedKind::kMatMulHcFold),
            .anchors = kFusedAnchors,
            .match = &fusions::HcUpFoldMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 2},
    Pattern{.name = "qk_attention",
            .version = 2,
            .result = ir::Fused(FusedKind::kQkAttention),
            .anchors = kAttentionAnchors,
            .match = &QkAttentionMatch,
            .own_checks = true,
            .rewrite = &QkAttentionRewrite,
            .numerical_change = NumericalChange::kBf16AttentionIntermediates,
            .round = 1},
    Pattern{.name = "split_gated_residual_modulate",
            .version = 2,
            .result = ir::Fused(FusedKind::kGatedResidualModulateSplit),
            .anchors = kFusedAnchors,
            .match = &SplitGatedResidualModulateMatch,
            .own_checks = true,
            .rewrite = &SplitGatedResidualModulateRewrite,
            .round = 1},
    Pattern{.name = "shared_i16_inputs",
            .result = ir::Fused(FusedKind::kPreparedI16Product),
            .anchors = kProductAnchors,
            .match = &SharedI16Match,
            .own_checks = true,
            .rewrite = &SharedI16Rewrite,
            .numerical_change = NumericalChange::kBlock32I16ProductInput,
            .round = 2},
    Pattern{.name = "prepared_i16_glu",
            .result = ir::Fused(FusedKind::kPreparedI16ProductGlu),
            .anchors = kGluAnchors,
            .match = &PreparedI16GluMatch,
            .rewrite = &Fused<FusedKind::kPreparedI16ProductGlu>,
            .round = 3},
    Pattern{.name = "shared_fp8_inputs",
            .result = ir::Fused(FusedKind::kPreparedFp8Product),
            .anchors = kProductAnchors,
            .match = &SharedRowsMatch<kSharedFp8>,
            .own_checks = true,
            .rewrite = &SharedRowsRewrite<kSharedFp8>,
            .round = 2},
    Pattern{.name = "shared_fp4_inputs",
            .result = ir::Fused(FusedKind::kPreparedFp4Product),
            .anchors = kProductAnchors,
            .match = &SharedRowsMatch<kSharedFp4>,
            .own_checks = true,
            .rewrite = &SharedRowsRewrite<kSharedFp4>,
            .round = 2},
    Pattern{.name = "shared_q8_inputs",
            .result = ir::Fused(FusedKind::kPreparedQ8Product),
            .anchors = kProductAnchors,
            .match = &SharedRowsMatch<kSharedQ8>,
            .own_checks = true,
            .rewrite = &SharedRowsRewrite<kSharedQ8>,
            .round = 2},
    Pattern{.name = "affine_sibling_products",
            .result = ir::Fused(FusedKind::kPreparedProducts),
            .anchors = kProductAnchors,
            .match = &AffineSiblingProductsMatch,
            .own_checks = true,
            .rewrite = &AffineSiblingProductsRewrite,
            .round = 2},
    Pattern{.name = "bf16_sibling_products",
            .result = ir::Fused(FusedKind::kBf16SiblingProducts),
            .anchors = kProductAnchors,
            .match = &Bf16SiblingProductsMatch,
            .own_checks = true,
            .rewrite = &Bf16SiblingProductsRewrite,
            .round = 2},
    Pattern{.name = "mxfp8_sibling_products",
            .result = ir::Fused(FusedKind::kMxfp8SiblingProducts),
            .anchors = kProductAnchors,
            .match = &Mxfp8SiblingProductsMatch,
            .own_checks = true,
            .rewrite = &Mxfp8SiblingProductsRewrite,
            .round = 2},
    Pattern{.name = "bf16_stacked_siblings",
            .result = ir::Primitive(Op::kMatMul),
            .anchors = kProductAnchors,
            .match = &Bf16StackedSiblingsMatch,
            .own_checks = true,
            .rewrite = &Bf16StackedSiblingsRewrite,
            .round = 4},
    Pattern{.name = "rms_norm_prepare_fp8",
            .result = ir::Fused(FusedKind::kRmsNormPrepareFp8),
            .anchors = kFusedAnchors,
            .match = &RmsNormPrepareMatch<kNormPrepFp8>,
            .own_checks = true,
            .rewrite = &RmsNormPrepareRewrite<kNormPrepFp8>,
            .round = 3},
    Pattern{.name = "rms_norm_prepare_fp4",
            .result = ir::Fused(FusedKind::kRmsNormPrepareFp4),
            .anchors = kFusedAnchors,
            .match = &RmsNormPrepareMatch<kNormPrepFp4>,
            .own_checks = true,
            .rewrite = &RmsNormPrepareRewrite<kNormPrepFp4>,
            .round = 3},
    Pattern{.name = "bf16_glu_inputs",
            .result = ir::Fused(FusedKind::kGluMatMul),
            .anchors = kFusedAnchors,
            .match = &Bf16GluInputsMatch,
            .own_checks = true,
            .rewrite = &Bf16GluInputsRewrite,
            .numerical_change = NumericalChange::kBf16ProductInputAndResult,
            .round = 3},
    Pattern{.name = "bf16_dense_glu",
            .result = ir::Primitive(Op::kGlu),
            .anchors = kGluAnchors,
            .match = &Bf16DenseGluMatch,
            .own_checks = true,
            .rewrite = &Bf16DenseGluRewrite,
            .numerical_change = NumericalChange::kBf16ProductInputAndResult,
            .round = 3},
    Pattern{.name = "bf16_fp8_rows",
            .result = ir::Fused(FusedKind::kPreparedFp8Product),
            .anchors = kProductAndFusedAnchors,
            .match = &Bf16Fp8RowsMatch,
            .own_checks = true,
            .rewrite = &Bf16Fp8RowsRewrite,
            .numerical_change = NumericalChange::kBf16ProductInputAndResult,
            .round = 3},
    Pattern{.name = "block32_i16_product",
            .result = ir::Primitive(Op::kMatMul),
            .anchors = kProductAnchors,
            .match = &I16ProductMatch,
            .own_checks = true,
            .rewrite = &I16ProductRewrite,
            .numerical_change = NumericalChange::kBlock32I16ProductInput,
            .round = 1},
    Pattern{.name = "tf32_product",
            .result = ir::Primitive(Op::kMatMul),
            .anchors = kProductAnchors,
            .match = &Tf32ProductMatch,
            .own_checks = true,
            .rewrite = &Tf32ProductRewrite,
            .numerical_change = NumericalChange::kTf32ProductInput,
            .round = 1},
    Pattern{.name = "bf16_vector_product",
            .result = ir::Primitive(Op::kMatMul),
            .anchors = kProductAnchors,
            .match = &Bf16VectorProductMatch,
            .own_checks = true,
            .rewrite = &Bf16VectorProductRewrite,
            .numerical_change = NumericalChange::kBf16VectorProductInput,
            .round = 1},
    Pattern{.name = "bf16_vector_glu",
            .result = ir::Fused(FusedKind::kMatMulGlu),
            .anchors = kProductAndFusedAnchors,
            .match = &Bf16VectorGluMatch,
            .own_checks = true,
            .rewrite = &Bf16VectorGluRewrite,
            .numerical_change = NumericalChange::kBf16VectorProductInput,
            .round = 1},
    Pattern{.name = "f16_attention_operands",
            .result = ir::Primitive(Op::kAttention),
            .anchors = kAttentionAnchors,
            .match = &F16AttentionOperandsMatch,
            .own_checks = true,
            .rewrite = &F16AttentionOperandsRewrite,
            .numerical_change = NumericalChange::kF16AttentionOperands,
            .round = 1},
    Pattern{.name = "tf32_attention",
            .result = ir::Primitive(Op::kAttention),
            .anchors = kAttentionAnchors,
            .match = &Tf32AttentionMatch,
            .own_checks = true,
            .rewrite = &Tf32AttentionRewrite,
            .numerical_change = NumericalChange::kTf32Attention,
            .round = 1},
    Pattern{.name = "cancel_qkv_concat",
            .result = ir::Primitive(Op::kAttention),
            .anchors = kAttentionAnchors,
            .match = &CancelQkvConcatMatch,
            .own_checks = true,
            .rewrite = &CancelQkvConcatRewrite,
            .round = 0},
    Pattern{.name = "f16_attention_intermediates",
            .result = ir::Primitive(Op::kAttention),
            .anchors = kAttentionAnchors,
            .match = &F16AttentionIntermediatesMatch,
            .own_checks = true,
            .rewrite = &F16AttentionOperandsRewrite,
            .numerical_change = NumericalChange::kF16AttentionIntermediates,
            .round = 2},
    Pattern{.name = "gelu_tanh_approx",
            .result = ir::Primitive(Op::kUnary),
            .anchors = kUnaryAnchors,
            .match = &GeluTanhApproxMatch,
            .own_checks = true,
            .rewrite = &GeluTanhApproxRewrite,
            .numerical_change = NumericalChange::kGeluTanhApprox,
            .round = 0},
    Pattern{.name = "cancel_transpose",
            .result = ir::Primitive(Op::kCont),
            .anchors = kContAnchors,
            .match = &CancelTransposeMatch,
            .own_checks = true,
            .rewrite = &CancelTransposeRewrite,
            .round = 1},
    Pattern{.name = "bf16_branch",
            .version = 2,
            .result = ir::Primitive(Op::kMatMul),
            .anchors = kProductAnchors,
            .match = &Bf16BranchMatch,
            .own_checks = true,
            .rewrite = &Bf16BranchRewrite,
            .numerical_change = NumericalChange::kBf16ProductInputAndResult,
            .round = 1},
    Pattern{.name = "bf16_inputs",
            .version = 2,
            .result = ir::Primitive(Op::kConvert),
            .anchors = kQuantProductAnchors,
            .match = &fusions::Bf16InputsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "bf16_rows",
            .result = ir::Primitive(Op::kMatMul),
            .anchors = kProductAnchors,
            .match = &fusions::Bf16RowsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .numerical_change = NumericalChange::kBf16ProductInputAndResult,
            .round = 2},
    Pattern{.name = "glu_bf16_out",
            .result = ir::Primitive(Op::kGlu),
            .anchors = kFusedAndGluAnchors,
            .match = &GluBf16OutMatch,
            .own_checks = true,
            .rewrite = &GluBf16OutRewrite,
            .round = 2},
    Pattern{.name = "glu_f16_out",
            .result = ir::Primitive(Op::kGlu),
            .anchors = kGluAnchors,
            .match = &GluF16OutMatch,
            .own_checks = true,
            .rewrite = &GluBf16OutRewrite,
            .round = 2},
    Pattern{.name = "norm_gate_f16_out",
            .result = ir::Fused(FusedKind::kNormGate),
            .anchors = kFusedAnchors,
            .match = &NormGateF16OutMatch,
            .own_checks = true,
            .rewrite = &NormGateF16OutRewrite,
            .round = 2},
    Pattern{.name = "trellis_sibling_products",
            .result = ir::Fused(FusedKind::kPreparedProducts),
            .anchors = kProductAnchors,
            .match = &TrellisSiblingProductsMatch,
            .own_checks = true,
            .rewrite = &TrellisSiblingProductsRewrite,
            .round = 4},
    Pattern{.name = "trellis_mxfp8_sibling_products",
            .result = ir::Fused(FusedKind::kPreparedProducts),
            .anchors = kProductAnchors,
            .match = &TrellisMxfp8SiblingProductsMatch,
            .own_checks = true,
            .rewrite = &TrellisMxfp8SiblingProductsRewrite,
            .round = 4},
    Pattern{.name = "trellis_mxfp8_glu_product",
            .result = ir::Fused(FusedKind::kGluMatMul),
            .anchors = kProductAnchors,
            .match = &TrellisMxfp8GluProductMatch,
            .rewrite = &Fused<FusedKind::kGluMatMul>,
            .round = 4},
    Pattern{.name = "f16_trellis_glu",
            .result = ir::Primitive(Op::kGlu),
            .anchors = kGluAnchors,
            .match = &F16TrellisGluMatch,
            .own_checks = true,
            .rewrite = &F16TrellisGluRewrite,
            .numerical_change = NumericalChange::kF16ProductResult,
            .round = 3},
    Pattern{.name = "grouped_down_combine",
            .result = ir::Fused(FusedKind::kMatMulIdCombine),
            .anchors = kFusedAndReduceAnchors,
            .match = &fusions::GroupedDownCombineMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "bf16_moe_down",
            .result = ir::Fused(FusedKind::kMoeCombine),
            .anchors = kFusedAnchors,
            .match = &fusions::Bf16MoeDownMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .numerical_change = NumericalChange::kBf16ProductInputAndResult,
            .round = 1},
    Pattern{.name = "bf16_moe_act_out",
            .result = ir::Primitive(Op::kMatMulId),
            .anchors = kFusedAndGluAnchors,
            .match = &fusions::Bf16MoeActOutMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 2},
    Pattern{.name = "grouped_vecq",
            .result = ir::Fused(FusedKind::kGroupedMatMul),
            .anchors = kGroupedProductAnchors,
            .match = &fusions::GroupedVecQMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "vecq_inputs",
            .version = 3,
            .result = ir::Primitive(Op::kPrepare),
            .anchors = kQuantProductAnchors,
            .match = &fusions::VecQInputsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite,
            .round = 1},
    Pattern{.name = "spatial_channel_norm",
            .result = ir::Fused(FusedKind::kSpatialChannelNorm),
            .anchors = kL2NormAnchors,
            .match = &SpatialChannelNormMatch,
            .rewrite = &Fused<FusedKind::kSpatialChannelNorm>},
    Pattern{.name = "rms_norm_mul_rope",
            .result = ir::Fused(FusedKind::kRmsNormMulRope),
            .anchors = kNormAnchors,
            .match = &NormMulRopeMatch,
            .rewrite = &Fused<FusedKind::kRmsNormMulRope>},
    Pattern{.name = "rms_norm_mul_rope_sections",
            .result = ir::Fused(FusedKind::kRmsNormMulRopeSections),
            .anchors = kNormAnchors,
            .match = &NormRopeSectionsMatch,
            .own_checks = true,
            .rewrite = &Fused<FusedKind::kRmsNormMulRopeSections>},
    Pattern{.name = "rms_norm_mul_add",
            .result = ir::Fused(FusedKind::kRmsNormMulAdd),
            .anchors = kNormAnchors,
            .match = &NormMulAddMatch,
            .rewrite = &Fused<FusedKind::kRmsNormMulAdd>},
    // Before bf16_glu, which reads a BF16 modulation as it is.
    Pattern{.name = "split_modulate",
            .result = ir::Fused(FusedKind::kLayerNormModulateSplit),
            .anchors = kMulAnchors,
            .match = &SplitModulateMatch,
            .own_checks = true,
            .rewrite = &SplitModulateRewrite},
    Pattern{.name = "split_gated_residual",
            .result = ir::Fused(FusedKind::kGatedResidualSplit),
            .anchors = kAddAnchors,
            .match = &SplitGatedResidualMatch,
            .own_checks = true,
            .rewrite = &Fused<FusedKind::kGatedResidualSplit>},
    Pattern{.name = "bf16_glu",
            .result = ir::Primitive(Op::kGlu),
            .anchors = kGluAnchors,
            .match = &Bf16GluMatch,
            .own_checks = true,
            .rewrite = &Bf16GluRewrite,
            .numerical_change = NumericalChange::kBf16SwiGluIntermediates},
    Pattern{.name = "float_mul_mat_glu",
            .result = ir::Fused(FusedKind::kMatMulGlu),
            .anchors = kProductAnchors,
            .match = &FloatMulMatGluMatch,
            .rewrite = &Fused<FusedKind::kMatMulGlu>},
    Pattern{.name = "float_mul_mat_add",
            .result = ir::Fused(FusedKind::kMatMulAdd),
            .anchors = kProductAnchors,
            .match = &FloatMulMatAddMatch,
            .rewrite = &Fused<FusedKind::kMatMulAdd>},
    Pattern{.name = "mul_mat_glu",
            .version = 2,
            .result = ir::Fused(FusedKind::kMatMulGlu),
            .anchors = kProductAnchors,
            .match = &MulMatGluMatch,
            .rewrite = &Fused<FusedKind::kMatMulGlu>},
    // After mul_mat_glu, which takes a GLU's gate and up products first;
    // glu_product before product_add, so a GLU's product keeps its add.
    Pattern{.name = "glu_product",
            .result = ir::Fused(FusedKind::kGluMatMul),
            .anchors = kProductAnchors,
            .match = &GluProductMatch,
            .rewrite = &Fused<FusedKind::kGluMatMul>},
    Pattern{.name = "product_add",
            .result = ir::Fused(FusedKind::kMatMulAdd),
            .anchors = kProductAnchors,
            .match = &ProductAddMatch,
            .rewrite = &Fused<FusedKind::kMatMulAdd>},
    Pattern{.name = "product_bias",
            .result = ir::Fused(FusedKind::kMatMulAdd),
            .anchors = kProductAnchors,
            .match = &ProductBiasMatch,
            .rewrite = &Fused<FusedKind::kMatMulAdd>},
    // Round 1: prepared MXFP8 products produced by round 0's mxfp8_inputs
    // fused with their trailing same-shape residual add into CUTLASS's
    // ElementC = float epilogue.
    Pattern{.name = "prepared_product_add",
            .result = ir::Fused(FusedKind::kMatMulAdd),
            .anchors = kProductAnchors,
            .match = &ProductAddMatch,
            .rewrite = &Fused<FusedKind::kMatMulAdd>,
            .round = 1},
    Pattern{.name = "rope_store",
            .result = ir::Fused(FusedKind::kRopeStore),
            .anchors = kRopeAnchors,
            .match = &RopeStoreMatch,
            .rewrite = &Fused<FusedKind::kRopeStore>},
    Pattern{.name = "rms_norm_mul",
            .result = ir::Fused(FusedKind::kRmsNormMul),
            .anchors = kNormAnchors,
            .match = &NormMulMatch,
            .rewrite = &Fused<FusedKind::kRmsNormMul>},
    Pattern{.name = "owner_attention",
            .result = ir::Fused(FusedKind::kOwnerAttention),
            .anchors = kAttentionAnchors,
            .match = &OwnerAttentionMatch,
            .own_checks = true,
            .rewrite = &OwnerRewrite},
    Pattern{.name = "trellis_products",
            .version = 3,
            .result = ir::Primitive(Op::kConvert),
            .anchors = kProductAnchors,
            .match = &fusions::TrellisProductsMatch,
            .own_checks = true,
            .rewrite = &fusions::Rewrite},
    Pattern{.name = "paired_glu_products",
            .result = ir::Fused(FusedKind::kPreparedProducts),
            .anchors = kProductAnchors,
            .match = &PairedGluProductsMatch,
            .rewrite = &PairedProductsRewrite,
            .round = 1},
    Pattern{.name = "prepared_inputs",
            .version = 2,
            .result = ir::Primitive(Op::kPrepare),
            .anchors = kProductAnchors,
            .match = &PreparedInputsMatch,
            .rewrite = &PreparedRewrite},
    Pattern{.name = "grouped_stores",
            .kind = PatternKind::kBatch,
            .result = ir::Fused(FusedKind::kGroupedStores),
            .anchors = kStoreAnchors,
            .match = &GroupedStoresMatch},
    Pattern{.name = "biased_route", .kind = PatternKind::kOption},
    Pattern{.name = "hash_route", .kind = PatternKind::kOption},
    Pattern{.name = "route_reduce", .kind = PatternKind::kComposite, .composites = kRouteReduce},
    Pattern{
        .name = "owner_bounded_roots", .kind = PatternKind::kOption, .parent = "owner_attention"},
    Pattern{
        .name = "owner_padded_reads", .kind = PatternKind::kOption, .parent = "owner_attention"},
    Pattern{
        .name = "owner_chained_masks", .kind = PatternKind::kOption, .parent = "owner_attention"},
    // Two owners' joined prompt chunks take each owner's own attention, not
    // owner_attention's prompt form (slice J2, Gemma 4). Opt-in.
    Pattern{.name = "owner_solo_prompts",
            .kind = PatternKind::kOption,
            .parent = "owner_attention",
            .opt_in = true},
    Pattern{.name = "narrow_final", .kind = PatternKind::kOption},
    Pattern{.name = "rounded_indexer", .kind = PatternKind::kOption, .opt_in = true},
    // attention.mla's expanded multi-head prompt form where its measured
    // crossover table picks it (components/step.h MlaPrefill); disabled, the
    // absorbed form everywhere. Its opt-in child takes the expanded form on
    // every eligible prompt segment (a diagnostic for measuring the table).
    Pattern{.name = "mla_expanded_prefill", .kind = PatternKind::kOption},
    Pattern{.name = "mla_expanded_always",
            .kind = PatternKind::kOption,
            .parent = "mla_expanded_prefill",
            .opt_in = true},
    // A step of several one-row owners retains scalar product arithmetic
    // (each owner's row what it is alone: today's Qwen3.8 waves;
    // StepPlan::owner_row_invariant). Opt-in.
    Pattern{.name = "owner_row_invariant", .kind = PatternKind::kOption, .opt_in = true},
    // The step's builder removes its layout round trips (ir/layout.h,
    // components/spatial.h sink_layouts), subject to layout capability checks.
    Pattern{.name = "layout_sinking", .kind = PatternKind::kOption},
    // split_gated_residual_modulate records a residual's sum in BF16 where
    // only later residuals read it and its numerical change is qualified.
    Pattern{.name = "bf16_residual", .kind = PatternKind::kOption},
};

bool Anchored(const Pattern& p, Op op) { return std::ranges::contains(p.anchors, op); }

}  // namespace

// ------------------------------------------------------------ the context

MatchContext::MatchContext(const ir::Graph& graph, const SelectionView& view,
                           const StepShape* shape, StateSpans state_spans)
    : graph_(graph),
      view_(view),
      shape_(shape),
      state_spans_(std::move(state_spans)),
      readers_(graph.tensor_count()),
      external_(graph.tensor_count(), false),
      kept_(graph.tensor_count(), false),
      taken_(graph.nodes().size(), false) {
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i) {
    for (const TensorId s : graph.nodes()[i].sources()) {
      if (s.valid()) {
        readers_.at(s.v).push_back(NodeId{i});
      }
    }
  }
  for (const auto list : {graph.outputs(), graph.keep()}) {
    for (const TensorId t : list) {
      external_.at(t.v) = true;
      external_.at(graph.root(t).v) = true;
      kept_.at(t.v) = true;
    }
  }
}

std::span<const NodeId> MatchContext::readers(TensorId t) const { return readers_.at(t.v); }

bool MatchContext::external(TensorId t) const {
  return external_.at(t.v) || external_.at(graph_.root(t).v);
}

bool MatchContext::kept(TensorId t) const { return kept_.at(t.v); }

void MatchContext::Take(std::span<const NodeId> nodes) {
  for (const NodeId n : nodes) {
    taken_.at(n.v) = true;
  }
}

std::optional<NodeId> MatchContext::OnlyReader(TensorId t) const {
  const auto& r = readers_.at(t.v);
  if (r.size() != 1 || external(t)) {
    return std::nullopt;
  }
  return r.front();
}

ir::Outputs RewriteContext::Copy(const ir::Node& node) {
  ContextOf(*this, node);
  std::array<TensorId, ir::kMaxSources> sources{};
  for (std::size_t i = 0; i < node.nsrc; ++i) sources[i] = Map(node.src[i]);
  std::array<ir::TensorDesc, ir::kMaxOutputs> requested{};
  for (std::size_t i = 0; i < node.nout; ++i) requested[i] = original_.tensor(node.out[i]);
  if (node.key == ir::Primitive(Op::kView) && node.nsrc != 0 && sources[0].valid() &&
      !ir::SameViewSource(original_.tensor(node.src[0]), builder_.tensor(sources[0]))) {
    builder_.Refuse(ir::GraphError::kFormat,
                    "a view's source changed layout in a rewrite: the view would read other "
                    "elements");
    return {};
  }
  ir::ParamBytes params = node.params;
  if (view_ && node.key == Prim(Op::kMatMul) && node.nsrc == 2 && sources[1].valid() &&
      original_.tensor(node.src[1]).format.encoding == format::Encoding::kF32 &&
      builder_.tensor(sources[1]).format.encoding == format::Encoding::kBF16 &&
      view_->IncumbentArithmetic(original_, node) == ir::ProductArithmetic::kBf16F32) {
    auto product = node.Params<ir::ProductParams>();
    product.arithmetic = ir::ProductArithmetic::kBf16F32;
    params = ir::ToBytes(product);
  }
  const ir::Outputs outs = builder_.Emit(
      node.key, params, std::span(sources).first(node.nsrc), std::span(requested).first(node.nout),
      node.nout > 0 ? original_.name(node.out[0]) : std::string_view());
  for (std::size_t i = 0; i < node.nout && i < outs.n; ++i) {
    Set(node.out.at(i), outs[i]);
  }
  return outs;
}

// ------------------------------------------------------------- the table

std::span<const Pattern> Patterns() { return kPatterns; }

const Pattern* FindPattern(std::string_view name) {
  const auto* const at = std::ranges::find(kPatterns, name, &Pattern::name);
  return at == kPatterns.end() ? nullptr : &*at;
}

bool CompositeImplemented(const Policy& policy, ir::OpKey key) {
  return std::ranges::none_of(kPatterns, [&](const Pattern& p) {
    return p.kind == PatternKind::kComposite && std::ranges::contains(p.composites, key) &&
           Disabled(policy, p.name);
  });
}

base::Sha256Digest PatternsDigest(const Policy& policy) {
  base::Sha256 hash;
  hash.Update(std::string_view("llmp.planner.patterns.v3;qualified-automatic-recipes\n"));
  for (const Pattern& p : kPatterns) {
    if (!Disabled(policy, p.name)) {
      hash.Update(std::format("{} {}\n", p.name, p.version));
    }
  }
  return hash.Finish();
}

std::optional<Match> BatchAt(const Pattern& pattern, const MatchContext& context, NodeId anchor) {
  if (pattern.kind != PatternKind::kBatch || Disabled(context.view().policy(), pattern.name) ||
      !Anchored(pattern, context.node(anchor).key.op) ||
      context.node(anchor).key.fused != FusedKind::kNone) {
    return std::nullopt;
  }
  return pattern.match(context, anchor);
}

namespace {

// A pattern's match at an anchor that a round leaves out.
struct Excluded {
  const Pattern* pattern = nullptr;
  NodeId anchor{};
  bool operator==(const Excluded&) const = default;
};

// One round of the table's rewrite patterns over `graph`, but the
// `excluded` matches. When a rewrite (or a copy reading what a rewrite
// made) fails, `failed` receives that match.
std::expected<Rewritten, ir::VerifyError> ApplyRound(
    const ir::Graph& graph, const SelectionView& view, const StepShape* shape,
    const StateSpans& state_spans, std::uint8_t round, std::span<const NodeId> preserve,
    std::span<const Pattern> table, std::span<const Excluded> excluded,
    std::optional<Excluded>& failed, bool discarded_unless_changed) {
  struct Found {
    const Pattern* pattern = nullptr;
    NodeId anchor{};
    Match match;
    std::vector<NumericalProof> numerical;
  };
  MatchContext context(graph, view, shape, state_spans);
  std::vector<Found> found;
  std::vector<MissingNumericalQualification> missing_numerical;
  const auto missing = [&](NumericalChange change, const ir::Node& node) {
    std::uint32_t arch = 0;
    view.Inspect(graph, node, [&](const execution::CapabilityQuery& query) { arch = query.arch; });
    const MissingNumericalQualification record{
        .change = change, .device_arch = arch, .component = node.component, .anchor = node.key};
    if (!std::ranges::contains(missing_numerical, record)) missing_numerical.push_back(record);
  };
  // Each operation's nodes, in node order: a pattern visits only the nodes
  // its anchors name (XM3b), in the same order as a scan of every node.
  std::vector<std::vector<std::uint32_t>> by_op(ir::kOpCount);
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i) {
    const auto op = static_cast<std::size_t>(graph.node(NodeId{i}).key.op);
    if (op < by_op.size()) by_op[op].push_back(i);
  }
  std::vector<std::uint32_t> anchored;
  // The table's order is priority: each pattern over the whole graph, in
  // node order, before the next.
  for (const Pattern& p : table) {
    if (p.kind != PatternKind::kRewrite || p.round != round || Disabled(view.policy(), p.name)) {
      continue;
    }
    anchored.clear();
    for (const ir::Op op : p.anchors) {
      const auto at = static_cast<std::size_t>(op);
      if (at < by_op.size()) anchored.insert(anchored.end(), by_op[at].begin(), by_op[at].end());
    }
    if (p.anchors.size() > 1) {
      std::ranges::sort(anchored);
      const auto [first, last] = std::ranges::unique(anchored);
      anchored.erase(first, last);
    }
    for (const std::uint32_t i : anchored) {
      const NodeId id{i};
      const ir::Node& node = graph.node(id);
      // Round 0 anchors at primitives; a later round at another's results
      // too.
      if (context.taken(id) || (round == 0 && node.key.fused != FusedKind::kNone) ||
          !Anchored(p, node.key.op) || std::ranges::contains(excluded, Excluded{&p, id})) {
        continue;
      }
      auto m = p.match(context, id);
      if (!m ||
          std::ranges::any_of(m->nodes,
                              [&](NodeId n) { return std::ranges::contains(preserve, n); }) ||
          (!p.own_checks &&
           ((p.result.op == Op::kFused && !ElidesF32(context, *m)) || !KeepsOrder(context, *m)))) {
        continue;
      }
      const auto change = m->numerical_change ? m->numerical_change : p.numerical_change;
      std::vector<NumericalProof> numerical;
      if (change) {
        for (const auto site : m->unqualified_sites) missing(*change, graph.node(site));
        const std::array anchor_site{id};
        const std::span<const NodeId> sites = m->numerical_sites.empty()
                                                  ? std::span<const NodeId>(anchor_site)
                                                  : std::span<const NodeId>(m->numerical_sites);
        bool authorized = true;
        for (const auto site : sites) {
          const auto& recipient = graph.node(site);
          for (std::uint8_t operand = 0; operand < SelectionView::NumericalOperands(recipient);
               ++operand) {
            const auto grant = view.Qualification(*change, graph, recipient, operand);
            if (!grant) {
              missing(*change, recipient);
              if (!std::ranges::contains(view.policy().numerical_candidates, *change)) {
                authorized = false;
                continue;
              }
            }
            std::array<const ir::TensorDesc*, ir::kMaxSources> sources{};
            std::array<const ir::TensorDesc*, ir::kMaxOutputs> outputs{};
            for (std::size_t j = 0; j < recipient.nsrc; ++j)
              if (recipient.src[j].valid()) sources[j] = &graph.tensor(recipient.src[j]);
            for (std::size_t j = 0; j < recipient.nout; ++j)
              outputs[j] = &graph.tensor(recipient.out[j]);
            auto actual = ShapeOfNode(recipient.key, std::span(sources).first(recipient.nsrc),
                                      std::span(outputs).first(recipient.nout));
            if (SelectionView::NumericalOperands(recipient) == 2) {
              const auto& weight = graph.tensor(recipient.source(operand));
              actual.k = weight.ne(0);
              actual.n = weight.ne(1);
            }
            NumericalProof proof{.site = site,
                                 .weight_operand = operand,
                                 .actual = actual,
                                 .candidate = !grant.has_value()};
            const bool product = recipient.key == ir::Primitive(Op::kMatMul) ||
                                 recipient.key == ir::Primitive(Op::kMatMulId) ||
                                 recipient.key == ir::Fused(FusedKind::kPreparedFp4Product) ||
                                 recipient.key == ir::Fused(FusedKind::kPreparedFp8Product) ||
                                 recipient.key == ir::Fused(FusedKind::kMatMulAdd) ||
                                 SelectionView::NumericalOperands(recipient) == 2;
            proof.observed.active_stage = view.policy().active_stage;
            if (product) {
              if (const auto weight =
                      SelectionView::ResolveWeightOperand(graph, recipient, operand)) {
                proof.observed.weight = weight->reference;
                const auto& leaf = graph.tensor(weight->leaf);
                const auto& actual_weight = graph.tensor(recipient.source(operand));
                const std::size_t input_at =
                    SelectionView::NumericalOperands(recipient) == 2 ? 2U : 1U;
                const auto& input = graph.tensor(recipient.source(input_at));
                proof.observed.operand_format = actual_weight.format;
                proof.observed.operand_strides = actual_weight.nb;
                proof.observed.leaf_format = leaf.format;
                proof.observed.leaf_strides = leaf.nb;
                proof.observed.input_format = input.format;
                proof.observed.input_strides = input.nb;
              }
            }
            if (grant) {
              proof.qualification = *grant;
              proof.grouped_projection = recipient.key == ir::Primitive(Op::kMatMul) &&
                                         operand == 0 &&
                                         fusions::GroupedProductOf(graph, site).has_value();
            } else {
              proof.qualification.change = *change;
              proof.qualification.stage = view.policy().active_stage;
              proof.qualification.component = recipient.component;
              proof.qualification.anchor =
                  SelectionView::NumericalOperands(recipient) == 2
                      ? ir::Primitive(recipient.key.fused == FusedKind::kMatMulGlu ? Op::kMatMul
                                                                                   : Op::kMatMulId)
                      : recipient.key;
            }
            numerical.push_back(proof);
          }
        }
        if (!authorized) continue;
      }
      if (m->unqualified_numerical) missing(*m->unqualified_numerical, node);
      context.Take(m->nodes);
      found.push_back(
          {.pattern = &p, .anchor = id, .match = std::move(*m), .numerical = std::move(numerical)});
    }
  }
  // A pass whose caller keeps only a change (ApplyPatternTable's final
  // round) and that matched nothing and recorded nothing rebuilds nothing:
  // the caller drops a result with nothing applied unread (XM3b). Not on a
  // retry after a dropped match: the caller then composes this result, maps
  // included.
  if (discarded_unless_changed && excluded.empty() && found.empty() && missing_numerical.empty()) {
    auto unchanged = graph.Clone();
    if (!unchanged) return std::unexpected(std::move(unchanged.error()));
    return Rewritten{.graph = std::move(*unchanged), .applied = {}, .from = {}, .tensors = {}};
  }
  // Recorded in node order (of each match's first node).
  std::ranges::sort(found, {}, [](const Found& f) { return f.match.nodes.front(); });
  std::vector<std::pair<std::size_t, std::size_t>> at(graph.nodes().size(),
                                                      {~std::size_t{0}, 0});  // match, index
  for (std::size_t f = 0; f < found.size(); ++f) {
    for (std::size_t k = 0; k < found[f].match.nodes.size(); ++k) {
      at.at(found[f].match.nodes[k].v) = {f, k};
    }
  }
  ir::Builder b;
  std::vector<TensorId> tensors(graph.tensor_count(), TensorId{});
  std::vector<Applied> applied(found.size());
  std::vector<NodeId> from;
  std::vector<std::vector<TensorId>> locals(found.size());
  RewriteContext rc(graph, b, tensors, &view);
  for (std::size_t f = 0; f < found.size(); ++f) {
    applied[f].pattern = found[f].pattern->name;
    applied[f].replaced = found[f].match.nodes;
    applied[f].numerical_proofs = std::move(found[f].numerical);
    if (!applied[f].numerical_proofs.empty()) {
      const auto& first = applied[f].numerical_proofs.front().qualification;
      applied[f].numerical_change = first.change;
      applied[f].numerical_evidence = first.evidence;
      applied[f].numerical_source = first.source;
      applied[f].numerical_semantic = first.semantic;
      applied[f].numerical_candidate =
          std::ranges::any_of(applied[f].numerical_proofs, &NumericalProof::candidate);
      applied[f].numerical_incumbent =
          std::ranges::all_of(applied[f].numerical_proofs, [](const auto& proof) {
            return !proof.candidate && proof.qualification.incumbent_recipe;
          });
    }
  }
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i) {
    const std::size_t before = b.node_count();
    const auto [f, k] = at[i];
    if (f == ~std::size_t{0}) {
      rc.Copy(graph.nodes()[i]);
    } else {
      rc.local() = std::move(locals[f]);
      found[f].pattern->rewrite(rc, found[f].match, k);
      locals[f] = std::move(rc.local());
    }
    if (!b.ok()) {
      ir::VerifyError e = *b.error();
      e.node = i;
      // The match that failed: this node's, or for a copied node the
      // match that made what it reads (a view over a changed layout).
      std::size_t blamed = f;
      for (const TensorId src : graph.nodes()[i].sources()) {
        if (blamed == ~std::size_t{0} && src.valid()) blamed = at[graph.producer(src).v].first;
      }
      if (blamed != ~std::size_t{0}) {
        failed = Excluded{found[blamed].pattern, found[blamed].anchor};
      }
      return std::unexpected(std::move(e));
    }
    if (f != ~std::size_t{0}) {
      for (std::size_t n = before; n < b.node_count(); ++n)
        applied[f].made.push_back(NodeId{static_cast<std::uint32_t>(n)});
    }
    from.resize(b.node_count(), NodeId{i});
  }
  for (const TensorId o : graph.outputs()) {
    b.Output(rc.Map(o));
  }
  for (const TensorId k : graph.keep()) {
    b.Keep(rc.Map(k));
  }
  auto g = std::move(b).Finish();
  if (!g) {
    return std::unexpected(std::move(g.error()));
  }
  return Rewritten{.graph = std::move(*g),
                   .applied = std::move(applied),
                   .from = std::move(from),
                   .tensors = std::move(tensors),
                   .missing_numerical = std::move(missing_numerical)};
}

Rewritten ComposeRewritten(Rewritten earlier, Rewritten later) {
  auto* first = &earlier;
  auto* second = &later;
  const std::size_t first_node_count = first->graph.nodes().size();
  // The maps composed: the primitive graph's tensors and nodes through
  // round 0's graph into round 1's; round 0's nodes it made, as round 1
  // copied them.
  Rewritten out{.graph = std::move(second->graph),
                .applied = {},
                .from = {},
                .tensors = {},
                .missing_numerical = std::move(first->missing_numerical),
                .dropped = std::move(first->dropped)};
  // Round 1's anchors as the primitive nodes they stood for.
  out.dropped.reserve(out.dropped.size() + second->dropped.size());
  for (auto& d : second->dropped) {
    d.anchor = first->from.at(d.anchor.v);
    out.dropped.push_back(std::move(d));
  }
  out.missing_numerical.reserve(out.missing_numerical.size() + second->missing_numerical.size());
  for (const auto& missing : second->missing_numerical)
    if (!std::ranges::contains(out.missing_numerical, missing))
      out.missing_numerical.push_back(missing);
  out.tensors.assign(first->tensors.size(), TensorId{});
  for (std::size_t t = 0; t < first->tensors.size(); ++t) {
    const TensorId mid = first->tensors[t];
    out.tensors[t] = mid.valid() ? second->tensors.at(mid.v) : TensorId{};
  }
  out.from.resize(second->from.size());
  for (std::size_t i = 0; i < second->from.size(); ++i) {
    out.from[i] = first->from.at(second->from[i].v);
  }
  // A round-0 node round 1 did not rewrite is one node of round 1's graph.
  std::vector<bool> rewritten(first_node_count, false);
  for (const Applied& a : second->applied) {
    for (const NodeId r : a.replaced) rewritten.at(r.v) = true;
  }
  out.applied.reserve(first->applied.size() + second->applied.size());
  // Each round-0 node's makers, so each round-1 node is asked of its own
  // makers rather than of every applied rewrite (F16).
  std::vector<std::vector<std::uint32_t>> makers(first_node_count);
  for (std::uint32_t k = 0; k < first->applied.size(); ++k)
    for (const NodeId m : first->applied[k].made) {
      if (m.v >= makers.size()) continue;  // no round-1 node stands for it
      auto& list = makers[m.v];
      if (list.empty() || list.back() != k) list.push_back(k);
    }
  std::vector<std::vector<NodeId>> made(first->applied.size());
  for (std::uint32_t j = 0; j < second->from.size(); ++j) {
    const NodeId mid = second->from[j];
    if (rewritten.at(mid.v)) continue;
    for (const std::uint32_t k : makers.at(mid.v)) made[k].push_back(NodeId{j});
  }
  for (std::uint32_t k = 0; k < first->applied.size(); ++k) {
    Applied& a = first->applied[k];
    a.made = std::move(made[k]);
    out.applied.push_back(std::move(a));
  }
  // Round 1's: its replaced nodes as the primitive nodes they stood for.
  for (Applied& a : second->applied) {
    for (NodeId& r : a.replaced) r = first->from.at(r.v);
    for (auto& proof : a.numerical_proofs) proof.site = first->from.at(proof.site.v);
    out.applied.push_back(std::move(a));
  }
  return out;
}

// ApplyRound until no rewrite fails: each failed match is dropped and the
// round applied again without it (finitely often: each retry excludes
// another of the round's matches). An error no match made is returned.
std::expected<Rewritten, ir::VerifyError> ApplyRoundDropping(
    const ir::Graph& graph, const SelectionView& view, const StepShape* shape,
    const StateSpans& state_spans, std::uint8_t round, std::span<const NodeId> preserve,
    std::span<const Pattern> table, bool discarded_unless_changed = false) {
  std::vector<Excluded> excluded;
  std::vector<DroppedRewrite> dropped;
  for (;;) {
    std::optional<Excluded> failed;
    auto r = ApplyRound(graph, view, shape, state_spans, round, preserve, table, excluded, failed,
                        discarded_unless_changed);
    if (r) {
      r->dropped = std::move(dropped);
      return r;
    }
    if (!failed || std::ranges::contains(excluded, *failed)) return r;
    excluded.push_back(*failed);
    dropped.push_back({.pattern = failed->pattern->name,
                       .anchor = failed->anchor,
                       .detail = std::move(r.error().detail)});
  }
}

}  // namespace

std::expected<Rewritten, ir::VerifyError> ApplyPatterns(const ir::Graph& graph,
                                                        const SelectionView& view,
                                                        const StepShape* shape,
                                                        const StateSpans& state_spans,
                                                        std::span<const NodeId> preserve) {
  return ApplyPatternTable(kPatterns, graph, view, shape, state_spans, preserve);
}

std::expected<Rewritten, ir::VerifyError> ApplyPatternTable(
    std::span<const Pattern> table, const ir::Graph& graph, const SelectionView& view,
    const StepShape* shape, const StateSpans& state_spans, std::span<const NodeId> preserve) {
  auto current = ApplyRoundDropping(graph, view, shape, state_spans, 0, preserve, table);
  if (!current) return current;
  // Round 2 consumes explicit arithmetic sealed and qualified by round 1;
  // round 3 fuses rms_norm_mul into round 2's prepare_fp8_rows;
  // round 4 stacks small BF16/F16 prefill siblings sharing round 3's norm output.
  for (std::uint8_t round = 1; round <= 4; ++round) {
    if (std::ranges::none_of(table, [&](const Pattern& p) {
          return p.kind == PatternKind::kRewrite && p.round == round &&
                 !Disabled(view.policy(), p.name);
        }))
      continue;
    SelectionView next_view = view;
    next_view.Forward(graph, current->graph, current->tensors);
    std::vector<NodeId> next_preserve;
    for (std::uint32_t i = 0; i < current->from.size(); ++i)
      if (std::ranges::contains(preserve, current->from[i])) next_preserve.push_back(NodeId{i});
    auto next = ApplyRoundDropping(current->graph, next_view, shape, state_spans, round,
                                   next_preserve, table, /*discarded_unless_changed=*/round >= 2);
    if (!next) return next;
    // Avoid changing the old graph/seals/provenance for a no-match final pass.
    if (round >= 2 && next->applied.empty() && next->missing_numerical.empty() &&
        next->dropped.empty())
      continue;
    current = ComposeRewritten(std::move(*current), std::move(*next));
  }
  return current;
}

}  // namespace llmp::planner
