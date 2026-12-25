// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The planner (planner/plan.h) on small graphs and a fake registry:
// - the policy's canonical text, its refusals and digests;
// - each rewrite pattern where it matches, and where it must not (an
//   intermediate read elsewhere or returned, no implementation for the
//   result, the policy's switch, another shape, a read it would move past
//   a store into the same bytes), the table's order where
//   patterns overlap, and the batch of cache stores;
// - selection: measured ranks per device class before the ladder, groups,
//   tuning data an implementation needs, row-invariant and capturable
//   requirements, the primitive fallback for a fused node and the refusal
//   of a node nothing computes; the same plan every time;
// - placement: lifetimes, the prepared input kept with its products, and
//   no two tensors live together in the same bytes;
// - lanes, and plan keys that follow what decides a plan and not a
//   segment's past.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "components/step.h"
#include "execution/fusion_ranks.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "ir/op_traits.h"
#include "planner/construction.h"
#include "planner/fusions.h"
#include "planner/lanes.h"
#include "planner/pattern.h"
#include "planner/placement.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "planner/step_shape.h"

namespace llmp::planner {
namespace {

namespace ex = llmp::execution;
using format::Encoding;
using format::Layout;
using ir::FusedKind;
using ir::Op;
using ir::TensorId;

// ------------------------------------------------------------ fixtures

constexpr std::array kQ8 = {Encoding::kQ8_0};
constexpr std::array kQ8_1 = {Encoding::kQ8_1};
constexpr std::array kF32 = {Encoding::kF32};
constexpr std::array kProductRules = {ex::OperandRule{.operand = 0, .encodings = kQ8},
                                      ex::OperandRule{.operand = 1, .encodings = kF32}};
constexpr std::array kPreparedRules = {ex::OperandRule{.operand = 0, .encodings = kQ8},
                                       ex::OperandRule{.operand = 1, .encodings = kQ8_1}};

bool Width64(const ex::CapabilityQuery& q) { return q.k == 64; }
ir::ProductArithmetic FixtureVectorArithmetic(const ex::CapabilityQuery& q) {
  return q.rows <= 8 ? ir::ProductArithmetic::kBlock32Q8SumF32
                     : ir::ProductArithmetic::kImplementation;
}

ex::Implementation Fake(std::string name, ex::Capability capability,
                        llmp::ir::OpKey operation = llmp::ir::Primitive(llmp::ir::Op::kAdd)) {
  return {.name = std::move(name),
          .operation = operation,
          .source = "fake",
          .revision = "r1",
          .build = "cpu",
          .variant = "test",
          .capability = capability};
}

ex::Capability Any(ir::OpKey key) { return ex::Capability{.op = key}; }

// Everything the tests' graphs use, primitive and fused.
std::vector<ex::Implementation> Everything() {
  const auto prim = [](Op op) { return Any(ir::Primitive(op)); };
  return {
      Fake("t.scale", prim(Op::kScale)),
      Fake("t.rms_norm", prim(Op::kRmsNorm)),
      Fake("t.mul", prim(Op::kMul)),
      Fake("t.add", prim(Op::kAdd)),
      Fake("t.rope", prim(Op::kRope)),
      Fake("t.glu", prim(Op::kGlu)),
      Fake("t.set_rows", prim(Op::kCacheStore)),
      Fake("t.q8_1", ex::Capability{.op = ir::Primitive(Op::kPrepare), .shape = {.max_rows = 8}}),
      Fake("t.mul_mat.vector", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                              .operands = kProductRules,
                                              .shape = {.max_rows = 8},
                                              .group = "t.mul_mat",
                                              .product_arithmetic = &FixtureVectorArithmetic}),
      Fake("t.mul_mat.tile", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                            .operands = kProductRules,
                                            .shape = {.min_rows = 9},
                                            .group = "t.mul_mat"}),
      Fake("t.mul_mat.prepared", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                .operands = kPreparedRules,
                                                .shape = {.max_rows = 8},
                                                .product_arithmetic = &FixtureVectorArithmetic}),
      Fake("t.rms_norm_mul", Any(ir::Fused(FusedKind::kRmsNormMul))),
      Fake("t.rms_norm_mul_rope",
           ex::Capability{.op = ir::Fused(FusedKind::kRmsNormMulRope), .accepts = &Width64}),
      Fake("t.rms_norm_mul_add", Any(ir::Fused(FusedKind::kRmsNormMulAdd))),
      Fake("t.mul_mat_glu",
           ex::Capability{.op = ir::Fused(FusedKind::kMatMulGlu), .shape = {.max_rows = 1}}),
      Fake("t.rope_store", Any(ir::Fused(FusedKind::kRopeStore))),
      Fake("t.set_rows.grouped",
           ex::Capability{.op = ir::Fused(FusedKind::kGroupedStores), .batch = 16}),
  };
}

ex::Registry Registry(std::vector<ex::Implementation> implementations = Everything()) {
  return std::move(ex::Registry::Create(std::move(implementations)).value());
}

// Everything but the named implementations.
ex::Registry Without(std::initializer_list<std::string_view> names) {
  std::vector<ex::Implementation> v;
  for (ex::Implementation& i : Everything()) {
    if (std::ranges::find(names, std::string_view(i.name)) == names.end()) {
      v.push_back(std::move(i));
    }
  }
  return Registry(std::move(v));
}

const DeviceFacts kDevice{.device_class = "test", .arch = 121};

format::TensorFormat F32(std::initializer_list<std::uint64_t> ne) {
  return ir::Dense(Encoding::kF32, ir::ShapeOf(ne));
}
format::TensorFormat Q8(std::uint64_t k, std::uint64_t n) {
  return {.encoding = Encoding::kQ8_0, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({k, n})};
}

ir::WeightRef W(std::uint16_t role, std::uint32_t layer = 0) {
  return {.stage = 0, .component = 1, .role = role, .layer = layer};
}

ir::Graph Finish(ir::Builder& b) {
  auto g = std::move(b).Finish();
  EXPECT_TRUE(g.has_value()) << (g ? "" : g.error().detail);
  return std::move(*g);
}

ir::Graph CloneOf(const ir::Graph& graph) {
  auto copy = graph.Clone();
  EXPECT_TRUE(copy.has_value()) << (copy ? "" : copy.error().detail);
  return std::move(*copy);
}

StepPlan PlanOf(ir::Graph g, const ex::Registry& registry, const Policy& policy = {},
                const PlanOptions& options = {}) {
  auto p = Plan(std::move(g), registry, kDevice, policy, options);
  EXPECT_TRUE(p.has_value()) << (p ? "" : p.error().detail);
  return std::move(*p);
}

StepPlan PlanOf(std::expected<ir::Graph, ir::VerifyError> g, const ex::Registry& registry,
                const Policy& policy = {}, const PlanOptions& options = {}) {
  EXPECT_TRUE(g.has_value()) << (g ? "" : g.error().detail);
  return PlanOf(std::move(*g), registry, policy, options);
}

// These synthetic numerical controls qualify their own exact graph sites;
// they are not historical checkpoint or production quality attestations.
Policy FixtureNumericalPolicy(const ir::Graph& graph, Policy policy,
                              std::span<const NumericalChange> changes) {
  const auto source = base::Sha256{}.Update("planner numerical control source").Finish();
  const auto semantic = graph.Digest();
  const auto evidence = base::Sha256{}.Update("independent synthetic numerical control").Finish();
  std::vector<NumericalQualification> entries;
  for (const auto& node : graph.nodes()) {
    if (node.key.op == ir::Op::kInput || node.key.op == ir::Op::kWeight ||
        node.key.op == ir::Op::kState)
      continue;
    std::vector<const ir::TensorDesc*> sources, outputs;
    for (const auto id : node.sources())
      sources.push_back(id.valid() ? &graph.tensor(id) : nullptr);
    for (const auto id : node.outputs()) outputs.push_back(&graph.tensor(id));
    const auto shape = ShapeOfNode(node.key, sources, outputs);
    for (const auto change : changes) {
      const auto add = [&](ir::OpKey anchor) {
        entries.push_back({.change = change,
                           .evidence = evidence,
                           .source = source,
                           .semantic = semantic,
                           .stage = 0,
                           .component = node.component,
                           .anchor = anchor,
                           .arch = kDevice.arch,
                           .min_rows = shape.rows,
                           .max_rows = shape.rows,
                           .max_k = shape.k,
                           .max_n = shape.n,
                           .exact_shape = true});
      };
      add(node.key);
      if (change == NumericalChange::kBf16ResidualCarry)
        add(ir::Fused(FusedKind::kLayerNormModulateSplit));
    }
  }
  auto bound = NumericalQualifications::Bind(entries, source, semantic);
  EXPECT_TRUE(bound) << (bound ? "" : bound.error());
  if (bound) policy.numerical = std::move(*bound);
  policy.active_stage = 0;
  return policy;
}
StepPlan NumericalPlanOf(ir::Graph graph, const ex::Registry& registry, const Policy& policy,
                         std::initializer_list<NumericalChange> changes) {
  const auto qualified = FixtureNumericalPolicy(graph, policy, changes);
  return PlanOf(std::move(graph), registry, qualified);
}

std::vector<std::string_view> Patterns(const StepPlan& p) {
  std::vector<std::string_view> out;
  for (const Applied& a : p.applied) out.push_back(a.pattern);
  return out;
}

std::vector<std::string> Names(const StepPlan& p, const ex::Registry& registry) {
  std::vector<std::string> out;
  for (const Selected& s : p.steps) out.push_back(registry.at(s.implementation).name);
  return out;
}

std::vector<ir::OpKey> Keys(const ir::Graph& g) {
  std::vector<ir::OpKey> out;
  for (const ir::Node& n : g.nodes()) {
    if (!LaunchesNothing(n.key)) out.push_back(n.key);
  }
  return out;
}

Policy Disabling(std::initializer_list<std::string> names) {
  Policy p{.disabled = names};
  Canonicalize(p);
  return p;
}

// ------------------------------------------------- the mutation harness (M4)
// A registered rewrite's positive control, broken in the ways every fusion
// must notice, by a generic edit of the graph. For each tensor a rewrite of
// the positive control elides, made by a node of the rewrite but its last:
//   - kObserved: the tensor is kept as well (another reader). A rewrite of
//     the mutated graph may replace its producer only by making it itself
//     (a fused kind's optional output): it never elides what is read;
//   - kNarrowed: the tensor, an F32 result, is recorded in F16. No fused
//     rewrite may elide it: one may end at its producer, never pass it
//     (the table's ElidesF32);
// and for the first node of each rewrite but its last that reads a root a
// store may target:
//   - kWritten: a store of one row into that root right after the node. No
//     rewrite may join the node with one past the store (the table's
//     KeepsOrder).
// The table applies kNarrowed's and kWritten's checks to the patterns that
// do not make their own (own_checks): those type and order their
// intermediates themselves (several emit at more than one place, and the
// BF16 ones take narrow intermediates by design), and are asserted for
// kObserved only. A mutation the graph cannot express (a view of a
// narrowed tensor, an output not recordable in F16) does not build and is
// skipped. Every mutated graph must also rewrite without error.
enum class Mutation : std::uint8_t { kObserved, kWritten, kNarrowed };

std::string_view MutationName(Mutation m) {
  switch (m) {
    case Mutation::kObserved:
      return "an observed intermediate";
    case Mutation::kWritten:
      return "an intervening write";
    case Mutation::kNarrowed:
      return "an F16 intermediate";
  }
  return "unknown";
}

// `pattern` alone over `graph`; each applied rewrite's nodes sorted.
std::optional<Rewritten> RewriteAlone(const Pattern& pattern, const ir::Graph& graph,
                                      const ex::Registry& registry, const Policy& policy,
                                      const StepShape* shape) {
  const SelectionView view(registry, kDevice, policy, false, false);
  auto result = ApplyPatternTable(std::span(&pattern, 1), graph, view, shape);
  EXPECT_TRUE(result) << (result ? "" : result.error().detail);
  if (!result) return std::nullopt;
  for (auto& applied : result->applied) std::ranges::sort(applied.replaced);
  return std::move(*result);
}

// `graph` copied node by node: with `keep` kept as well, `narrow` (an F32
// result) recorded in F16, and after node `store_after` a store of one row
// into `store_root`. None where the copy does not build.
std::optional<ir::Graph> MutatedCopy(const ir::Graph& graph, TensorId keep, TensorId narrow,
                                     std::optional<ir::NodeId> store_after, TensorId store_root) {
  ir::Builder b;
  std::vector<TensorId> map(graph.tensor_count());
  RewriteContext rc(graph, b, map);
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i) {
    const ir::Node& node = graph.node(ir::NodeId{i});
    if (narrow.valid() && graph.producer(narrow).v == i) {
      b.SetComponent(node.component);
      if (node.batch == ir::Batch::kPerOwner && node.nout > 0) {
        b.SetOwner(graph.tensor(node.out[0]).segment);
      } else {
        b.SetJoined();
      }
      std::array<TensorId, ir::kMaxSources> sources{};
      for (std::size_t k = 0; k < node.nsrc; ++k) sources[k] = rc.Map(node.src[k]);
      std::array<ir::TensorDesc, ir::kMaxOutputs> requested{};
      for (std::size_t k = 0; k < node.nout; ++k) {
        requested[k] = graph.tensor(node.out[k]);
        if (node.out[k] == narrow) requested[k].format.encoding = Encoding::kF16;
      }
      const ir::Outputs outs = b.Emit(node.key, node.params, std::span(sources).first(node.nsrc),
                                      std::span(requested).first(node.nout));
      for (std::size_t k = 0; k < node.nout && k < outs.n; ++k) rc.Set(node.out[k], outs[k]);
      if (b.ok() && b.tensor(rc.Map(narrow)).format.encoding != Encoding::kF16) return std::nullopt;
    } else {
      rc.Copy(node);
    }
    if (store_after && store_after->v == i) {
      const ir::TensorDesc root = graph.tensor(store_root);
      b.SetJoined();
      const TensorId rows = b.Input(F32({root.ne(0), 1, root.ne(2), root.ne(3)}));
      const TensorId idx = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
      (void)b.CacheStore(rc.Map(store_root), rows, idx);
    }
    if (!b.ok()) return std::nullopt;
  }
  for (const TensorId o : graph.outputs()) b.Output(rc.Map(o));
  for (const TensorId k : graph.keep()) b.Keep(rc.Map(k));
  if (keep.valid()) b.Keep(rc.Map(keep));
  auto g = std::move(b).Finish();
  if (!g) return std::nullopt;
  return std::move(*g);
}

// A store's target: a root of the step's that is neither a weight nor a
// plan constant, in a float encoding of one part.
bool StoreTarget(const ir::TensorDesc& root) {
  return root.role != ir::Role::kWeight && root.role != ir::Role::kConstant &&
         root.format.layout == Layout::kDense &&
         (root.format.encoding == Encoding::kF32 || root.format.encoding == Encoding::kF16 ||
          root.format.encoding == Encoding::kBF16);
}

// The patterns the harness does not mutate, each with its reason
// (PlannerPatternCoverageTest checks that every registered pattern is
// harnessed or here, never both).
struct MutationExempt {
  std::string_view pattern;
  std::string_view reason;
};
constexpr std::string_view kNotWired =
    "positive control not through CheckRegisteredRewrite or CheckMatcherRewrites";
constexpr std::string_view kElidesNothing =
    "its rewrite elides no intermediate (one node replaced, or every replaced node's output "
    "stays visible: re-recorded or made by the fused kind), so no mutation applies; its "
    "refusals are its own tests'";
constexpr MutationExempt kMutationExempt[] = {
    {"grouped_stores",
     "a batch: it joins independent stores and elides nothing; its order and distinct-cache "
     "checks are pattern.cc's batch hazard checks (PlannerBatchTest.ConsecutiveStoresRunAsOne)"},
    {"bf16_branch", kElidesNothing},
    {"block32_i16_product", kElidesNothing},
    {"tf32_product", kElidesNothing},
    {"bf16_vector_product", kElidesNothing},
    {"bf16_vector_glu", kElidesNothing},
    {"f16_attention_operands", kElidesNothing},
    {"tf32_attention", kElidesNothing},
    {"shared_i16_inputs", kElidesNothing},
    {"prepared_i16_glu", kElidesNothing},
    {"shared_fp8_inputs", kElidesNothing},
    {"shared_fp4_inputs", kElidesNothing},
    {"shared_q8_inputs", kElidesNothing},
    {"affine_sibling_products", kElidesNothing},
    {"bf16_sibling_products", kElidesNothing},
    {"mxfp8_sibling_products", kElidesNothing},
    {"bf16_stacked_siblings", kElidesNothing},
    {"trellis_sibling_products", kElidesNothing},
    {"trellis_mxfp8_sibling_products", kElidesNothing},
    {"trellis_mxfp8_glu_product", kElidesNothing},
    {"rms_norm_prepare_fp8", kNotWired},
    {"rms_norm_prepare_fp4", kNotWired},
    {"bf16_glu_inputs", kElidesNothing},
    {"bf16_fp8_rows", kElidesNothing},
    {"bf16_glu", kElidesNothing},
    {"glu_bf16_out", kElidesNothing},
    {"bf16_dense_glu", kElidesNothing},
    {"glu_f16_out", kElidesNothing},
    {"f16_trellis_glu", kElidesNothing},
    {"bf16_rows", kElidesNothing},
    {"gdn_chunk_bf16_out", kElidesNothing},
    {"gdn_chunk_bf16_out_fp8", kElidesNothing},
    {"ssm_gate_norm_bf16_out", kElidesNothing},
    {"bf16_moe_down", kElidesNothing},
    {"bf16_moe_act_out", kElidesNothing},
    {"hc_fold_inputs", kElidesNothing},
    {"hc_bf16_residual", kElidesNothing},
    {"mxfp8_inputs", kElidesNothing},
    {"selected_mxfp8_inputs", kElidesNothing},
    {"trellis_mxfp8_inputs", kElidesNothing},
    {"split_gated_residual_modulate", kElidesNothing},
    {"trellis_products", kElidesNothing},
    // Not yet harnessed (a follow-up): their positive controls plan with
    // their tests' own policies, registries and facts rather than through
    // the generic helpers, and assert their refusals in those tests.
    {"state_bank_attention", kNotWired},
    {"rms_norm_rope_tail", kNotWired},
    {"prepared_head_gate", kNotWired},
    {"vecq_glu", kNotWired},
    {"grouped_glu", kNotWired},
    {"mul_mat_id_glu", kNotWired},
    {"mul_mat_id_add", kNotWired},
    {"bf16_inputs", kNotWired},
    {"vecq_inputs", kNotWired},
};
bool MutationExempted(std::string_view name) {
  return std::ranges::contains(kMutationExempt, name, &MutationExempt::pattern);
}

// A positive control's policy for another graph (a mutated copy of it):
// its qualifications bound to that graph, as they were to the control.
using PolicyFor = std::function<Policy(const ir::Graph&)>;

// Every rewrite `name` applies to `graph` (its positive control) refuses
// each mutation that applies to it (see above). Returns how many mutated
// graphs it checked; a pattern not exempt (kMutationExempt) must apply to
// its control and be checked at least once, so a listed pattern is never
// harnessed in name only. `rebind` makes the control's policy for a
// mutated graph where the generic rebinding (FixtureNumericalPolicy) would
// not reproduce it (a role's full-leaf qualification).
std::size_t CheckMutationsRefuse(std::string_view name, const ir::Graph& graph,
                                 const ex::Registry& registry, const Policy* policy_override,
                                 const StepShape* shape, const PolicyFor& rebind = {}) {
  const Pattern* pattern = FindPattern(name);
  if (pattern == nullptr || pattern->kind != PatternKind::kRewrite || MutationExempted(name))
    return 0;
  std::vector<NumericalChange> changes;
  if (pattern->numerical_change) changes.push_back(*pattern->numerical_change);
  // The positive control's policy; synthetic qualifications are bound to
  // each mutated graph's own digest, as they were to the control's.
  const auto policy_for = [&](const ir::Graph& g) {
    if (rebind) return rebind(g);
    if (policy_override != nullptr) {
      return policy_override->numerical ? FixtureNumericalPolicy(g, *policy_override, changes)
                                        : *policy_override;
    }
    Policy policy = FixtureNumericalPolicy(g, {}, changes);
    policy.enabled.emplace_back(name);
    Canonicalize(policy);
    return policy;
  };
  const auto rewrite = [&](const ir::Graph& g) {
    return RewriteAlone(*pattern, g, registry, policy_for(g), shape);
  };
  const bool fused = pattern->result.op == Op::kFused;
  const bool table_checked = !pattern->own_checks;
  std::size_t checked = 0;
  const auto positive = rewrite(graph);
  if (!positive) return 0;
  EXPECT_FALSE(positive->applied.empty())
      << name << ": the harness's rewrite of the positive control applies nothing";
  for (const auto& applied : positive->applied) {
    const auto& nodes = applied.replaced;
    if (nodes.size() < 2) continue;
    const ir::NodeId last = nodes.back();
    for (const ir::NodeId id : nodes) {
      if (id == last) continue;
      for (const TensorId o : graph.node(id).outputs()) {
        // What the positive rewrite elides.
        if (o.v < positive->tensors.size() && positive->tensors[o.v].valid()) continue;
        if (auto mutated = MutatedCopy(graph, o, {}, std::nullopt, {})) {
          SCOPED_TRACE(std::format("{}: tensor {}", MutationName(Mutation::kObserved), o.v));
          ++checked;
          if (const auto result = rewrite(*mutated)) {
            for (const auto& r : result->applied) {
              if (!std::ranges::contains(r.replaced, id)) continue;
              // Replaced only by making the observed tensor itself.
              const TensorId made =
                  o.v < result->tensors.size() ? result->tensors[o.v] : TensorId{};
              EXPECT_TRUE(made.valid() &&
                          std::ranges::contains(r.made, result->graph.producer(made)))
                  << "node " << id.v << " replaced, its output elided";
            }
          }
        }
        const ir::TensorDesc& t = graph.tensor(o);
        bool computed_readers = true;
        for (const ir::Node& reader : graph.nodes())
          if (std::ranges::contains(reader.sources(), o) && LaunchesNothing(reader.key))
            computed_readers = false;
        if (!fused || !table_checked || t.is_view() || t.format.encoding != Encoding::kF32 ||
            t.format.layout != Layout::kDense || !computed_readers)
          continue;
        if (auto mutated = MutatedCopy(graph, {}, o, std::nullopt, {})) {
          SCOPED_TRACE(std::format("{}: tensor {}", MutationName(Mutation::kNarrowed), o.v));
          ++checked;
          if (const auto result = rewrite(*mutated)) {
            for (const auto& r : result->applied)
              EXPECT_TRUE(!std::ranges::contains(r.replaced, id) || r.replaced.back() == id)
                  << "node " << id.v << "'s F16 result elided";
          }
        }
      }
    }
    if (!table_checked) continue;
    for (const ir::NodeId id : nodes) {
      if (id == last) break;
      std::optional<TensorId> target;
      for (const TensorId s : graph.node(id).sources()) {
        if (s.valid() && StoreTarget(graph.tensor(graph.root(s)))) {
          target = graph.root(s);
          break;
        }
      }
      if (!target) continue;
      if (auto mutated = MutatedCopy(graph, {}, {}, id, *target)) {
        SCOPED_TRACE(std::format("{}: into tensor {} after node {}",
                                 MutationName(Mutation::kWritten), target->v, id.v));
        ++checked;
        // The store's rows, index and store are nodes id + 1 to id + 3.
        if (const auto result = rewrite(*mutated)) {
          for (const auto& r : result->applied)
            EXPECT_TRUE(!std::ranges::contains(r.replaced, id) || r.replaced.back().v < id.v + 3)
                << "node " << id.v << " joined past a write to what it reads";
        }
      }
      break;
    }
  }
  EXPECT_GT(checked, 0U) << name << ": no mutation applies to its positive control";
  return checked;
}

// Exercise registered entries, including round-one rewrites, in isolation so
// another fusion cannot satisfy a positive assertion or hide a refusal.
void CheckRegisteredRewrite(std::string_view name, const ir::Graph& graph,
                            const ex::Registry& registry, bool matches,
                            const StepShape* shape = nullptr) {
  SCOPED_TRACE(name);
  const Pattern* pattern = FindPattern(name);
  ASSERT_NE(pattern, nullptr);
  std::vector<NumericalChange> changes;
  if (pattern->numerical_change) changes.push_back(*pattern->numerical_change);
  Policy policy = FixtureNumericalPolicy(graph, {}, changes);
  policy.enabled.push_back(std::string(name));
  const SelectionView view(registry, kDevice, policy, false, false);
  const MatchContext context(graph, view, shape);
  bool matched = false;
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i) {
    const auto& node = graph.node({i});
    if (std::ranges::contains(pattern->anchors, node.key.op) && pattern->match(context, {i}))
      matched = true;
  }
  EXPECT_EQ(matched, matches);
  auto result = ApplyPatternTable(std::span(pattern, 1), graph, view, shape);
  ASSERT_TRUE(result) << (result ? "" : result.error().detail);
  EXPECT_TRUE(result->dropped.empty())
      << (result->dropped.empty() ? "" : result->dropped.front().detail);
  EXPECT_EQ(result->applied.empty(), !matches);
  for (const auto& applied : result->applied) EXPECT_EQ(applied.pattern, name);
  // A positive control is also the mutation harness's (M4).
  if (matches) (void)CheckMutationsRefuse(name, graph, registry, nullptr, shape);
}

// `name`'s matcher accepts an anchor of `source` under its own policy (or
// `policy_override`), and the rewrite applies through the pattern table.
void CheckMatcherRewrites(std::string_view name, const ir::Graph& source,
                          const ex::Registry& registry, const Policy* policy_override = nullptr,
                          const StepShape* shape = nullptr, const PolicyFor& rebind = {}) {
  const Pattern* pattern = FindPattern(name);
  ASSERT_NE(pattern, nullptr);
  std::vector<NumericalChange> changes;
  if (pattern->numerical_change) changes.push_back(*pattern->numerical_change);
  Policy policy;
  if (policy_override != nullptr) {
    policy = *policy_override;
  } else {
    policy = FixtureNumericalPolicy(source, {}, changes);
    policy.enabled.emplace_back(name);
    Canonicalize(policy);
  }
  const SelectionView view(registry, kDevice, policy, false, false);
  const MatchContext context(source, view, shape);
  bool accepted = false;
  for (std::uint32_t i = 0; i < source.nodes().size() && !accepted; ++i) {
    if (!std::ranges::contains(pattern->anchors, source.node(ir::NodeId{i}).key.op)) continue;
    accepted = pattern->match(context, ir::NodeId{i}).has_value();
  }
  ASSERT_TRUE(accepted) << name;
  if (pattern->kind == PatternKind::kRewrite) {
    const auto rewritten = ApplyPatternTable(std::span(pattern, 1), source, view, shape);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    EXPECT_NE(std::ranges::find(rewritten->applied, name, &Applied::pattern),
              rewritten->applied.end())
        << name;
    // A positive control is also the mutation harness's (M4).
    (void)CheckMutationsRefuse(name, source, registry, policy_override, shape, rebind);
  }
}

// x [64, rows] normed, times w.
struct NormGraph {
  ir::Builder b;
  TensorId x, w, n, m;
  explicit NormGraph(std::uint64_t width = 64, std::uint64_t rows = 3) {
    x = b.Input(F32({width, rows}));
    w = b.Weight(F32({width}), W(0));
    n = b.RmsNorm(x, 1e-6f);
    m = b.Mul(n, w);
  }
};

TEST(PlannerReportTest, StreamsActualOrderedSelectionsWithoutValuesOrTensorNames) {
  auto registry = ex::Registry::Create(Everything()).value();
  ir::Builder b;
  auto x = b.Input(F32({64, 3}), "private_prompt_contents");
  auto w = b.Weight(F32({64}), W(0));
  b.Output(b.Mul(b.RmsNorm(x, 1e-6F), w));
  auto plan = PlanOf(Finish(b), registry);
  std::vector<std::string> records;
  ReportPlan(plan, registry, [&](std::string_view record) { records.emplace_back(record); });
  ASSERT_FALSE(records.empty());
  std::size_t selected = 0;
  for (const auto& record : records) {
    EXPECT_EQ(record.find("private_prompt_contents"), std::string::npos);
    auto parsed = base::json::Parse(record);
    ASSERT_TRUE(parsed) << record;
    const auto kind = parsed->root().find("kind");
    ASSERT_TRUE(kind);
    if (kind->string() != "selection") continue;
    ASSERT_LT(selected, plan.steps.size());
    const auto& step = plan.steps[selected];
    EXPECT_EQ(parsed->root().find("implementation")->string(),
              registry.at(step.implementation).name);
    EXPECT_EQ(parsed->root().find("identity")->string(),
              base::ToHex(registry.identity(step.implementation)));
    EXPECT_EQ(parsed->root().find("step")->int64(), selected);
    ++selected;
  }
  EXPECT_EQ(selected, plan.steps.size());
  std::vector<std::string> repeated;
  ReportPlan(plan, registry, [&](std::string_view record) { repeated.emplace_back(record); });
  EXPECT_EQ(records, repeated);
  ReportPlan(plan, registry, {});
}

TEST(PlannerReportTest, ExactFragmentCountParsesEscapesAndMaximumUnsignedFields) {
  auto registry = ex::Registry::Create(Everything()).value();
  ir::Builder b;
  auto x = b.Input(F32({64, 3}));
  auto w = b.Weight(F32({64}), W(0));
  b.Output(b.Mul(b.RmsNorm(x, 1e-6F), w));
  auto plan = PlanOf(Finish(b), registry);
  EXPECT_EQ(plan.graph_digest, plan.graph.Digest());
  ASSERT_FALSE(plan.steps.empty());
  ASSERT_FALSE(plan.placement.offsets.empty());
  const std::string escaped = std::string("quoted\" slash\\ tab\t line\n") + char{0} + char{1};
  plan.steps[0].group = escaped;
  plan.applied.push_back({.pattern = escaped});
  plan.decomposed.push_back(escaped);
  plan.placement.extent = UINT64_MAX;
  plan.placement.offsets[0].second = UINT64_MAX;
  std::size_t counted = 0, fragments = 0;
  StreamPlanReport(plan, registry, [&](std::string_view part) {
    counted += part.size();
    ++fragments;
  });
  EXPECT_GT(fragments, plan.steps.size());
  std::string filled(counted, '\0');
  std::size_t written = 0;
  StreamPlanReport(plan, registry, [&](std::string_view part) {
    ASSERT_LE(part.size(), filled.size() - written);
    std::ranges::copy(part, filled.begin() + static_cast<std::ptrdiff_t>(written));
    written += part.size();
  });
  ASSERT_EQ(written, counted);
  std::string wrapped;
  ReportPlan(plan, registry, [&](std::string_view record) {
    wrapped.append(record);
    wrapped += '\n';
  });
  EXPECT_EQ(wrapped, filled);
  bool header = false, group = false, pattern = false, fallback = false, offset = false;
  std::string_view records = filled;
  while (!records.empty()) {
    const auto end = records.find('\n');
    ASSERT_NE(end, std::string_view::npos);
    const auto record = records.substr(0, end);
    auto parsed = base::json::Parse(record);
    ASSERT_TRUE(parsed) << record;
    const auto root = parsed->root();
    const auto kind = root.find("kind")->string();
    if (kind == "plan") {
      EXPECT_EQ(root.find("activation_bytes")->number(), "18446744073709551615");
      EXPECT_EQ(root.find("graph")->string(), base::ToHex(plan.graph_digest));
      header = true;
    } else if (kind == "selection" && root.find("step")->int64() == 0) {
      EXPECT_EQ(root.find("group")->string(), escaped);
      group = true;
      EXPECT_EQ(root.find("nodes")->size(), plan.steps[0].nodes.size());
      EXPECT_EQ(root.find("implementation")->string(),
                registry.at(plan.steps[0].implementation).name);
    } else if (kind == "pattern" && root.find("name")->string() == escaped) {
      pattern = true;
    } else if (kind == "fallback" && root.find("op")->string() == escaped) {
      EXPECT_EQ(root.find("reason")->string(), "no_eligible_implementation");
      fallback = true;
    } else if (kind == "activation" && root.find("offset")->number() == "18446744073709551615") {
      offset = true;
    }
    records.remove_prefix(end + 1);
  }
  EXPECT_TRUE(header && group && pattern && fallback && offset);
}

// ---------------------------------------------------------------- policy

TEST(PlannerPolicyTest, TextIsCanonicalAndChecked) {
  Policy p{.disabled = {"rope_store", "grouped_stores"},
           .max_decode_rows = 8,
           .row_invariant = true,
           .ranks = {{.device_class = "sm_86", .implementation = "a.b", .rank = 1},
                     {.device_class = "sm_121", .implementation = "c", .rank = 0}}};
  EXPECT_FALSE(Validate(p).has_value());  // not in order
  Canonicalize(p);
  ASSERT_TRUE(Validate(p).has_value());
  const std::string text = ToText(p);
  EXPECT_EQ(text,
            "max_decode_rows 8\nrow_invariant\ndisable grouped_stores\ndisable rope_store\n"
            "rank sm_121 c 0\nrank sm_86 a.b 1\n");
  EXPECT_EQ(ParsePolicy(text).value(), p);
  EXPECT_EQ(ToText(Policy{}), "max_decode_rows 16\n");
  for (const std::string_view bad : {
           "max_decode_rows 16",                             // no newline
           "disable rope_store\nmax_decode_rows 16\n",       // out of order
           "max_decode_rows 16\ndisable fuse_everything\n",  // no such pattern
           "max_decode_rows 16\ndisable rope_store\ndisable rope_store\n",
           "max_decode_rows 0\n",                                     // out of range
           "max_decode_rows 016\n",                                   // not canonical
           "max_decode_rows 16\nfuse harder\n",                       // no such directive
           "max_decode_rows 16\nrank sm.121 x 0\n",                   // a class with a dot
           "max_decode_rows 16\nrank sm_121 x 0\nrank sm_121 x 1\n",  // ranked twice
       }) {
    EXPECT_FALSE(ParsePolicy(bad).has_value()) << bad;
  }
}

TEST(PlannerPolicyTest, ProductChoicesAreIndependentCanonicalAndKeyed) {
  const Policy base{};
  EXPECT_TRUE(base.products.compact_experts);
  EXPECT_TRUE(base.products.dense_pair);
  EXPECT_TRUE(base.products.pair_experts);
  EXPECT_TRUE(base.products.pair_glu);
  EXPECT_TRUE(base.products.pair_glu_q8);
  EXPECT_FALSE(base.products.d2r_experts);
  EXPECT_FALSE(base.products.vector_floats);
  EXPECT_FALSE(base.products.fp4_activations);    // lossy: the alias's opt-in (D-130)
  EXPECT_FALSE(base.products.mxfp8_activations);  // the alias's choice (G6a)
  EXPECT_EQ(ToText(base), "max_decode_rows 16\n");

  Policy p = base;
  p.products.dense_pair = false;
  const auto text_no = ToText(p);
  EXPECT_EQ(text_no, "max_decode_rows 16\nno_product dense_pair\n");
  EXPECT_EQ(ParsePolicy(text_no).value(), p);
  EXPECT_NE(Digest(base), Digest(p));

  p = base;
  p.products.d2r_experts = true;
  const auto text_d2r = ToText(p);
  EXPECT_EQ(text_d2r, "max_decode_rows 16\nproduct d2r_experts\n");
  EXPECT_EQ(ParsePolicy(text_d2r).value(), p);
  EXPECT_NE(Digest(base), Digest(p));

  p = base;
  p.products.fp4_activations = true;
  const auto text_fp4 = ToText(p);
  EXPECT_EQ(text_fp4, "max_decode_rows 16\nproduct fp4_activations\n");
  EXPECT_EQ(ParsePolicy(text_fp4).value(), p);
  EXPECT_NE(Digest(base), Digest(p));
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\nno_product fp4_activations\n"));

  p = base;
  p.products.mxfp8_activations = true;  // the alias's choice too (G6a)
  const auto text_mxfp8 = ToText(p);
  EXPECT_EQ(text_mxfp8, "max_decode_rows 16\nproduct mxfp8_activations\n");
  EXPECT_EQ(ParsePolicy(text_mxfp8).value(), p);
  EXPECT_NE(Digest(base), Digest(p));
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\nno_product mxfp8_activations\n"));

  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\nproduct unknown\n"));
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\nno_product unknown\n"));
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\nproduct dense_pair\n"));
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\nno_product d2r_experts\n"));
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\nproduct d2r_experts\nproduct d2r_experts\n"));
}

TEST(PlannerPolicyTest, CompactExpertCrossoverPreservesDefaultTextAndKeysOverrides) {
  Policy policy;
  EXPECT_EQ(ToText(policy), "max_decode_rows 16\n");
  const auto original = Digest(policy);
  policy.products.compact_expert_min_rows = 512;
  EXPECT_EQ(ToText(policy), "max_decode_rows 16\ncompact_expert_min_rows 512\n");
  EXPECT_EQ(ParsePolicy(ToText(policy)).value(), policy);
  EXPECT_NE(Digest(policy), original);
  policy.products.compact_experts = false;
  EXPECT_EQ(ToText(policy),
            "max_decode_rows 16\ncompact_expert_min_rows 512\nno_product compact_experts\n");
  EXPECT_EQ(ParsePolicy(ToText(policy)).value(), policy);
  for (const auto bound : {0U, 65537U}) {
    policy.products.compact_expert_min_rows = bound;
    EXPECT_FALSE(Validate(policy));
  }
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\ncompact_expert_min_rows 256\n"));
  EXPECT_FALSE(ParsePolicy(
      "max_decode_rows 16\ncompact_expert_min_rows 512\ncompact_expert_min_rows 512\n"));
}

TEST(PlannerPolicyTest, CompactExpertCrossoverResolvesBeforeLowering) {
  const auto registry = Registry();
  Policy policy;
  policy.products.compact_expert_min_rows = 512;
  for (const auto rows : {511U, 512U, 513U}) {
    NormGraph graph(64, rows);
    graph.b.Output(graph.m);
    const StepShape shape{.segments = {{.rows = rows, .outputs = rows}}};
    const auto plan = PlanOf(Finish(graph.b), registry, policy, {.shape = &shape});
    EXPECT_EQ(plan.products.compact_experts, rows >= 512);
    EXPECT_EQ(plan.products.compact_expert_min_rows, 512U);
  }
  NormGraph graph;
  graph.b.Output(graph.m);
  EXPECT_FALSE(PlanOf(Finish(graph.b), registry, policy).products.compact_experts);
}

TEST(PlannerPolicyTest, DigestsFollowWhatChanges) {
  const Policy base{};
  const Policy off = Disabling({"rms_norm_mul_rope"});
  EXPECT_NE(Digest(base), Digest(off));
  EXPECT_NE(PatternsDigest(base), PatternsDigest(off));
  Policy rows = base;
  rows.max_decode_rows = 8;
  EXPECT_NE(Digest(base), Digest(rows));
  EXPECT_EQ(PatternsDigest(base), PatternsDigest(rows));  // same patterns
  EXPECT_EQ(Digest(base), Digest(Policy{}));
}

TEST(PlannerPolicyTest, NumericalCandidatesAreTypedCanonicalAndNeverEvidence) {
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kQ8VectorReduction,
                                    NumericalChange::kBf16ResidualCarry};
  Canonicalize(candidate);
  const auto text = ToText(candidate);
  EXPECT_EQ(text,
            "max_decode_rows 16\ncandidate_numerics bf16_residual_carry\n"
            "candidate_numerics q8_vector_reduction\n");
  ASSERT_TRUE(ParsePolicy(text));
  EXPECT_EQ(ParsePolicy(text).value(), candidate);
  EXPECT_NE(Digest(candidate), Digest(Policy{}));
  EXPECT_FALSE(candidate.numerical);
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\ncandidate_numerics all\n"));
  EXPECT_FALSE(
      ParsePolicy("max_decode_rows 16\ncandidate_numerics q8_vector_reduction\n"
                  "candidate_numerics q8_vector_reduction\n"));
  EXPECT_FALSE(
      ParsePolicy("max_decode_rows 16\ncandidate_numerics q8_vector_reduction\n"
                  "candidate_numerics bf16_residual_carry\n"));
}

TEST(PlannerPolicyTest, NumericalQualificationsBindOnlyTheActiveNonzeroIdentityAndExactSite) {
  const auto source = base::Sha256{}.Update("authenticated source receipt set").Finish();
  const auto semantic = base::Sha256{}.Update("admitted semantic spec").Finish();
  NumericalQualification grant{.change = NumericalChange::kBf16ProductInputAndResult,
                               .evidence = base::Sha256{}.Update("same quality control").Finish(),
                               .source = source,
                               .semantic = semantic,
                               .stage = 0,
                               .component = 3,
                               .anchor = ir::Primitive(Op::kMatMul),
                               .arch = 121,
                               .min_rows = 17,
                               .max_rows = 17,
                               .max_k = 64,
                               .max_n = 32,
                               .exact_shape = true,
                               .weight_role = 0};
  const std::array entries{grant};
  EXPECT_FALSE(NumericalQualifications::Bind(entries, {}, semantic));
  EXPECT_FALSE(NumericalQualifications::Bind(entries, source, {}));
  EXPECT_FALSE(NumericalQualifications::Bind(entries, semantic, semantic));
  EXPECT_FALSE(NumericalQualifications::Bind(entries, source, source));
  auto unproven = grant;
  unproven.evidence = {};
  EXPECT_FALSE(NumericalQualifications::Bind(std::array{unproven}, source, semantic));
  unproven = grant;
  unproven.max_rows = 18;  // Exact evidence is not a general smaller-shape rule.
  EXPECT_FALSE(NumericalQualifications::Bind(std::array{unproven}, source, semantic));
  auto facts = NumericalQualifications::Bind(entries, source, semantic);
  ASSERT_TRUE(facts);
  EXPECT_EQ((*facts)->host_bytes(), NumericalQualificationBytes(entries.size()).value());
  Policy qualified{.numerical = *facts, .active_stage = 0};
  const auto key = Digest(qualified);
  EXPECT_NE(key, Digest(Policy{}));
  EXPECT_FALSE(ParsePolicy("max_decode_rows 16\nnumerical same_quality\n"));
  const auto registry = Registry();
  for (int mutation = 0; mutation < 8; ++mutation) {
    ir::Builder builder;
    builder.SetComponent(mutation == 1 ? 4 : 3);
    auto ref = W(mutation == 6 ? 1 : 0);
    ref.component = mutation == 1 ? 4 : 3;
    if (mutation == 7) ref.stage = 1;  // same role/K/N from another admitted stage
    const auto weight = builder.Weight(Q8(mutation == 3 ? 96 : 64, mutation == 4 ? 16 : 32), ref);
    const auto input = builder.Input(F32({mutation == 3 ? 96U : 64U, mutation == 2 ? 16U : 17U}));
    const auto output = builder.MatMul(weight, input);
    builder.Output(output);
    const auto graph = Finish(builder);
    Policy policy = qualified;
    if (mutation == 5) policy.active_stage = 1;
    const SelectionView view(registry, kDevice, policy, false, false);
    const auto matched =
        view.Qualification(grant.change, graph, graph.node(graph.producer(output)));
    EXPECT_EQ(matched.has_value(), mutation == 0);
    if (matched) EXPECT_EQ(matched->evidence, grant.evidence);
  }
  qualified.active_stage = 1;
  EXPECT_NE(Digest(qualified), key);
  auto other = grant;
  other.evidence = base::Sha256{}.Update("different measured evidence").Finish();
  qualified.numerical = NumericalQualifications::Bind(std::array{other}, source, semantic).value();
  qualified.active_stage = 0;
  EXPECT_NE(Digest(qualified), key);
}

TEST(PlannerPolicyTest, ExactRoleEvidenceProjectsOnlyAlongThePartitionedProductAxis) {
  const auto source = base::Sha256{}.Update("receipts").Finish();
  const auto semantic = base::Sha256{}.Update("spec").Finish();
  const auto registry = Registry();
  for (bool routed : {false, true}) {
    for (const auto change :
         {NumericalChange::kBf16ProductInputAndResult, NumericalChange::kMxfp8ProductInput}) {
      const NumericalQualification grant{
          .change = change,
          .evidence = base::Sha256{}.Update("evidence").Finish(),
          .source = source,
          .semantic = semantic,
          .stage = 0,
          .component = 3,
          .anchor = ir::Primitive(routed ? Op::kMatMulId : Op::kMatMul),
          .arch = kDevice.arch,
          .min_rows = 1,
          .max_rows = 64,
          .max_k = 256,
          .max_n = 256,
          .exact_dimensions = true,
          .project_weight_shards = true,
          .weight_role = 0};
      const auto facts = NumericalQualifications::Bind(std::array{grant}, source, semantic);
      ASSERT_TRUE(facts) << facts.error();
      Policy policy{.numerical = *facts, .active_stage = 0};
      for (const auto axis : {0U, 1U}) {
        for (const auto parts : {1U, 2U, 4U}) {
          ir::Builder builder;
          builder.SetComponent(3);
          const auto k = axis == 0 ? 128U : 256U;
          const auto n = axis == 0 ? 256U : 128U;
          ir::TensorDesc w{.role = ir::Role::kWeight,
                           .weight_axis = static_cast<std::uint8_t>(axis),
                           .weight_parts = parts,
                           .format = {.encoding = Encoding::kNvfp4,
                                      .layout = Layout::kSplit,
                                      .stacked = 1,
                                      .shape = ir::ShapeOf({k, n, routed ? 4U : 1U})},
                           .binding = ir::WeightRef{.component = 3, .expert_array = routed}};
          if (!routed) {
            w.format = Q8(k, n);
            w.nb = ir::NaturalStrides(w.format);
          }
          const auto weight = builder.Emit(ir::Primitive(Op::kWeight), {}, {}, std::span(&w, 1))[0];
          const auto input = builder.Input(F32({k, 32}));
          const auto output =
              routed
                  ? builder.MatMulId(weight, builder.Reshape(input, ir::ShapeOf({k, 1, 32})),
                                     builder.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 32}))))
                  : builder.MatMul(weight, input);
          builder.Output(output);
          TensorId grouped{};
          if (!routed) {
            const auto view = builder.Reshape(weight, ir::ShapeOf({k, n / 2, 2}));
            const auto x = builder.Input(F32({k, 2, 32}));
            grouped = builder.MatMul(view, builder.Permute(x, {0, 2, 1, 3}));
            builder.Output(
                builder.Cont(builder.Permute(grouped, {0, 2, 1, 3}), ir::ShapeOf({n, 32})));
          }
          const auto graph = Finish(builder);
          const SelectionView view(registry, kDevice, policy, false, false);
          const auto q =
              view.Qualification(grant.change, graph, graph.node(graph.producer(output)));
          const bool qualifies =
              parts == 2 && (axis == 1 || change == NumericalChange::kMxfp8ProductInput);
          ASSERT_EQ(q.has_value(), qualifies);
          if (!routed) {
            const auto viewed =
                view.Qualification(grant.change, graph, graph.node(graph.producer(grouped)));
            ASSERT_EQ(viewed.has_value(), qualifies);
            if (viewed) EXPECT_EQ(viewed->max_n, n / 2);
          }
          if (q) {
            EXPECT_EQ(q->max_k, k);
            EXPECT_EQ(q->max_n, n);
          }
        }
      }
    }
  }
}

// A block drafter's injection runs in its target's steps: a product of the
// drafter stage's weight is qualified by that stage's own facts
// (Policy::injected_numerical) and never by the active stage's, and the
// active stage's own products never by the injected stage's facts.
TEST(PlannerPolicyTest, InjectedStageFactsQualifyOnlyThatStagesWeights) {
  const auto source = base::Sha256{}.Update("target receipts").Finish();
  const auto semantic = base::Sha256{}.Update("composed spec").Finish();
  const auto drafter_source = base::Sha256{}.Update("drafter receipts").Finish();
  NumericalQualification grant{.change = NumericalChange::kBlock32I16ProductInput,
                               .evidence = base::Sha256{}.Update("drafter evidence").Finish(),
                               .source = drafter_source,
                               .semantic = semantic,
                               .stage = 1,
                               .component = 3,
                               .anchor = ir::Primitive(Op::kMatMul),
                               .arch = 121,
                               .min_rows = 2,
                               .max_rows = 2,
                               .max_k = 64,
                               .max_n = 32,
                               .exact_dimensions = true,
                               .weight_role = 0};
  auto own = grant;
  own.source = source;
  own.stage = 0;
  own.evidence = base::Sha256{}.Update("target evidence").Finish();
  const auto drafter = NumericalQualifications::Bind(std::array{grant}, drafter_source, semantic);
  const auto target = NumericalQualifications::Bind(std::array{own}, source, semantic);
  ASSERT_TRUE(drafter && target);
  const auto registry = Registry();
  const auto qualify = [&](const Policy& policy, std::uint16_t weight_stage) {
    ir::Builder builder;
    builder.SetComponent(3);
    auto ref = W(0);
    ref.component = 3;
    ref.stage = weight_stage;
    const auto weight = builder.Weight(Q8(64, 32), ref);
    const auto input = builder.Input(F32({64U, 2U}));
    const auto output = builder.MatMul(weight, input);
    builder.Output(output);
    const auto graph = Finish(builder);
    const SelectionView view(registry, kDevice, policy, false, false);
    return view.Qualification(grant.change, graph, graph.node(graph.producer(output)));
  };
  Policy alone{.numerical = *target, .active_stage = 0};
  // Without the drafter's facts, its weight is never qualified in the target.
  EXPECT_FALSE(qualify(alone, 1));
  ASSERT_TRUE(qualify(alone, 0));
  EXPECT_EQ(qualify(alone, 0)->evidence, own.evidence);
  Policy injected = alone;
  injected.injected_numerical = *drafter;
  injected.injected_stage = 1;
  EXPECT_NE(Digest(injected), Digest(alone));
  ASSERT_TRUE(qualify(injected, 1));
  EXPECT_EQ(qualify(injected, 1)->evidence, grant.evidence);
  // The target's own product keeps its own facts, not the drafter's.
  ASSERT_TRUE(qualify(injected, 0));
  EXPECT_EQ(qualify(injected, 0)->evidence, own.evidence);
  // A weight of a third stage is qualified by neither.
  EXPECT_FALSE(qualify(injected, 2));
  // The injected facts answer only for the stage they name.
  injected.injected_stage = 2;
  EXPECT_FALSE(qualify(injected, 1));
}

TEST(PlannerPolicyTest, ForeignStageWeightMatchesWeightOwnerComponent) {
  const auto target_source = base::Sha256{}.Update("target lm_head receipts").Finish();
  const auto drafter_source = base::Sha256{}.Update("drafter receipts").Finish();
  const auto semantic = base::Sha256{}.Update("composed dflash2 spec").Finish();
  const NumericalQualification target_head{
      .change = NumericalChange::kQ8VectorReduction,
      .evidence = base::Sha256{}.Update("target head evidence").Finish(),
      .source = target_source,
      .semantic = semantic,
      .stage = 0,
      .component = 130,
      .anchor = ir::Primitive(Op::kMatMul),
      .arch = 121,
      .min_rows = 6,
      .max_rows = 16,
      .max_k = 64,
      .max_n = 32,
      .exact_dimensions = true,
      .incumbent_recipe = true,
      .weight_role = 0};
  const NumericalQualification drafter_own{
      .change = NumericalChange::kQ8VectorReduction,
      .evidence = base::Sha256{}.Update("drafter own evidence").Finish(),
      .source = drafter_source,
      .semantic = semantic,
      .stage = 1,
      .component = 12,
      .anchor = ir::Primitive(Op::kMatMul),
      .arch = 121,
      .min_rows = 6,
      .max_rows = 16,
      .max_k = 64,
      .max_n = 32,
      .exact_dimensions = true,
      .incumbent_recipe = true,
      .weight_role = 0};
  const auto target =
      NumericalQualifications::Bind(std::array{target_head}, target_source, semantic);
  const auto drafter =
      NumericalQualifications::Bind(std::array{drafter_own}, drafter_source, semantic);
  ASSERT_TRUE(target && drafter);
  const auto registry = Registry();
  const auto qualify = [&](const Policy& policy, std::uint16_t node_component,
                           std::uint16_t weight_stage, std::uint16_t weight_component,
                           std::uint16_t weight_role) {
    ir::Builder builder;
    builder.SetComponent(node_component);
    auto ref = W(weight_role);
    ref.stage = weight_stage;
    ref.component = weight_component;
    const auto weight = builder.Weight(Q8(64, 32), ref);
    const auto input = builder.Input(F32({64U, 7U}));
    const auto output = builder.MatMul(weight, input);
    builder.Output(output);
    const auto graph = Finish(builder);
    const SelectionView view(registry, kDevice, policy, false, false);
    return view.Qualification(target_head.change, graph, graph.node(graph.producer(output)));
  };
  Policy alone{.numerical = *drafter, .active_stage = 1};
  EXPECT_FALSE(qualify(alone, 12, 0, 130, 0));
  Policy with_target = alone;
  with_target.injected_numerical = *target;
  with_target.injected_stage = 0;
  // Drafter node.component=12 using target's shared weight (stage=0, component=130) qualifies.
  ASSERT_TRUE(qualify(with_target, 12, 0, 130, 0));
  EXPECT_EQ(qualify(with_target, 12, 0, 130, 0)->evidence, target_head.evidence);
  // Foreign weight with unauthenticated component or role is rejected.
  EXPECT_FALSE(qualify(with_target, 12, 0, 12, 0));
  EXPECT_FALSE(qualify(with_target, 12, 0, 131, 0));
  EXPECT_FALSE(qualify(with_target, 12, 0, 130, 1));
  // Active stage's own weight still authenticates against node.component.
  ASSERT_TRUE(qualify(with_target, 12, 1, 12, 0));
  EXPECT_EQ(qualify(with_target, 12, 1, 12, 0)->evidence, drafter_own.evidence);
  EXPECT_FALSE(qualify(with_target, 13, 1, 12, 0));
}

TEST(PlannerPolicyTest, ScalarIncumbentCannotAuthorizeMoreRowsOtherRolesOrGeometry) {
  const auto source = base::Sha256{}.Update("exact scalar checkpoint receipts").Finish();
  const auto semantic = base::Sha256{}.Update("exact scalar admitted spec").Finish();
  const NumericalQualification grant{
      .change = NumericalChange::kQ8VectorReduction,
      .evidence = base::Sha256{}.Update("retained scalar incumbent reference evidence").Finish(),
      .source = source,
      .semantic = semantic,
      .stage = 0,
      .component = 3,
      .anchor = ir::Primitive(Op::kMatMul),
      .arch = 121,
      .min_rows = 1,
      .max_rows = 1,
      .max_k = 64,
      .max_n = 32,
      .exact_dimensions = true,
      .incumbent_recipe = true,
      .weight_role = 0};
  auto facts = NumericalQualifications::Bind(std::array{grant}, source, semantic);
  ASSERT_TRUE(facts);
  EXPECT_FALSE(NumericalQualifications::Bind(std::array{grant}, semantic, semantic));
  const auto registry = Registry();
  for (const auto rows : {1U, 2U, 3U, 4U, 8U}) {
    for (unsigned mutation = 0; mutation != 5; ++mutation) {
      SCOPED_TRACE(rows);
      SCOPED_TRACE(mutation);
      ir::Builder builder;
      builder.SetComponent(3);
      auto ref = W(mutation == 1 ? 1 : 0);
      ref.component = 3;
      if (mutation == 4) ref.stage = 1;
      const auto k = mutation == 2 ? 96U : 64U;
      const auto n = mutation == 3 ? 16U : 32U;
      const auto weight = builder.Weight(Q8(k, n), ref);
      const auto input = builder.Input(F32({k, rows}));
      const auto output = builder.MatMul(weight, input);
      builder.Output(output);
      const auto graph = Finish(builder);
      const Policy policy{.numerical = *facts, .active_stage = 0};
      const SelectionView view(registry, kDevice, policy, false, false);
      EXPECT_EQ(
          view.Qualification(grant.change, graph, graph.node(graph.producer(output))).has_value(),
          rows == 1 && mutation == 0);
    }
  }
}

TEST(PlannerPolicyTest, DefaultAvailabilityDoesNotTurnEnableIntoNumericalAuthority) {
  EXPECT_FALSE(Disabled({}, "rms_norm_mul_rope"));
  EXPECT_FALSE(Disabled({}, "bf16_glu"));
  EXPECT_TRUE(Disabled({}, "rounded_indexer"));
  EXPECT_TRUE(Disabled({}, "owner_row_invariant"));
  const auto explicit_enable = ParsePolicy("max_decode_rows 16\nenable bf16_glu\n");
  ASSERT_TRUE(explicit_enable);
  EXPECT_FALSE(explicit_enable->numerical);
  EXPECT_TRUE(Validate(Policy{.enabled = {"rms_norm_mul"}}));
}

TEST(PlannerPolicyTest, StepRulesAreCanonicalAndChecked) {
  Policy p{
      .enabled = {"vecq_glu"},
      .vector_rows = 12,
      .rules = {
          {.scope = StepScope::kJoined, .test = RowTest::kPast, .rows = 16, .pattern = "vecq_glu"},
          {.scope = StepScope::kSolo,
           .test = RowTest::kPast,
           .rows = 8,
           .action = StepAction::kVectorRows,
           .value = 8},
          {.scope = StepScope::kAny,
           .test = RowTest::kUnder,
           .rows = 64,
           .pattern = "rope_store"}}};
  EXPECT_FALSE(Validate(p).has_value());  // not in order
  Canonicalize(p);
  ASSERT_TRUE(Validate(p).has_value());
  const std::string text = ToText(p);
  EXPECT_EQ(text,
            "max_decode_rows 16\nvector_rows 12\nenable vecq_glu\n"
            "when any under 64 disable rope_store\nwhen solo past 8 vector_rows 8\n"
            "when joined past 16 disable vecq_glu\n");
  EXPECT_EQ(ParsePolicy(text).value(), p);
  EXPECT_NE(Digest(p), Digest(Policy{.enabled = {"vecq_glu"}, .vector_rows = 12}));
  for (const std::string_view bad : {
           "max_decode_rows 16\nvector_rows 0\n",                          // its absence
           "max_decode_rows 16\nvector_rows 65537\n",                      // out of range
           "max_decode_rows 16\nwhen solo past 8 disable nothing_such\n",  // no such pattern
           "max_decode_rows 16\nwhen some past 8 disable rope_store\n",    // no such scope
           "max_decode_rows 16\nwhen solo over 8 disable rope_store\n",    // no such test
           "max_decode_rows 16\nwhen solo past 8 enable rope_store\n",     // no such action
           "max_decode_rows 16\nwhen solo past 8 vector_rows 0\n",         // no bound
           "max_decode_rows 16\nwhen solo past 8 max_decode_rows x\n",     // not a number
           "max_decode_rows 16\nwhen any under 0 disable rope_store\n",    // holds for nothing
           "max_decode_rows 16\nwhen solo past 8 disable rope_store\n"
           "when any past 8 disable rope_store\n",  // out of order
           "max_decode_rows 16\nwhen solo past 8 disable rope_store\n"
           "when solo past 8 disable rope_store\n",  // twice
           "max_decode_rows 16\nrank sm_121 x 0\nwhen solo past 8 disable rope_store\n",
       }) {
    EXPECT_FALSE(ParsePolicy(bad).has_value()) << bad;
  }
}

// A step's policy: the rules that hold for its rows and owners applied,
// none left; others' patterns and bounds unchanged.
TEST(PlannerPolicyTest, ForStepAppliesTheRulesThatHold) {
  const Policy p =
      ParsePolicy(
          "max_decode_rows 16\nenable grouped_vecq\nenable vecq_glu\nenable vecq_inputs\n"
          "when any under 4 disable rope_store\nwhen solo past 8 disable vecq_glu\n"
          "when solo past 8 max_decode_rows 8\nwhen solo past 8 vector_rows 8\n"
          "when solo past 12 vector_rows 4\nwhen joined past 16 disable vecq_inputs\n")
          .value();
  const auto at = [&](std::uint64_t rows, std::size_t segments) {
    const Policy step = ForStep(p, rows, segments).value();
    EXPECT_TRUE(step.rules.empty());
    EXPECT_TRUE(Validate(step).has_value());
    EXPECT_FALSE(Disabled(step, "grouped_vecq"));
    return step;
  };
  {
    const Policy step = at(2, 1);  // a solo step of 2 rows: only rope_store off
    EXPECT_TRUE(Disabled(step, "rope_store"));
    EXPECT_FALSE(Disabled(step, "vecq_glu"));
    EXPECT_EQ(step.max_decode_rows, 16U);
    EXPECT_EQ(step.vector_rows, 0U);
  }
  {
    const Policy step = at(8, 1);  // the gate is past 8, not at it
    EXPECT_FALSE(Disabled(step, "rope_store"));
    EXPECT_FALSE(Disabled(step, "vecq_glu"));
    EXPECT_EQ(ToText(step), ToText(ForStep(Policy{.enabled = p.enabled}, 8, 1).value()));
  }
  {
    const Policy step = at(9, 1);
    EXPECT_TRUE(Disabled(step, "vecq_glu"));
    EXPECT_FALSE(Disabled(step, "vecq_inputs"));
    EXPECT_EQ(step.max_decode_rows, 8U);
    EXPECT_EQ(step.vector_rows, 8U);
  }
  EXPECT_EQ(at(13, 1).vector_rows, 4U);  // the least bound
  {
    const Policy step = at(13, 2);  // joined: the solo rules do not hold
    EXPECT_FALSE(Disabled(step, "vecq_glu"));
    EXPECT_FALSE(Disabled(step, "vecq_inputs"));
    EXPECT_EQ(step.max_decode_rows, 16U);
    EXPECT_EQ(step.vector_rows, 0U);
  }
  EXPECT_TRUE(Disabled(at(17, 3), "vecq_inputs"));
  EXPECT_FALSE(Disabled(at(17, 3), "vecq_glu"));
  // Without rules, the policy itself.
  const Policy plain = ParsePolicy("max_decode_rows 16\nenable vecq_glu\n").value();
  EXPECT_EQ(ForStep(plain, 4096, 1).value(), plain);
}

TEST(PlannerPolicyTest, RanksAreTheDeviceClasses) {
  Policy p{.ranks = {{.device_class = "a", .implementation = "x", .rank = 0},
                     {.device_class = "b", .implementation = "y", .rank = 0}}};
  const auto ranks = RanksFor(p, "b");
  ASSERT_EQ(ranks.size(), 1U);
  EXPECT_EQ(ranks[0].implementation, "y");
  EXPECT_TRUE(RanksFor(p, "c").empty());
}

// ------------------------------------------------------- rewrite patterns

TEST(PlannerPatternTest, DirectBankFormulaDecomposesWithoutProofAndAllowsGeneralRecipes) {
  std::vector<ex::Implementation> implementations = {
      Fake("t.concat", Any(ir::Primitive(Op::kConcat))),
      Fake("t.attention", Any(ir::Primitive(Op::kAttention))),
      Fake("t.bank", {.op = ir::Fused(FusedKind::kStateBankAttention),
                      .priority = 1,
                      .needs_state_span = true})};
  const auto registry = Registry(implementations);
  implementations.push_back(Fake("t.general", Any(ir::Fused(FusedKind::kStateBankAttention))));
  const auto general = Registry(implementations);
  for (const bool state : {false, true}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto half = [](std::initializer_list<std::uint64_t> ne) {
      return ir::Dense(Encoding::kF16, ir::ShapeOf(ne));
    };
    const auto q = b.Input(F32({4, 1, 8}));
    const auto a = state ? b.State(half({4, 256}), {.tensor = 0}) : b.Input(half({4, 256}));
    const auto z = state ? b.State(half({4, 512}), {.tensor = 1}) : b.Input(half({4, 512}));
    const auto av = b.View(a, ir::ShapeOf({4, 1, 256}), {2, 8, 8, 2048}, 0);
    const auto zv = b.View(z, ir::ShapeOf({4, 1, 256}), {2, 8, 8, 4096}, 0);
    const auto mask = b.Input(half({512, 32}));
    b.Output(
        b.Fused(FusedKind::kStateBankAttention, std::array{q, av, zv, mask}, ir::AttnParams{})[0]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    auto fallback = Plan(graph->Clone(), registry, kDevice, {});
    ASSERT_TRUE(fallback) << (fallback ? "" : fallback.error().detail);
    EXPECT_EQ(fallback->decomposed, std::vector<std::string>{"fused.state_bank_attention"});
    const StateSpans malformed = [](std::span<const StateCellSlice>) {
      return std::optional<StateSpanFact>{{.bank = {.range = {.offset = 0, .bytes = 1},
                                                    .encoding = Encoding::kF16,
                                                    .cell_bytes = 8},
                                           .region_bytes = 6144}};
    };
    auto bad_fact = Plan(graph->Clone(), registry, kDevice, {}, {.state_spans = malformed});
    ASSERT_TRUE(bad_fact);
    EXPECT_EQ(bad_fact->decomposed, fallback->decomposed);
    auto ordinary = Plan(graph->Clone(), general, kDevice, {});
    ASSERT_TRUE(ordinary);
    EXPECT_TRUE(ordinary->decomposed.empty());
    ASSERT_EQ(ordinary->steps.size(), 1U);
    EXPECT_EQ(general.at(ordinary->steps.front().implementation).name, "t.general");
  }
}

TEST(PlannerPatternTest, StateBanksKeepAttentionParametersAndRefuseObservableCopies) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  implementations.push_back(Fake("t.attention", Any(ir::Primitive(Op::kAttention))));
  implementations.push_back(
      Fake("t.bank", {.op = ir::Fused(FusedKind::kStateBankAttention), .needs_state_span = true}));
  const auto registry = Registry(std::move(implementations));
  Policy on;
  on.enabled = {"state_bank_attention"};
  const SelectionView enabled(registry, kDevice, on, false, false);
  const Policy default_policy{.disabled = {"state_bank_attention"}};
  const SelectionView off(registry, kDevice, default_policy, false, false);
  // 0: canonical; others change exactly one proof premise.
  for (int mutation = 0; mutation < 14; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    b.SetOwner(0);
    const auto half = [](std::initializer_list<std::uint64_t> ne) {
      return ir::Dense(Encoding::kF16, ir::ShapeOf(ne));
    };
    ir::TensorId q;
    if (mutation == 12) {
      b.SetJoined();
      const auto joined_q = b.Input(F32({4, 5, 2}));
      b.SetOwner(0);
      q = b.View(joined_q, ir::ShapeOf({4, 2, 2}), {4, 16, 80, 160}, 48);
    } else {
      if (mutation == 13) b.SetOwner(1);
      q = b.Input(F32({4, 2, 2}));
      b.SetOwner(0);
    }
    const auto raw = b.State(half({mutation == 2 ? 8U : 4U, 256}), {.tensor = 0});
    const auto compressed = b.State(half({4, 256}), {.tensor = 1});
    const std::uint64_t raw_cells = mutation == 1 || mutation == 3 ? 255 : 256;
    const auto& rd = b.tensor(raw);
    const auto a = b.View(raw, ir::ShapeOf({4, 1, raw_cells}), {2, rd.nb[1], rd.nb[1], rd.nb[2]},
                          mutation == 3 ? 8 : 0);
    const auto z = b.View(compressed, ir::ShapeOf({4, 1, 256}), {2, 8, 8, 2048}, 0);
    const auto joined = b.Concat(a, z, 2);
    if (mutation == 4) b.Keep(joined);
    const auto keys = b.Permute(joined, {0, 2, 1, 3});
    const auto values = b.Permute(mutation == 5 ? b.Concat(a, z, 2) : joined, {0, 2, 1, 3});
    if (mutation == 6) b.Keep(values);
    if (mutation == 7 || mutation == 8) {
      // Mutate either state root through an alias between copy and Attention.
      const auto target = mutation == 8 ? compressed : raw;
      const auto alias = b.View(target, ir::ShapeOf({4, 256}), {2, 8, 2048, 2048}, 0);
      const auto replacement = b.Input(F32({4, 1}));
      const auto row = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
      b.CacheStore(alias, replacement, row);
    }
    const auto mask = b.Input(half({raw_cells + 256, 32}));
    const auto sinks = b.Input(F32({2}));
    const ir::AttnParams params{.scale = 0.25F,
                                .softcap = 2,
                                .max_bias = 4,
                                .window = 128,
                                .sinks = true,
                                .accumulate = ir::Accumulate::kF32,
                                .sparse_any = true,
                                .n_kv_max = 128};
    ir::TensorDesc rounded;
    rounded.format = half({4, 2, 2});
    const auto output =
        mutation == 9 ? b.Emit(ir::Primitive(Op::kAttention), ir::ToBytes(params),
                               std::array{q, keys, values, mask, sinks}, std::array{rounded})[0]
                      : b.Attention(q, keys, values, mask, sinks, params);
    b.Output(output);
    auto graph = std::move(b).Finish();
    if (mutation == 13) {
      ASSERT_FALSE(graph);  // the IR already rejects a foreign owner's query
      EXPECT_NE(graph.error().detail.find("reads segment 1 for owner 0"), std::string::npos);
      continue;
    }
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    const StateSpans proof =
        [=](std::span<const StateCellSlice> slices) -> std::optional<StateSpanFact> {
      if (mutation == 10 || slices.size() != 2) return std::nullopt;
      return StateSpanFact{.bank = {.range = {.offset = 4096, .bytes = 4096},
                                    .encoding = Encoding::kF16,
                                    .cell_bytes = mutation == 11 ? 10U : 8U},
                           .region_bytes = 16384};
    };
    const MatchContext context(*graph, enabled, nullptr, proof);
    EXPECT_EQ(fusions::StateBankAttentionMatch(context, graph->producer(output)).has_value(),
              mutation == 0 || mutation == 12);
    if (mutation != 0 && mutation != 12) continue;
    auto changed = ApplyPatterns(*graph, enabled, nullptr, proof);
    ASSERT_TRUE(changed);
    ASSERT_EQ(changed->applied.size(), 1U);
    const auto& result = changed->graph.node(changed->graph.producer(changed->graph.outputs()[0]));
    EXPECT_EQ(result.key, ir::Fused(FusedKind::kStateBankAttention));
    EXPECT_EQ(result.src[0], changed->tensors.at(q.v));  // exact joined owner view retained
    EXPECT_EQ(result.params, ir::ToBytes(params));       // every field, including sparse flags
    EXPECT_EQ(changed->applied[0].replaced.size(), 4U);  // concat, two views, attention
    auto disabled = ApplyPatterns(*graph, off, nullptr, proof);
    ASSERT_TRUE(disabled);
    EXPECT_TRUE(disabled->applied.empty());
    auto absent = ApplyPatterns(*graph, enabled);
    ASSERT_TRUE(absent);
    EXPECT_TRUE(absent->applied.empty());
    auto no_bank = Everything();
    no_bank.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
    no_bank.push_back(Fake("t.attention", Any(ir::Primitive(Op::kAttention))));
    const auto fallback_registry = Registry(std::move(no_bank));
    auto fallback = Plan(changed->graph.Clone(), fallback_registry, kDevice, on);
    ASSERT_TRUE(fallback) << (fallback ? "" : fallback.error().detail);
    EXPECT_EQ(fallback->decomposed, std::vector<std::string>{"fused.state_bank_attention"});
    const auto& old_attn =
        fallback->graph.node(fallback->graph.producer(fallback->graph.outputs()[0]));
    EXPECT_EQ(old_attn.key, ir::Primitive(Op::kAttention));
    EXPECT_EQ(old_attn.params, ir::ToBytes(params));
  }
}

TEST(PlannerPatternTest, GroupedOutputShapeComesFromItsWeightRatherThanACheckpoint) {
  ir::TensorDesc weight, heads;
  weight.format = F32({128, 384, 2});
  heads.format = F32({64, 4, 5});
  const std::array<const ir::TensorDesc*, 2> sources{&weight, &heads};
  const auto shape = ShapeOfNode(ir::Fused(FusedKind::kInverseRopeGroupedMatMul), sources, {});
  EXPECT_EQ(shape.rows, 5U);
  EXPECT_EQ(shape.k, 256U);
  EXPECT_EQ(shape.n, 768U);
}

// A product's rows are its input's second dimension alone (ne11), the count
// upstream's MMVQ routing compares with its batch bound (kernels/ggml
// capabilities.cc MmvqRouted), not every dimension past the first: a 3-D
// input of 4 rows in 3 batches routes as 4 rows.
TEST(PlannerPatternTest, ProductRowsAreTheInputsSecondDimensionOnly) {
  ir::TensorDesc weight, input;
  weight.format = F32({64, 32});
  input.format = F32({64, 4, 3});
  const std::array<const ir::TensorDesc*, 2> sources{&weight, &input};
  const auto shape = ShapeOfNode(ir::Primitive(Op::kMatMul), sources, {});
  EXPECT_EQ(shape.rows, 4U);
  EXPECT_EQ(shape.k, 64U);
  EXPECT_EQ(shape.n, 32U);
  // The fused GLU product reads its input as operand 2, the same way.
  const std::array<const ir::TensorDesc*, 3> glu{&weight, &weight, &input};
  const auto fused = ShapeOfNode(ir::Fused(FusedKind::kMatMulGlu), glu, {});
  EXPECT_EQ(fused.rows, 4U);
  EXPECT_EQ(fused.n, 32U);
}

// A grouped product (w [K, N, G], x [K, G, T]) presents its tokens, K and
// each group's N (L1), not the weight's extents.
TEST(PlannerPatternTest, GroupedProductRowsAreItsTokens) {
  ir::TensorDesc weight, input;
  weight.format = F32({64, 16, 3});
  input.format = F32({64, 3, 5});
  const std::array<const ir::TensorDesc*, 2> sources{&weight, &input};
  const auto shape = ShapeOfNode(ir::Fused(FusedKind::kGroupedMatMul), sources, {});
  EXPECT_EQ(shape.rows, 5U);
  EXPECT_EQ(shape.k, 64U);
  EXPECT_EQ(shape.n, 16U);
}

// What launches nothing is the trait table's structural rows.
TEST(PlannerPatternTest, LaunchesNothingIsTheStructuralRows) {
  for (const auto& traits : ir::PrimitiveTraits()) {
    SCOPED_TRACE(traits.name);
    EXPECT_EQ(LaunchesNothing(traits.key), traits.layout == ir::LayoutClass::kStructural);
  }
  for (const auto& traits : ir::FusedTraits()) EXPECT_FALSE(LaunchesNothing(traits.key));
  EXPECT_TRUE(LaunchesNothing(ir::Primitive(Op::kPermute)));
  EXPECT_FALSE(LaunchesNothing(ir::Primitive(Op::kCont)));
}

// A capability is told what an operand of a graph is: a whole bound weight
// (the leaf, or a reshape of all of it), state or a view of it (a K/V cache
// read), or something else.
TEST(PlannerSelectionTest, OperandBindingsNameWholeWeightsOnly) {
  ir::Builder b;
  const format::TensorFormat q8{
      .encoding = Encoding::kQ8_0, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({64, 48})};
  const TensorId leaf = b.Weight(q8, W(7));
  const TensorId grouped = b.Reshape(leaf, ir::ShapeOf({64, 16, 3}));
  const TensorId part = b.View(leaf, ir::ShapeOf({64, 32}), ir::NaturalStrides(q8), 68);
  const TensorId experts = b.Weight(q8, {.role = 8, .expert_array = true});
  const TensorId input = b.Input(F32({64, 3}));
  const TensorId reshaped_input = b.Reshape(input, ir::ShapeOf({64, 1, 3}));
  b.Output(b.Add(b.MatMul(leaf, input), b.MatMul(experts, input)));
  b.Output(b.MatMul(part, input));
  b.Output(b.Scale(reshaped_input, 2.0F));
  b.Output(b.MatMul(grouped, b.Input(F32({64, 2, 3}))));
  const format::TensorFormat f16_cache = ir::Dense(Encoding::kF16, ir::ShapeOf({64, 8}));
  const TensorId cache = b.State(f16_cache, {.tensor = 0});
  const TensorId cells =
      b.Permute(b.View(cache, ir::ShapeOf({16, 4, 8}),
                       ir::NaturalStrides(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 4, 8}))), 0),
                {0, 2, 1, 3});
  b.Output(b.MatMul(cells, b.Input(F32({16, 3, 4}))));
  const ir::Graph g = Finish(b);
  for (const TensorId state : {cache, cells})
    EXPECT_EQ(BindingOf(g, state).source, ex::OperandSource::kState);
  for (const TensorId whole : {leaf, grouped}) {
    const auto binding = BindingOf(g, whole);
    EXPECT_EQ(binding.source, ex::OperandSource::kWholeWeight);
    EXPECT_EQ(binding.stored.rank, 2);
    EXPECT_FALSE(binding.stored.expert_array);
  }
  EXPECT_TRUE(BindingOf(g, experts).stored.expert_array);
  for (const TensorId other : {part, input, reshaped_input, TensorId{}})
    EXPECT_EQ(BindingOf(g, other).source, ex::OperandSource::kOther);
}

// The registry's index by operation lists every implementation of it, and
// only those, in index order: a scan of it is a scan of the registry.
TEST(PlannerSelectionTest, RegistryIndexByOperationCoversExactlyItsImplementations) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.scale.second", Any(ir::Primitive(Op::kScale))));
  const auto registry = Registry(std::move(implementations));
  std::size_t listed = 0;
  std::vector<ir::OpKey> keys;
  for (std::size_t i = 0; i < registry.size(); ++i)
    if (registry.at(i).capability && !std::ranges::contains(keys, registry.at(i).capability->op))
      keys.push_back(registry.at(i).capability->op);
  for (const ir::OpKey key : keys) {
    const auto capable = registry.Capable(key);
    EXPECT_TRUE(std::ranges::is_sorted(capable));
    for (std::size_t i = 0; i < registry.size(); ++i) {
      const bool computes = registry.at(i).capability && registry.at(i).capability->op == key;
      EXPECT_EQ(std::ranges::contains(capable, i), computes) << registry.at(i).name;
    }
    listed += capable.size();
  }
  std::size_t declared = 0;
  for (std::size_t i = 0; i < registry.size(); ++i) declared += registry.at(i).capability ? 1 : 0;
  EXPECT_EQ(listed, declared);
  EXPECT_EQ(registry.Capable(ir::Primitive(Op::kScale)).size(), 2U);
  EXPECT_TRUE(registry.Capable(ir::Primitive(Op::kSoftMax)).empty());
}

TEST(PlannerPatternTest, GroupedOutputMatcherDelegatesSpecializedDimensionsToTheCandidate) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.outa", Any(ir::Fused(FusedKind::kInverseRopeGroupedMatMul))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (const auto encoding :
       {Encoding::kF32, Encoding::kBF16, Encoding::kQ8_0, Encoding::kNvfp4, Encoding::kMxfp8}) {
    SCOPED_TRACE(static_cast<int>(encoding));
    ir::Builder b;
    auto weight_format = F32({128, 384, 2});
    weight_format.encoding = encoding;
    weight_format.layout = encoding == Encoding::kQ8_0 ? llmp::format::Layout::kGgmlBlocks
                           : encoding == Encoding::kNvfp4 || encoding == Encoding::kMxfp8
                               ? llmp::format::Layout::kSplit
                               : llmp::format::Layout::kDense;
    const auto weight = b.Input(weight_format);
    const auto heads = b.Input(F32({64, 4, 5}));
    const auto positions = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({5})));
    const auto rotated =
        b.Rope(heads, positions, {},
               {.mode = ir::RopeMode::kNormal, .inverse = true, .dims = 32, .offset = 32});
    const auto reshaped = b.Reshape(rotated, ir::ShapeOf({128, 2, 5}));
    const auto low = b.MatMul(weight, b.Permute(reshaped, {0, 2, 1, 3}));
    const auto out = b.Cont(b.Permute(low, {0, 2, 1, 3}), ir::ShapeOf({768, 5}));
    b.Output(out);
    const auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    const auto match = fusions::InverseRopeGroupedMatMulMatch(
        MatchContext(*graph, selection, nullptr), graph->producer(out));
    EXPECT_TRUE(match);
    // No encoding is permission to fuse without an accepting implementation.
    const auto absent = Registry(Everything());
    const SelectionView unavailable(absent, kDevice, policy, false, false);
    EXPECT_FALSE(fusions::InverseRopeGroupedMatMulMatch(MatchContext(*graph, unavailable, nullptr),
                                                        graph->producer(out)));
  }
}

TEST(PlannerPatternTest, Dsv4QHeadChecksTailOwnershipSideReadersAndInterveningWrites) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.dsv4_qhead", Any(ir::Fused(FusedKind::kRmsNormMulRope))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{.disabled = {"rms_norm_rope_tail"}};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (int mutation = 0; mutation <= 10; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    b.SetComponent(1);
    const TensorId root = mutation == 5
                              ? b.State(F32({512, 6}), ir::StateRef{})
                              : b.Input(ir::Dense(mutation == 8 ? Encoding::kF16 : Encoding::kF32,
                                                  ir::ShapeOf({512, 6})));
    const TensorId q = b.Reshape(root, ir::ShapeOf({512, 2, 3}));
    const TensorId positions = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
    ir::TensorDesc rounded;
    rounded.format = ir::Dense(Encoding::kF16, ir::ShapeOf({512, 2, 3}));
    const TensorId normalized = mutation == 9 ? b.Emit(ir::Primitive(Op::kRmsNorm),
                                                       ir::ToBytes(ir::NormParams{.eps = 1e-6F}),
                                                       std::array{q}, std::array{rounded})[0]
                                              : b.RmsNorm(q, 1e-6F);
    if (mutation == 4) b.Keep(normalized);
    if (mutation == 5) {
      const TensorId replacement = b.Input(F32({512, 1}));
      const TensorId cell = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
      b.CacheStore(root, replacement, cell);
    }
    const TensorId frequency = mutation == 7 ? b.Input(F32({32})) : TensorId{};
    if (mutation == 6) b.SetComponent(2);
    const ir::RopeParams rope{.mode = mutation == 2 ? ir::RopeMode::kNeox : ir::RopeMode::kNormal,
                              .inverse = mutation == 3,
                              .dims = 64,
                              .offset = mutation == 1 ? 446U : 448U,
                              .original_context = 65536,
                              .base = 1000000.0F,
                              .scale = 0.125F,
                              .ext_factor = 1.0F,
                              .attn_factor = 1.25F};
    ir::TensorDesc result_desc;
    result_desc.format =
        ir::Dense(mutation == 10 ? Encoding::kF16 : Encoding::kF32, ir::ShapeOf({512, 2, 3}));
    const TensorId out =
        b.Emit(ir::Primitive(Op::kRope), ir::ToBytes(rope),
               std::array{normalized, positions, frequency}, std::array{result_desc})[0];
    b.Output(out);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g) << (g ? "" : g.error().detail);
    const MatchContext c(*g, selection, nullptr);
    EXPECT_EQ(fusions::RmsNormRopeTailMatch(c, g->producer(out)).has_value(), mutation == 0);
    if (mutation != 0) continue;
    Policy on;
    on.enabled = {"rms_norm_rope_tail"};
    const SelectionView enabled(registry, kDevice, on, false, false);
    auto rewritten = ApplyPatterns(*g, enabled, nullptr);
    ASSERT_TRUE(rewritten) << (rewritten ? "" : rewritten.error().detail);
    ASSERT_EQ(rewritten->applied.size(), 1U);
    EXPECT_EQ(rewritten->applied[0].pattern, "rms_norm_rope_tail");
    const auto& result =
        rewritten->graph.node(rewritten->graph.producer(rewritten->graph.outputs()[0]));
    EXPECT_EQ(result.key, ir::Fused(FusedKind::kRmsNormMulRope));
    const auto params = result.Params<ir::NormRopeParams>();
    EXPECT_EQ(ir::ToBytes(params.rope), g->node(g->producer(out)).params);
    EXPECT_EQ(params.eps, 1e-6F);
    auto disabled = ApplyPatterns(*g, selection, nullptr);
    ASSERT_TRUE(disabled);
    EXPECT_TRUE(disabled->applied.empty());
    const auto primitive_registry = Registry();
    const SelectionView unavailable(primitive_registry, kDevice, on, false, false);
    EXPECT_FALSE(
        fusions::RmsNormRopeTailMatch(MatchContext(*g, unavailable, nullptr), g->producer(out)));
  }
}

TEST(PlannerPatternTest, Dsv4HcPreChecksTheFullCarryAndPrimitiveArithmetic) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (int mutation = 0; mutation <= 10; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    b.SetComponent(1);
    b.SetOwner(0);
    const TensorId x =
        mutation == 7 ? b.State(F32({8, 4, 3}), ir::StateRef{}) : b.Input(F32({8, 4, 3}));
    const TensorId fn = b.Weight(F32({32, 24}), ir::WeightRef{});
    const TensorId scale = b.Weight(F32({3}), ir::WeightRef{.role = 1});
    const TensorId base = b.Weight(F32({24}), ir::WeightRef{.role = 2});
    const TensorId norm_weight =
        mutation == 10 ? b.Input(F32({8})) : b.Weight(F32({8}), ir::WeightRef{.role = 3});
    const TensorId mixes =
        b.MatMul(fn, b.RmsNorm(b.Reshape(x, ir::ShapeOf({32, 3})), mutation == 1 ? 1e-3F : 1e-6F));
    const auto run = [&](std::uint64_t first) {
      return b.View(mixes, ir::ShapeOf({4, 3}), {4, 96, 288, 288}, first * 4);
    };
    const auto sub = [&](TensorId t, std::uint64_t n, std::uint64_t first) {
      return b.View(t, ir::ShapeOf({n}), {4, n * 4, n * 4, n * 4}, first * 4);
    };
    TensorId post = b.Mul(run(4), sub(scale, 1, 1));
    post = b.Scale(b.Unary(b.Add(post, sub(base, 4, 4)), ir::UnaryFn::kSigmoid),
                   mutation == 3 ? 3.0F : 2.0F);
    const TensorId comb =
        b.HcMix(mixes, mutation == 5 ? b.Input(F32({3})) : scale, base,
                {.mix = ir::HcMixKind::kSinkhorn, .streams = 4, .iterations = 5, .eps = 1e-5F});
    if (mutation == 6) b.Keep(mixes);
    if (mutation == 7) {
      const TensorId replacement = b.Input(F32({8, 1, 3}));
      const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1, 3})));
      b.CacheStore(x, replacement, idx);
    }
    if (mutation == 9) b.Output(b.Add(post, post));
    TensorId pre = b.Mul(run(0), sub(scale, 1, 0));
    pre = b.Scale(b.Unary(b.Add(pre, sub(base, 4, 0)), ir::UnaryFn::kSigmoid), 1.0F,
                  mutation == 2 ? 1e-4F : 1e-5F);
    if (mutation == 8) b.SetComponent(2);
    const TensorId folded = b.HcPre(mutation == 4 ? b.Input(F32({8, 4, 3})) : x, pre,
                                    {.fold = ir::HcFold::kWeights, .streams = 4});
    const TensorId out = b.Mul(b.RmsNorm(folded, 1e-6F), norm_weight);
    for (const TensorId t : {out, post, comb}) b.Output(t);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g) << (g ? "" : g.error().detail);
    const MatchContext c(*g, selection, nullptr);
    EXPECT_EQ(fusions::SinkhornHcPreMatch(c, g->producer(out)).has_value(), mutation == 0);
    if (mutation != 0) continue;
    Policy on;
    on.enabled = {"sinkhorn_hc_pre"};
    CheckMatcherRewrites("sinkhorn_hc_pre", *g, registry, &on);
    const SelectionView enabled(registry, kDevice, on, false, false);
    auto rewritten = ApplyPatterns(*g, enabled, nullptr);
    ASSERT_TRUE(rewritten) << (rewritten ? "" : rewritten.error().detail);
    ASSERT_EQ(rewritten->applied.size(), 1U);
    EXPECT_EQ(rewritten->applied[0].pattern, "sinkhorn_hc_pre");
    const auto& node =
        rewritten->graph.node(rewritten->graph.producer(rewritten->graph.outputs()[0]));
    EXPECT_EQ(node.key, ir::Fused(FusedKind::kSinkhornHcPre));
    EXPECT_EQ(node.nout, 3);
    for (const TensorId t : node.outputs())
      EXPECT_TRUE(ir::IsContiguous(rewritten->graph.tensor(t)));
  }
}

TEST(PlannerPatternTest, Dsv4HcPostPreservesBothOutputsAcrossComponentBoundaries) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.dsv4_hc_post", Any(ir::Fused(FusedKind::kHcNormPost))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (int example = 0; example < 12; ++example) {
    const int mutation = example < 10 ? example : 0;
    const auto rows = example == 10 ? 1U : (example == 11 ? 1024U : 3U);
    SCOPED_TRACE(mutation);
    ir::Builder b;
    b.SetComponent(1);
    b.SetOwner(0);
    const auto input = [&](int strided, std::uint64_t width, std::uint64_t inner) {
      const auto root = b.Input(F32({width * (mutation == strided ? 2U : 1U), inner, rows}));
      return mutation == strided
                 ? b.View(root, ir::ShapeOf({width, inner, rows}), b.tensor(root).nb, 0)
                 : root;
    };
    const TensorId x = input(6, 8, 4);
    const TensorId y = b.Reshape(b.Input(F32({mutation == 7 ? 16U : 8U, rows})),
                                 ir::ShapeOf({mutation == 7 ? 16U : 8U, rows}));
    const TensorId yy = mutation == 7 ? b.View(y, ir::ShapeOf({8, rows}), b.tensor(y).nb, 0) : y;
    const TensorId p_root = b.Input(F32({mutation == 8 ? 8U : 4U, rows}));
    const TensorId p =
        mutation == 8 ? b.View(p_root, ir::ShapeOf({4, rows}), b.tensor(p_root).nb, 0) : p_root;
    const TensorId c = mutation == 1 ? TensorId{} : input(9, 4, 4);
    const TensorId post = b.HcPost(yy, x, p, c, {.streams = 4});
    b.SetComponent(2);
    if (mutation == 2) b.SetJoined();
    const TensorId flat = mutation == 3 ? post : b.Reshape(post, ir::ShapeOf({32, rows}));
    if (mutation == 4) b.Keep(flat);
    if (mutation == 5) b.SetComponent(3);
    const TensorId norm = b.RmsNorm(flat, 1e-6F);
    b.Output(post);
    b.Output(norm);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g) << (g ? "" : g.error().detail);
    EXPECT_EQ(fusions::HcPostFlatNormMatch(MatchContext(*g, selection, nullptr), g->producer(norm))
                  .has_value(),
              mutation == 0);
    if (mutation != 0) continue;
    Policy on;
    on.enabled = {"hc_post_flat_norm"};
    const SelectionView enabled(registry, kDevice, on, false, false);
    auto rewritten = ApplyPatterns(*g, enabled, nullptr);
    ASSERT_TRUE(rewritten) << (rewritten ? "" : rewritten.error().detail);
    ASSERT_EQ(rewritten->applied.size(), 1U);
    EXPECT_EQ(rewritten->applied[0].pattern, "hc_post_flat_norm");
    CheckMatcherRewrites("hc_post_flat_norm", *g, registry, &on);
    EXPECT_EQ(rewritten->graph.producer(rewritten->graph.outputs()[0]),
              rewritten->graph.producer(rewritten->graph.outputs()[1]));
  }
}

TEST(PlannerPatternTest, SinkhornHcCorridorFusesPostAndMixAcrossDecodeAndPrefill) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  implementations.push_back(Fake("t.dsv4_hc_post", Any(ir::Fused(FusedKind::kHcNormPost))));
  implementations.push_back(
      Fake("t.sinkhorn_post_pre", Any(ir::Fused(FusedKind::kSinkhornHcPostPre))));
  const auto registry = Registry(std::move(implementations));

  const auto build_post_pre = [&](std::uint64_t rows, int mutation) {
    ir::Builder b;
    b.SetComponent(1);
    constexpr std::uint64_t width = 8, hc = 4, mixes = 24;
    const TensorId y_root = b.Input(F32({width * (mutation == 1 ? 2U : 1U), rows}));
    const TensorId y =
        mutation == 1 ? b.View(y_root, ir::ShapeOf({width, rows}), b.tensor(y_root).nb, 0) : y_root;
    const TensorId x = b.Input(F32({width, hc, rows}));
    const TensorId pin = b.Input(F32({hc, rows}));
    const TensorId cin = mutation == 2 ? TensorId{} : b.Input(F32({hc, hc, rows}));
    const TensorId h_out = b.HcPost(y, x, pin, cin, {.streams = 4});
    if (mutation == 5) {
      // Simulate DFlash2 TapPoint::kStreamMean + CacheStore between HcPost and next SinkhornEmit,
      // with layer l+1 Op::kWeight leaves emitted afterward so Building::Pull must pull them.
      b.SetComponent(0);
      const auto hd = b.tensor(h_out);
      const format::Shape one = ir::ShapeOf({width, rows});
      const std::array<std::uint64_t, 4> nb{hd.nb[0], hd.nb[2], hd.nb[2] * rows, hd.nb[2] * rows};
      TensorId tap_sum = b.View(h_out, one, nb, 0);
      for (std::uint64_t st = 1; st < hc; ++st) {
        tap_sum = b.Add(tap_sum, b.View(h_out, one, nb, st * hd.nb[1]));
      }
      const TensorId tap = b.Scale(tap_sum, 0.25F);
      const TensorId tap_cache = b.State(F32({width, rows}), {});
      const TensorId tap_idx = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({rows})));
      (void)b.CacheStore(tap_cache, tap, tap_idx);
    }
    b.SetComponent(2);
    const TensorId fn = b.Weight(F32({width * hc, mixes}), {.role = 0});
    const TensorId scale = b.Weight(F32({3}), {.role = 1});
    const TensorId base = b.Weight(F32({mixes}), {.role = 2});
    const TensorId norm = b.Weight(F32({width}), {.role = 3});
    const ir::SinkhornPreParams params{
        .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 20};
    if (mutation == 3) {
      // Escaped intermediate `mixes` must refuse both decode Round-0 and corridor fusion.
      const TensorId flat = b.Reshape(h_out, ir::ShapeOf({width * hc, rows}));
      const TensorId mm = b.MatMul(fn, b.RmsNorm(flat, 1e-5F));
      const auto md = b.tensor(mm);
      const auto run = [&](std::uint64_t f) {
        return b.View(mm, ir::ShapeOf({hc, rows}),
                      std::array{md.nb[0], md.nb[1], md.nb[1] * rows, md.nb[1] * rows},
                      f * md.nb[0]);
      };
      const auto sl = [&](std::uint64_t f, std::uint64_t k) {
        const auto d = b.tensor(base);
        return b.View(base, ir::ShapeOf({k}),
                      std::array{d.nb[0], d.nb[0] * k, d.nb[0] * k, d.nb[0] * k}, f * d.nb[0]);
      };
      const auto sc = [&](std::uint64_t f) {
        const auto d = b.tensor(scale);
        return b.View(scale, ir::ShapeOf({1}), std::array{d.nb[0], d.nb[0], d.nb[0], d.nb[0]},
                      f * d.nb[0]);
      };
      const TensorId post =
          b.Scale(b.Unary(b.Add(b.Mul(run(hc), sc(1)), sl(hc, hc)), ir::UnaryFn::kSigmoid), 2.0F);
      const TensorId comb =
          b.HcMix(mm, scale, base,
                  {.mix = ir::HcMixKind::kSinkhorn, .streams = 4, .iterations = 20, .eps = 1e-6F});
      const TensorId pre = b.Scale(
          b.Unary(b.Add(b.Mul(run(0), sc(0)), sl(0, hc)), ir::UnaryFn::kSigmoid), 1.0F, 1e-6F);
      const TensorId normed =
          b.Mul(b.RmsNorm(b.HcPre(h_out, pre, {.fold = ir::HcFold::kWeights, .streams = 4}), 1e-5F),
                norm);
      b.Output(h_out);
      b.Output(normed);
      b.Output(post);
      b.Output(comb);
      b.Output(mm);
    } else {
      const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(params),
                                      std::array{h_out, fn, scale, base, norm}, {});
      if (mutation == 4) b.Keep(h_out);
      b.Output(h_out);
      for (const TensorId o : outs.span()) b.Output(o);
    }
    return std::move(b).Finish();
  };

  for (const std::uint64_t rows : {4ULL, 32ULL}) {
    SCOPED_TRACE(rows);
    for (int mutation = 0; mutation <= 5; ++mutation) {
      SCOPED_TRACE(mutation);
      auto g = build_post_pre(rows, mutation);
      ASSERT_TRUE(g) << (g ? "" : g.error().detail);
      Policy policy;
      policy.max_decode_rows = 16;
      const SelectionView view(registry, kDevice, policy, false, false);
      auto rewritten = ApplyPatterns(*g, view, nullptr);
      ASSERT_TRUE(rewritten) << (rewritten ? "" : rewritten.error().detail);
      const auto corridor_count = std::ranges::count_if(
          rewritten->applied, [](const auto& a) { return a.pattern == "sinkhorn_hc_corridor"; });
      // mutation 1 (strided y), 2 (missing comb_in), 3 (escaped mixes) refuse;
      // mutation 0, 4 (kept H_out), 5 (DFlash2 TapOfStreams + CacheStore on H_out) fuse.
      const bool expect_fused = (mutation == 0 || mutation == 4 || mutation == 5);
      EXPECT_EQ(corridor_count > 0, expect_fused);
      if (expect_fused) {
        const ir::NodeId prod = rewritten->graph.producer(rewritten->graph.outputs()[0]);
        EXPECT_EQ(rewritten->graph.node(prod).key, ir::Fused(FusedKind::kSinkhornHcPostPre));
        for (std::size_t i = 0; i < 4; ++i) {
          EXPECT_EQ(rewritten->graph.producer(rewritten->graph.outputs()[i]), prod);
        }
        if (rows == 32 && mutation == 0) {
          Policy on;
          on.enabled = {"sinkhorn_hc_corridor"};
          CheckMatcherRewrites("sinkhorn_hc_corridor", *g, registry, &on);
        }
      }
    }
  }
}

TEST(PlannerPatternTest, SinkhornHcInitCorridorFusesInitAcrossPrefillAndRefusesEscaped) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  implementations.push_back(Fake("t.sinkhorn_init", Any(ir::Fused(FusedKind::kSinkhornHcInit))));
  const auto registry = Registry(std::move(implementations));

  for (int mutation = 0; mutation <= 2; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    constexpr std::uint64_t width = 8, hc = 4, mixes = 24, rows = 32;
    const TensorId x = b.Input(F32({width, hc, rows}));
    const TensorId fn = b.Weight(F32({width * hc, mixes}), {.role = 0});
    const TensorId scale = b.Weight(F32({3}), {.role = 1});
    const TensorId base = b.Weight(F32({mixes}), {.role = 2});
    const TensorId norm = b.Weight(F32({width}), {.role = 3});
    const ir::SinkhornPreParams params{
        .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 20};
    const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(params),
                                    std::array{x, fn, scale, base, norm}, {});
    for (const TensorId o : outs.span()) b.Output(o);
    auto g = std::move(b).Finish();
    ASSERT_TRUE(g) << (g ? "" : g.error().detail);
    if (mutation == 1) {
      // Rebuild with kept intermediate reshape output.
      ir::Builder b2;
      const TensorId x2 = b2.Input(F32({width, hc, rows}));
      const TensorId fn2 = b2.Weight(F32({width * hc, mixes}), {.role = 0});
      const TensorId sc2 = b2.Weight(F32({3}), {.role = 1});
      const TensorId bs2 = b2.Weight(F32({mixes}), {.role = 2});
      const TensorId n2 = b2.Weight(F32({width}), {.role = 3});
      const TensorId flat = b2.Reshape(x2, ir::ShapeOf({width * hc, rows}));
      b2.Keep(flat);
      const TensorId mm = b2.MatMul(fn2, b2.RmsNorm(flat, 1e-5F));
      const auto md = b2.tensor(mm);
      const auto run = [&](std::uint64_t f) {
        return b2.View(mm, ir::ShapeOf({hc, rows}),
                       std::array{md.nb[0], md.nb[1], md.nb[1] * rows, md.nb[1] * rows},
                       f * md.nb[0]);
      };
      const auto sl = [&](std::uint64_t f, std::uint64_t k) {
        const auto d = b2.tensor(bs2);
        return b2.View(bs2, ir::ShapeOf({k}),
                       std::array{d.nb[0], d.nb[0] * k, d.nb[0] * k, d.nb[0] * k}, f * d.nb[0]);
      };
      const auto sc = [&](std::uint64_t f) {
        const auto d = b2.tensor(sc2);
        return b2.View(sc2, ir::ShapeOf({1}), std::array{d.nb[0], d.nb[0], d.nb[0], d.nb[0]},
                       f * d.nb[0]);
      };
      TensorId post = b2.Scale(
          b2.Unary(b2.Add(b2.Mul(run(hc), sc(1)), sl(hc, hc)), ir::UnaryFn::kSigmoid), 2.0F);
      const TensorId comb =
          b2.HcMix(mm, sc2, bs2,
                   {.mix = ir::HcMixKind::kSinkhorn, .streams = 4, .iterations = 20, .eps = 1e-6F});
      TensorId pre = b2.Scale(
          b2.Unary(b2.Add(b2.Mul(run(0), sc(0)), sl(0, hc)), ir::UnaryFn::kSigmoid), 1.0F, 1e-6F);
      b2.Output(b2.Mul(
          b2.RmsNorm(b2.HcPre(x2, pre, {.fold = ir::HcFold::kWeights, .streams = 4}), 1e-5F), n2));
      b2.Output(post);
      b2.Output(comb);
      g = std::move(b2).Finish();
      ASSERT_TRUE(g) << g.error().detail;
    } else if (mutation == 2) {
      // Strided x must be refused.
      ir::Builder b2;
      const TensorId x_root = b2.Input(F32({width * 2, hc, rows}));
      const TensorId x2 = b2.View(x_root, ir::ShapeOf({width, hc, rows}), b2.tensor(x_root).nb, 0);
      const TensorId fn2 = b2.Weight(F32({width * hc, mixes}), {.role = 0});
      const TensorId sc2 = b2.Weight(F32({3}), {.role = 1});
      const TensorId bs2 = b2.Weight(F32({mixes}), {.role = 2});
      const TensorId n2 = b2.Weight(F32({width}), {.role = 3});
      const auto outs2 = ir::Decompose(b2, ir::Fused(FusedKind::kSinkhornHcPre),
                                       ir::ToBytes(params), std::array{x2, fn2, sc2, bs2, n2}, {});
      for (const TensorId o : outs2.span()) b2.Output(o);
      g = std::move(b2).Finish();
      ASSERT_TRUE(g) << g.error().detail;
    }

    Policy policy;
    policy.max_decode_rows = 16;
    const SelectionView view(registry, kDevice, policy, false, false);
    auto rewritten = ApplyPatterns(*g, view, nullptr);
    ASSERT_TRUE(rewritten) << (rewritten ? "" : rewritten.error().detail);
    const auto init_count = std::ranges::count_if(
        rewritten->applied, [](const auto& a) { return a.pattern == "sinkhorn_hc_init_corridor"; });
    EXPECT_EQ(init_count > 0, mutation == 0);
    if (mutation == 0) {
      const ir::NodeId prod = rewritten->graph.producer(rewritten->graph.outputs()[0]);
      EXPECT_EQ(rewritten->graph.node(prod).key, ir::Fused(FusedKind::kSinkhornHcInit));
      Policy on;
      on.enabled = {"sinkhorn_hc_init_corridor"};
      CheckMatcherRewrites("sinkhorn_hc_init_corridor", *g, registry, &on);
    }
  }
}

TEST(PlannerPatternTest, SinkhornHcCorridorFusesF16IoAndAbsorbsConverts) {
  std::vector<ex::Implementation> implementations;
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  implementations.push_back(
      Fake("t.sinkhorn_post_pre", Any(ir::Fused(FusedKind::kSinkhornHcPostPre))));
  implementations.push_back(Fake("t.sinkhorn_init", Any(ir::Fused(FusedKind::kSinkhornHcInit))));
  for (const Op op :
       {Op::kHcPost, Op::kHcPre, Op::kHcMix, Op::kRmsNorm, Op::kMul, Op::kAdd, Op::kScale,
        Op::kUnary, Op::kReshape, Op::kView, Op::kRepeat, Op::kConcat, Op::kConvert}) {
    implementations.push_back(
        Fake(std::format("t.prim.{}", static_cast<int>(op)), Any(ir::Primitive(op))));
  }
  const ex::Registry registry = Registry(std::move(implementations));

  constexpr std::uint64_t kW = 64;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = static_cast<std::uint32_t>(kHc), .eps = 1e-6F, .hc_eps = 1e-6F, .iterations = 20};

  const auto run_post_pre = [&](bool y_via_convert, bool normed_via_convert,
                                bool extra_sibling_convert, bool extra_f32_reader,
                                bool observe_y_conv, bool bf16 = false) {
    ir::Builder b;
    const auto y_raw = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 4})));
    const auto residual = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 4})));
    const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 4})));
    const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 4})));
    const TensorId y = y_via_convert ? b.Convert(y_raw, Encoding::kF32) : y_raw;
    if (observe_y_conv && y_via_convert) b.Output(y);
    const TensorId post =
        b.HcPost(y, residual, post_in, comb_in, {.streams = static_cast<std::uint32_t>(kHc)});
    const auto fn = b.Weight(
        ir::Dense(bf16 ? Encoding::kBF16 : Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), W(0));
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), W(1));
    const auto base = bf16
                          ? b.Convert(b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({kM})), W(2)),
                                      Encoding::kF32)
                          : b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), W(2));
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), W(3));
    const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                                    std::array{post, fn, scale, base, norm}, {});
    b.Output(post);
    const auto out_span = outs.span();
    if (normed_via_convert) {
      b.Output(b.Convert(out_span[0], Encoding::kF16));
      if (extra_sibling_convert) b.Output(b.Convert(out_span[0], Encoding::kF16));
      if (extra_f32_reader) b.Output(out_span[0]);
    } else {
      b.Output(out_span[0]);
    }
    b.Output(out_span[1]);
    b.Output(out_span[2]);
    auto g = Finish(b);
    Policy policy;
    policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor"};
    Canonicalize(policy);
    const SelectionView view(registry, kDevice, policy, false, false);
    return ApplyPatterns(g, view);
  };

  {
    const auto rewritten = run_post_pre(false, true, false, false, false, true);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    EXPECT_TRUE(
        std::ranges::contains(rewritten->applied, "sinkhorn_hc_corridor", &Applied::pattern));
  }

  // Direct F16 y + single Convert(normed, F16).
  {
    const auto rewritten = run_post_pre(false, true, false, false, false);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    EXPECT_TRUE(
        std::ranges::contains(rewritten->applied, "sinkhorn_hc_corridor", &Applied::pattern));
    for (const auto& node : rewritten->graph.nodes()) {
      EXPECT_NE(node.key, ir::Primitive(Op::kConvert));
      if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
        EXPECT_EQ(rewritten->graph.tensor(node.src[0]).format.encoding, Encoding::kF16);
        EXPECT_EQ(rewritten->graph.tensor(node.out[0]).format.encoding, Encoding::kF32);
        EXPECT_EQ(rewritten->graph.tensor(node.out[1]).format.encoding, Encoding::kF16);
      }
    }
  }

  // Upstream Convert(y_f16, F32) + two sibling Convert(normed, F16) readers absorbed.
  {
    const auto rewritten = run_post_pre(true, true, true, false, false);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    EXPECT_TRUE(
        std::ranges::contains(rewritten->applied, "sinkhorn_hc_corridor", &Applied::pattern));
    for (const auto& node : rewritten->graph.nodes()) {
      EXPECT_NE(node.key, ir::Primitive(Op::kConvert));
      if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
        EXPECT_EQ(rewritten->graph.tensor(node.src[0]).format.encoding, Encoding::kF16);
        EXPECT_EQ(rewritten->graph.tensor(node.out[0]).format.encoding, Encoding::kF32);
        EXPECT_EQ(rewritten->graph.tensor(node.out[1]).format.encoding, Encoding::kF16);
      }
    }
  }

  // External F32 readers on y and normed keep both ends of kSinkhornHcPostPre in F32.
  {
    const auto rewritten = run_post_pre(true, true, false, true, true);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    EXPECT_TRUE(
        std::ranges::contains(rewritten->applied, "sinkhorn_hc_corridor", &Applied::pattern));
    bool saw_post_pre = false;
    for (const auto& node : rewritten->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
        saw_post_pre = true;
        EXPECT_EQ(rewritten->graph.tensor(node.src[0]).format.encoding, Encoding::kF32);
        EXPECT_EQ(rewritten->graph.tensor(node.out[0]).format.encoding, Encoding::kF32);
        EXPECT_EQ(rewritten->graph.tensor(node.out[1]).format.encoding, Encoding::kF32);
      }
    }
    EXPECT_TRUE(saw_post_pre);
  }

  // Init corridor absorbs trailing Convert(normed, F16) when exclusive, keeps F32 if observed.
  for (const bool extra_f32_reader : {false, true}) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 4})));
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), W(0));
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), W(1));
    const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), W(2));
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), W(3));
    const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                                    std::array{x, fn, scale, base, norm}, {});
    const auto out_span = outs.span();
    b.Output(b.Convert(out_span[0], Encoding::kF16));
    if (extra_f32_reader) b.Output(out_span[0]);
    b.Output(out_span[1]);
    b.Output(out_span[2]);
    auto g = Finish(b);
    Policy policy;
    policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_init_corridor"};
    Canonicalize(policy);
    const SelectionView view(registry, kDevice, policy, false, false);
    const auto rewritten = ApplyPatterns(g, view);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    bool saw_init = false;
    for (const auto& node : rewritten->graph.nodes()) {
      if (!extra_f32_reader) EXPECT_NE(node.key, ir::Primitive(Op::kConvert));
      if (node.key == ir::Fused(FusedKind::kSinkhornHcInit)) {
        saw_init = true;
        EXPECT_EQ(rewritten->graph.tensor(node.out[0]).format.encoding,
                  extra_f32_reader ? Encoding::kF32 : Encoding::kF16);
      }
    }
    EXPECT_TRUE(saw_init);
  }
}

TEST(PlannerPatternTest, SinkhornHcCorridorDualNormedAndReshapedYUnwrap) {
  std::vector<ex::Implementation> implementations;
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  implementations.push_back(
      Fake("t.sinkhorn_post_pre", Any(ir::Fused(FusedKind::kSinkhornHcPostPre))));
  implementations.push_back(Fake("t.sinkhorn_init", Any(ir::Fused(FusedKind::kSinkhornHcInit))));
  for (const Op op :
       {Op::kHcPost, Op::kHcPre, Op::kHcMix, Op::kRmsNorm, Op::kMul, Op::kAdd, Op::kScale,
        Op::kUnary, Op::kReshape, Op::kView, Op::kRepeat, Op::kConcat, Op::kConvert, Op::kMatMul}) {
    implementations.push_back(
        Fake(std::format("t.prim.{}", static_cast<int>(op)), Any(ir::Primitive(op))));
  }
  const ex::Registry registry = Registry(std::move(implementations));
  constexpr std::uint64_t kW = 256;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 5};

  auto W = [](std::uint16_t role) { return ir::WeightRef{.component = 1, .role = role}; };

  // Mixed readers on normed_out: an internal F32 MatMul + Convert(F32->F16), plus wrapped y_raw
  // Reshape -> Convert(F16->F32) -> Reshape into HcPost.
  ir::Builder b;
  const auto y_raw = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 4})));
  const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 4})));
  const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 4})));
  const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 4})));
  const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), W(0));
  const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), W(1));
  const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), W(2));
  const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), W(3));
  const auto w_router = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 16})), W(4));
  const auto y_mid_f16 = b.Reshape(y_raw, ir::ShapeOf({kW, 4}));
  const auto y_conv = b.Convert(y_mid_f16, Encoding::kF32);
  const auto y_f32 = b.Reshape(y_conv, ir::ShapeOf({kW, 4}));
  const auto h_out = b.HcPost(y_f32, x, post_in, comb_in, {.streams = 4});
  const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                                  std::array{h_out, fn, scale, base, norm}, {});
  const auto out_span = outs.span();
  b.Output(h_out);
  b.Output(b.MatMul(w_router, out_span[0]));
  b.Output(b.Convert(out_span[0], Encoding::kF16));
  b.Output(out_span[1]);
  b.Output(out_span[2]);
  auto g = Finish(b);
  Policy policy;
  policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor"};
  Canonicalize(policy);
  const SelectionView view(registry, kDevice, policy, false, false);
  const auto rewritten = ApplyPatterns(g, view);
  ASSERT_TRUE(rewritten) << rewritten.error().detail;
  bool saw_post_pre = false;
  for (const auto& node : rewritten->graph.nodes()) {
    EXPECT_NE(node.key, ir::Primitive(Op::kConvert));
    if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
      saw_post_pre = true;
      EXPECT_EQ(node.nout, 5U);
      const auto sp = node.Params<ir::SinkhornPreParams>();
      EXPECT_TRUE(sp.dual_normed);
      EXPECT_EQ(rewritten->graph.tensor(node.src[0]).format.encoding, Encoding::kF16);
      EXPECT_EQ(rewritten->graph.tensor(node.out[0]).format.encoding, Encoding::kF32);
      EXPECT_EQ(rewritten->graph.tensor(node.out[1]).format.encoding, Encoding::kF32);
      EXPECT_EQ(rewritten->graph.tensor(node.out[4]).format.encoding, Encoding::kF16);
    }
  }
  EXPECT_TRUE(saw_post_pre);
}

TEST(PlannerPatternTest, SinkhornHcCorridorRebindsTrellisMatMulIdWhileKeepingRouterF32) {
  static constexpr std::array kF32Only = {Encoding::kF32};
  static constexpr std::array kF16Only = {Encoding::kF16};
  static constexpr std::array kI32Only = {Encoding::kI32};
  static constexpr std::array kTrellisOnly = {Encoding::kExl3Trellis};
  static constexpr std::array kTilesOnly = {format::Layout::kExl3Tiles};
  static constexpr std::array kTrellisMatMulIdRules = {
      ex::OperandRule{.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      ex::OperandRule{.operand = 1, .encodings = kF16Only},
      ex::OperandRule{.operand = 2, .encodings = kI32Only},
      ex::OperandRule{.operand = ex::kOutputOperand, .encodings = kF32Only}};
  static constexpr std::array kTrellisRoutedRules = {
      ex::OperandRule{.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      ex::OperandRule{.operand = 1, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      ex::OperandRule{.operand = 2, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      ex::OperandRule{.operand = 3, .encodings = kF16Only},
      ex::OperandRule{.operand = 4, .encodings = kI32Only},
      ex::OperandRule{.operand = 5, .encodings = kF32Only},
      ex::OperandRule{.operand = ex::kOutputOperand, .encodings = kF32Only}};
  std::vector<ex::Implementation> implementations;
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  implementations.push_back(
      Fake("t.sinkhorn_post_pre", Any(ir::Fused(FusedKind::kSinkhornHcPostPre))));
  implementations.push_back(Fake("t.sinkhorn_init", Any(ir::Fused(FusedKind::kSinkhornHcInit))));
  for (const Op op : {Op::kHcPost, Op::kHcPre, Op::kHcMix, Op::kRmsNorm, Op::kMul, Op::kAdd,
                      Op::kScale, Op::kUnary, Op::kReshape, Op::kPad, Op::kView, Op::kRepeat,
                      Op::kConcat, Op::kConvert, Op::kMatMul, Op::kRoute}) {
    implementations.push_back(
        Fake(std::format("t.prim.{}", static_cast<int>(op)), Any(ir::Primitive(op))));
  }
  implementations.push_back(
      Fake("t.trellis.matmul_id",
           ex::Capability{.op = ir::Primitive(Op::kMatMulId), .operands = kTrellisMatMulIdRules}));
  implementations.push_back(Fake(
      "t.trellis.routed",
      ex::Capability{.op = ir::Fused(FusedKind::kRoutedExperts), .operands = kTrellisRoutedRules}));
  const ex::Registry registry = Registry(std::move(implementations));

  constexpr std::uint64_t kW = 256;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 5};
  auto W = [](std::uint16_t role) { return ir::WeightRef{.component = 1, .role = role}; };

  format::TensorFormat w_trellis{.encoding = Encoding::kExl3Trellis,
                                 .layout = format::Layout::kExl3Tiles,
                                 .shape = ir::ShapeOf({kW, 256, 8})};
  w_trellis.params.k_bits = 4;
  w_trellis.params.codebook = format::Codebook::kMul1;

  // Dual corridor with D-126 router_f32 (kF32 accumulate) on normed_f32 +
  // Reshape -> MatMulId AND direct kRoutedExperts rebound to normed_f16.
  {
    ir::Builder b;
    const auto y = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 4})));
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 4})));
    const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 4})));
    const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 4})));
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), W(0));
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), W(1));
    const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), W(2));
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), W(3));
    const auto w_router = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, 8})), W(4));
    const auto w_exp = b.Weight(w_trellis, W(5));
    auto w_trellis_d = w_trellis;
    w_trellis_d.shape = ir::ShapeOf({256, kW, 8});
    const auto w_exp_d = b.Weight(w_trellis_d, W(6));
    const auto h_out = b.HcPost(y, x, post_in, comb_in, {.streams = 4});
    const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                                    std::array{h_out, fn, scale, base, norm}, {});
    const auto out_span = outs.span();
    const auto router_logits =
        b.MatMul(w_router, out_span[0], {.accumulate = ir::Accumulate::kF32});
    const auto routed = b.Route(router_logits, {}, {}, {}, {.experts = 8, .used = 2});
    const auto x_exp = b.Reshape(out_span[0], ir::ShapeOf({kW, 1, 4}));
    const auto mm_id = b.MatMulId(w_exp, x_exp, routed[0]);
    const ir::MoeExpertsParams ep{.glu = {.kind = ir::GluKind::kSwiGlu}, .hidden = 256};
    const auto fused_exp =
        b.Fused(FusedKind::kRoutedExperts,
                std::array{w_exp, w_exp, w_exp_d, out_span[0], routed[0], routed[1]}, ep);
    b.Output(router_logits);
    b.Output(mm_id);
    b.Output(fused_exp[0]);
    b.Output(out_span[1]);
    b.Output(out_span[2]);
    auto g = Finish(b);
    Policy policy;
    policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor"};
    Canonicalize(policy);
    const SelectionView view(registry, kDevice, policy, false, false);
    const auto rewritten = ApplyPatterns(g, view);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;

    TensorId normed_f32_tid{};
    TensorId normed_f16_tid{};
    bool saw_post_pre = false;
    bool saw_router = false;
    bool saw_matmul_id = false;
    bool saw_routed = false;
    for (const auto& node : rewritten->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
        saw_post_pre = true;
        EXPECT_TRUE(node.Params<ir::SinkhornPreParams>().dual_normed);
        EXPECT_EQ(node.nout, 5U);
        normed_f32_tid = node.out[1];
        normed_f16_tid = node.out[4];
        EXPECT_EQ(rewritten->graph.tensor(node.out[0]).format.encoding, Encoding::kF32);
        EXPECT_EQ(rewritten->graph.tensor(normed_f32_tid).format.encoding, Encoding::kF32);
        EXPECT_EQ(rewritten->graph.tensor(normed_f16_tid).format.encoding, Encoding::kF16);
      } else if (node.key == ir::Primitive(Op::kMatMul)) {
        saw_router = true;
        EXPECT_EQ(node.src[1], normed_f32_tid);
        EXPECT_EQ(node.Params<ir::ProductParams>().accumulate, ir::Accumulate::kF32);
      } else if (node.key == ir::Primitive(Op::kMatMulId)) {
        saw_matmul_id = true;
        EXPECT_EQ(rewritten->graph.tensor(node.src[1]).format.encoding, Encoding::kF16);
      } else if (node.key == ir::Fused(FusedKind::kRoutedExperts)) {
        saw_routed = true;
        EXPECT_EQ(node.src[3], normed_f16_tid);
      }
    }
    EXPECT_TRUE(saw_post_pre && saw_router && saw_matmul_id && saw_routed);
  }
}

TEST(PlannerPatternTest, SinkhornHcCorridorRebindsF16MatMulPrefillAndDropsDual) {
  std::vector<ex::Implementation> implementations;
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  implementations.push_back(
      Fake("t.sinkhorn_post_pre", Any(ir::Fused(FusedKind::kSinkhornHcPostPre))));
  for (const Op op : {Op::kHcPost, Op::kHcPre, Op::kHcMix, Op::kRmsNorm, Op::kMul, Op::kAdd,
                      Op::kScale, Op::kUnary, Op::kReshape, Op::kPad, Op::kView, Op::kRepeat,
                      Op::kConcat, Op::kConvert, Op::kMatMul}) {
    implementations.push_back(
        Fake(std::format("t.prim.{}", static_cast<int>(op)), Any(ir::Primitive(op))));
  }
  const ex::Registry registry = Registry(std::move(implementations));

  constexpr std::uint64_t kW = 256;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 5};
  auto W = [](std::uint16_t role) { return ir::WeightRef{.component = 1, .role = role}; };

  auto run_case = [&](std::uint64_t rows, bool with_router) {
    ir::Builder b;
    const auto y = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, rows})));
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, rows})));
    const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, rows})));
    const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, rows})));
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), W(0));
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), W(1));
    const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), W(2));
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), W(3));
    const auto w_f16 = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 64})), W(4));
    const auto w_router = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 8})), W(5));
    const auto h_out = b.HcPost(y, x, post_in, comb_in, {.streams = 4});
    const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                                    std::array{h_out, fn, scale, base, norm}, {});
    const auto out_span = outs.span();
    b.Output(b.MatMul(w_f16, out_span[0]));
    if (with_router) {
      b.Output(b.MatMul(w_router, out_span[0], {.accumulate = ir::Accumulate::kF32}));
    }
    b.Output(out_span[1]);
    b.Output(out_span[2]);
    auto g = Finish(b);
    Policy policy;
    policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor"};
    Canonicalize(policy);
    const SelectionView view(registry, kDevice, policy, false, false);
    return ApplyPatterns(g, view);
  };

  // Prefill (rows > 8) with only F16 MatMul: rebinds to normed_f16 and drops kDual -> kF16.
  {
    const auto rewritten = run_case(16, /*with_router=*/false);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    TensorId normed_f16_tid{};
    bool saw_corridor = false;
    bool saw_f16_mm = false;
    for (const auto& node : rewritten->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
        saw_corridor = true;
        EXPECT_FALSE(node.Params<ir::SinkhornPreParams>().dual_normed);
        EXPECT_EQ(node.nout, 4U);
        normed_f16_tid = node.out[1];
        EXPECT_EQ(rewritten->graph.tensor(normed_f16_tid).format.encoding, Encoding::kF16);
      } else if (node.key == ir::Primitive(Op::kMatMul)) {
        saw_f16_mm = true;
        EXPECT_EQ(node.src[1], normed_f16_tid);
      }
    }
    EXPECT_TRUE(saw_corridor && saw_f16_mm);
  }

  // Prefill (rows > 8) with F16 MatMul + router_f32: kDual, F16 on normed_f16, router on f32.
  {
    const auto rewritten = run_case(16, /*with_router=*/true);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    TensorId normed_f32_tid{};
    TensorId normed_f16_tid{};
    bool saw_corridor = false;
    bool saw_f16_mm = false;
    bool saw_router = false;
    for (const auto& node : rewritten->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
        saw_corridor = true;
        EXPECT_TRUE(node.Params<ir::SinkhornPreParams>().dual_normed);
        EXPECT_EQ(node.nout, 5U);
        normed_f32_tid = node.out[1];
        normed_f16_tid = node.out[4];
      } else if (node.key == ir::Primitive(Op::kMatMul)) {
        if (node.Params<ir::ProductParams>().accumulate == ir::Accumulate::kF32) {
          saw_router = true;
          EXPECT_EQ(node.src[1], normed_f32_tid);
        } else {
          saw_f16_mm = true;
          EXPECT_EQ(node.src[1], normed_f16_tid);
        }
      }
    }
    EXPECT_TRUE(saw_corridor && saw_f16_mm && saw_router);
  }

  // Decode (rows <= 8): F16 MatMul stays on normed_f32 (preserving Bf16SiblingProducts).
  {
    const auto rewritten = run_case(4, /*with_router=*/false);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    TensorId normed_f32_tid{};
    bool saw_corridor = false;
    bool saw_f16_mm = false;
    for (const auto& node : rewritten->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
        saw_corridor = true;
        EXPECT_FALSE(node.Params<ir::SinkhornPreParams>().dual_normed);
        EXPECT_EQ(node.nout, 4U);
        normed_f32_tid = node.out[1];
        EXPECT_EQ(rewritten->graph.tensor(normed_f32_tid).format.encoding, Encoding::kF32);
      } else if (node.key == ir::Primitive(Op::kMatMul)) {
        saw_f16_mm = true;
        EXPECT_EQ(node.src[1], normed_f32_tid);
      }
    }
    EXPECT_TRUE(saw_corridor && saw_f16_mm);
  }
}

TEST(PlannerPatternTest, SinkhornHcCorridorDoesNotUnwrapNonZeroOffsetViews) {
  std::vector<ex::Implementation> implementations;
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  implementations.push_back(
      Fake("t.sinkhorn_post_pre", Any(ir::Fused(FusedKind::kSinkhornHcPostPre))));
  implementations.push_back(Fake("t.sinkhorn_init", Any(ir::Fused(FusedKind::kSinkhornHcInit))));
  for (const Op op :
       {Op::kHcPost, Op::kHcPre, Op::kHcMix, Op::kRmsNorm, Op::kMul, Op::kAdd, Op::kScale,
        Op::kUnary, Op::kReshape, Op::kView, Op::kRepeat, Op::kConcat, Op::kConvert, Op::kMatMul}) {
    implementations.push_back(
        Fake(std::format("t.prim.{}", static_cast<int>(op)), Any(ir::Primitive(op))));
  }
  const ex::Registry registry = Registry(std::move(implementations));
  constexpr std::uint64_t kW = 256;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 5};

  auto W = [](std::uint16_t role) { return ir::WeightRef{.component = 1, .role = role}; };

  for (const bool view_before_convert : {true, false}) {
    SCOPED_TRACE(view_before_convert);
    ir::Builder b;
    const auto y_base = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 8})));
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 4})));
    const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 4})));
    const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 4})));
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), W(0));
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), W(1));
    const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), W(2));
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), W(3));

    TensorId y_in{};
    if (view_before_convert) {
      const auto f16_nb = ir::NaturalStrides(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 4})));
      const auto y_view =
          b.View(y_base, ir::ShapeOf({kW, 4}), f16_nb, kW * 4ULL * sizeof(std::uint16_t));
      y_in = b.Convert(y_view, Encoding::kF32);
    } else {
      const auto y_f32 = b.Convert(y_base, Encoding::kF32);
      const auto f32_nb = ir::NaturalStrides(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, 4})));
      y_in = b.View(y_f32, ir::ShapeOf({kW, 4}), f32_nb, kW * 4ULL * sizeof(float));
    }
    const auto h_out = b.HcPost(y_in, x, post_in, comb_in, {.streams = 4});
    const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                                    std::array{h_out, fn, scale, base, norm}, {});
    const auto out_span = outs.span();
    b.Output(h_out);
    b.Output(out_span[0]);
    b.Output(out_span[1]);
    b.Output(out_span[2]);
    auto g = Finish(b);
    Policy policy;
    policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor"};
    Canonicalize(policy);
    const SelectionView view(registry, kDevice, policy, false, false);
    const auto rewritten = ApplyPatterns(g, view);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;

    bool saw_view = false;
    bool saw_convert = false;
    bool saw_post_pre = false;
    for (const auto& node : rewritten->graph.nodes()) {
      if (node.key == ir::Primitive(Op::kView)) saw_view = true;
      if (node.key == ir::Primitive(Op::kConvert)) saw_convert = true;
      if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
        saw_post_pre = true;
        EXPECT_EQ(rewritten->graph.tensor(node.src[0]).format.encoding, Encoding::kF32);
        if (!view_before_convert) {
          EXPECT_EQ(rewritten->graph.node(rewritten->graph.producer(node.src[0])).key,
                    ir::Primitive(Op::kView));
        }
      }
    }
    EXPECT_TRUE(saw_post_pre);
    EXPECT_TRUE(saw_view);
    EXPECT_TRUE(saw_convert);
  }
}

TEST(PlannerPatternTest, NormGateF16OutEliminatesReshapeConvertChain) {
  std::vector<ex::Implementation> implementations;
  implementations.push_back(Fake("t.norm_gate", Any(ir::Fused(FusedKind::kNormGate))));
  for (const Op op : {Op::kReshape, Op::kView, Op::kConvert}) {
    implementations.push_back(
        Fake(std::format("t.prim.{}", static_cast<int>(op)), Any(ir::Primitive(op))));
  }
  const ex::Registry registry = Registry(std::move(implementations));
  auto build_positive = [&]() {
    ir::Builder b;
    const auto o = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 8, 16})));
    const auto w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({128})),
                            ir::WeightRef{.component = 1, .role = 0});
    const auto z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 8, 16})));
    const auto ng = b.Fused(FusedKind::kNormGate, std::array{o, w, z},
                            ir::NormGateParams{.eps = 1e-5F, .gate = ir::NormGateFn::kSigmoid});
    const auto flat = b.Reshape(ng[0], ir::ShapeOf({1024, 16}));
    b.Output(b.Convert(flat, Encoding::kF16));
    return Finish(b);
  };
  const ir::Graph good = build_positive();
  CheckMatcherRewrites("norm_gate_f16_out", good, registry);
  const StepPlan plan = PlanOf(build_positive(), registry);
  EXPECT_EQ(std::ranges::count(Patterns(plan), "norm_gate_f16_out"), 1);
  bool saw_norm_gate = false;
  for (const ir::Node& n : plan.graph.nodes()) {
    EXPECT_NE(n.key, ir::Primitive(Op::kConvert));
    if (n.key == ir::Fused(FusedKind::kNormGate)) {
      saw_norm_gate = true;
      EXPECT_EQ(plan.graph.tensor(n.out[0]).format.encoding, Encoding::kF16);
    }
  }
  EXPECT_TRUE(saw_norm_gate);

  // Refusal: extra reader on the F32 Reshape prevents F16 rewrite.
  ir::Builder b;
  const auto o = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 8, 16})));
  const auto w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({128})),
                          ir::WeightRef{.component = 1, .role = 0});
  const auto z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 8, 16})));
  const auto ng = b.Fused(FusedKind::kNormGate, std::array{o, w, z},
                          ir::NormGateParams{.eps = 1e-5F, .gate = ir::NormGateFn::kSigmoid});
  const auto flat = b.Reshape(ng[0], ir::ShapeOf({1024, 16}));
  b.Output(b.Convert(flat, Encoding::kF16));
  b.Output(flat);
  CheckRegisteredRewrite("norm_gate_f16_out", Finish(b), registry, false);
}

TEST(PlannerPatternTest, KdaDecayGateFusesAddMulSigmoidWithBroadcastAndScales) {
  std::vector<ex::Implementation> implementations;
  implementations.push_back(Fake("t.kda_decay_gate", Any(ir::Fused(FusedKind::kKdaDecayGate))));
  for (const Op op : {Op::kAdd, Op::kMul, Op::kScale, Op::kUnary}) {
    implementations.push_back(
        Fake(std::format("t.prim.{}", static_cast<int>(op)), Any(ir::Primitive(op))));
  }
  const ex::Registry registry = Registry(std::move(implementations));
  auto build = [&](float tail_bias, bool extra_add_reader) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 64, 16})));
    const auto dt_b = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 64, 1})),
                               ir::WeightRef{.component = 1, .role = 0});
    const auto a_h = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 64, 1})),
                              ir::WeightRef{.component = 1, .role = 1});
    const auto added = b.Add(x, dt_b);
    const auto scaled_a = b.Scale(a_h, -1.0F);
    const auto mul = b.Mul(added, scaled_a);
    const auto sig = b.Unary(mul, ir::UnaryFn::kSigmoid);
    const auto out = b.Scale(sig, -5.0F, tail_bias);
    b.Output(out);
    if (extra_add_reader) b.Output(added);
    return Finish(b);
  };
  const ir::Graph good = build(0.0F, false);
  CheckRegisteredRewrite("kda_decay_gate", good, registry, true);
  CheckMatcherRewrites("kda_decay_gate", good, registry);
  const StepPlan plan = PlanOf(build(0.0F, false), registry);
  EXPECT_EQ(std::ranges::count(Patterns(plan), "kda_decay_gate"), 1);
  bool saw_fused = false;
  for (const ir::Node& n : plan.graph.nodes()) {
    EXPECT_NE(n.key, ir::Primitive(Op::kAdd));
    EXPECT_NE(n.key, ir::Primitive(Op::kMul));
    EXPECT_NE(n.key, ir::Primitive(Op::kUnary));
    if (n.key == ir::Fused(FusedKind::kKdaDecayGate)) {
      saw_fused = true;
      const auto p = n.Params<ir::KdaDecayGateParams>();
      EXPECT_FLOAT_EQ(p.out_scale, -5.0F);
      EXPECT_FLOAT_EQ(p.a_scale, -1.0F);
    }
  }
  EXPECT_TRUE(saw_fused);

  // Refusals: extra reader on intermediate Add, and non-zero bias on trailing Scale (elides tail
  // only cleanly -> biased tail must remain explicit).
  CheckRegisteredRewrite("kda_decay_gate", build(0.0F, true), registry, false);
  const ir::Graph biased = build(0.25F, false);
  const StepPlan biased_plan = PlanOf(build(0.25F, false), registry);
  bool saw_scale_bias = false;
  for (const ir::Node& n : biased_plan.graph.nodes()) {
    if (n.key == ir::Primitive(Op::kScale) && n.Params<ir::ScaleParams>().bias == 0.25F) {
      saw_scale_bias = true;
    }
  }
  EXPECT_TRUE(saw_scale_bias);
}

TEST(PlannerPatternTest, SinkhornHcCorridorAbsorbsMoEResidualAddIntoNinthSource) {
  std::vector<ex::Implementation> implementations;
  implementations.push_back(Fake("t.dsv4_hc_pre", Any(ir::Fused(FusedKind::kSinkhornHcPre))));
  implementations.push_back(
      Fake("t.sinkhorn_post_pre", Any(ir::Fused(FusedKind::kSinkhornHcPostPre))));
  implementations.push_back(Fake("t.sinkhorn_init", Any(ir::Fused(FusedKind::kSinkhornHcInit))));
  for (const Op op :
       {Op::kHcPost, Op::kHcPre, Op::kHcMix, Op::kRmsNorm, Op::kMul, Op::kAdd, Op::kScale,
        Op::kUnary, Op::kReshape, Op::kView, Op::kRepeat, Op::kConcat, Op::kConvert, Op::kMatMul}) {
    implementations.push_back(
        Fake(std::format("t.prim.{}", static_cast<int>(op)), Any(ir::Primitive(op))));
  }
  const ex::Registry registry = Registry(std::move(implementations));
  constexpr std::uint64_t kW = 256;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 5};

  auto W = [](std::uint16_t role) { return ir::WeightRef{.component = 1, .role = role}; };

  ir::Builder b;
  const auto y_shared = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, 4})));
  const auto y_routed = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, 4})));
  const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 4})));
  const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 4})));
  const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 4})));
  const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), W(0));
  const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), W(1));
  const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), W(2));
  const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), W(3));
  const auto w_router = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 16})), W(4));
  const auto y_sum = b.Add(y_shared, y_routed);
  const auto h_out = b.HcPost(y_sum, x, post_in, comb_in, {.streams = 4});
  const auto outs = ir::Decompose(b, ir::Fused(FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                                  std::array{h_out, fn, scale, base, norm}, {});
  const auto out_span = outs.span();
  b.Output(h_out);
  b.Output(b.MatMul(w_router, out_span[0]));
  b.Output(b.Convert(out_span[0], Encoding::kF16));
  b.Output(out_span[1]);
  b.Output(out_span[2]);
  auto g = Finish(b);

  const Policy policy{.enabled = {"sinkhorn_hc_corridor", "sinkhorn_hc_init_corridor"}};
  const SelectionView selection(registry, kDevice, policy, false, false);
  const auto rewritten = ApplyPatterns(g, selection);
  ASSERT_TRUE(rewritten.has_value()) << rewritten.error().detail;
  bool saw_post_pre = false;
  for (const ir::Node& node : rewritten->graph.nodes()) {
    EXPECT_NE(node.key, ir::Primitive(Op::kAdd));
    EXPECT_NE(node.key, ir::Primitive(Op::kConvert));
    if (node.key == ir::Fused(FusedKind::kSinkhornHcPostPre)) {
      saw_post_pre = true;
      EXPECT_EQ(node.nsrc, 9U);
      EXPECT_EQ(node.nout, 5U);
      EXPECT_TRUE(node.Params<ir::SinkhornPreParams>().dual_normed);
      EXPECT_TRUE(node.src[8].valid());
    }
  }
  EXPECT_TRUE(saw_post_pre);
}

TEST(PlannerPatternTest, Dsv4CompressorDefinitionRejectsMalformedTypedOperands) {
  for (int mutation = 0; mutation <= 7; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    const std::uint64_t channels = mutation == 3 ? 7 : 8;
    const TensorId state = b.Input(F32({channels, 8}));
    const TensorId state_score = b.Input(F32({channels, mutation == 2 ? 7U : 8U}));
    const TensorId current = b.Input(F32({channels, 3}));
    const TensorId current_score = b.Input(
        ir::Dense(mutation == 1 ? Encoding::kF16 : Encoding::kF32, ir::ShapeOf({channels, 3})));
    const TensorId indices = b.Input(ir::Dense(mutation == 4 ? Encoding::kI64 : Encoding::kI32,
                                               ir::ShapeOf({mutation == 5 ? 15U : 16U})));
    const ir::CompressorParams params{.ratio = mutation == 0 ? 0U : 4U, .overlap = true};
    ir::ParamBytes raw = ir::ToBytes(params);
    if (mutation == 6) raw[4] = std::byte{2};  // noncanonical bool
    if (mutation == 7) raw[5] = std::byte{1};  // reserved byte
    b.FusedBytes(FusedKind::kSoftmaxPoolCompress,
                 std::array{state, state_score, current, current_score, indices}, raw, {});
    EXPECT_FALSE(b.ok());
  }
}

TEST(PlannerPatternTest, Dsv4CompressorChecksTheEntireCanonicalAssemblyAndReadOrder) {
  auto implementations = Everything();
  implementations.push_back(
      Fake("t.dsv4_compress", Any(ir::Fused(FusedKind::kSoftmaxPoolCompress))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{.disabled = {"softmax_pool_compress"}};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (bool overlap : {false, true}) {
    for (int mutation = 0; mutation <= 9; ++mutation) {
      if (!overlap && mutation >= 1 && mutation <= 3) continue;
      SCOPED_TRACE(overlap);
      SCOPED_TRACE(mutation);
      constexpr std::uint64_t kDim = 8, kRatio = 4, kBlocks = 2, kRows = 3;
      const std::uint64_t channels = kDim * (overlap ? 2 : 1);
      const std::uint64_t reads = kRatio * kBlocks;
      ir::Builder b;
      b.SetComponent(1);
      b.SetOwner(0);
      const TensorId state = b.State(F32({channels, 8}), ir::StateRef{});
      const TensorId state_score = b.State(F32({channels, 8}), ir::StateRef{.tensor = 1});
      const TensorId current = b.Input(F32({channels, kRows}));
      const TensorId current_score = b.Input(F32({channels, kRows}));
      const auto index = [&]() {
        return b.Input(ir::Dense(mutation == 8 ? Encoding::kI64 : Encoding::kI32,
                                 ir::ShapeOf({reads * (overlap ? 2 : 1)})));
      };
      const TensorId indices = index();
      const TensorId other_indices = mutation == 4 ? index() : indices;
      const auto side = [&](TensorId saved, TensorId fresh, bool scores) {
        TensorId source = b.Concat(saved, fresh, 1);
        if (overlap) {
          const TensorId zero = b.Fill(
              ir::ShapeOf({channels, 1}),
              scores ? (mutation == 1 ? -1000.0F : -std::numeric_limits<float>::infinity()) : 0.0F,
              Encoding::kF32);
          source = b.Concat(source, zero, 1);
        }
        const TensorId picked = b.GetRows(source, scores ? other_indices : indices);
        if (!scores && mutation == 5) b.Keep(picked);
        if (!scores && mutation == 9)
          b.Keep(b.View(picked, ir::ShapeOf({channels}),
                        {4, channels * 4, channels * 4, channels * 4}, 0));
        if (!overlap) return b.Reshape(picked, ir::ShapeOf({kDim, kRatio, kBlocks}));
        const std::array<std::uint64_t, 4> strides{4, channels * 4, channels * 4 * reads,
                                                   channels * 4 * reads};
        const auto half = [&](std::uint64_t offset) {
          return b.Reshape(b.Cont(b.View(picked, ir::ShapeOf({kDim, reads}), strides, offset)),
                           ir::ShapeOf({kDim, kRatio, kBlocks}));
        };
        const TensorId previous = half(0);
        const TensorId next = half(mutation == 2 ? 0 : reads * channels * 4 + kDim * 4);
        return mutation == 3 ? b.Concat(next, previous, 1) : b.Concat(previous, next, 1);
      };
      const TensorId values = side(state, current, false);
      if (mutation == 6) {
        const TensorId replacement = b.Input(F32({channels, 1}));
        const TensorId cell = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
        b.CacheStore(state, replacement, cell);
      }
      const TensorId scores = side(state_score, current_score, true);
      if (mutation == 7) b.SetJoined();
      const TensorId out = b.Pool(values, scores,
                                  {.ratio = static_cast<std::uint32_t>(kRatio * (overlap ? 2 : 1)),
                                   .kind = ir::PoolKind::kSoftmax});
      b.Output(out);
      auto g = std::move(b).Finish();
      if (mutation == 8) {
        // The IR itself refuses I64 gathers, before pattern selection.
        EXPECT_FALSE(g);
        continue;
      }
      ASSERT_TRUE(g) << (g ? "" : g.error().detail);
      const MatchContext c(*g, selection, nullptr);
      EXPECT_EQ(fusions::SoftmaxPoolCompressMatch(c, g->producer(out)).has_value(), mutation == 0);
      if (mutation != 0) continue;
      if (!overlap) {
        CheckMatcherRewrites("softmax_pool_compress", *g, registry);
      }
      Policy on;
      on.enabled = {"softmax_pool_compress"};
      const SelectionView enabled(registry, kDevice, on, false, false);
      auto rewritten = ApplyPatterns(*g, enabled, nullptr);
      ASSERT_TRUE(rewritten) << (rewritten ? "" : rewritten.error().detail);
      ASSERT_EQ(rewritten->applied.size(), 1U);
      EXPECT_EQ(rewritten->applied[0].pattern, "softmax_pool_compress");
      const auto& result =
          rewritten->graph.node(rewritten->graph.producer(rewritten->graph.outputs()[0]));
      EXPECT_EQ(result.key, ir::Fused(FusedKind::kSoftmaxPoolCompress));
      EXPECT_EQ(result.Params<ir::CompressorParams>().ratio, kRatio);
      EXPECT_EQ(result.Params<ir::CompressorParams>().overlap, overlap);
      EXPECT_EQ(result.nsrc, 5U);
      auto disabled = ApplyPatterns(*g, selection, nullptr);
      ASSERT_TRUE(disabled);
      EXPECT_TRUE(disabled->applied.empty());
    }
  }
}

TEST(PlannerPatternTest, HyperConnectionMixChecksItsStreamViewsAndFinalScale) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.hc_norm", Any(ir::Fused(FusedKind::kHcNorm))));
  implementations.push_back(Fake("t.hc_fold", Any(ir::Fused(FusedKind::kHcFold))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (int mutation : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    const TensorId x =
        mutation == 4 ? b.State(F32({4, 2, 3}), ir::StateRef{}) : b.Input(F32({4, 2, 3}));
    const TensorId norm = b.Weight(F32({8}), W(0));
    const TensorId down = b.Weight(F32({8, 2}), W(1));
    const TensorId up = b.Weight(F32({2, 8}), W(2));
    const TensorId rms = b.RmsNorm(x, 1e-6F);
    const TensorId xn = b.Mul(b.Reshape(rms, ir::ShapeOf({8, 3})), norm);
    if (mutation == 4) {
      const TensorId replacement = b.Input(F32({4, 2, 3}));
      const TensorId ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2})));
      b.CacheStore(x, replacement, ids);
    }
    const TensorId low = b.Unary(b.Scale(b.MatMul(down, xn), 0.5F), ir::UnaryFn::kSilu);
    const TensorId gate = b.Unary(b.MatMul(up, low), ir::UnaryFn::kSigmoid);
    const TensorId gated = b.Reshape(b.Mul(xn, gate), ir::ShapeOf({4, 2, 3}));
    const auto first = b.View(gated, ir::ShapeOf({4, 3}), {4, 32, 96, 96}, 0);
    const TensorId packed = b.Cont(first);
    const TensorId second =
        b.View(gated, ir::ShapeOf({4, 3}), {4, 32, 96, 96}, mutation == 1 ? 0 : 16);
    const TensorId mixed =
        b.Scale(b.Add(packed, second), mutation == 2 ? 1.0F : 0.5F, mutation == 3 ? 1.0F : 0.0F);
    b.Output(mixed);
    const auto g = Finish(b);
    const MatchContext c(g, selection, nullptr);
    EXPECT_EQ(fusions::HcMixMatch(c, g.producer(rms)).has_value(), mutation == 0);
    CheckRegisteredRewrite("hc_mix", g, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("hc_mix", g, registry);
  }
}

TEST(PlannerPatternTest, HyperConnectionMixMatchesWhenInjectScaleAlreadyTakenByNextPrep) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.hc_norm", Any(ir::Fused(FusedKind::kHcNorm))));
  implementations.push_back(Fake("t.hc_fold", Any(ir::Fused(FusedKind::kHcFold))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  ir::Builder b;
  const TensorId x = b.Input(F32({4, 2, 3}));
  const TensorId norm = b.Weight(F32({8}), W(0));
  const TensorId down = b.Weight(F32({8, 2}), W(1));
  const TensorId up = b.Weight(F32({2, 8}), W(2));
  const TensorId inj_w = b.Weight(F32({8, 2}), W(3));
  const TensorId rms = b.RmsNorm(x, 1e-6F);
  const TensorId xn = b.Mul(b.Reshape(rms, ir::ShapeOf({8, 3})), norm);
  const TensorId low = b.Unary(b.Scale(b.MatMul(down, xn), 0.5F), ir::UnaryFn::kSilu);
  const TensorId gate = b.Unary(b.MatMul(up, low), ir::UnaryFn::kSigmoid);
  const TensorId gated = b.Reshape(b.Mul(xn, gate), ir::ShapeOf({4, 2, 3}));
  const auto first = b.View(gated, ir::ShapeOf({4, 3}), {4, 32, 96, 96}, 0);
  const TensorId packed = b.Cont(first);
  const TensorId second = b.View(gated, ir::ShapeOf({4, 3}), {4, 32, 96, 96}, 16);
  const TensorId mixed = b.Scale(b.Add(packed, second), 0.5F, 0.0F);
  // Inject product whose kScale reader is already taken by a subsequent hc_prep.
  const TensorId inj_logits = b.MatMul(inj_w, xn);
  const TensorId inj_scaled = b.Scale(inj_logits, 0.5F, 0.0F);
  b.Output(mixed);
  b.Output(inj_scaled);
  const auto g = Finish(b);
  MatchContext c(g, selection, nullptr);
  const std::array taken_nodes{g.producer(inj_scaled)};
  c.Take(taken_nodes);
  EXPECT_TRUE(fusions::HcMixMatch(c, g.producer(rms)).has_value());
}

TEST(PlannerPatternCoverageTest, PreparedI16GluFusesSiblingPreparedProductsAndRefusesMismatch) {
  auto implementations = Everything();
  auto prepared = Any(ir::Fused(FusedKind::kPreparedI16Product));
  prepared.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBlock32I16F32; };
  auto prepared_glu = Any(ir::Fused(FusedKind::kPreparedI16ProductGlu));
  prepared_glu.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBlock32I16F32; };
  implementations.push_back(Fake("t.prepare", Any(ir::Fused(FusedKind::kPrepareI16))));
  implementations.push_back(Fake("t.prepared", prepared));
  implementations.push_back(Fake("t.prepared_glu", prepared_glu));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const auto make = [&](bool mismatch_payload) {
    ir::Builder b;
    const auto q8 = [](std::uint64_t k, std::uint64_t n) {
      return format::TensorFormat{.encoding = Encoding::kQ8_0,
                                  .layout = format::Layout::kGgmlBlocks,
                                  .shape = ir::ShapeOf({k, n})};
    };
    const TensorId x = b.Input(F32({64, 1}));
    const TensorId wg = b.Weight(q8(64, 32), W(0));
    const TensorId wu = b.Weight(q8(64, 32), W(1));
    const TensorId p1 = b.Fused(FusedKind::kPrepareI16, std::array{x})[0];
    const TensorId p2 = mismatch_payload ? b.Fused(FusedKind::kPrepareI16, std::array{x})[0] : p1;
    ir::ProductParams pp{};
    pp.arithmetic = ir::ProductArithmetic::kBlock32I16F32;
    const TensorId gate = b.Fused(FusedKind::kPreparedI16Product, std::array{wg, x, p1}, pp)[0];
    const TensorId up = b.Fused(FusedKind::kPreparedI16Product, std::array{wu, x, p2}, pp)[0];
    const TensorId out = b.Glu(gate, up, {.kind = ir::GluKind::kSwiGlu});
    b.Output(out);
    return Finish(b);
  };
  const auto good = make(false);
  CheckRegisteredRewrite("prepared_i16_glu", good, registry, true);
  CheckMatcherRewrites("prepared_i16_glu", good, registry, &policy);
  const auto bad = make(true);
  CheckRegisteredRewrite("prepared_i16_glu", bad, registry, false);
}

TEST(PlannerPatternTest, HyperConnectionCombineRejectsUnrepresentedScaleParameters) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.hc_combine", Any(ir::Fused(FusedKind::kHcCombine))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (int mutation : {0, 1, 2, 3}) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    const TensorId streams = b.Input(F32({4, 2, 3}));
    const TensorId out = b.Input(F32({4, 3}));
    const TensorId logits = b.Input(F32({2, 3}));
    const TensorId repeated =
        b.Repeat(b.Reshape(out, ir::ShapeOf({4, 1, 3})), ir::ShapeOf({4, 2, 3}));
    const TensorId scaled =
        b.Scale(logits, mutation == 3 ? 0.5000001F : 0.5F, mutation == 1 ? 1.0F : 0.0F);
    const TensorId weights =
        b.Scale(b.Unary(scaled, ir::UnaryFn::kSigmoid), 2.0F, mutation == 2 ? 1.0F : 0.0F);
    const TensorId mixed =
        b.Add(streams, b.Mul(repeated, b.Reshape(weights, ir::ShapeOf({1, 2, 3}))));
    b.Output(mixed);
    const auto g = Finish(b);
    const MatchContext c(g, selection, nullptr);
    EXPECT_EQ(fusions::HcCombineMatch(c, g.producer(mixed)).has_value(), mutation == 0);
    CheckRegisteredRewrite("hc_combine", g, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("hc_combine", g, registry);
  }
}

TEST(PlannerPatternTest, HyperConnectionPrepRejectsLowRankScaleBias) {
  auto implementations = Everything();
  for (const FusedKind kind : {FusedKind::kHcPrep, FusedKind::kScaledUnary, FusedKind::kHcFold}) {
    implementations.push_back(
        Fake("t.hc_" + std::to_string(static_cast<int>(kind)), Any(ir::Fused(kind))));
  }
  implementations.push_back(Fake("t.any_product", Any(ir::Primitive(Op::kMatMul))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (bool widened : {false, true}) {
    for (bool bias : {false, true}) {
      SCOPED_TRACE(bias);
      ir::Builder b;
      // The prepared fold emits MXFP8 rows, so use a whole encoding block.
      constexpr std::uint64_t width = 256;
      const TensorId x = b.Input(F32({width, 2, 3}));
      const TensorId norm = b.Weight(F32({2 * width}), W(0));
      const TensorId down = b.Weight(F32({2 * width, 2}), W(1));
      const TensorId rms = b.RmsNorm(x, 1e-6F);
      const TensorId xn = b.Mul(b.Reshape(rms, ir::ShapeOf({2 * width, 3})), norm);
      const TensorId low =
          b.Unary(b.Scale(b.MatMul(down, xn), 0.5F, bias ? 1.0F : 0.0F), ir::UnaryFn::kSilu);
      const TensorId up =
          widened
              ? b.Convert(b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2, 2 * width})), W(2)),
                          Encoding::kF32)
              : b.Weight(F32({2, 2 * width}), W(2));
      const TensorId gated = b.Reshape(b.Mul(xn, b.Unary(b.MatMul(up, low), ir::UnaryFn::kSigmoid)),
                                       ir::ShapeOf({width, 2, 3}));
      const TensorId first =
          b.Cont(b.View(gated, ir::ShapeOf({width, 3}), {4, 8 * width, 24 * width, 24 * width}, 0));
      const TensorId second =
          b.View(gated, ir::ShapeOf({width, 3}), {4, 8 * width, 24 * width, 24 * width}, 4 * width);
      b.Output(b.Scale(b.Add(first, second), 0.5F));
      const auto g = Finish(b);
      const MatchContext c(g, selection, nullptr);
      EXPECT_EQ(fusions::HcPrepMatch(c, g.producer(rms)).has_value(), !bias);
      CheckRegisteredRewrite("hc_prep", g, registry, !bias);
      if (!bias) CheckMatcherRewrites("hc_prep", g, registry);
    }
  }
}

TEST(PlannerPatternTest, GdnConvolutionChecksBothNormalizedSlicesAndHistoryTail) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.gdn_conv", Any(ir::Fused(FusedKind::kGdnConv))));
  implementations.push_back(Fake("t.gdn_history", Any(ir::Fused(FusedKind::kGdnHistory))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  // 11: a verify in the key-grouped value-head order, q and k each also read
  // by the recurrence's repeat (packed [head, 1, k_heads, n]) after the save's rows.
  for (int mutation : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    const TensorId state = b.State(F32({18, 1}), ir::StateRef{});
    const TensorId rows = b.Input(F32({6, 2, 1}));
    const TensorId weights = b.Weight(F32({4, 6}), W(0));
    const TensorId input =
        b.Concat(b.Reshape(state, ir::ShapeOf({3, 6, 1})), b.Cont(b.Transpose(rows)), 0);
    if (mutation < 6) {
      const TensorId tail =
          b.View(input, ir::ShapeOf({3, 6, 1}), {4, 20, 120, 120}, mutation == 5 ? 0 : 8);
      const TensorId ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
      b.CacheStore(state, b.Reshape(b.Cont(tail), ir::ShapeOf({18, 1})), ids);
    }
    const TensorId convolution = b.SsmConv(input, weights);
    const TensorId conv = b.Unary(convolution, ir::UnaryFn::kSilu);
    std::vector<TensorId> qk;
    for (std::uint64_t i = 0; i < 2; ++i) {
      const TensorId view = b.View(conv, ir::ShapeOf({2, 1, 2, 1}), {4, 8, 24, 48},
                                   i == 0 && mutation == 4 ? 4 : i * 8);
      const TensorId norm = b.RmsNorm(b.Cont(view), i == 1 && mutation == 1 ? 0.25F : 1e-6F);
      qk.push_back(b.Scale(norm, i == 1 && mutation == 2 ? 2.0F : 0.5F,
                           i == 1 && mutation == 3 ? 1.0F : 0.0F));
      b.Output(qk.back());
    }
    b.Output(b.View(conv, ir::ShapeOf({2, 1, 2, 1}), {4, 8, 24, 48}, 16));
    if (mutation >= 6) {
      const TensorId q = b.Reshape(qk[0], ir::ShapeOf({2, 2}));
      const TensorId k = b.Reshape(qk[1], ir::ShapeOf({2, 2}));
      const std::uint8_t dim = mutation == 10 ? 1 : 0;
      const TensorId both = mutation == 7 ? b.Concat(k, q, dim) : b.Concat(q, k, dim);
      const TensorId v =
          b.Cont(b.View(conv, ir::ShapeOf({2, 2}), {4, 24, 48, 48}, mutation == 8 ? 0 : 16));
      b.Keep(mutation == 9 ? b.Concat(v, both, dim) : b.Concat(both, v, dim));
      if (mutation == 11)
        for (const TensorId t : qk)
          b.Output(b.Repeat(b.Cont(t, ir::ShapeOf({2, 1, 1, 2})), ir::ShapeOf({2, 2, 1, 2})));
    }
    const auto g = Finish(b);
    const MatchContext c(g, selection, nullptr);
    const bool matches = mutation == 0 || mutation == 6 || mutation == 11;
    EXPECT_EQ(fusions::GdnConvMatch(c, g.producer(convolution)).has_value(), matches);
    if (matches) {
      CheckRegisteredRewrite("gdn_conv", g, registry, true);
      if (mutation == 0) CheckMatcherRewrites("gdn_conv", g, registry);
    }
  }
}

TEST(PlannerPatternTest, GdnHistoryChecksStandaloneCommitTail) {
  for (int mutation : {0, 1, 2, 3, 4, 5, 6, 7, 8}) {
    SCOPED_TRACE(mutation);
    auto implementations = Everything();
    if (mutation != 6) {
      implementations.push_back(Fake("t.gdn_history", Any(ir::Fused(FusedKind::kGdnHistory))));
    }
    const auto registry = Registry(std::move(implementations));
    const Policy policy{.disabled = {"gdn_conv"}};
    const SelectionView selection(registry, kDevice, policy, false, false);

    ir::Builder b;
    const TensorId state = b.State(F32({18, 1}), ir::StateRef{.tensor = 0});
    const TensorId other_state = b.State(F32({18, 1}), ir::StateRef{.tensor = 1});
    const TensorId rows = b.Input(F32({6, 3, 1}));
    const TensorId history = b.Reshape(mutation == 3 ? other_state : state, ir::ShapeOf({3, 6, 1}));
    const TensorId transposed = b.Cont(b.Transpose(rows));
    const std::uint8_t cat_dim = mutation == 4 ? 1 : 0;
    const TensorId input =
        mutation == 2 ? b.Concat(transposed, history, 0) : b.Concat(history, transposed, cat_dim);
    const std::uint64_t offset = mutation == 1 ? 0 : 12;
    const std::array<std::uint64_t, 4> tail_strides =
        mutation == 4 ? std::array<std::uint64_t, 4>{4, 12, 144, 144}
                      : std::array<std::uint64_t, 4>{4, 24, 144, 144};
    const TensorId tail =
        b.View(input, ir::ShapeOf({3, 6, 1}), tail_strides, mutation == 4 ? 0 : offset);
    if (mutation == 5) {
      b.Keep(tail);
    }
    const TensorId kept = b.Reshape(b.Cont(tail), ir::ShapeOf({18, 1}));
    if (mutation == 7) {
      b.Keep(kept);
    }
    const TensorId ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
    const TensorId store = b.CacheStore(state, kept, ids);
    if (mutation == 8) {
      b.Keep(store);
    }
    const auto g = Finish(b);
    const MatchContext c(g, selection, nullptr);
    const bool valid = (mutation == 0);
    EXPECT_EQ(fusions::GdnHistoryMatch(c, g.producer(store)).has_value(), valid);
    EXPECT_EQ(fusions::GdnConvMatch(c, g.producer(store)).has_value(), valid);
    CheckRegisteredRewrite("gdn_conv", g, registry, valid);
    if (!valid) continue;

    Policy on;
    on.enabled = {"gdn_conv"};
    const SelectionView enabled(registry, kDevice, on, false, false);
    auto rewritten = ApplyPatterns(g, enabled, nullptr);
    ASSERT_TRUE(rewritten) << (rewritten ? "" : rewritten.error().detail);
    ASSERT_EQ(rewritten->applied.size(), 1U);
    EXPECT_EQ(rewritten->applied[0].pattern, "gdn_conv");
    EXPECT_EQ(rewritten->applied[0].replaced.size(), 8U);
    bool found_history = false;
    for (const ir::Node& n : rewritten->graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kGdnHistory)) {
        found_history = true;
        EXPECT_EQ(n.Params<ir::GdnHistoryParams>().taps, 3U);
      }
    }
    EXPECT_TRUE(found_history);

    auto disabled = ApplyPatterns(g, selection, nullptr);
    ASSERT_TRUE(disabled);
    EXPECT_TRUE(disabled->applied.empty());
  }
}

// The real history rewrite removes the old-history read when the saved rows
// cover every tap; the mapped state check accepts only that eliminated read.
TEST(PlannerPatternTest, GdnCommitMappedStateAllowsOnlyEliminatedReads) {
  for (const std::uint64_t rows_count : {2U, 3U}) {
    SCOPED_TRACE(rows_count);
    auto implementations = Everything();
    implementations.push_back(Fake("t.gdn_history", Any(ir::Fused(FusedKind::kGdnHistory))));
    const auto registry = Registry(std::move(implementations));
    Policy policy;
    policy.enabled = {"gdn_conv"};
    ir::Builder b;
    std::vector<components::StepState> states;
    for (std::uint8_t owner = 0; owner < 2; ++owner) {
      b.SetOwner(owner);
      const ir::StateRef ref{.segment = owner};
      const auto state = b.State(F32({18, 1}), ref);
      const auto rows = b.Input(F32({6, rows_count, 1}));
      const auto history = b.Reshape(state, ir::ShapeOf({3, 6, 1}));
      const auto input = b.Concat(history, b.Cont(b.Transpose(rows)), 0);
      const auto stride = (3 + rows_count) * 4;
      const auto tail = b.View(input, ir::ShapeOf({3, 6, 1}), {4, stride, 6 * stride, 6 * stride},
                               rows_count * 4);
      const auto kept = b.Reshape(b.Cont(tail), ir::ShapeOf({18, 1}));
      const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
      b.CacheStore(state, kept, ids);
      b.Output(rows);
      states.push_back({.tensor = state, .ref = ref, .read = true, .written = true});
    }
    const auto graph = Finish(b);
    ASSERT_TRUE(components::CheckStateAccess(graph, states));
    auto planned = Plan(graph.Clone(), registry, kDevice, policy);
    ASSERT_TRUE(planned) << (planned ? "" : planned.error().detail);
    EXPECT_EQ(std::ranges::count_if(
                  planned->graph.nodes(),
                  [](const auto& node) { return node.key == ir::Fused(FusedKind::kGdnHistory); }),
              2);
    EXPECT_EQ(components::CheckStateAccess(planned->graph, states, planned->tensors).has_value(),
              rows_count < 3);
    // Source declarations stay exact, including the read that the rewrite
    // proved unnecessary; callers cannot relabel the original state contract.
    auto false_source = states;
    false_source[0].read = false;
    EXPECT_FALSE(components::CheckStateAccess(graph, false_source));
    if (rows_count < 3)
      EXPECT_FALSE(
          components::CheckMappedStateAccess(planned->graph, false_source, planned->tensors));
    auto wrong_writes = states;
    wrong_writes[0].written = false;
    EXPECT_FALSE(
        components::CheckMappedStateAccess(planned->graph, wrong_writes, planned->tensors));
    // Even a graph that only removed reads may not silently omit a required
    // write. Exact root identities alone cannot authorize a missing store.
    ir::Builder no_writes;
    std::vector<TensorId> map(graph.tensor_count());
    for (const auto& state : states) map[state.tensor.v] = no_writes.State(F32({18, 1}), state.ref);
    const auto unwritten = Finish(no_writes);
    EXPECT_FALSE(components::CheckMappedStateAccess(unwritten, states, map));
  }
}

constexpr ir::InputParams kPositions1{.fact = ir::InputFact::kPositions, .sections = 1};
constexpr ir::InputParams kPositions4{.fact = ir::InputFact::kPositions, .sections = 4};

TEST(PlannerPatternTest, QsaSelectionChecksItsFixedWeightsMasksAndBias) {
  auto implementations = Everything();
  implementations.push_back(
      Fake("t.qsa_attention", Any(ir::Fused(FusedKind::kBlockSparseAttention))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (int mutation : {0, 1, 2, 3, 4, 5, 6}) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})), {}, kPositions1);
    const TensorId q = b.Input(F32({2, 2, 1}));
    const TensorId k = b.Input(F32({2, 4, 1}));
    const TensorId v = b.Input(F32({2, 4, 1}));
    const TensorId queries = b.Convert(b.Input(F32({2, 2, 1})), Encoding::kBF16);
    const TensorId keys = b.Input(F32({2, 1, 2}));
    const TensorId seen = b.Input(F32({2, 1}));
    const TensorId causal = b.Input(F32({4, 1}));
    const TensorId mask = b.Input(F32({4, 1}));
    const TensorId bias = b.Scale(b.Clamp(seen, mutation == 4 ? -1.0F : -1e9F, 0.0F),
                                  mutation == 5 ? -2.0F : -1.0F, mutation == 6 ? 1.0F : 0.0F);
    const TensorId ones = b.Fill(ir::ShapeOf({2, 1, 1, 1}), mutation == 1 ? 2.0F : 1.0F);
    const TensorId score =
        b.IndexScore(queries, keys, ones, b.Reshape(bias, ir::ShapeOf({2, 1, 1, 1})));
    const TensorId spread =
        b.Repeat(b.Reshape(score, ir::ShapeOf({1, 2, 1})), ir::ShapeOf({2, 2, 1}));
    const TensorId top = b.TopK(b.Add(b.Reshape(spread, ir::ShapeOf({4, 1})), causal), 2);
    const TensorId selected = b.Fill(
        ir::ShapeOf({1, 4, 1, 1}), mutation == 2 ? 0.0F : -std::numeric_limits<float>::infinity());
    const TensorId zeros = b.Fill(ir::ShapeOf({1, 2, 1, 1}), mutation == 3 ? 1.0F : 0.0F);
    const TensorId stored = b.CacheStore(selected, zeros, top);
    const TensorId viewed_mask = b.View(mask, ir::ShapeOf({4, 1}), {4, 16, 16, 16}, 0);
    const TensorId attn = b.Attention(b.Permute(q, {0, 2, 1, 3}), k, v,
                                      b.Add(b.Reshape(stored, ir::ShapeOf({4, 1})), viewed_mask),
                                      {}, {.scale = 0.5F, .sparse_any = true, .n_kv_max = 2});
    b.Output(b.Reshape(attn, ir::ShapeOf({4, 1})));
    const auto g = Finish(b);
    const MatchContext c(g, selection, nullptr);
    EXPECT_EQ(fusions::BlockSparseAttentionMatch(c, g.producer(attn)).has_value(), mutation == 0);
    CheckRegisteredRewrite("block_sparse_attention", g, registry, mutation == 0);
  }
}

TEST(PlannerPatternTest, QsaPoolingDoesNotDropRotationFrequencyFactors) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.qsa_pool", Any(ir::Fused(FusedKind::kMeanPoolNormRopeStore))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  for (bool frequencies : {false, true}) {
    SCOPED_TRACE(frequencies);
    ir::Builder b;
    b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})), {}, kPositions1);
    const TensorId raw = b.Input(F32({2, 4}));
    const TensorId blocks =
        b.State(ir::Dense(Encoding::kBF16, ir::ShapeOf({2, 2})), ir::StateRef{});
    const TensorId norm = b.Weight(F32({2}), W(0));
    // Two pooled blocks, each with the four QSA rotation-position sections.
    const TensorId positions = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({8})));
    const TensorId cells = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2})));
    const TensorId freq = frequencies ? b.Input(F32({1})) : TensorId{};
    const TensorId pooled = b.Pool(raw, {}, {.ratio = 2, .kind = ir::PoolKind::kMean});
    const TensorId weighted = b.Mul(b.RmsNorm(pooled, 1e-6F), norm);
    const TensorId rotated =
        b.Rope(b.Reshape(weighted, ir::ShapeOf({2, 1, 2})), positions, freq,
               {.mode = ir::RopeMode::kInterleavedMulti, .dims = 2, .sections = {1, 0, 0, 0}});
    const TensorId rounded = b.Convert(rotated, Encoding::kBF16);
    const TensorId stored = b.CacheStore(blocks, b.Reshape(rounded, ir::ShapeOf({2, 2})), cells);
    b.Keep(stored);
    const auto g = Finish(b);
    const MatchContext c(g, selection, nullptr);
    EXPECT_EQ(fusions::MeanPoolNormRopeStoreMatch(c, g.producer(stored)).has_value(), !frequencies);
    CheckRegisteredRewrite("mean_pool_norm_rope_store", g, registry, !frequencies);
  }
}

// The four-section positions a QSA pool reads are the input whose typed
// fact says so (ir::InputParams, in the digest), never the one named so: two
// graphs that digest alike plan alike.
TEST(PlannerPatternTest, QsaPositionsAreTheTypedInputNotANamedOne) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.qsa_pool", Any(ir::Fused(FusedKind::kMeanPoolNormRopeStore))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);
  struct Built {
    ir::Graph graph;
    TensorId stored;
  };
  const auto build = [](std::string_view name, ir::InputParams fact) {
    ir::Builder b;
    b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})), name, fact);
    const TensorId raw = b.Input(F32({2, 4}));
    const TensorId blocks =
        b.State(ir::Dense(Encoding::kBF16, ir::ShapeOf({2, 2})), ir::StateRef{});
    const TensorId norm = b.Weight(F32({2}), W(0));
    const TensorId positions = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2})));
    const TensorId cells = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2})));
    const TensorId pooled = b.Pool(raw, {}, {.ratio = 2, .kind = ir::PoolKind::kMean});
    const TensorId weighted = b.Mul(b.RmsNorm(pooled, 1e-6F), norm);
    const TensorId rotated =
        b.Rope(b.Reshape(weighted, ir::ShapeOf({2, 1, 2})), positions, {}, {.dims = 2});
    const TensorId rounded = b.Convert(rotated, Encoding::kBF16);
    const TensorId stored = b.CacheStore(blocks, b.Reshape(rounded, ir::ShapeOf({2, 2})), cells);
    b.Keep(stored);
    return Built{Finish(b), stored};
  };
  const auto matches = [&](const Built& built) {
    const MatchContext c(built.graph, selection, nullptr);
    return fusions::MeanPoolNormRopeStoreMatch(c, built.graph.producer(built.stored)).has_value();
  };
  const Built typed = build("", kPositions1);
  const Built named = build("positions", {});
  const Built other = build("anything", {});
  const Built four = build("positions.4", kPositions4);
  EXPECT_TRUE(matches(typed));
  EXPECT_TRUE(matches(build("renamed", kPositions1)));
  EXPECT_FALSE(matches(named));
  EXPECT_FALSE(matches(four));
  // Names stay out of the digest; the fact is in it.
  EXPECT_EQ(named.graph.Digest(), other.graph.Digest());
  EXPECT_EQ(typed.graph.Digest(), build("renamed", kPositions1).graph.Digest());
  EXPECT_NE(typed.graph.Digest(), named.graph.Digest());
  EXPECT_NE(typed.graph.Digest(), four.graph.Digest());
}

TEST(PlannerIrTest, InputFactsAreChecked) {
  for (const auto fact :
       {ir::InputParams{.fact = ir::InputFact::kNone, .sections = 1},
        ir::InputParams{.fact = ir::InputFact::kPositions, .sections = 0},
        ir::InputParams{.fact = static_cast<ir::InputFact>(9), .sections = 1},
        ir::InputParams{.fact = ir::InputFact::kPositions, .sections = 4, .reserved = {1, 0}}}) {
    ir::Builder b;
    b.Output(b.Scale(b.Input(F32({4}), {}, fact), 1.0F, 0.0F));
    EXPECT_FALSE(std::move(b).Finish().has_value());
  }
}

// A rewrite whose builder refuses it drops that match alone: the round runs
// again without it, its node stays primitive, and the other matches apply.
constexpr std::array kScaleAnchors = {Op::kScale};
constexpr std::array kRefusingTable = {Pattern{
    .name = "t.refusing",
    .kind = PatternKind::kRewrite,
    .result = ir::Primitive(Op::kScale),
    .anchors = kScaleAnchors,
    .match = [](const MatchContext&, ir::NodeId anchor) -> std::optional<Match> {
      return Match{.nodes = {anchor}};
    },
    .rewrite =
        [](RewriteContext& r, const Match& m, std::size_t) {
          const ir::Node& node = r.original().node(m.nodes[0]);
          if (node.Params<ir::ScaleParams>().scale == 2.0F) {
            r.builder().Refuse(ir::GraphError::kFormat, "a test's refused emission");
            return;
          }
          r.Copy(node);
        },
}};

// A pattern of several anchors visits its anchored nodes in node order,
// whatever the order of its anchor list (ApplyRound indexes nodes by
// operation, XM3b): the first anchored node takes the next one with it.
constexpr std::array kAddThenScaleAnchors = {Op::kAdd, Op::kScale};
constexpr std::array kPairingTable = {Pattern{
    .name = "t.pairing",
    .kind = PatternKind::kRewrite,
    .result = ir::Primitive(Op::kScale),
    .anchors = kAddThenScaleAnchors,
    .match = [](const MatchContext& c, ir::NodeId anchor) -> std::optional<Match> {
      const ir::NodeId next{anchor.v + 1};
      if (next.v < c.graph().nodes().size() && !c.taken(next) &&
          (c.graph().node(next).key.op == Op::kAdd || c.graph().node(next).key.op == Op::kScale))
        return Match{.nodes = {anchor, next}};
      return Match{.nodes = {anchor}};
    },
    .own_checks = true,
    .rewrite = [](RewriteContext& r, const Match& m,
                  std::size_t index) { r.Copy(r.original().node(m.nodes[index])); },
}};

TEST(PlannerPatternTest, SeveralAnchorsMatchInNodeOrder) {
  const auto registry = Registry();
  const Policy policy{};
  const SelectionView view(registry, kDevice, policy, false, false);
  ir::Builder b;
  const TensorId x = b.Input(F32({8}));
  const TensorId scaled = b.Scale(x, 3.0F);
  const TensorId added = b.Add(scaled, x);
  const TensorId last = b.Scale(added, 5.0F);
  b.Output(last);
  const ir::Graph g = Finish(b);
  const auto out = ApplyPatternTable(kPairingTable, g, view);
  ASSERT_TRUE(out.has_value()) << out.error().detail;
  ASSERT_EQ(out->applied.size(), 2U);
  // Node order: the first scale takes the add; the last scale stands alone.
  EXPECT_EQ(out->applied[0].replaced,
            (std::vector<ir::NodeId>{g.producer(scaled), g.producer(added)}));
  EXPECT_EQ(out->applied[1].replaced, std::vector<ir::NodeId>{g.producer(last)});
}

TEST(PlannerPatternTest, ARefusedRewriteFallsBackToItsPrimitives) {
  const auto registry = Registry();
  const Policy policy{};
  const SelectionView view(registry, kDevice, policy, false, false);
  ir::Builder b;
  const TensorId x = b.Input(F32({8}));
  const TensorId first = b.Scale(x, 3.0F);
  const TensorId refused = b.Scale(first, 2.0F);
  b.Output(b.Scale(refused, 5.0F));
  const ir::Graph g = Finish(b);
  const auto out = ApplyPatternTable(kRefusingTable, g, view);
  ASSERT_TRUE(out.has_value()) << out.error().detail;
  ASSERT_EQ(out->dropped.size(), 1U);
  EXPECT_EQ(out->dropped[0].pattern, "t.refusing");
  EXPECT_EQ(out->dropped[0].anchor, g.producer(refused));
  EXPECT_NE(out->dropped[0].detail.find("refused emission"), std::string::npos);
  EXPECT_EQ(out->applied.size(), 2U);
  for (const Applied& a : out->applied) EXPECT_NE(a.replaced.front(), g.producer(refused));
  EXPECT_EQ(out->graph.Digest(), g.Digest());
  // The built-in table refuses none of it (StepPlan::dropped_rewrites).
  const auto plan = PlanOf(g.Clone(), registry);
  EXPECT_TRUE(plan.dropped_rewrites.empty());
}

// A final-round pass whose only match is refused applies nothing but keeps
// its dropped record: the retry composes in, maps and all (XM3b review).
constexpr std::array kRefusingFinalTable = {Pattern{
    .name = "t.refusing_final",
    .kind = PatternKind::kRewrite,
    .result = ir::Primitive(Op::kScale),
    .anchors = kScaleAnchors,
    .match = [](const MatchContext&, ir::NodeId anchor) -> std::optional<Match> {
      return Match{.nodes = {anchor}};
    },
    .rewrite =
        [](RewriteContext& r, const Match& m, std::size_t) {
          r.builder().Refuse(ir::GraphError::kFormat, "a test's refused emission");
          (void)m;
        },
    .round = 2,
}};

TEST(PlannerPatternTest, AFinalRoundsOnlyRefusedMatchIsRecorded) {
  const auto registry = Registry();
  const Policy policy{};
  const SelectionView view(registry, kDevice, policy, false, false);
  ir::Builder b;
  const TensorId refused = b.Scale(b.Input(F32({8})), 2.0F);
  b.Output(refused);
  const ir::Graph g = Finish(b);
  const auto out = ApplyPatternTable(kRefusingFinalTable, g, view);
  ASSERT_TRUE(out.has_value()) << out.error().detail;
  ASSERT_EQ(out->dropped.size(), 1U);
  EXPECT_EQ(out->dropped[0].anchor, g.producer(refused));
  EXPECT_TRUE(out->applied.empty());
  EXPECT_EQ(out->from.size(), g.nodes().size());
  EXPECT_EQ(out->graph.Digest(), g.Digest());
}

// One write set (ir::ForEachWrittenSource): a cache store writes its cache,
// a fused node each aliased output's source (a mean-pool store its blocks,
// source 1, not its rotation's source 3).
TEST(PlannerIrTest, WriteSetsAreTheStoresAndAliasedSources) {
  const auto written = [](ir::OpKey key, std::uint8_t nsrc, std::uint8_t nout) {
    ir::Node n{.key = key, .nsrc = nsrc, .nout = nout};
    for (std::uint32_t i = 0; i < nsrc; ++i) n.src.at(i) = TensorId{i};
    for (std::uint32_t i = 0; i < nout; ++i) n.out.at(i) = TensorId{100 + i};
    std::vector<std::size_t> out;
    ir::ForEachWrittenSource(n, [&](std::size_t s) { out.push_back(s); });
    EXPECT_EQ(ir::WritesInPlace(n), !out.empty());
    return out;
  };
  using V = std::vector<std::size_t>;
  EXPECT_EQ(written(ir::Primitive(Op::kCacheStore), 3, 1), V{0});
  EXPECT_EQ(written(ir::Fused(FusedKind::kMeanPoolNormRopeStore), 6, 1), V{1});
  EXPECT_EQ(written(ir::Fused(FusedKind::kGdnStep), 7, 2), V{5});
  EXPECT_EQ(written(ir::Fused(FusedKind::kRopeStore), 4, 1), V{2});
  EXPECT_EQ(written(ir::Primitive(Op::kAdd), 2, 1), V{});
  EXPECT_EQ(written(ir::Fused(FusedKind::kRmsNormMul), 2, 1), V{});
  // An absent aliased source writes nothing.
  ir::Node absent{.key = ir::Fused(FusedKind::kGdnStep), .nsrc = 7, .nout = 2};
  EXPECT_FALSE(ir::WritesInPlace(absent));
}

// A routing implementation's pitched IDs (Capability::pitched_output) get
// the compact copy their byte-layout readers need; the planner reads the
// declared fact, never an implementation's name.
TEST(PlannerPlanTest, PitchedRouteIdsGetACompactCopyByTheirCapability) {
  for (const bool pitched : {false, true}) {
    SCOPED_TRACE(pitched);
    auto implementations = Everything();
    implementations.push_back(
        Fake("ggml.topk_moe.route.fused",
             ex::Capability{.op = ir::Primitive(Op::kRoute), .pitched_output = pitched},
             ir::Primitive(Op::kRoute)));
    implementations.push_back(
        Fake("t.cont", Any(ir::Primitive(Op::kCont)), ir::Primitive(Op::kCont)));
    const auto registry = Registry(std::move(implementations));
    ir::Builder b;
    const auto logits = b.Input(F32({4, 3}));
    const auto route = b.Route(logits, {}, {}, {}, {.normalize = true, .experts = 4, .used = 2});
    b.Output(b.Reshape(route[0], ir::ShapeOf({6})));
    b.Output(route[1]);
    const auto plan = PlanOf(Finish(b), registry);
    const auto names = Names(plan, registry);
    EXPECT_EQ(std::ranges::count(names, "ggml.topk_moe.route.fused"), 1);
    EXPECT_EQ(std::ranges::count(names, "t.cont"), pitched ? 1 : 0);
  }
}

TEST(PlannerPolicyTest, NumericalConstructionRejectsUnrepresentableResourceInventory) {
  EXPECT_EQ(NumericalConstructionBytes(0), 0U);
  EXPECT_FALSE(NumericalConstructionBytes(UINT64_MAX));
  ASSERT_TRUE(NumericalConstructionBytes(ir::Graph::kMaxNodes));
}

// Exact role-bound synthetic evidence for numerical admission controls only.
Policy RoleNumericalPolicy(const ir::Graph& graph, Policy policy, NumericalChange change,
                           std::span<const std::uint16_t> roles,
                           bool wrong_second_geometry = false) {
  const auto source = base::Sha256{}.Update("role-bound numerical control source").Finish();
  const auto semantic = graph.Digest();
  std::vector<NumericalQualification> entries;
  for (const auto& node : graph.nodes()) {
    if (node.key != ir::Primitive(Op::kMatMul) && node.key != ir::Primitive(Op::kMatMulId))
      continue;
    const auto& weight = graph.tensor(graph.root(node.src[0]));
    const auto* ref = std::get_if<ir::WeightRef>(&weight.binding);
    if (!ref || !std::ranges::contains(roles, ref->role)) continue;
    std::array<const ir::TensorDesc*, ir::kMaxSources> sources{};
    for (std::size_t i = 0; i < node.nsrc; ++i) sources[i] = &graph.tensor(node.src[i]);
    const std::array outputs{&graph.tensor(node.out[0])};
    auto shape = ShapeOfNode(node.key, std::span(sources).first(node.nsrc), outputs);
    auto max_n = weight.ne(1);
    if (wrong_second_geometry && ref->role == 1) ++max_n;
    entries.push_back({.change = change,
                       .evidence = base::Sha256{}.Update(std::to_string(ref->role)).Finish(),
                       .source = source,
                       .semantic = semantic,
                       .stage = 0,
                       .component = node.component,
                       .anchor = node.key,
                       .arch = kDevice.arch,
                       .min_rows = shape.rows,
                       .max_rows = shape.rows,
                       .max_k = weight.ne(0),
                       .max_n = max_n,
                       .exact_shape = true,
                       .weight_role = ref->role});
  }
  auto bound = NumericalQualifications::Bind(entries, source, semantic);
  EXPECT_TRUE(bound) << (bound ? "" : bound.error());
  if (bound) policy.numerical = std::move(*bound);
  policy.active_stage = 0;
  return policy;
}

TEST(PlannerPatternTest, QuantizedGluAuthenticatesBothProductsAndPreparedCompoundOperands) {
  for (const bool routed : {false, true}) {
    for (const bool already_fused : {false, true}) {
      for (unsigned authority = 0; authority < 8; ++authority) {
        SCOPED_TRACE(routed);
        SCOPED_TRACE(already_fused);
        SCOPED_TRACE(authority);
        auto implementations = Everything();
        // These controls have no incumbent conversion-equivalence fact.
        auto product = Any(ir::Primitive(routed ? Op::kMatMulId : Op::kMatMul));
        product.priority = 100;
        implementations.push_back(Fake("test.changed_product", product));
        auto fused = Any(ir::Fused(routed ? FusedKind::kMatMulIdGlu : FusedKind::kMatMulGlu));
        fused.priority = 100;
        implementations.push_back(Fake("test.changed_glu", fused));
        const auto registry = Registry(std::move(implementations));
        ir::Builder b;
        b.SetComponent(1);
        const auto x = b.Input(F32({256, 4}));
        std::array<TensorId, 2> weights{};
        for (std::uint16_t role = 0; role < 2; ++role) {
          auto ref = W(role);
          if ((authority == 3 || authority == 7) && role == 1) ref.stage = 1;
          auto format = Q8(256, 128);
          if (routed) format.shape = ir::ShapeOf({256, 128, 4});
          weights[role] = b.Weight(format, ref);
        }
        const auto ids =
            routed ? b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 4}))) : TensorId{};
        const auto input = routed ? b.Reshape(x, ir::ShapeOf({256, 1, 4})) : x;
        const auto gate = routed ? b.MatMulId(weights[0], input, ids) : b.MatMul(weights[0], input);
        const auto up = routed ? b.MatMulId(weights[1], input, ids) : b.MatMul(weights[1], input);
        b.Output(b.Glu(gate, up, {}));
        auto primitive = Finish(b);
        std::array<ir::NodeId, 2> original_sites{};
        std::size_t found = 0;
        for (std::uint32_t i = 0; i < primitive.nodes().size(); ++i)
          if (primitive.node({i}).key == product.op) original_sites.at(found++) = {i};
        ASSERT_EQ(found, 2U);
        Policy policy{.disabled = {"float_mul_mat_glu", "mul_mat_glu", "paired_glu_products"}};
        const std::array<std::uint16_t, 1> first{0};
        const std::array<std::uint16_t, 2> both{0, 1};
        if (authority != 0 && authority != 4)
          policy = RoleNumericalPolicy(primitive, policy, NumericalChange::kQ8VectorReduction,
                                       authority == 1 ? std::span<const std::uint16_t>(first)
                                                      : std::span<const std::uint16_t>(both),
                                       authority == 5);
        if (authority == 6 || authority == 7) {
          std::vector<NumericalQualification> entries(policy.numerical->entries().begin(),
                                                      policy.numerical->entries().end());
          if (authority == 6) {
            // The review's counterexample supplied gate-side GLU/compound
            // grants rather than either original product contract.
            entries.resize(2);
            entries[0].anchor = ir::Primitive(Op::kGlu);
            entries[0].max_k = 128;
            entries[0].max_n = 0;
            entries[0].weight_role = 0;
            entries[1] = entries[0];
            entries[1].anchor = fused.op;
            entries[1].max_k = 256;
            entries[1].max_n = 128;
          } else {
            // Even a whole-component role wildcard cannot borrow authority
            // for a weight belonging to a different authenticated stage.
            for (auto& entry : entries) entry.weight_role = UINT16_MAX;
          }
          auto qualified = NumericalQualifications::Bind(entries, entries.front().source,
                                                         entries.front().semantic);
          ASSERT_TRUE(qualified) << (qualified ? "" : qualified.error());
          policy.numerical = std::move(*qualified);
        }
        if (authority == 4) policy.numerical_candidates = {NumericalChange::kQ8VectorReduction};
        auto graph = CloneOf(primitive);
        if (already_fused) {
          // Supply the fused input directly rather than relying on a round-0
          // proof transfer. Grants still describe each original product.
          ir::Builder direct;
          direct.SetComponent(1);
          const auto dx = direct.Input(F32({256, 4}));
          std::array<TensorId, 2> dw{};
          for (std::size_t i = 0; i < dw.size(); ++i)
            dw[i] = direct.Weight(primitive.tensor(weights[i]).format,
                                  std::get<ir::WeightRef>(primitive.tensor(weights[i]).binding));
          if (routed) {
            const auto di = direct.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 4})));
            const std::array src{dw[0], dw[1], dx, di};
            direct.Output(direct.Fused(FusedKind::kMatMulIdGlu, src,
                                       ir::MoeExpertsParams{.glu = {}, .hidden = 128})[0]);
          } else {
            const std::array src{dw[0], dw[1], dx};
            direct.Output(direct.Fused(FusedKind::kMatMulGlu, src, ir::GluParams{})[0]);
          }
          graph = Finish(direct);
        }
        const auto plan = PlanOf(std::move(graph), registry, policy);
        const bool permitted = authority == 2 || authority == 4;
        const auto compound = std::ranges::find(plan.graph.nodes(), fused.op, &ir::Node::key);
        if (already_fused || permitted) {
          ASSERT_NE(compound, plan.graph.nodes().end());
          EXPECT_EQ(plan.graph.tensor(compound->src[2]).format.encoding == Encoding::kQ8_1,
                    permitted);
        }
        std::size_t preparations = 0, paired = 0;
        for (const auto& applied : plan.applied) {
          if (applied.pattern != "vecq_glu" && applied.pattern != "vecq_inputs") continue;
          if (applied.pattern == "vecq_glu") {
            ++paired;
            ASSERT_EQ(applied.numerical_proofs.size(), 2U);
            EXPECT_EQ(applied.numerical_proofs[0].site, original_sites[0]);
            EXPECT_EQ(applied.numerical_proofs[1].site, original_sites[1]);
          }
          if (applied.pattern == "vecq_inputs" && permitted) {
            ++preparations;
            ASSERT_EQ(applied.numerical_proofs.size(), 2U);
            EXPECT_EQ(applied.numerical_proofs[0].weight_operand, 0U);
            EXPECT_EQ(applied.numerical_proofs[1].weight_operand, 1U);
          }
          for (const auto& proof : applied.numerical_proofs) {
            EXPECT_EQ(proof.candidate, authority == 4);
            EXPECT_EQ(proof.actual.rows, 4U);
            EXPECT_EQ(proof.actual.k, 256U);
            EXPECT_EQ(proof.actual.n, 128U);
            ASSERT_TRUE(proof.observed.weight);
            EXPECT_EQ(proof.observed.weight->component, 1U);
            EXPECT_LT(proof.observed.weight->role, 2U);
            EXPECT_EQ(
                proof.observed.weight->stage,
                ((authority == 3 || authority == 7) && proof.observed.weight->role == 1) ? 1U : 0U);
            EXPECT_EQ(proof.observed.operand_format.encoding, Encoding::kQ8_0);
            EXPECT_EQ(proof.observed.leaf_format.encoding, Encoding::kQ8_0);
            if (!proof.candidate) {
              EXPECT_EQ(proof.qualification.stage, 0U);
              EXPECT_EQ(proof.qualification.anchor, product.op);
              EXPECT_NE(proof.qualification.evidence, base::Sha256Digest{});
            }
          }
        }
        EXPECT_EQ(paired, !already_fused && permitted ? 1U : 0U);
        EXPECT_EQ(preparations, permitted ? 1U : 0U);
        if (authority == 1 || authority == 3 || authority == 5 || authority == 6 || authority == 7)
          EXPECT_FALSE(plan.missing_numerical.empty());
      }
    }
  }
}

TEST(PlannerPatternTest, QuantizedGluCannotEraseAnExplicitProductConstraint) {
  auto implementations = Everything();
  auto product = Any(ir::Primitive(Op::kMatMul));
  product.priority = 100;
  implementations.push_back(Fake("test.changed_product", product));
  implementations.push_back(Fake("test.changed_glu", Any(ir::Fused(FusedKind::kMatMulGlu))));
  const auto registry = Registry(std::move(implementations));
  ir::Builder builder;
  builder.SetComponent(1);
  const auto x = builder.Input(F32({256, 4}));
  const auto gate = builder.MatMul(builder.Weight(Q8(256, 128), W(0)), x);
  const auto up =
      builder.MatMul(builder.Weight(Q8(256, 128), W(1)), x, {.accumulate = ir::Accumulate::kF32});
  builder.Output(builder.Glu(gate, up, {}));
  auto graph = Finish(builder);
  const std::array<std::uint16_t, 2> roles{0, 1};
  auto policy = RoleNumericalPolicy(graph, {}, NumericalChange::kQ8VectorReduction, roles);
  const auto plan = PlanOf(std::move(graph), registry, policy);
  EXPECT_EQ(std::ranges::count(plan.applied, "vecq_glu", &Applied::pattern), 0);
  EXPECT_EQ(std::ranges::count(plan.graph.nodes(), ir::Primitive(Op::kGlu), &ir::Node::key), 1);
  const auto constrained = std::ranges::find_if(plan.graph.nodes(), [](const auto& node) {
    return node.key == ir::Primitive(Op::kMatMul) &&
           node.template Params<ir::ProductParams>().accumulate == ir::Accumulate::kF32;
  });
  ASSERT_NE(constrained, plan.graph.nodes().end());
  EXPECT_EQ(plan.graph.tensor(constrained->src[1]).format.encoding, Encoding::kQ8_1);
}

TEST(PlannerPatternTest, SharedChangedPreparationQualifiesEveryRecipientAndRetainsEachProof) {
  for (const auto encoding : {Encoding::kMxfp8, Encoding::kQ8_0}) {
    for (unsigned authority = 0; authority < 6; ++authority) {
      SCOPED_TRACE(static_cast<unsigned>(encoding));
      SCOPED_TRACE(authority);
      auto implementations = Everything();
      auto product = Any(ir::Primitive(Op::kMatMul));
      product.priority = 100;  // No incumbent-equivalence fact, for either input encoding.
      implementations.push_back(Fake("t.changed_product", product));
      implementations.push_back(Fake("t.prepare", Any(ir::Primitive(Op::kPrepare))));
      const auto registry = Registry(std::move(implementations));
      ir::Builder b;
      b.SetComponent(1);
      const auto x = b.Input(F32({128, 2}));
      std::array<ir::NodeId, 2> sites{};
      for (std::uint16_t role = 0; role < 2; ++role) {
        auto ref = W(role);
        if (authority == 3 && role == 1)
          ref.stage = 1;  // A foreign-stage weight stays unqualified.
        const auto format = encoding == Encoding::kMxfp8
                                ? format::TensorFormat{.encoding = encoding,
                                                       .layout = Layout::kScaleAtoms,
                                                       .shape = ir::ShapeOf({128, 8 + 8ULL * role})}
                                : Q8(128, 8 + 8ULL * role);
        const auto w = b.Weight(format, ref);
        const auto y = b.MatMul(w, x);
        b.Output(b.Scale(y, 2));
      }
      const auto graph = Finish(b);
      // Resolve primitive IDs before planning/remapping.
      std::size_t at = 0;
      for (std::uint32_t i = 0; i < graph.nodes().size(); ++i)
        if (graph.node({i}).key == ir::Primitive(Op::kMatMul)) sites.at(at++) = {i};
      const auto change = encoding == Encoding::kMxfp8 ? NumericalChange::kMxfp8ProductInput
                                                       : NumericalChange::kQ8VectorReduction;
      const std::array<std::uint16_t, 2> both{0, 1};
      const std::array<std::uint16_t, 1> first{0};
      Policy policy;
      if (authority != 0 && authority != 4)
        policy = RoleNumericalPolicy(graph, policy, change,
                                     authority == 1 ? std::span<const std::uint16_t>(first)
                                                    : std::span<const std::uint16_t>(both),
                                     authority == 5);
      if (authority == 4) policy.numerical_candidates = {change};
      const auto plan = PlanOf(graph.Clone(), registry, policy);
      std::size_t changed = 0, proof_count = 0;
      for (const auto& node : plan.graph.nodes())
        if (node.key == ir::Primitive(Op::kMatMul) &&
            plan.graph.tensor(node.src[1]).format.encoding != Encoding::kF32)
          ++changed;
      EXPECT_EQ(changed, authority == 0
                             ? 0U
                             : (authority == 1 || authority == 3 || authority == 5 ? 1U : 2U));
      for (const auto& applied : plan.applied) {
        for (const auto& proof : applied.numerical_proofs) {
          EXPECT_TRUE(std::ranges::contains(sites, proof.site));
          if (!proof.candidate)
            EXPECT_EQ(proof.site, sites.at(proof.qualification.weight_role == 1 ? 1 : 0));
          EXPECT_EQ(proof.actual.rows, 2U);
          EXPECT_EQ(proof.actual.k, 128U);
          EXPECT_EQ(proof.candidate, authority == 4);
          if (!proof.candidate) {
            EXPECT_EQ(proof.qualification.stage, 0U);
            EXPECT_EQ(proof.actual.n, proof.qualification.max_n);
            EXPECT_NE(proof.qualification.evidence, base::Sha256Digest{});
          }
          ++proof_count;
        }
      }
      EXPECT_EQ(proof_count, changed);
      EXPECT_EQ(std::ranges::count(plan.graph.nodes(), ir::Primitive(Op::kPrepare), &ir::Node::key),
                authority == 0 ? 0 : 1);
      if (authority == 1 || authority == 3 || authority == 5)
        EXPECT_FALSE(plan.missing_numerical.empty());
    }
  }
}

TEST(PlannerPatternTest, GroupedVecQRequiresTheActualProductQualification) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.grouped", Any(ir::Fused(FusedKind::kGroupedMatMul))));
  implementations.push_back(Fake("t.cont", Any(ir::Primitive(Op::kCont))));
  const auto registry = Registry(std::move(implementations));
  ir::Builder b;
  b.SetComponent(1);
  const auto leaf = b.Weight(Q8(64, 48), W(7));
  const auto w = b.Reshape(leaf, ir::ShapeOf({64, 16, 3}));
  const auto x = b.Input(F32({64, 3, 2}));
  const auto y = b.MatMul(w, b.Permute(x, {0, 2, 1, 3}));
  b.Output(b.Cont(b.Permute(y, {0, 2, 1, 3}), ir::ShapeOf({48, 2})));
  const auto graph = Finish(b);
  const auto product = graph.producer(y);
  const auto grouped_product = fusions::GroupedProductOf(graph, product);
  ASSERT_TRUE(grouped_product.has_value());
  EXPECT_EQ(grouped_product->product, product);
  EXPECT_EQ(grouped_product->leaf, leaf);
  EXPECT_EQ(grouped_product->weight, w);
  EXPECT_EQ(grouped_product->input, x);
  const std::array<std::uint16_t, 1> role{7};
  // 0: unqualified, 1: concrete full-leaf role qualification [64, 48],
  // 2: explicit candidate proposal, 3: wildcard role [64, 48],
  // 4: unprojected per-group [64, 16] without full-leaf authority,
  // 5: non-exact full-leaf [64, 48].
  for (unsigned authority = 0; authority < 6; ++authority) {
    SCOPED_TRACE(authority);
    Policy policy;
    if (authority == 1 || authority >= 3) {
      policy = RoleNumericalPolicy(graph, policy, NumericalChange::kQ8VectorReduction, role);
      if (authority >= 3) {
        std::vector<NumericalQualification> entries(policy.numerical->entries().begin(),
                                                    policy.numerical->entries().end());
        ASSERT_EQ(entries.size(), 1U);
        if (authority == 3) entries[0].weight_role = UINT16_MAX;
        if (authority == 4) entries[0].max_n = 16;
        if (authority == 5) {
          entries[0].exact_shape = false;
          entries[0].exact_dimensions = false;
        }
        auto bound = NumericalQualifications::Bind(entries, entries[0].source, entries[0].semantic);
        ASSERT_TRUE(bound) << (bound ? "" : bound.error());
        policy.numerical = std::move(*bound);
      }
    }
    if (authority == 2) policy.numerical_candidates = {NumericalChange::kQ8VectorReduction};
    const SelectionView view(registry, kDevice, policy, false, false);
    const auto matched =
        view.Qualification(NumericalChange::kQ8VectorReduction, graph, graph.node(product));
    EXPECT_EQ(matched.has_value(), authority == 1);
    if (matched) {
      EXPECT_EQ(matched->weight_role, 7U);
      EXPECT_EQ(matched->max_k, 64U);
      EXPECT_EQ(matched->max_n, 16U);
    }
    if (authority == 1) {
      // The role's full-leaf qualification, bound to each mutated graph.
      CheckMatcherRewrites(
          "grouped_vecq", graph, registry, &policy, nullptr, [&](const ir::Graph& g) {
            return RoleNumericalPolicy(g, {}, NumericalChange::kQ8VectorReduction, role);
          });
    }
    const auto plan = PlanOf(graph.Clone(), registry, policy);
    const auto found = std::ranges::find(plan.applied, "grouped_vecq", &Applied::pattern);
    const bool permitted = authority == 1 || authority == 2;
    EXPECT_EQ(found != plan.applied.end(), permitted);
    if (found != plan.applied.end()) {
      ASSERT_EQ(found->numerical_proofs.size(), 1U);
      const auto& proof = found->numerical_proofs[0];
      EXPECT_EQ(proof.site, product);
      EXPECT_EQ(proof.candidate, authority == 2);
      EXPECT_EQ(proof.grouped_projection, authority == 1);
      EXPECT_EQ(proof.actual.rows, 2U);
      EXPECT_EQ(proof.actual.k, 64U);
      EXPECT_EQ(proof.actual.n, 16U);
      ASSERT_TRUE(proof.observed.weight.has_value());
      EXPECT_EQ(*proof.observed.weight, W(7));
      EXPECT_EQ(proof.observed.operand_format.shape.ne,
                (std::array<std::uint64_t, 4>{64, 16, 3, 1}));
      EXPECT_EQ(proof.observed.leaf_format.shape.ne, (std::array<std::uint64_t, 4>{64, 48, 1, 1}));
      if (authority == 1) {
        EXPECT_EQ(proof.qualification.max_k, 64U);
        EXPECT_EQ(proof.qualification.max_n, 16U);
        const auto bytes = PlanReportInventory::StorageBytes(plan, registry);
        ASSERT_TRUE(bytes.has_value());
        const auto inventory = PlanReportInventory::Capture(plan, registry, *bytes);
        ASSERT_TRUE(inventory.has_value());
        std::string streamed, captured;
        StreamPlanReport(plan, registry, [&](std::string_view part) { streamed.append(part); });
        inventory->Stream([&](std::string_view part) { captured.append(part); });
        EXPECT_EQ(streamed, captured);
        bool saw_pattern = false;
        std::string_view remaining = streamed;
        while (!remaining.empty()) {
          const auto end = remaining.find('\n');
          ASSERT_NE(end, std::string_view::npos);
          auto json = base::json::Parse(remaining.substr(0, end));
          ASSERT_TRUE(json.has_value());
          if (json->root().find("kind")->string() == "pattern" &&
              json->root().find("name")->string() == "grouped_vecq") {
            const auto recipient = json->root().find("numerical_recipients")->at(0);
            EXPECT_EQ(recipient.find("rows")->int64(), 2);
            EXPECT_EQ(recipient.find("k")->int64(), 64);
            EXPECT_EQ(recipient.find("n")->int64(), 16);
            EXPECT_TRUE(recipient.find("grouped_projection")->boolean());
            const auto envelope = recipient.find("qualified_envelope");
            ASSERT_TRUE(envelope.has_value());
            EXPECT_EQ(envelope->at(2).int64(), 64);
            EXPECT_EQ(envelope->at(3).int64(), 16);
            const auto leaf_envelope = recipient.find("qualified_leaf_envelope");
            ASSERT_TRUE(leaf_envelope.has_value());
            EXPECT_EQ(leaf_envelope->at(2).int64(), 64);
            EXPECT_EQ(leaf_envelope->at(3).int64(), 48);
            const auto observed = recipient.find("observed");
            ASSERT_TRUE(observed.has_value());
            EXPECT_EQ(observed->find("weight_operand")->find("shape")->at(1).int64(), 16);
            EXPECT_EQ(observed->find("weight_operand")->find("shape")->at(2).int64(), 3);
            EXPECT_EQ(observed->find("weight_operand")->find("encoding_params")->size(), 9U);
            EXPECT_EQ(observed->find("weight_leaf")->find("shape")->at(1).int64(), 48);
            saw_pattern = true;
          }
          remaining.remove_prefix(end + 1);
        }
        EXPECT_TRUE(saw_pattern);
      }
    } else {
      EXPECT_FALSE(plan.missing_numerical.empty());
    }
  }
}

TEST(PlannerPatternTest,
     GroupedQualificationProjectionRejectsMalformedUnclosedAndSharedLeafMisuse) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.grouped", Any(ir::Fused(FusedKind::kGroupedMatMul))));
  implementations.push_back(Fake("t.cont", Any(ir::Primitive(Op::kCont))));
  implementations.push_back(Fake("t.prepare", Any(ir::Primitive(Op::kPrepare))));
  auto changed = Any(ir::Primitive(Op::kMatMul));
  changed.priority = 100;
  implementations.push_back(Fake("t.changed_product", changed));
  const auto registry = Registry(std::move(implementations));
  const std::array<std::uint16_t, 1> role{7};

  // 0: valid closed grouped product, 1: non-zero view offset on weight,
  // 2: non-contiguous weight view, 3: wrong input permute axes,
  // 4: missing input permute, 5: wrong output permute axes,
  // 6: missing Cont assembly, 7: mismatched Cont shape,
  // 8: groups < 2, 9: unclosed product output escaping to graph outputs.
  for (unsigned mutation = 0; mutation < 10; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    b.SetComponent(1);
    const std::uint64_t groups = mutation == 8 ? 1U : 3U;
    const std::uint64_t n_per = mutation == 8 ? 48U : 16U;
    const auto leaf = b.Weight(Q8(64, 48), W(7));
    TensorId w{};
    if (mutation == 1) {
      const auto sub = b.View(leaf, ir::ShapeOf({64, 32}), ir::NaturalStrides(Q8(64, 32)), 68);
      w = b.Reshape(sub, ir::ShapeOf({64, 16, 2}));
    } else if (mutation == 2) {
      w = b.View(leaf, ir::ShapeOf({64, 8, 3}), {34, 136, 1088, 3264}, 0);
    } else {
      w = b.Reshape(leaf, ir::ShapeOf({64, n_per, groups}));
    }
    ASSERT_TRUE(b.ok()) << (b.error() ? b.error()->detail : "");
    const std::uint64_t w_groups = b.tensor(w).ne(2);
    const std::uint64_t w_n = b.tensor(w).ne(1);
    const bool swapped_x = mutation == 3 || mutation == 4;
    const auto x = b.Input(F32({64, swapped_x ? 2U : w_groups, swapped_x ? w_groups : 2U}));
    const auto x_in = mutation == 4
                          ? x
                          : b.Permute(x, mutation == 3 ? std::array<std::uint8_t, 4>{0, 1, 2, 3}
                                                       : std::array<std::uint8_t, 4>{0, 2, 1, 3});
    const auto y = b.MatMul(w, x_in);
    if (mutation == 9) b.Output(y);
    const auto y_out = b.Permute(y, mutation == 5 ? std::array<std::uint8_t, 4>{0, 1, 2, 3}
                                                  : std::array<std::uint8_t, 4>{0, 2, 1, 3});
    if (mutation == 6) {
      b.Output(y_out);
    } else {
      const auto cont_shape =
          mutation == 7 ? ir::ShapeOf({w_n * w_groups * 2, 1}) : ir::ShapeOf({w_n * w_groups, 2});
      b.Output(b.Cont(y_out, cont_shape));
    }
    const auto graph = Finish(b);
    const auto product = graph.producer(y);
    EXPECT_EQ(fusions::GroupedProductOf(graph, product).has_value(), mutation == 0);
    const auto policy = RoleNumericalPolicy(graph, {}, NumericalChange::kQ8VectorReduction, role);
    const SelectionView view(registry, kDevice, policy, false, false);
    EXPECT_EQ(view.Qualification(NumericalChange::kQ8VectorReduction, graph, graph.node(product))
                  .has_value(),
              mutation == 0);
    const auto plan = PlanOf(graph.Clone(), registry, policy);
    const auto found = std::ranges::find(plan.applied, "grouped_vecq", &Applied::pattern);
    EXPECT_EQ(found != plan.applied.end(), mutation == 0);
  }

  // Shared-leaf isolation: a single weight leaf [64, 48] consumed in the same
  // plan by a valid dense [64, 48] MatMul, a valid closed grouped [64, 16, 3]
  // product, and malformed/unclosed consumers qualifies the dense consumer with
  // full-leaf [1, 1, 64, 48] (grouped_projection == false), the closed grouped
  // consumer with projected [1, 1, 64, 16] (grouped_projection == true and
  // qualified_leaf_envelope == [1, 1, 64, 48]), and rejects only the malformed
  // consumer sites.
  ir::Builder shared;
  shared.SetComponent(1);
  const auto leaf = shared.Weight(Q8(64, 48), W(7));
  const auto x_dense = shared.Input(F32({64, 1}));
  const auto y_dense = shared.MatMul(leaf, x_dense);
  shared.Output(y_dense);
  const auto w_grouped = shared.Reshape(leaf, ir::ShapeOf({64, 16, 3}));
  const auto x_grouped = shared.Input(F32({64, 3, 1}));
  const auto y_grouped = shared.MatMul(w_grouped, shared.Permute(x_grouped, {0, 2, 1, 3}));
  shared.Output(shared.Cont(shared.Permute(y_grouped, {0, 2, 1, 3}), ir::ShapeOf({48, 1})));
  const auto w_slice = shared.View(leaf, ir::ShapeOf({64, 16}), ir::NaturalStrides(Q8(64, 48)), 0);
  const auto x_slice = shared.Input(F32({64, 1}));
  const auto y_slice = shared.MatMul(w_slice, x_slice);
  shared.Output(y_slice);
  const auto w_unclosed = shared.Reshape(leaf, ir::ShapeOf({64, 16, 3}));
  const auto x_unclosed = shared.Input(F32({64, 3, 1}));
  const auto y_unclosed = shared.MatMul(w_unclosed, shared.Permute(x_unclosed, {0, 2, 1, 3}));
  shared.Output(y_unclosed);
  shared.Output(shared.Cont(shared.Permute(y_unclosed, {0, 2, 1, 3}), ir::ShapeOf({48, 1})));
  const auto shared_graph = Finish(shared);
  const auto dense_site = shared_graph.producer(y_dense);
  const auto grouped_site = shared_graph.producer(y_grouped);
  const auto slice_site = shared_graph.producer(y_slice);
  const auto unclosed_site = shared_graph.producer(y_unclosed);
  EXPECT_TRUE(fusions::GroupedProductOf(shared_graph, grouped_site).has_value());
  EXPECT_FALSE(fusions::GroupedProductOf(shared_graph, slice_site).has_value());
  EXPECT_FALSE(fusions::GroupedProductOf(shared_graph, unclosed_site).has_value());

  // Bind a single concrete full-leaf [1, 1, 64, 48] qualification for role 7.
  const auto source = base::Sha256{}.Update("shared-leaf control source").Finish();
  const auto semantic = shared_graph.Digest();
  const NumericalQualification full_leaf_grant{
      .change = NumericalChange::kQ8VectorReduction,
      .evidence = base::Sha256{}.Update("role-7-full-leaf").Finish(),
      .source = source,
      .semantic = semantic,
      .stage = 0,
      .component = 1,
      .anchor = ir::Primitive(Op::kMatMul),
      .arch = kDevice.arch,
      .min_rows = 1,
      .max_rows = 1,
      .max_k = 64,
      .max_n = 48,
      .exact_dimensions = true,
      .weight_role = 7};
  auto bound = NumericalQualifications::Bind(std::array{full_leaf_grant}, source, semantic);
  ASSERT_TRUE(bound.has_value());
  const Policy policy{.numerical = std::move(*bound), .active_stage = 0};
  const SelectionView view(registry, kDevice, policy, false, false);
  const auto q_dense = view.Qualification(NumericalChange::kQ8VectorReduction, shared_graph,
                                          shared_graph.node(dense_site));
  ASSERT_TRUE(q_dense.has_value());
  EXPECT_EQ(q_dense->max_k, 64U);
  EXPECT_EQ(q_dense->max_n, 48U);
  const auto q_grouped = view.Qualification(NumericalChange::kQ8VectorReduction, shared_graph,
                                            shared_graph.node(grouped_site));
  ASSERT_TRUE(q_grouped.has_value());
  EXPECT_EQ(q_grouped->max_k, 64U);
  EXPECT_EQ(q_grouped->max_n, 16U);
  EXPECT_FALSE(view.Qualification(NumericalChange::kQ8VectorReduction, shared_graph,
                                  shared_graph.node(slice_site))
                   .has_value());
  EXPECT_FALSE(view.Qualification(NumericalChange::kQ8VectorReduction, shared_graph,
                                  shared_graph.node(unclosed_site))
                   .has_value());

  const auto plan = PlanOf(shared_graph.Clone(), registry, policy);
  const auto found_grouped = std::ranges::find(plan.applied, "grouped_vecq", &Applied::pattern);
  ASSERT_NE(found_grouped, plan.applied.end());
  ASSERT_EQ(found_grouped->numerical_proofs.size(), 1U);
  EXPECT_EQ(found_grouped->numerical_proofs[0].site, grouped_site);
  EXPECT_TRUE(found_grouped->numerical_proofs[0].grouped_projection);
  EXPECT_EQ(found_grouped->numerical_proofs[0].qualification.max_k, 64U);
  EXPECT_EQ(found_grouped->numerical_proofs[0].qualification.max_n, 16U);

  const auto found_dense = std::ranges::find(plan.applied, "vecq_inputs", &Applied::pattern);
  ASSERT_NE(found_dense, plan.applied.end());
  ASSERT_EQ(found_dense->numerical_proofs.size(), 1U);
  EXPECT_EQ(found_dense->numerical_proofs[0].site, dense_site);
  EXPECT_FALSE(found_dense->numerical_proofs[0].grouped_projection);
  EXPECT_EQ(found_dense->numerical_proofs[0].qualification.max_k, 64U);
  EXPECT_EQ(found_dense->numerical_proofs[0].qualification.max_n, 48U);

  std::string streamed;
  StreamPlanReport(plan, registry, [&](std::string_view part) { streamed.append(part); });
  bool saw_grouped_report = false, saw_dense_report = false;
  std::string_view remaining = streamed;
  while (!remaining.empty()) {
    const auto end = remaining.find('\n');
    ASSERT_NE(end, std::string_view::npos);
    auto json = base::json::Parse(remaining.substr(0, end));
    ASSERT_TRUE(json.has_value());
    if (json->root().find("kind")->string() == "pattern") {
      const auto name = json->root().find("name")->string();
      if (name == "grouped_vecq") {
        const auto recipient = json->root().find("numerical_recipients")->at(0);
        EXPECT_TRUE(recipient.find("grouped_projection")->boolean());
        const auto env = recipient.find("qualified_envelope");
        ASSERT_TRUE(env.has_value());
        EXPECT_EQ(env->at(0).int64(), 1);
        EXPECT_EQ(env->at(1).int64(), 1);
        EXPECT_EQ(env->at(2).int64(), 64);
        EXPECT_EQ(env->at(3).int64(), 16);
        const auto leaf_env = recipient.find("qualified_leaf_envelope");
        ASSERT_TRUE(leaf_env.has_value());
        EXPECT_EQ(leaf_env->at(0).int64(), 1);
        EXPECT_EQ(leaf_env->at(1).int64(), 1);
        EXPECT_EQ(leaf_env->at(2).int64(), 64);
        EXPECT_EQ(leaf_env->at(3).int64(), 48);
        saw_grouped_report = true;
      } else if (name == "vecq_inputs") {
        const auto recipient = json->root().find("numerical_recipients")->at(0);
        EXPECT_FALSE(recipient.find("grouped_projection").has_value());
        EXPECT_FALSE(recipient.find("qualified_leaf_envelope").has_value());
        const auto env = recipient.find("qualified_envelope");
        ASSERT_TRUE(env.has_value());
        EXPECT_EQ(env->at(0).int64(), 1);
        EXPECT_EQ(env->at(1).int64(), 1);
        EXPECT_EQ(env->at(2).int64(), 64);
        EXPECT_EQ(env->at(3).int64(), 48);
        saw_dense_report = true;
      }
    }
    remaining.remove_prefix(end + 1);
  }
  EXPECT_TRUE(saw_grouped_report);
  EXPECT_TRUE(saw_dense_report);

  // Only the malformed sites fail qualification; the dense MatMul takes Q8_1,
  // the closed grouped product becomes kGroupedMatMul, and the two malformed
  // MatMul sites remain F32.
  EXPECT_EQ(
      std::ranges::count(plan.graph.nodes(), ir::Fused(FusedKind::kGroupedMatMul), &ir::Node::key),
      1);
  EXPECT_EQ(std::ranges::count(plan.graph.nodes(), ir::Primitive(Op::kPrepare), &ir::Node::key), 1);
  std::size_t q8_products = 0, f32_products = 0;
  for (const auto& node : plan.graph.nodes()) {
    if (node.key != ir::Primitive(Op::kMatMul)) continue;
    if (plan.graph.tensor(node.src[1]).format.encoding == Encoding::kQ8_1)
      ++q8_products;
    else if (plan.graph.tensor(node.src[1]).format.encoding == Encoding::kF32)
      ++f32_products;
  }
  EXPECT_EQ(q8_products, 1U);
  EXPECT_EQ(f32_products, 2U);
  EXPECT_TRUE(plan.missing_numerical.empty());
}

TEST(PlannerPatternTest, MqaOutAGroupedAndDenseVecQQualifyAtOneRowAndRefuseMultiRow) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.grouped", Any(ir::Fused(FusedKind::kGroupedMatMul))));
  implementations.push_back(Fake("t.cont", Any(ir::Primitive(Op::kCont))));
  implementations.push_back(Fake("t.prepare", Any(ir::Primitive(Op::kPrepare))));
  auto changed = Any(ir::Primitive(Op::kMatMul));
  changed.priority = 100;
  implementations.push_back(Fake("t.changed_product", changed));
  const auto registry = Registry(std::move(implementations));

  // Real MQA output projection geometry: out_a (role 6) full leaf [1536, 32768]
  // reshaped to [1536, 2048, 16] for grouped_vecq, feeding out_b (role 7)
  // [32768, 7168] for vecq_inputs, under a single-row (rows = {1}) incumbent
  // qualification.
  for (const std::uint64_t rows : {1ULL, 2ULL, 4ULL}) {
    SCOPED_TRACE(rows);
    ir::Builder b;
    b.SetComponent(3);
    const auto out_a =
        b.Weight(Q8(1536, 32768), ir::WeightRef{.stage = 0, .component = 3, .role = 6});
    const auto out_b =
        b.Weight(Q8(32768, 7168), ir::WeightRef{.stage = 0, .component = 3, .role = 7});
    const auto x = b.Input(F32({1536, 16, rows}));
    const auto groups = b.Reshape(out_a, ir::ShapeOf({1536, 2048, 16}));
    const auto low_grouped = b.MatMul(groups, b.Permute(x, {0, 2, 1, 3}));
    const auto low = b.Cont(b.Permute(low_grouped, {0, 2, 1, 3}), ir::ShapeOf({32768, rows}));
    const auto y = b.MatMul(out_b, low);
    b.Output(y);
    const auto graph = Finish(b);
    const auto out_a_site = graph.producer(low_grouped);
    const auto out_b_site = graph.producer(y);

    const auto source = base::Sha256{}.Update("mqa-out-a-incumbent-source").Finish();
    const auto semantic = graph.Digest();
    const std::array<NumericalQualification, 2> grants{
        NumericalQualification{.change = NumericalChange::kQ8VectorReduction,
                               .evidence = base::Sha256{}.Update("mqa-out-a").Finish(),
                               .source = source,
                               .semantic = semantic,
                               .stage = 0,
                               .component = 3,
                               .anchor = ir::Primitive(Op::kMatMul),
                               .arch = kDevice.arch,
                               .min_rows = 1,
                               .max_rows = 1,
                               .max_k = 1536,
                               .max_n = 32768,
                               .exact_dimensions = true,
                               .incumbent_recipe = true,
                               .weight_role = 6},
        NumericalQualification{.change = NumericalChange::kQ8VectorReduction,
                               .evidence = base::Sha256{}.Update("mqa-out-b").Finish(),
                               .source = source,
                               .semantic = semantic,
                               .stage = 0,
                               .component = 3,
                               .anchor = ir::Primitive(Op::kMatMul),
                               .arch = kDevice.arch,
                               .min_rows = 1,
                               .max_rows = 1,
                               .max_k = 32768,
                               .max_n = 7168,
                               .exact_dimensions = true,
                               .incumbent_recipe = true,
                               .weight_role = 7},
    };
    auto bound = NumericalQualifications::Bind(grants, source, semantic);
    ASSERT_TRUE(bound.has_value());
    const Policy policy{.numerical = std::move(*bound), .active_stage = 0};
    const auto plan = PlanOf(graph.Clone(), registry, policy);
    const auto grouped = std::ranges::find(plan.applied, "grouped_vecq", &Applied::pattern);
    const auto vecq = std::ranges::find(plan.applied, "vecq_inputs", &Applied::pattern);
    if (rows == 1) {
      ASSERT_NE(grouped, plan.applied.end());
      ASSERT_NE(vecq, plan.applied.end());
      EXPECT_TRUE(plan.missing_numerical.empty());
      ASSERT_EQ(grouped->numerical_proofs.size(), 1U);
      EXPECT_EQ(grouped->numerical_proofs[0].site, out_a_site);
      EXPECT_TRUE(grouped->numerical_proofs[0].grouped_projection);
      EXPECT_EQ(grouped->numerical_proofs[0].actual.rows, 1U);
      EXPECT_EQ(grouped->numerical_proofs[0].actual.k, 1536U);
      EXPECT_EQ(grouped->numerical_proofs[0].actual.n, 2048U);
      EXPECT_EQ(grouped->numerical_proofs[0].qualification.max_k, 1536U);
      EXPECT_EQ(grouped->numerical_proofs[0].qualification.max_n, 2048U);
      ASSERT_EQ(vecq->numerical_proofs.size(), 1U);
      EXPECT_EQ(vecq->numerical_proofs[0].site, out_b_site);
      EXPECT_FALSE(vecq->numerical_proofs[0].grouped_projection);
      EXPECT_EQ(vecq->numerical_proofs[0].actual.rows, 1U);
      EXPECT_EQ(vecq->numerical_proofs[0].actual.k, 32768U);
      EXPECT_EQ(vecq->numerical_proofs[0].actual.n, 7168U);
      EXPECT_EQ(std::ranges::count(plan.graph.nodes(), ir::Fused(FusedKind::kGroupedMatMul),
                                   &ir::Node::key),
                1);
      EXPECT_EQ(std::ranges::count(plan.graph.nodes(), ir::Primitive(Op::kPrepare), &ir::Node::key),
                1);
      const auto final_matmul =
          std::ranges::find(plan.graph.nodes(), ir::Primitive(Op::kMatMul), &ir::Node::key);
      ASSERT_NE(final_matmul, plan.graph.nodes().end());
      EXPECT_EQ(plan.graph.tensor(final_matmul->src[1]).format.encoding, Encoding::kQ8_1);
    } else {
      EXPECT_EQ(grouped, plan.applied.end());
      EXPECT_EQ(vecq, plan.applied.end());
      EXPECT_FALSE(plan.missing_numerical.empty());
      EXPECT_EQ(std::ranges::count(plan.graph.nodes(), ir::Fused(FusedKind::kGroupedMatMul),
                                   &ir::Node::key),
                0);
      EXPECT_EQ(std::ranges::count(plan.graph.nodes(), ir::Primitive(Op::kPrepare), &ir::Node::key),
                0);
      EXPECT_FALSE(
          SelectionView(registry, kDevice, policy, false, false)
              .Qualification(NumericalChange::kQ8VectorReduction, graph, graph.node(out_a_site))
              .has_value());
      EXPECT_FALSE(
          SelectionView(registry, kDevice, policy, false, false)
              .Qualification(NumericalChange::kQ8VectorReduction, graph, graph.node(out_b_site))
              .has_value());
    }
  }
}

TEST(PlannerPatternTest, QsaGateQualifiesItsDownstreamProductRatherThanItsMulAnchor) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.product", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("t.cont", Any(ir::Primitive(Op::kCont))));
  implementations.push_back(Fake("t.unary", Any(ir::Primitive(Op::kUnary))));
  implementations.push_back(Fake("t.gate", Any(ir::Fused(FusedKind::kHeadGate))));
  const auto registry = Registry(std::move(implementations));
  ir::Builder b;
  b.SetComponent(1);
  const auto x = b.Input(F32({128, 2}));
  const auto full = b.Input(F32({256, 2}));
  const auto view = b.View(full, ir::ShapeOf({64, 2, 2}), {4, 512, 1024, 2048}, 256);
  const auto gate = b.Cont(view, ir::ShapeOf({128, 2}));
  const auto gated = b.Mul(x, b.Unary(gate, ir::UnaryFn::kSigmoid));
  const auto w = b.Weight(
      {.encoding = Encoding::kMxfp8, .layout = Layout::kScaleAtoms, .shape = ir::ShapeOf({128, 8})},
      W(3));
  const auto product = b.MatMul(w, gated);
  b.Output(product);
  const auto graph = Finish(b);
  const std::array<std::uint16_t, 1> role{3};
  for (unsigned authority = 0; authority < 3; ++authority) {
    Policy policy;
    if (authority == 1)
      policy = RoleNumericalPolicy(graph, policy, NumericalChange::kMxfp8ProductInput, role);
    if (authority == 2) policy.numerical_candidates = {NumericalChange::kMxfp8ProductInput};
    const auto plan = PlanOf(graph.Clone(), registry, policy);
    const auto found = std::ranges::find(plan.applied, "prepared_head_gate", &Applied::pattern);
    EXPECT_EQ(found != plan.applied.end(), authority != 0);
    if (found != plan.applied.end()) {
      ASSERT_EQ(found->numerical_proofs.size(), 1U);
      EXPECT_EQ(found->numerical_proofs[0].site, graph.producer(product));
      EXPECT_EQ(found->numerical_proofs[0].candidate, authority == 2);
    }
  }
}

TEST(PlannerPatternTest, DefaultPreparationRequiresIncumbentFactsAndConstrainsFinalCompetitors) {
  constexpr std::array bf16{Encoding::kBF16};
  const std::array raw{ex::OperandRule{.operand = 0, .encodings = bf16},
                       ex::OperandRule{.operand = 1, .encodings = kF32}};
  const std::array rounded{ex::OperandRule{.operand = 0, .encodings = bf16},
                           ex::OperandRule{.operand = 1, .encodings = bf16}};
  for (const bool facts : {false, true}) {
    auto implementations = Everything();
    auto incumbent = ex::Capability{.op = ir::Primitive(Op::kMatMul), .operands = raw};
    if (facts)
      incumbent.product_arithmetic =
          +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBf16F32; };
    implementations.push_back(Fake("t.raw", incumbent));
    implementations.push_back(
        Fake("t.rounded", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                         .operands = rounded,
                                         .product_arithmetic = +[](const ex::CapabilityQuery&) {
                                           return ir::ProductArithmetic::kBf16F32;
                                         }}));
    // Correct for its typed operands, but it offers no incumbent-equivalence
    // contract. Priority cannot override the required numerical recipe.
    implementations.push_back(Fake(
        "t.unqualified",
        ex::Capability{.op = ir::Primitive(Op::kMatMul), .operands = rounded, .priority = 100}));
    implementations.push_back(Fake("t.convert", Any(ir::Primitive(Op::kConvert))));
    const auto registry = Registry(std::move(implementations));
    ir::Builder b;
    const auto x = b.Input(F32({64, 17}));
    for (std::uint16_t role = 0; role < 2; ++role) {
      const auto w = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({64, 8})), W(role));
      b.Output(b.Scale(b.MatMul(w, x), 2));
    }
    const auto plan = PlanOf(Finish(b), registry);
    EXPECT_EQ(
        std::ranges::any_of(plan.applied,
                            [](const auto& applied) { return applied.pattern == "bf16_inputs"; }),
        facts);
    std::size_t products = 0;
    for (const auto& step : plan.steps) {
      for (const auto id : step.nodes) {
        const auto& node = plan.graph.node(id);
        if (node.key.op != Op::kMatMul) continue;
        ++products;
        EXPECT_EQ(registry.at(step.implementation).name, facts ? "t.rounded" : "t.raw");
        EXPECT_EQ(node.Params<ir::ProductParams>().arithmetic,
                  facts ? ir::ProductArithmetic::kBf16F32 : ir::ProductArithmetic::kImplementation);
      }
    }
    EXPECT_EQ(products, 2U);
  }
}

TEST(PlannerPatternTest, QualifiedVectorRecipientsReachTheirOwnArithmeticSelection) {
  // Exercise both sibling orders: an equivalent sharing match must neither
  // capture a qualified sibling nor use its authority for an unqualified one.
  for (unsigned control = 0; control < 9; ++control) {
    SCOPED_TRACE(control);
    auto implementations = Everything();
    if (control != 8) {
      auto changed = ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                    .operands = kPreparedRules,
                                    .shape = {.max_rows = 8},
                                    .priority = 100};
      implementations.push_back(Fake("t.changed_vector", changed));
    }
    const auto registry = Registry(std::move(implementations));
    ir::Builder builder;
    builder.SetComponent(1);
    const auto x = builder.Input(F32({128, 2}));
    for (std::uint16_t role = 0; role < 2; ++role) {
      auto ref = W(role);
      if (control == 4 && role == 0) ref.stage = 1;
      const auto w = builder.Weight(Q8(128, 8 + 8ULL * role), ref);
      ir::ProductParams params;
      if (control == 7 && role == 0) params.arithmetic = ir::ProductArithmetic::kBlock32Q8SumF32;
      builder.Output(builder.Scale(builder.MatMul(w, x, params), 2));
    }
    const auto graph = Finish(builder);
    const std::array<std::uint16_t, 1> first{0}, second{1};
    const std::array<std::uint16_t, 2> both{0, 1};
    Policy policy;
    if (control != 0 && control != 6)
      policy = RoleNumericalPolicy(
          graph, policy, NumericalChange::kQ8VectorReduction,
          control == 2 ? std::span<const std::uint16_t>(second)
                       : (control == 3 || control == 7 ? std::span<const std::uint16_t>(both)
                                                       : std::span<const std::uint16_t>(first)));
    if (control == 5) {
      // Same source/role/geometry, but this evidence covers one actual row.
      auto entries = std::vector<NumericalQualification>(policy.numerical->entries().begin(),
                                                         policy.numerical->entries().end());
      for (auto& entry : entries) entry.min_rows = entry.max_rows = 1;
      auto bound =
          NumericalQualifications::Bind(entries, entries.front().source, entries.front().semantic);
      ASSERT_TRUE(bound) << (bound ? "" : bound.error());
      policy.numerical = std::move(*bound);
    }
    if (control == 6) policy.numerical_candidates = {NumericalChange::kQ8VectorReduction};
    const auto plan = PlanOf(graph.Clone(), registry, policy);
    std::array<bool, 2> seen{};
    for (const auto& step : plan.steps) {
      for (const auto id : step.nodes) {
        const auto& node = plan.graph.node(id);
        if (node.key != ir::Primitive(Op::kMatMul)) continue;
        const auto& ref = std::get<ir::WeightRef>(plan.graph.tensor(node.src[0]).binding);
        ASSERT_LT(ref.role, seen.size());
        EXPECT_FALSE(seen[ref.role]);
        seen[ref.role] = true;
        const bool changed = control == 3 || control == 6 || (control == 1 && ref.role == 0) ||
                             ((control == 2 || control == 7) && ref.role == 1);
        const bool explicit_raw = control == 7 && ref.role == 0;
        EXPECT_EQ(registry.at(step.implementation).name,
                  changed ? "t.changed_vector"
                          : (explicit_raw ? "t.mul_mat.vector" : "t.mul_mat.prepared"));
        EXPECT_EQ(node.Params<ir::ProductParams>().arithmetic,
                  changed || (control == 8 && ref.role == 0)
                      ? ir::ProductArithmetic::kImplementation
                      : ir::ProductArithmetic::kBlock32Q8SumF32);
        EXPECT_EQ(plan.graph.tensor(node.src[1]).format.encoding,
                  explicit_raw ? Encoding::kF32 : Encoding::kQ8_1);
      }
    }
    EXPECT_TRUE(std::ranges::all_of(seen, [](bool found) { return found; }));
    std::array<unsigned, 2> proofs{};
    for (const auto& applied : plan.applied) {
      for (const auto& proof : applied.numerical_proofs) {
        ASSERT_TRUE(proof.observed.weight.has_value());
        const auto role = proof.observed.weight->role;
        ASSERT_LT(role, proofs.size());
        ++proofs[role];
        EXPECT_EQ(proof.actual.rows, 2U);
        EXPECT_EQ(proof.observed.weight->stage, 0U);
        EXPECT_EQ(proof.candidate, control == 6);
        if (!proof.candidate) EXPECT_EQ(proof.qualification.weight_role, role);
      }
    }
    EXPECT_EQ(proofs[0], control == 1 || control == 3 || control == 6 || control == 8 ? 1U : 0U);
    EXPECT_EQ(proofs[1], control == 2 || control == 3 || control == 6 || control == 7 ? 1U : 0U);
  }
}

TEST(PlannerPatternTest, SharedInputPreparationStopsAtAnInPlaceWrite) {
  for (bool bf16 : {false, true}) {
    SCOPED_TRACE(bf16);
    auto implementations = Everything();
    auto product = Any(ir::Primitive(Op::kMatMul));
    if (bf16)
      product.product_arithmetic =
          +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBf16F32; };
    implementations.push_back(Fake("t.any_product", product));
    implementations.push_back(Fake("t.convert", Any(ir::Primitive(Op::kConvert))));
    const auto registry = Registry(std::move(implementations));
    const Policy policy{};
    const SelectionView selection(registry, kDevice, policy, false, false);
    ir::Builder b;
    const std::uint64_t rows = bf16 ? 17 : 2;
    const TensorId x = b.State(F32({64, rows}), ir::StateRef{});
    const TensorId w =
        b.Weight(bf16 ? ir::Dense(Encoding::kBF16, ir::ShapeOf({64, 4})) : Q8(64, 4), W(0));
    const TensorId first = b.MatMul(w, x);
    const TensorId replacement = b.Input(F32({64, rows}));
    const TensorId indices = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({rows})));
    b.CacheStore(x, replacement, indices);
    const TensorId second = b.MatMul(w, x);
    b.Output(b.Scale(first, 1.0F));
    b.Output(b.Scale(second, 1.0F));
    const auto g = Finish(b);
    const MatchContext c(g, selection, nullptr);
    const auto match = bf16 ? fusions::Bf16InputsMatch(c, g.producer(first))
                            : fusions::VecQInputsMatch(c, g.producer(first));
    ASSERT_TRUE(match.has_value());
    EXPECT_FALSE(std::ranges::contains(match->nodes, g.producer(second)));
  }
}

TEST(PlannerPatternTest, EveryRewriteLookupRequiresQualificationWhileDirectNodesRemainAvailable) {
  auto implementations = Everything();
  for (auto& implementation : implementations)
    if (implementation.name == "t.rms_norm_mul")
      implementation.capability->fusion_needs_measurement = true;
  const auto registry = Registry(std::move(implementations));
  NormGraph fixture;
  fixture.b.Output(fixture.m);
  auto graph = Finish(fixture.b);
  EXPECT_EQ(Names(PlanOf(graph.Clone(), registry), registry),
            (std::vector<std::string>{"t.rms_norm", "t.mul"}));
  Policy measured;
  measured.ranks = {{.device_class = "test", .implementation = "t.rms_norm_mul", .rank = 0}};
  EXPECT_EQ(Names(PlanOf(graph.Clone(), registry, measured), registry),
            std::vector<std::string>{"t.rms_norm_mul"});
  measured.ranks[0].device_class = "different_device";
  EXPECT_TRUE(Patterns(PlanOf(graph.Clone(), registry, measured)).empty());
  measured.ranks[0].device_class = "test";
  measured.ranks[0].implementation = "different_implementation";
  EXPECT_TRUE(Patterns(PlanOf(graph.Clone(), registry, measured)).empty());
  ir::Builder direct;
  const auto x = direct.Input(F32({64, 3}));
  const auto w = direct.Weight(F32({64}), W(0));
  direct.Output(
      direct.Fused(FusedKind::kRmsNormMul, std::array{x, w}, ir::NormParams{.eps = 1e-6f})[0]);
  EXPECT_EQ(Names(PlanOf(Finish(direct), registry), registry),
            std::vector<std::string>{"t.rms_norm_mul"});
}

TEST(PlannerPatternTest, FinalRewriteSelectionCannotBorrowAnotherImplementationsQualification) {
  auto implementations = Everything();
  std::erase_if(implementations, [](const auto& implementation) {
    return implementation.name == "t.rms_norm_mul_add";
  });
  auto competitor = Any(ir::Fused(FusedKind::kRmsNormMul));
  competitor.priority = 100;
  competitor.fusion_needs_measurement = true;
  implementations.push_back(Fake("t.unmeasured_norm", competitor));
  const auto registry = Registry(std::move(implementations));
  Policy policy;
  policy.enabled = {"bf16_branch"};  // Exercise both rewrite rounds, even without a branch match.
  for (const bool fallback : {false, true}) {
    SCOPED_TRACE(fallback);
    ir::Builder b;
    const auto x = b.Input(F32({64, 3}));
    const auto w = b.Weight(F32({64}), W(0));
    (void)b.Scale(x, 7.0F);  // Pruning renumbers the rewrite's nodes.
    b.Output(b.Mul(b.RmsNorm(x, 1e-6F), w));
    if (fallback) {
      const auto residual = b.Input(F32({64, 3}));
      b.Output(b.Fused(ir::FusedKind::kRmsNormMulAdd, std::array{x, w, residual},
                       ir::NormParams{.eps = 1e-6F})[0]);
    }
    const auto graph = Finish(b);
    const auto ordinary = PlanOf(graph.Clone(), registry, policy);
    const auto ordinary_names = Names(ordinary, registry);
    EXPECT_EQ(std::ranges::count(ordinary_names, "t.rms_norm_mul"), 1);
    EXPECT_FALSE(std::ranges::contains(ordinary_names, "t.unmeasured_norm"));
    EXPECT_EQ(ordinary.decomposed.empty(), !fallback);
    policy.ranks = {{.device_class = "test", .implementation = "t.unmeasured_norm", .rank = 0}};
    EXPECT_EQ(std::ranges::count(Names(PlanOf(graph.Clone(), registry, policy), registry),
                                 "t.unmeasured_norm"),
              1);
    policy.ranks.clear();
  }
  ir::Builder direct;
  const auto x = direct.Input(F32({64, 3}));
  const auto w = direct.Weight(F32({64}), W(0));
  direct.Output(
      direct.Fused(FusedKind::kRmsNormMul, std::array{x, w}, ir::NormParams{.eps = 1e-6F})[0]);
  EXPECT_EQ(Names(PlanOf(Finish(direct), registry), registry),
            std::vector<std::string>{"t.unmeasured_norm"});
}

TEST(PlannerPatternTest, NormAndItsWeightFuse) {
  NormGraph t;
  t.b.Output(t.m);
  const ex::Registry r = Registry();
  auto graph = Finish(t.b);
  CheckMatcherRewrites("rms_norm_mul", graph, r);
  const StepPlan p = PlanOf(std::move(graph), r);
  EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"rms_norm_mul"});
  EXPECT_EQ(Keys(p.graph), std::vector{ir::Fused(FusedKind::kRmsNormMul)});
  EXPECT_EQ(Names(p, r), std::vector<std::string>{"t.rms_norm_mul"});
  ASSERT_EQ(p.applied.size(), 1U);
  EXPECT_EQ(p.applied[0].replaced.size(), 2U);
  EXPECT_FALSE(p.tensors[t.n.v].valid());  // elided
  EXPECT_TRUE(p.tensors[t.m.v].valid());
  EXPECT_EQ(p.graph.outputs()[0], p.tensors[t.m.v]);
  EXPECT_EQ(p.graph.tensor(p.tensors[t.m.v]).shape(), ir::ShapeOf({64, 3}));
}

TEST(PlannerPatternTest, NothingFusesAnIntermediateReadElsewhere) {
  const ex::Registry r = Registry();
  const std::vector primitive = {ir::Primitive(Op::kRmsNorm), ir::Primitive(Op::kMul)};
  {
    NormGraph t;  // the norm also returned
    t.b.Output(t.m);
    t.b.Output(t.n);
    EXPECT_EQ(Keys(PlanOf(Finish(t.b), r).graph), primitive);
  }
  {
    NormGraph t;  // the norm kept past the step
    t.b.Output(t.m);
    t.b.Keep(t.n);
    EXPECT_EQ(Keys(PlanOf(Finish(t.b), r).graph), primitive);
  }
  {
    NormGraph t;  // the norm read by another node too
    t.b.Output(t.m);
    t.b.Output(t.b.Scale(t.n, 2.0f));
    EXPECT_EQ(Keys(PlanOf(Finish(t.b), r).graph).size(), 3U);
  }
  {
    NormGraph t;  // a view of the norm
    t.b.Output(t.m);
    t.b.Output(t.b.Scale(t.b.Reshape(t.n, ir::ShapeOf({192})), 2.0f));
    EXPECT_EQ(Patterns(PlanOf(Finish(t.b), r)).size(), 0U);
  }
  {
    // A norm the graph rounds to F16: the fused kind's would not be.
    ir::Builder b;
    const TensorId x = b.Input(F32({64, 3}));
    ir::TensorDesc f16;
    f16.format = ir::Dense(Encoding::kF16, ir::ShapeOf({64, 3}));
    f16.nb = ir::NaturalStrides(f16.format);
    const TensorId n =
        b.Emit(ir::Primitive(Op::kRmsNorm), ir::ToBytes(ir::NormParams{.eps = 1e-6f}),
               std::array{x}, std::array{f16})[0];
    ASSERT_EQ(b.tensor(n).format.encoding, Encoding::kF16);
    b.Output(b.Mul(n, b.Weight(F32({64}), W(0))));
    EXPECT_TRUE(Patterns(PlanOf(Finish(b), r)).empty());
  }
}

// A rewrite moves its reads to the match's last node: never past a store
// into what they read (here the norm's input, an activation a store
// targets between the norm and its mul), nor a prepared input's snapshot
// past a store into its source.
TEST(PlannerPatternTest, NothingMovesAReadPastAWrite) {
  const ex::Registry r = Registry();
  const auto rows = [](ir::Builder& b) {
    return std::pair{b.Input(F32({64, 1})), b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})))};
  };
  for (const bool store : {false, true}) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({64, 3})), 2.0f);
    const TensorId n = b.RmsNorm(x, 1e-6f);
    const auto [src, idx] = rows(b);
    if (store) {
      b.CacheStore(x, src, idx);
    } else {
      b.Output(b.Scale(src, 1.0f));
    }
    b.Output(b.Mul(n, b.Weight(F32({64}), W(0))));
    EXPECT_EQ(Patterns(PlanOf(Finish(b), r)).size(), store ? 0U : 1U) << store;
  }
  for (const bool store : {false, true}) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({64, 2})), 2.0f);
    const TensorId first = b.MatMul(b.Weight(Q8(64, 32), W(0)), x);
    const auto [src, idx] = rows(b);
    if (store) {
      b.CacheStore(x, src, idx);
    } else {
      b.Output(b.Scale(src, 1.0f));
    }
    b.Output(b.Add(first, b.MatMul(b.Weight(Q8(64, 32), W(1)), x)));
    const auto plan = PlanOf(Finish(b), r);
    EXPECT_EQ(std::ranges::count(plan.applied, "prepared_inputs", &Applied::pattern),
              store ? 0 : 1);
    if (store) {
      std::array<std::uint32_t, 2> preparations{};
      std::size_t count = 0;
      std::uint32_t store_at = UINT32_MAX;
      for (std::uint32_t i = 0; i < plan.graph.nodes().size(); ++i) {
        const auto key = plan.graph.node({i}).key;
        if (key == ir::Primitive(Op::kPrepare)) {
          ASSERT_LT(count, preparations.size());
          preparations[count++] = i;
        }
        if (key == ir::Primitive(Op::kCacheStore)) store_at = i;
      }
      ASSERT_EQ(count, 2U);
      EXPECT_LT(preparations[0], store_at);
      EXPECT_LT(store_at, preparations[1]);
    }
  }
}

TEST(PlannerPatternTest, NothingFusesWithoutAnImplementationOrWhenDisabled) {
  const std::vector primitive = {ir::Primitive(Op::kRmsNorm), ir::Primitive(Op::kMul)};
  {
    NormGraph t;
    t.b.Output(t.m);
    const ex::Registry r = Without({"t.rms_norm_mul"});
    const StepPlan p = PlanOf(Finish(t.b), r);
    EXPECT_EQ(Keys(p.graph), primitive);
    EXPECT_EQ(Names(p, r), (std::vector<std::string>{"t.rms_norm", "t.mul"}));
  }
  {
    NormGraph t;
    t.b.Output(t.m);
    EXPECT_EQ(Keys(PlanOf(Finish(t.b), Registry(), Disabling({"rms_norm_mul"})).graph), primitive);
  }
  {
    // A factor of the norm's own shape may be the mul's first operand.
    ir::Builder b;
    const TensorId x = b.Input(F32({64, 3}));
    const TensorId full = b.Input(F32({64, 3}));
    b.Output(b.Mul(full, b.RmsNorm(x, 1e-6f)));
    const StepPlan p = PlanOf(Finish(b), Registry());
    EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"rms_norm_mul"});
  }
}

// The spatial channel norm as components/image_blocks.cc emits it: the
// pixels' channel rows, L2-normed, scaled, times gamma, SiLU or not, and
// back. Packed [W, H, C] pixels (rank 3: an image extent of one drops).
TEST(PlannerPatternTest, SpatialChannelNormTakesTheWholeLayoutRoundTrip) {
  std::vector<ex::Implementation> everything = Everything();
  for (const Op op : {Op::kL2Norm, Op::kCont, Op::kUnary})
    everything.push_back(
        Fake(std::string("t.") + std::string(ir::OpName(op)), Any(ir::Primitive(op))));
  const ex::Registry r = Registry(everything);
  everything.push_back(
      Fake("t.spatial_channel_norm", Any(ir::Fused(FusedKind::kSpatialChannelNorm))));
  const ex::Registry fused = Registry(std::move(everything));
  struct Variant {
    bool silu = false;
    bool rows_read = false;  // the channel rows also a step output
    float bias = 0.0F;       // a scale with a bias is not the norm's
    std::array<std::uint8_t, 4> back{2, 0, 1, 3};
  };
  const auto graph = [](const Variant& v) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({4, 3, 8})), 2.0F);
    const TensorId gamma = b.Weight(F32({8}), W(0));
    const TensorId rows = b.Cont(b.Permute(x, {1, 2, 0, 3}));
    TensorId out = b.Mul(b.Scale(b.L2Norm(rows, 1e-6F), std::sqrt(8.0F), v.bias), gamma);
    if (v.silu) out = b.Unary(out, ir::UnaryFn::kSilu);
    b.Output(b.Cont(b.Permute(out, v.back)));
    if (v.rows_read) b.Output(rows);
    return Finish(b);
  };
  for (const bool silu : {false, true}) {
    CheckMatcherRewrites("spatial_channel_norm", graph({.silu = silu}), fused);
    const StepPlan p = PlanOf(graph({.silu = silu}), fused);
    EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"spatial_channel_norm"}) << silu;
    ASSERT_EQ(p.applied.size(), 1U);
    EXPECT_EQ(p.applied[0].replaced.size(), silu ? 8U : 7U);
    EXPECT_EQ(Keys(p.graph),
              (std::vector{ir::Primitive(Op::kScale), ir::Fused(FusedKind::kSpatialChannelNorm)}));
    const ir::Node& norm = p.graph.node(p.graph.producer(p.graph.outputs()[0]));
    const auto params = norm.Params<ir::SpatialNormParams>();
    EXPECT_EQ(params.eps, 1e-6F);
    EXPECT_EQ(params.scale, std::sqrt(8.0F));
    EXPECT_EQ(params.silu, silu);
    EXPECT_EQ(p.graph.tensor(p.graph.outputs()[0]).shape(), ir::ShapeOf({4, 3, 8}));
    // Without an implementation, or disabled: the primitives stay.
    EXPECT_TRUE(Patterns(PlanOf(graph({.silu = silu}), r)).empty());
    EXPECT_TRUE(Patterns(PlanOf(graph({.silu = silu}), fused, Disabling({"spatial_channel_norm"})))
                    .empty());
  }
  EXPECT_TRUE(Patterns(PlanOf(graph({.rows_read = true}), fused)).empty());
  EXPECT_TRUE(Patterns(PlanOf(graph({.bias = 1.0F}), fused)).empty());
  EXPECT_TRUE(Patterns(PlanOf(graph({.back = {1, 2, 0, 3}}), fused)).empty());
}

// The multi-axis rotation as components/conditioning_blocks.cc RopeEmit
// emits it: heads normed, times a BF16 weight widened to F32, then three
// sections rotated by packed copies of their positions' views.
TEST(PlannerPatternTest, RotatedSectionsTakeTheWeightWideningAndPositionCopies) {
  std::vector<ex::Implementation> everything = Everything();
  for (const Op op : {Op::kCont, Op::kConvert})
    everything.push_back(
        Fake(std::string("t.") + std::string(ir::OpName(op)), Any(ir::Primitive(op))));
  const ex::Registry r = Registry(everything);
  everything.push_back(
      Fake("t.rms_norm_mul_rope_sections", Any(ir::Fused(FusedKind::kRmsNormMulRopeSections))));
  const ex::Registry fused = Registry(std::move(everything));
  Policy on{.enabled = {"rms_norm_mul_rope_sections"}};
  Canonicalize(on);
  struct Variant {
    std::array<std::uint32_t, 3> dims{4, 2, 2};
    float last_base = 50.0F;  // the third section's
    bool copy_read = false;   // the second positions' copy also an output
  };
  const auto graph = [](const Variant& v) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({8, 2, 3})), 2.0F);
    const TensorId aux = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3, 3})));
    const TensorId w =
        b.Convert(b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({8})), W(0)), Encoding::kF32);
    TensorId out = b.Mul(b.RmsNorm(x, 1e-6F), w);
    std::uint32_t offset = 0;
    for (std::uint64_t i = 0; i < 3; ++i) {
      const TensorId pos = b.Cont(b.View(aux, ir::ShapeOf({3}), {4, 12, 12, 12}, i * 12));
      if (v.copy_read && i == 1) b.Output(pos);
      out = b.Rope(out, pos, {},
                   {.mode = ir::RopeMode::kNeox,
                    .dims = v.dims.at(i),
                    .offset = offset,
                    .base = i == 2 ? v.last_base : 50.0F});
      offset += v.dims.at(i);
    }
    b.Output(out);
    return Finish(b);
  };
  {
    const auto source = graph({});
    CheckMatcherRewrites("rms_norm_mul_rope_sections", source, fused, &on);
    const StepPlan p = PlanOf(CloneOf(source), fused, on);
    EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"rms_norm_mul_rope_sections"});
    ASSERT_EQ(p.applied.size(), 1U);
    EXPECT_EQ(p.applied[0].replaced.size(), 9U);  // norm, mul, widening, 3 copies, 3 rotations
    EXPECT_EQ(Keys(p.graph), (std::vector{ir::Primitive(Op::kScale),
                                          ir::Fused(FusedKind::kRmsNormMulRopeSections)}));
    const ir::Node& n = p.graph.node(p.graph.producer(p.graph.outputs()[0]));
    const auto params = n.Params<ir::RopeSectionsParams>();
    EXPECT_EQ(params.sections, 3U);
    EXPECT_EQ(params.dims, (std::array<std::uint32_t, 3>{4, 2, 2}));
    EXPECT_EQ(params.mode, ir::RopeMode::kNeox);
    EXPECT_EQ(params.base, 50.0F);
    EXPECT_EQ(p.graph.tensor(n.src[1]).format.encoding, Encoding::kBF16);
    for (std::size_t i = 2; i < 5; ++i) EXPECT_TRUE(p.graph.tensor(n.src[i]).is_view()) << i;
  }
  {
    // A copy read elsewhere stays; the match reads it.
    const StepPlan p = PlanOf(graph({.copy_read = true}), fused, on);
    EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"rms_norm_mul_rope_sections"});
    ASSERT_EQ(p.applied.size(), 1U);
    EXPECT_EQ(p.applied[0].replaced.size(), 8U);
  }
  // Explicitly disabled, without an implementation, with sections
  // that leave part of the head, or of different bases: no sections (the
  // norm and weight still fuse).
  const std::vector<std::string_view> norm_only{"rms_norm_mul"};
  EXPECT_EQ(Patterns(PlanOf(graph({}), fused, Disabling({"rms_norm_mul_rope_sections"}))),
            norm_only);
  EXPECT_EQ(Patterns(PlanOf(graph({}), r, on)), norm_only);
  EXPECT_EQ(Patterns(PlanOf(graph({.dims = {2, 2, 2}}), fused, on)), norm_only);
  EXPECT_EQ(Patterns(PlanOf(graph({.last_base = 60.0F}), fused, on)), norm_only);
}

// Each exact matcher can be disabled independently. Disable both matching
// norm/rotation patterns when the control requires primitive rotation.
TEST(PlannerPatternTest, DisablingNormRopeIsNotUndoneByTheSectionedForm) {
  std::vector<ex::Implementation> everything = Everything();
  everything.push_back(
      Fake("t.rms_norm_mul_rope_sections", Any(ir::Fused(FusedKind::kRmsNormMulRopeSections))));
  const ex::Registry r = Registry(std::move(everything));
  const auto graph = [] {
    ir::Builder b;
    const TensorId x = b.Input(F32({64, 2, 3}));
    const TensorId pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
    const ir::RopeParams rope{.mode = ir::RopeMode::kNeox, .dims = 64, .base = 10000.0f};
    b.Output(b.Rope(b.Mul(b.RmsNorm(x, 1e-6f), b.Weight(F32({64}), W(0))), pos, {}, rope));
    return Finish(b);
  };
  // Both fused fakes take this graph.
  EXPECT_EQ(Patterns(PlanOf(graph(), r, Disabling({"interleaved_norm_rope"}))),
            std::vector<std::string_view>{"rms_norm_mul_rope"});
  const StepPlan off = PlanOf(
      graph(), r,
      Disabling({"interleaved_norm_rope", "rms_norm_mul_rope", "rms_norm_mul_rope_sections"}));
  EXPECT_EQ(Patterns(off), std::vector<std::string_view>{"rms_norm_mul"});
  EXPECT_EQ(Keys(off.graph),
            (std::vector{ir::Fused(FusedKind::kRmsNormMul), ir::Primitive(Op::kRope)}));
  EXPECT_EQ(Names(off, r), (std::vector<std::string>{"t.rms_norm_mul", "t.rope"}));
  // Leaving the sectioned matcher available selects that exact alternative.
  Policy image{.enabled = {"rms_norm_mul_rope_sections"},
               .disabled = {"interleaved_norm_rope", "rms_norm_mul_rope"}};
  Canonicalize(image);
  EXPECT_EQ(Patterns(PlanOf(graph(), r, image)),
            std::vector<std::string_view>{"rms_norm_mul_rope_sections"});
}

// bf16_glu: the gate and up products of BF16 weights, their SwiGLU and its
// readers' products in BF16, the products' input converted once.
TEST(PlannerPatternTest, Bf16GluRecordsTheMlpInBf16) {
  static constexpr std::array kBf16 = {Encoding::kBF16};
  static constexpr std::array kBf16Products = {ex::OperandRule{.operand = 0, .encodings = kBf16},
                                               ex::OperandRule{.operand = 1, .encodings = kBf16}};
  static constexpr std::array kFloatProducts = {ex::OperandRule{.operand = 0, .encodings = kBf16},
                                                ex::OperandRule{.operand = 1, .encodings = kF32}};
  static constexpr std::array kF32Products = {ex::OperandRule{.operand = 0, .encodings = kF32},
                                              ex::OperandRule{.operand = 1, .encodings = kF32}};
  std::vector<ex::Implementation> everything = Everything();
  everything.push_back(Fake("t.convert", Any(ir::Primitive(Op::kConvert))));
  everything.push_back(Fake("t.mul_mat.float", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                              .operands = kFloatProducts}));
  everything.push_back(Fake(
      "t.mul_mat.f32", ex::Capability{.op = ir::Primitive(Op::kMatMul), .operands = kF32Products}));
  const ex::Registry plain = Registry(everything);
  everything.push_back(Fake("t.mul_mat.bf16", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                             .operands = kBf16Products}));
  const ex::Registry r = Registry(std::move(everything));
  Policy on{.enabled = {"bf16_glu"}};
  Canonicalize(on);
  struct Variant {
    bool gate_read = false;   // the gate product also an output
    bool glu_scaled = false;  // the GLU also read by a scale
    bool f32_down = false;    // the down product's weight F32
  };
  const auto graph = [](const Variant& v) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({64, 32})), 2.0F);
    const auto bf16 = [&](std::uint64_t k, std::uint64_t n, std::uint16_t role) {
      return b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({k, n})), W(role));
    };
    const TensorId gate = b.MatMul(bf16(64, 128, 0), x);
    const TensorId up = b.MatMul(bf16(64, 128, 1), x);
    const TensorId glu = b.Glu(gate, up, {.kind = ir::GluKind::kSwiGlu});
    const TensorId wd = v.f32_down ? b.Weight(F32({128, 64}), W(2)) : bf16(128, 64, 2);
    b.Output(b.MatMul(wd, glu));
    if (v.gate_read) b.Output(gate);
    if (v.glu_scaled) b.Output(b.Scale(glu, 2.0F));
    return Finish(b);
  };
  const StepPlan p = NumericalPlanOf(graph({}), r, on, {NumericalChange::kBf16SwiGluIntermediates});
  EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"bf16_glu"});
  const Pattern* bf16_pattern = FindPattern("bf16_glu");
  ASSERT_NE(bf16_pattern, nullptr);
  {
    const auto source = graph({});
    const std::array change{NumericalChange::kBf16SwiGluIntermediates};
    const Policy qualified = FixtureNumericalPolicy(source, on, change);
    const SelectionView view(r, kDevice, qualified, false, false);
    const auto accepted = ApplyPatternTable(std::span(bf16_pattern, 1), source, view);
    ASSERT_TRUE(accepted) << accepted.error().detail;
    ASSERT_EQ(accepted->applied.size(), 1U);
    EXPECT_EQ(accepted->applied.front().pattern, "bf16_glu");
    CheckMatcherRewrites("bf16_glu", source, r, &qualified);
  }
  std::size_t converts = 0, bf16_products = 0;
  for (const ir::Node& n : p.graph.nodes()) {
    converts += n.key == ir::Primitive(Op::kConvert);
    if (n.key == ir::Primitive(Op::kMatMul)) {
      EXPECT_EQ(p.graph.tensor(n.src[1]).format.encoding, Encoding::kBF16);
      bf16_products += p.graph.tensor(n.out[0]).format.encoding == Encoding::kBF16;
    }
    if (n.key == ir::Primitive(Op::kGlu))
      EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kBF16);
  }
  EXPECT_EQ(converts, 1U);       // the products' shared input, once
  EXPECT_EQ(bf16_products, 2U);  // the gate and the up; the down writes F32
  EXPECT_EQ(p.graph.tensor(p.graph.outputs()[0]).format.encoding, Encoding::kF32);
  // Without numerical authority, without BF16 products, a gate read elsewhere, or a GLU read by
  // other than a product; an F32 down product: nothing.
  const auto preserved = PlanOf(graph({}), r);
  EXPECT_TRUE(Patterns(preserved).empty());
  EXPECT_FALSE(preserved.missing_numerical.empty());
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kBf16SwiGluIntermediates};
  const auto proposed = PlanOf(graph({}), r, candidate);
  ASSERT_EQ(proposed.applied.size(), 1U);
  EXPECT_EQ(proposed.applied[0].pattern, "bf16_glu");
  EXPECT_TRUE(proposed.applied[0].numerical_candidate);
  EXPECT_FALSE(proposed.applied[0].numerical_incumbent);
  EXPECT_EQ(proposed.applied[0].numerical_evidence, base::Sha256Digest{});
  EXPECT_FALSE(proposed.missing_numerical.empty());
  // The diagnostic cannot relax observer closure or implementation support.
  EXPECT_TRUE(Patterns(PlanOf(graph({.gate_read = true}), r, candidate)).empty());
  EXPECT_TRUE(Patterns(PlanOf(graph({}), plain, candidate)).empty());
  EXPECT_TRUE(
      Patterns(NumericalPlanOf(graph({}), plain, on, {NumericalChange::kBf16SwiGluIntermediates}))
          .empty());
  EXPECT_TRUE(Patterns(NumericalPlanOf(graph({.gate_read = true}), r, on,
                                       {NumericalChange::kBf16SwiGluIntermediates}))
                  .empty());
  EXPECT_TRUE(Patterns(NumericalPlanOf(graph({.glu_scaled = true}), r, on,
                                       {NumericalChange::kBf16SwiGluIntermediates}))
                  .empty());
  EXPECT_TRUE(Patterns(NumericalPlanOf(graph({.f32_down = true}), r, on,
                                       {NumericalChange::kBf16SwiGluIntermediates}))
                  .empty());
}

TEST(PlannerPatternTest, GluBf16OutFusesSplitGluAndBf16Convert) {
  static constexpr std::array kF32OrBf16 = {Encoding::kF32, Encoding::kBF16};
  static constexpr std::array kBf16Only = {Encoding::kBF16};
  static constexpr std::array kGluBf16Rules = {
      ex::OperandRule{.operand = 0, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = 1, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = ex::kOutputOperand, .encodings = kBf16Only}};
  std::vector<ex::Implementation> impls = Everything();
  impls.push_back(Fake("t.convert", Any(ir::Primitive(Op::kConvert))));
  impls.push_back(
      Fake("llmp.image.swiglu_bf16", ex::Capability{.op = ir::Primitive(Op::kGlu),
                                                    .operands = kGluBf16Rules,
                                                    .accepts = [](const ex::CapabilityQuery& q) {
                                                      if (q.params.size() != sizeof(ir::GluParams))
                                                        return false;
                                                      ir::GluParams p{};
                                                      std::memcpy(&p, q.params.data(), sizeof(p));
                                                      return p.kind == ir::GluKind::kSwiGlu;
                                                    }}));
  impls.push_back(
      Fake("llmp.geglu_bf16", ex::Capability{.op = ir::Primitive(Op::kGlu),
                                             .operands = kGluBf16Rules,
                                             .accepts = [](const ex::CapabilityQuery& q) {
                                               if (q.params.size() != sizeof(ir::GluParams))
                                                 return false;
                                               ir::GluParams p{};
                                               std::memcpy(&p, q.params.data(), sizeof(p));
                                               return p.kind == ir::GluKind::kGeGluTanh;
                                             }}));
  const ex::Registry r = Registry(std::move(impls));
  for (const ir::GluKind kind : {ir::GluKind::kSwiGlu, ir::GluKind::kGeGluTanh}) {
    SCOPED_TRACE(kind == ir::GluKind::kSwiGlu ? "swiglu" : "geglu");
    ir::Builder b;
    const TensorId g = b.Input(F32({64, 32}));
    const TensorId u = b.Input(F32({64, 32}));
    const TensorId glu = b.Glu(g, u, ir::GluParams{.kind = kind});
    const TensorId bf16 = b.Convert(glu, Encoding::kBF16);
    b.Output(bf16);
    const StepPlan p = PlanOf(Finish(b), r);
    EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"glu_bf16_out"});
    std::size_t glus = 0, converts = 0;
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Primitive(Op::kGlu)) {
        ++glus;
        EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kBF16);
      }
      converts += n.key == ir::Primitive(Op::kConvert);
    }
    EXPECT_EQ(glus, 1U);
    EXPECT_EQ(converts, 0U);
  }
  // Refusal: when the F32 GLU output has a second reader, do not elide it.
  {
    ir::Builder b;
    const TensorId g = b.Input(F32({64, 32}));
    const TensorId u = b.Input(F32({64, 32}));
    const TensorId glu = b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kGeGluTanh});
    b.Output(b.Convert(glu, Encoding::kBF16));
    b.Output(b.Scale(glu, 2.0F));
    const StepPlan p = PlanOf(Finish(b), r);
    EXPECT_TRUE(Patterns(p).empty());
  }
}

TEST(PlannerPatternTest, Bf16DenseGluRecordsGateAndUpInBf16WhenQualified) {
  static constexpr std::array kF32OrBf16 = {Encoding::kF32, Encoding::kBF16};
  static constexpr std::array kBf16Only = {Encoding::kBF16};
  static constexpr std::array kGluBf16Rules = {
      ex::OperandRule{.operand = 0, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = 1, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = ex::kOutputOperand, .encodings = kBf16Only}};
  static constexpr std::array kBf16MatMulRules = {
      ex::OperandRule{.operand = 0, .encodings = kBf16Only},
      ex::OperandRule{.operand = 1, .encodings = kBf16Only},
      ex::OperandRule{.operand = ex::kOutputOperand, .encodings = kF32OrBf16}};
  std::vector<ex::Implementation> impls = Everything();
  impls.push_back(Fake("t.convert", Any(ir::Primitive(Op::kConvert))));
  impls.push_back(Fake("llmp.gemm.bf16", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                        .operands = kBf16MatMulRules}));
  impls.push_back(
      Fake("llmp.geglu_bf16", ex::Capability{.op = ir::Primitive(Op::kGlu),
                                             .operands = kGluBf16Rules,
                                             .accepts = [](const ex::CapabilityQuery& q) {
                                               if (q.params.size() != sizeof(ir::GluParams))
                                                 return false;
                                               ir::GluParams p{};
                                               std::memcpy(&p, q.params.data(), sizeof(p));
                                               return p.kind == ir::GluKind::kGeGluTanh;
                                             }}));
  const ex::Registry r = Registry(std::move(impls));
  auto build_graph = [](std::uint64_t rows) {
    ir::Builder b;
    const TensorId wg = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({64, 128})), W(0));
    const TensorId wu = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({64, 128})), W(1));
    const TensorId x = b.Input(ir::Dense(Encoding::kBF16, ir::ShapeOf({64, rows})));
    const TensorId g = b.MatMul(wg, x);
    const TensorId u = b.MatMul(wu, x);
    const TensorId glu = b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kGeGluTanh});
    b.Output(b.Convert(glu, Encoding::kBF16));
    return Finish(b);
  };
  // Without D-126 numerical authority: glu_bf16_out fires, bf16_dense_glu stays blocked.
  {
    const StepPlan p = PlanOf(build_graph(32), r);
    EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"glu_bf16_out"});
  }
  // With D-126 numerical authority (rows > 16): both glu_bf16_out and bf16_dense_glu fire.
  {
    const StepPlan p =
        NumericalPlanOf(build_graph(32), r, {}, {NumericalChange::kBf16ProductInputAndResult});
    EXPECT_EQ(std::ranges::count(Patterns(p), "bf16_dense_glu"), 1);
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Primitive(Op::kMatMul)) {
        EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kBF16);
      }
    }
  }
  // Refusal at decode rows (<= 16): bf16_dense_glu does not fire.
  {
    const StepPlan p =
        NumericalPlanOf(build_graph(16), r, {}, {NumericalChange::kBf16ProductInputAndResult});
    EXPECT_EQ(std::ranges::count(Patterns(p), "bf16_dense_glu"), 0);
  }
}

TEST(PlannerPatternTest, GluF16OutAndF16TrellisGluFuseDecodeTrellisMlp) {
  static constexpr std::array kF32OrF16 = {Encoding::kF32, Encoding::kF16};
  static constexpr std::array kF16Only = {Encoding::kF16};
  static constexpr std::array kTrellisOnly = {Encoding::kExl3Trellis};
  static constexpr std::array kTilesOnly = {format::Layout::kExl3Tiles};
  static constexpr std::array kGluF16Rules = {
      ex::OperandRule{.operand = 0, .encodings = kF32OrF16},
      ex::OperandRule{.operand = 1, .encodings = kF32OrF16},
      ex::OperandRule{.operand = ex::kOutputOperand, .encodings = kF16Only}};
  static constexpr std::array kTrellisMatMulRules = {
      ex::OperandRule{.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      ex::OperandRule{.operand = 1, .encodings = kF16Only},
      ex::OperandRule{.operand = ex::kOutputOperand, .encodings = kF32OrF16}};
  std::vector<ex::Implementation> impls = Everything();
  impls.push_back(Fake("t.convert", Any(ir::Primitive(Op::kConvert))));
  impls.push_back(Fake("exl3.linear.gemm", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                          .operands = kTrellisMatMulRules}));
  impls.push_back(
      Fake("llmp.geglu_f16", ex::Capability{.op = ir::Primitive(Op::kGlu),
                                            .operands = kGluF16Rules,
                                            .accepts = [](const ex::CapabilityQuery& q) {
                                              if (q.params.size() != sizeof(ir::GluParams))
                                                return false;
                                              ir::GluParams p{};
                                              std::memcpy(&p, q.params.data(), sizeof(p));
                                              return p.kind == ir::GluKind::kGeGluTanh;
                                            }}));
  const ex::Registry r = Registry(std::move(impls));
  auto build_graph = [](std::uint64_t rows) {
    ir::Builder b;
    format::TensorFormat w_fmt{.encoding = Encoding::kExl3Trellis,
                               .layout = format::Layout::kExl3Tiles,
                               .shape = ir::ShapeOf({128, 256})};
    w_fmt.params.k_bits = 4;
    w_fmt.params.codebook = format::Codebook::kMul1;
    const TensorId wg = b.Weight(w_fmt, W(0));
    const TensorId wu = b.Weight(w_fmt, W(1));
    const TensorId x = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({128, rows})));
    const TensorId g = b.MatMul(wg, x);
    const TensorId u = b.MatMul(wu, x);
    const TensorId glu = b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kGeGluTanh});
    b.Output(b.Convert(glu, Encoding::kF16));
    return Finish(b);
  };
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kF16ProductResult};
  // Without D-126 qualification: bit-identical glu_f16_out fires, f16_trellis_glu does not.
  {
    const StepPlan p = PlanOf(build_graph(4), r);
    EXPECT_EQ(std::ranges::count(Patterns(p), "glu_f16_out"), 1);
    EXPECT_EQ(std::ranges::count(Patterns(p), "f16_trellis_glu"), 0);
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Primitive(Op::kMatMul)) {
        EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kF32);
      } else if (n.key == ir::Primitive(Op::kGlu)) {
        EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kF16);
      }
      EXPECT_NE(n.key, ir::Primitive(Op::kConvert));
    }
  }
  // Positive control at decode rows (<= 16) with D-126 candidate: both patterns fire.
  {
    const StepPlan p = PlanOf(build_graph(4), r, candidate);
    EXPECT_EQ(std::ranges::count(Patterns(p), "glu_f16_out"), 1);
    EXPECT_EQ(std::ranges::count(Patterns(p), "f16_trellis_glu"), 1);
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Primitive(Op::kMatMul) || n.key == ir::Primitive(Op::kGlu)) {
        EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kF16);
      }
      EXPECT_NE(n.key, ir::Primitive(Op::kConvert));
    }
  }
  // Positive control at prefill rows (> 16) with D-126 candidate: both patterns fire.
  {
    const StepPlan p = PlanOf(build_graph(32), r, candidate);
    EXPECT_EQ(std::ranges::count(Patterns(p), "glu_f16_out"), 1);
    EXPECT_EQ(std::ranges::count(Patterns(p), "f16_trellis_glu"), 1);
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Primitive(Op::kMatMul) || n.key == ir::Primitive(Op::kGlu)) {
        EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kF16);
      }
      EXPECT_NE(n.key, ir::Primitive(Op::kConvert));
    }
  }
  // Without D-126 qualification at prefill rows (> 16): f16_trellis_glu does not fire.
  {
    const StepPlan p = PlanOf(build_graph(32), r);
    EXPECT_EQ(std::ranges::count(Patterns(p), "glu_f16_out"), 1);
    EXPECT_EQ(std::ranges::count(Patterns(p), "f16_trellis_glu"), 0);
  }
  // Refusal for glu_f16_out: second reader of F32 GLU prevents elision.
  {
    ir::Builder b;
    const TensorId g = b.Input(F32({64, 4}));
    const TensorId u = b.Input(F32({64, 4}));
    const TensorId glu = b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kGeGluTanh});
    b.Output(b.Convert(glu, Encoding::kF16));
    b.Output(b.Scale(glu, 2.0F));
    const StepPlan p = PlanOf(Finish(b), r);
    EXPECT_TRUE(Patterns(p).empty());
  }
}

TEST(PlannerPatternTest, SplitModulationAndGatedResidualFuseTheirConditioning) {
  static constexpr std::array kBf16 = {Encoding::kBF16};
  static constexpr std::array kBf16Products = {ex::OperandRule{.operand = 0, .encodings = kBf16},
                                               ex::OperandRule{.operand = 1, .encodings = kBf16}};
  static constexpr std::array kFloatProducts = {ex::OperandRule{.operand = 0, .encodings = kBf16},
                                                ex::OperandRule{.operand = 1, .encodings = kF32}};
  const auto prim = [](Op op) { return Any(ir::Primitive(op)); };
  std::vector<ex::Implementation> everything = Everything();
  for (const Op op : {Op::kLayerNorm, Op::kRepeat, Op::kConcat, Op::kUnary, Op::kConvert})
    everything.push_back(Fake(std::format("t.{}", ir::OpKeyName(ir::Primitive(op))), prim(op)));
  everything.push_back(
      Fake("t.mul_mat.float", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                             .operands = kFloatProducts,
                                             .product_arithmetic = +[](const ex::CapabilityQuery&) {
                                               return ir::ProductArithmetic::kBf16F32;
                                             }}));
  everything.push_back(
      Fake("t.modulate_split", Any(ir::Fused(FusedKind::kLayerNormModulateSplit))));
  everything.push_back(Fake("t.gated_split", Any(ir::Fused(FusedKind::kGatedResidualSplit))));
  const ex::Registry f32_inputs = Registry(everything);
  everything.push_back(
      Fake("t.mul_mat.bf16", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                            .operands = kBf16Products,
                                            .product_arithmetic = +[](const ex::CapabilityQuery&) {
                                              return ir::ProductArithmetic::kBf16F32;
                                            }}));
  const ex::Registry r = Registry(std::move(everything));
  Policy on{.enabled = {"split_gated_residual", "split_modulate"}};
  Canonicalize(on);
  struct Variant {
    bool one_side = false;     // one conditioning vector over every row
    bool norm_scaled = false;  // the modulation also read by a scale
    float bias = 1.0F;         // the conditioning's added one
    std::uint32_t first = 12;  // layout sinking elides a one-row side's repeat
    bool observe_side = false;
  };
  const auto graph = [](const Variant& v) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({64, 32})), 2.0F);
    const auto side = [&] {
      const TensorId a = b.Input(F32({64}));
      if (v.one_side) return b.Repeat(a, ir::ShapeOf({64, 32}));
      const TensorId c = b.Input(F32({64}));
      if (v.observe_side) {
        b.Output(a);
        b.Output(c);
      }
      const auto repeated = [&](TensorId t, std::uint32_t rows) {
        return rows == 1 ? t : b.Repeat(t, ir::ShapeOf({64, rows}));
      };
      return b.Concat(repeated(a, v.first), repeated(c, 32 - v.first), 1);
    };
    const TensorId m = b.Mul(b.LayerNorm(x, 1e-6F), b.Scale(side(), 1.0F, v.bias));
    const TensorId w = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({64, 64})), W(0));
    const TensorId y = b.MatMul(w, m);
    b.Output(b.Add(x, b.Mul(y, b.Unary(side(), ir::UnaryFn::kTanh))));
    if (v.norm_scaled) b.Output(b.Scale(m, 2.0F));
    return Finish(b);
  };
  CheckMatcherRewrites("split_modulate", graph({}), r);
  CheckMatcherRewrites("split_gated_residual", graph({}), r);
  const auto split_of = [](const StepPlan& p, FusedKind kind) -> std::optional<std::uint32_t> {
    for (const ir::Node& n : p.graph.nodes())
      if (n.key == ir::Fused(kind)) return n.Params<ir::SplitModulateParams>().split;
    return std::nullopt;
  };
  const auto modulation = [](const StepPlan& p) {
    for (const ir::Node& n : p.graph.nodes())
      if (n.key == ir::Fused(FusedKind::kLayerNormModulateSplit))
        return p.graph.tensor(n.out[0]).format.encoding;
    return Encoding::kF32;
  };
  const auto converts = [](const StepPlan& p) {
    return std::ranges::count(p.graph.nodes(), ir::Primitive(Op::kConvert), &ir::Node::key);
  };
  {
    const StepPlan p = PlanOf(graph({}), r, on);
    EXPECT_EQ(Patterns(p),
              (std::vector<std::string_view>{"split_modulate", "split_gated_residual"}));
    EXPECT_EQ(split_of(p, FusedKind::kLayerNormModulateSplit), 12U);
    EXPECT_EQ(split_of(p, FusedKind::kGatedResidualSplit), 12U);
    // Read only by a product of a BF16 weight that takes BF16 input: made
    // in BF16, no conversion.
    EXPECT_EQ(modulation(p), Encoding::kBF16);
    EXPECT_EQ(converts(p), 0);
  }
  {
    const StepPlan p = PlanOf(graph({.one_side = true}), r, on);
    EXPECT_EQ(split_of(p, FusedKind::kLayerNormModulateSplit), 32U);
    EXPECT_EQ(split_of(p, FusedKind::kGatedResidualSplit), 32U);
  }
  // Either side may be a direct vector after identity-repeat removal.
  // Its original producer and independent observers must survive fusion.
  for (const std::uint32_t first : {1U, 31U}) {
    for (const bool observe : {false, true}) {
      const StepPlan p = PlanOf(graph({.first = first, .observe_side = observe}), r, on);
      EXPECT_EQ(split_of(p, FusedKind::kLayerNormModulateSplit), first);
      EXPECT_EQ(split_of(p, FusedKind::kGatedResidualSplit), first);
      EXPECT_EQ(modulation(p), Encoding::kBF16);
      EXPECT_EQ(p.graph.outputs().size(), observe ? 5U : 1U);
    }
  }
  // F32 where its product takes only F32 input, or another reads it.
  EXPECT_EQ(modulation(PlanOf(graph({}), f32_inputs, on)), Encoding::kF32);
  {
    const StepPlan p = PlanOf(graph({.norm_scaled = true}), r, on);
    EXPECT_EQ(split_of(p, FusedKind::kLayerNormModulateSplit), 12U);
    EXPECT_EQ(modulation(p), Encoding::kF32);
  }
  // An explicit control disables both exact matchers. A conditioning
  // without its one still refuses the modulation.
  EXPECT_EQ(Patterns(PlanOf(graph({}), r, Disabling({"split_gated_residual", "split_modulate"}))),
            std::vector<std::string_view>{"bf16_inputs"});
  EXPECT_EQ(Patterns(PlanOf(graph({.bias = 2.0F}), r, on)),
            (std::vector<std::string_view>{"split_gated_residual", "bf16_inputs"}));
}

TEST(PlannerPatternTest, SplitResidualJoinsTheModulationOfItsSum) {
  const auto prim = [](Op op) { return Any(ir::Primitive(op)); };
  std::vector<ex::Implementation> everything = Everything();
  for (const Op op : {Op::kLayerNorm, Op::kRepeat, Op::kConcat, Op::kUnary, Op::kConvert})
    everything.push_back(Fake(std::format("t.{}", ir::OpKeyName(ir::Primitive(op))), prim(op)));
  everything.push_back(
      Fake("t.modulate_split", Any(ir::Fused(FusedKind::kLayerNormModulateSplit))));
  everything.push_back(Fake("t.gated_split", Any(ir::Fused(FusedKind::kGatedResidualSplit))));
  const ex::Registry apart = Registry(everything);
  everything.push_back(
      Fake("t.gated_modulate_split", Any(ir::Fused(FusedKind::kGatedResidualModulateSplit))));
  const ex::Registry r = Registry(std::move(everything));
  Policy on{.enabled = {"split_gated_residual", "split_gated_residual_modulate", "split_modulate"}};
  Canonicalize(on);
  const auto graph = [](bool read_between) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({64, 32})), 2.0F);
    const TensorId y = b.Scale(b.Input(F32({64, 32})), 3.0F);
    const auto side = [&] {
      return b.Concat(b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, 12})),
                      b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, 20})), 1);
    };
    const TensorId sum = b.Add(x, b.Mul(y, b.Unary(side(), ir::UnaryFn::kTanh)));
    // A reader of the sum before its modulation.
    if (read_between) b.Output(b.Scale(sum, 2.0F));
    b.Output(b.Mul(b.LayerNorm(sum, 1e-6F), b.Scale(side(), 1.0F, 1.0F)));
    b.Output(b.Scale(sum, 4.0F));
    return Finish(b);
  };
  const auto count = [](const StepPlan& p, FusedKind kind) {
    return std::ranges::count(p.graph.nodes(), ir::Fused(kind), &ir::Node::key);
  };
  {
    Policy first_round = on;
    first_round.disabled.push_back("split_gated_residual_modulate");
    Canonicalize(first_round);
    const SelectionView view(r, kDevice, first_round, false, false);
    auto phase = ApplyPatterns(graph(false), view);
    ASSERT_TRUE(phase) << phase.error().detail;
    CheckMatcherRewrites("split_gated_residual_modulate", phase->graph, r);
  }
  const StepPlan p = PlanOf(graph(false), r, on);
  EXPECT_EQ(Patterns(p), (std::vector<std::string_view>{"split_gated_residual", "split_modulate",
                                                        "split_gated_residual_modulate"}));
  EXPECT_EQ(count(p, FusedKind::kGatedResidualModulateSplit), 1);
  EXPECT_EQ(count(p, FusedKind::kGatedResidualSplit), 0);
  EXPECT_EQ(count(p, FusedKind::kLayerNormModulateSplit), 0);
  // Explicitly disabled, not implemented, or read before modulation: apart.
  Policy without = on;
  std::erase(without.enabled, "split_gated_residual_modulate");
  without.disabled.push_back("split_gated_residual_modulate");
  Canonicalize(without);
  EXPECT_EQ(count(PlanOf(graph(false), r, without), FusedKind::kGatedResidualModulateSplit), 0);
  EXPECT_EQ(count(PlanOf(graph(false), apart, on), FusedKind::kGatedResidualModulateSplit), 0);
  const StepPlan between = PlanOf(graph(true), r, on);
  EXPECT_EQ(count(between, FusedKind::kGatedResidualModulateSplit), 0);
  EXPECT_EQ(count(between, FusedKind::kGatedResidualSplit), 1);
}

// The modulation of a range of the sum's rows (the image's output norm over
// its latent rows): joined, its readers reading the range of every row's.
TEST(PlannerPatternTest, SplitResidualJoinsTheModulationOfARangeOfItsRows) {
  const auto prim = [](Op op) { return Any(ir::Primitive(op)); };
  std::vector<ex::Implementation> everything = Everything();
  for (const Op op :
       {Op::kLayerNorm, Op::kRepeat, Op::kConcat, Op::kUnary, Op::kConvert, Op::kCont})
    everything.push_back(Fake(std::format("t.{}", ir::OpKeyName(ir::Primitive(op))), prim(op)));
  everything.push_back(
      Fake("t.modulate_split", Any(ir::Fused(FusedKind::kLayerNormModulateSplit))));
  everything.push_back(Fake("t.gated_split", Any(ir::Fused(FusedKind::kGatedResidualSplit))));
  everything.push_back(
      Fake("t.gated_modulate_split", Any(ir::Fused(FusedKind::kGatedResidualModulateSplit))));
  const ex::Registry r = Registry(std::move(everything));
  Policy on{.enabled = {"bf16_residual", "split_gated_residual", "split_gated_residual_modulate",
                        "split_modulate"}};
  Canonicalize(on);
  // Rows [first, 32) of the sum, its split at 12; `two`: the range's own
  // modulation split at `split` between two vectors.
  const auto graph = [](std::uint64_t first, bool copy, bool two, std::uint64_t split) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({64, 32})), 2.0F);
    const TensorId y = b.Scale(b.Input(F32({64, 32})), 3.0F);
    const TensorId side = b.Concat(b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, 12})),
                                   b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, 20})), 1);
    const TensorId sum = b.Add(x, b.Mul(y, b.Unary(side, ir::UnaryFn::kTanh)));
    const std::uint64_t rows = 32 - first;
    TensorId range =
        b.View(sum, ir::ShapeOf({64, rows}), {4, 256, 256 * rows, 256 * rows}, first * 256);
    if (copy) range = b.Cont(range);
    const TensorId scale =
        two ? b.Concat(b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, split})),
                       b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, rows - split})), 1)
            : b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, rows}));
    b.Output(b.Scale(b.Mul(b.LayerNorm(range, 1e-6F), b.Scale(scale, 1.0F, 1.0F)), 2.0F));
    return Finish(b);
  };
  const auto count = [](const StepPlan& p, FusedKind kind) {
    return std::ranges::count(p.graph.nodes(), ir::Fused(kind), &ir::Node::key);
  };
  for (const bool copy : {false, true}) {
    const StepPlan p =
        NumericalPlanOf(graph(12, copy, false, 0), r, on, {NumericalChange::kBf16ResidualCarry});
    EXPECT_EQ(count(p, FusedKind::kGatedResidualModulateSplit), 1) << copy;
    EXPECT_EQ(count(p, FusedKind::kGatedResidualSplit), 0) << copy;
    EXPECT_EQ(count(p, FusedKind::kLayerNormModulateSplit), 0) << copy;
    EXPECT_EQ(std::ranges::count(p.graph.nodes(), ir::Primitive(Op::kCont), &ir::Node::key), 0);
    for (const ir::Node& n : p.graph.nodes())
      if (n.key == ir::Fused(FusedKind::kGatedResidualModulateSplit)) {
        // The sum nothing else reads, in BF16; every row modulated.
        EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kBF16);
        EXPECT_EQ(p.graph.tensor(n.out[1]).ne(1), 32U);
        EXPECT_EQ(n.Params<ir::SplitModulateParams>().split, 12U);
      }
  }
  // A range's split at the residual's (counted from its first row): joined.
  EXPECT_EQ(
      count(NumericalPlanOf(graph(8, false, true, 4), r, on, {NumericalChange::kBf16ResidualCarry}),
            FusedKind::kGatedResidualModulateSplit),
      1);
  // Elsewhere: apart.
  const StepPlan apart =
      NumericalPlanOf(graph(8, false, true, 6), r, on, {NumericalChange::kBf16ResidualCarry});
  EXPECT_EQ(count(apart, FusedKind::kGatedResidualModulateSplit), 0);
  EXPECT_EQ(count(apart, FusedKind::kGatedResidualSplit), 1);
}

TEST(PlannerPatternTest, Bf16BranchRecordsTheResidualsBranchInBf16) {
  static constexpr std::array kBf16 = {Encoding::kBF16};
  static constexpr std::array kBf16Products = {ex::OperandRule{.operand = 0, .encodings = kBf16},
                                               ex::OperandRule{.operand = 1, .encodings = kBf16}};
  static constexpr std::array kFloatProducts = {ex::OperandRule{.operand = 0, .encodings = kBf16},
                                                ex::OperandRule{.operand = 1, .encodings = kF32}};
  const auto prim = [](Op op) { return Any(ir::Primitive(op)); };
  std::vector<ex::Implementation> everything = Everything();
  for (const Op op : {Op::kRepeat, Op::kConcat, Op::kUnary, Op::kConvert})
    everything.push_back(Fake(std::format("t.{}", ir::OpKeyName(ir::Primitive(op))), prim(op)));
  everything.push_back(Fake("t.gated_split", Any(ir::Fused(FusedKind::kGatedResidualSplit))));
  everything.push_back(Fake("t.mul_mat.float", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                              .operands = kFloatProducts}));
  everything.push_back(Fake("t.mul_mat.bf16", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                             .operands = kBf16Products}));
  const ex::Registry r = Registry(std::move(everything));
  Policy on{.enabled = {"bf16_branch", "split_gated_residual"}};
  Canonicalize(on);
  const auto graph = [](bool read_twice) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({64, 32})), 2.0F);
    const TensorId carry = b.Scale(b.Input(F32({64, 32})), 3.0F);
    const TensorId w = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({64, 64})), W(0));
    const TensorId y = b.MatMul(w, x);
    const TensorId side = b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, 32}));
    b.Output(b.Add(carry, b.Mul(y, b.Unary(side, ir::UnaryFn::kTanh))));
    if (read_twice) b.Output(b.Scale(y, 2.0F));
    return Finish(b);
  };
  const auto branch = [](const StepPlan& p) {
    for (const ir::Node& n : p.graph.nodes())
      if (n.key == ir::Fused(FusedKind::kGatedResidualSplit))
        return p.graph.tensor(n.src[1]).format.encoding;
    return Encoding::kF16;  // none
  };
  {
    Policy first_round = on;
    first_round.disabled.push_back("bf16_branch");
    Canonicalize(first_round);
    const SelectionView view(r, kDevice, first_round, false, false);
    auto phase = ApplyPatterns(graph(false), view);
    ASSERT_TRUE(phase) << phase.error().detail;
    CheckMatcherRewrites("bf16_branch", phase->graph, r);
  }
  const StepPlan p =
      NumericalPlanOf(graph(false), r, on, {NumericalChange::kBf16ProductInputAndResult});
  EXPECT_EQ(Patterns(p), (std::vector<std::string_view>{"split_gated_residual", "bf16_branch"}));
  EXPECT_EQ(branch(p), Encoding::kBF16);
  // The input converted once, for the product.
  EXPECT_EQ(std::ranges::count(p.graph.nodes(), ir::Primitive(Op::kConvert), &ir::Node::key), 1);
  // Missing numerical authority or another product reader keeps F32.
  Policy without{.enabled = {"split_gated_residual"}};
  Canonicalize(without);
  EXPECT_EQ(branch(PlanOf(graph(false), r, without)), Encoding::kF32);
  EXPECT_EQ(
      branch(NumericalPlanOf(graph(true), r, on, {NumericalChange::kBf16ProductInputAndResult})),
      Encoding::kF32);
}

TEST(PlannerPatternTest, Round1Bf16BranchPreservesOnlyItsMatchingPreparedArithmeticSeal) {
  static constexpr std::array bf16{Encoding::kBF16};
  static constexpr std::array rules{ex::OperandRule{.operand = 0, .encodings = bf16},
                                    ex::OperandRule{.operand = 1, .encodings = bf16}};
  for (unsigned control = 0; control < 8; ++control) {
    SCOPED_TRACE(control);
    auto implementations = Everything();
    for (const auto op : {Op::kRepeat, Op::kUnary, Op::kConvert})
      implementations.push_back(
          Fake(std::format("test.{}", ir::OpName(op)), Any(ir::Primitive(op))));
    implementations.push_back(
        Fake("test.residual", Any(ir::Fused(FusedKind::kGatedResidualSplit))));
    auto arithmetic = +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBf16F32; };
    if (control == 7)
      arithmetic = +[](const ex::CapabilityQuery& query) {
        const auto output =
            std::ranges::find(query.operands, ex::kOutputOperand, &ex::OperandFormat::operand);
        return output != query.operands.end() && output->encoding == Encoding::kF32
                   ? ir::ProductArithmetic::kBf16F32
                   : ir::ProductArithmetic::kImplementation;
      };
    implementations.push_back(
        Fake("test.bf16_product", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                 .operands = rules,
                                                 .product_arithmetic = arithmetic}));
    const auto registry = Registry(std::move(implementations));
    ir::Builder builder;
    builder.SetComponent(1);
    auto input = ir::Dense(control == 5 ? Encoding::kF32 : Encoding::kBF16, ir::ShapeOf({64, 32}));
    const auto x = builder.Input(input);
    const auto w = builder.Weight(
        ir::Dense(control == 6 ? Encoding::kF32 : Encoding::kBF16, ir::ShapeOf({64, 64})), W(0));
    ir::ProductParams params{.arithmetic = control == 2 ? ir::ProductArithmetic::kBlock32Q8SumF32
                                                        : ir::ProductArithmetic::kBf16F32};
    if (control == 3) params.accumulate = ir::Accumulate::kF32;
    if (control == 4) params.hint = ir::ProductHint::kHadamard;
    const auto product = builder.MatMul(w, x, params);
    const auto carry = builder.Input(F32({64, 32}));
    const auto side = builder.Repeat(builder.Input(F32({64})), ir::ShapeOf({64, 32}));
    builder.Output(
        builder.Add(carry, builder.Mul(product, builder.Unary(side, ir::UnaryFn::kTanh))));
    auto graph = Finish(builder);
    Policy policy;
    if (control != 1) {
      const std::array changes{NumericalChange::kBf16ProductInputAndResult};
      policy = FixtureNumericalPolicy(graph, policy, changes);
    }
    const SelectionView view(registry, kDevice, policy, false, false);
    // ApplyPatterns isolates matcher refusal even for an intentionally
    // unsupported foreign seal. It never invents a runnable implementation.
    auto rewritten = ApplyPatterns(graph, view);
    ASSERT_TRUE(rewritten) << (rewritten ? "" : rewritten.error().detail);
    EXPECT_EQ(std::ranges::count(rewritten->applied, "bf16_branch", &Applied::pattern),
              control == 0 ? 1 : 0);
    const auto kept =
        std::ranges::find(rewritten->graph.nodes(), ir::Primitive(Op::kMatMul), &ir::Node::key);
    ASSERT_NE(kept, rewritten->graph.nodes().end());
    EXPECT_EQ(kept->params, ir::ToBytes(params));
    EXPECT_EQ(rewritten->graph.tensor(kept->out[0]).format.encoding,
              control == 0 ? Encoding::kBF16 : Encoding::kF32);
    if (control == 1) EXPECT_FALSE(rewritten->missing_numerical.empty());
    if (control == 0) {
      // Final selection must honor the retained seal as well as the matcher.
      const auto plan = PlanOf(graph.Clone(), registry, policy);
      EXPECT_EQ(std::ranges::count(plan.applied, "bf16_branch", &Applied::pattern), 1);
      const auto selected =
          std::ranges::find(plan.graph.nodes(), ir::Primitive(Op::kMatMul), &ir::Node::key);
      ASSERT_NE(selected, plan.graph.nodes().end());
      EXPECT_EQ(selected->params, ir::ToBytes(params));
      EXPECT_EQ(plan.graph.tensor(selected->out[0]).format.encoding, Encoding::kBF16);
    }
  }
}

TEST(PlannerPatternTest, Bf16ResidualKeepsTheSumANextResidualCarriesInBf16) {
  const auto prim = [](Op op) { return Any(ir::Primitive(op)); };
  std::vector<ex::Implementation> everything = Everything();
  for (const Op op : {Op::kLayerNorm, Op::kRepeat, Op::kConcat, Op::kUnary, Op::kConvert})
    everything.push_back(Fake(std::format("t.{}", ir::OpKeyName(ir::Primitive(op))), prim(op)));
  everything.push_back(
      Fake("t.modulate_split", Any(ir::Fused(FusedKind::kLayerNormModulateSplit))));
  everything.push_back(Fake("t.gated_split", Any(ir::Fused(FusedKind::kGatedResidualSplit))));
  everything.push_back(
      Fake("t.gated_modulate_split", Any(ir::Fused(FusedKind::kGatedResidualModulateSplit))));
  const ex::Registry r = Registry(std::move(everything));
  Policy on{.enabled = {"bf16_residual", "split_gated_residual", "split_gated_residual_modulate",
                        "split_modulate"}};
  Canonicalize(on);
  const auto graph = [](bool read_elsewhere) {
    ir::Builder b;
    const TensorId x = b.Scale(b.Input(F32({64, 32})), 2.0F);
    const auto side = [&] { return b.Repeat(b.Input(F32({64})), ir::ShapeOf({64, 32})); };
    const auto gated = [&](TensorId carry) {
      const TensorId y = b.Scale(b.Input(F32({64, 32})), 3.0F);
      return b.Add(carry, b.Mul(y, b.Unary(side(), ir::UnaryFn::kTanh)));
    };
    const TensorId sum = gated(x);
    b.Output(b.Mul(b.LayerNorm(sum, 1e-6F), b.Scale(side(), 1.0F, 1.0F)));
    b.Output(gated(sum));
    if (read_elsewhere) b.Output(b.Scale(sum, 2.0F));
    return Finish(b);
  };
  const auto sum = [](const StepPlan& p) {
    for (const ir::Node& n : p.graph.nodes())
      if (n.key == ir::Fused(FusedKind::kGatedResidualModulateSplit))
        return p.graph.tensor(n.out[0]).format.encoding;
    return Encoding::kF16;  // none
  };
  EXPECT_EQ(sum(NumericalPlanOf(graph(false), r, on, {NumericalChange::kBf16ResidualCarry})),
            Encoding::kBF16);
  // Missing numerical authority or another sum reader keeps F32.
  Policy without = on;
  std::erase(without.enabled, "bf16_residual");
  without.disabled.push_back("bf16_residual");
  Canonicalize(without);
  EXPECT_EQ(sum(NumericalPlanOf(graph(false), r, without, {NumericalChange::kBf16ResidualCarry})),
            Encoding::kF32);
  EXPECT_EQ(sum(NumericalPlanOf(graph(true), r, on, {NumericalChange::kBf16ResidualCarry})),
            Encoding::kF32);
}

TEST(PlannerPatternTest, TheLongerChainComesFirst) {
  const auto graph = [](std::uint64_t width) {
    ir::Builder b;
    const TensorId x = b.Input(F32({width, 2, 3}));
    const TensorId pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
    const TensorId w = b.Weight(F32({width}), W(0));
    const ir::RopeParams rope{
        .mode = ir::RopeMode::kNeox, .dims = static_cast<std::uint32_t>(width), .base = 10000.0f};
    b.Output(b.Rope(b.Mul(b.RmsNorm(x, 1e-6f), w), pos, {}, rope));
    return Finish(b);
  };
  const ex::Registry r = Registry();
  const Policy no_interleaved = Disabling({"interleaved_norm_rope"});
  auto narrow_graph = graph(64);
  CheckMatcherRewrites("rms_norm_mul_rope", narrow_graph, r, &no_interleaved);
  EXPECT_EQ(Patterns(PlanOf(std::move(narrow_graph), r, no_interleaved)),
            std::vector<std::string_view>{"rms_norm_mul_rope"});
  EXPECT_EQ(Keys(PlanOf(graph(64), r, no_interleaved).graph),
            std::vector{ir::Fused(FusedKind::kRmsNormMulRope)});
  // Disabled, or at a width its implementation does not take: the norm and
  // its weight still fuse, the rotation stays.
  EXPECT_EQ(
      Patterns(PlanOf(graph(64), r, Disabling({"interleaved_norm_rope", "rms_norm_mul_rope"}))),
      std::vector<std::string_view>{"rms_norm_mul"});
  const StepPlan wide = PlanOf(graph(128), r, Disabling({"interleaved_norm_rope"}));
  EXPECT_EQ(Patterns(wide), std::vector<std::string_view>{"rms_norm_mul"});
  EXPECT_EQ(Keys(wide.graph),
            (std::vector{ir::Fused(FusedKind::kRmsNormMul), ir::Primitive(Op::kRope)}));
}

TEST(PlannerPatternTest, NormThenResidualAdd) {
  const auto graph = [](bool broadcast) {
    NormGraph t;
    const TensorId residual = t.b.Input(broadcast ? F32({64}) : F32({64, 3}));
    t.b.Output(t.b.Add(t.m, residual));
    return Finish(t.b);
  };
  const ex::Registry r = Registry();
  auto exact = graph(false);
  CheckMatcherRewrites("rms_norm_mul_add", exact, r);
  EXPECT_EQ(Patterns(PlanOf(std::move(exact), r)),
            std::vector<std::string_view>{"rms_norm_mul_add"});
  // A residual broadcast over the rows is not the fused kind's.
  EXPECT_EQ(Patterns(PlanOf(graph(true), r)), std::vector<std::string_view>{"rms_norm_mul"});
}

// Gate and up products of x, and the GLU over them.
ir::Graph GluGraph(std::uint64_t rows, bool read_gate, bool other_input, bool accumulate) {
  ir::Builder b;
  const TensorId x = b.Input(F32({64, rows}));
  const TensorId x2 = b.Input(F32({64, rows}));
  const TensorId wg = b.Weight(Q8(64, 32), W(0));
  const TensorId wu = b.Weight(Q8(64, 32), W(1));
  const TensorId gate =
      b.MatMul(wg, x, {.accumulate = accumulate ? ir::Accumulate::kF32 : ir::Accumulate::kDefault});
  const TensorId up = b.MatMul(wu, other_input ? x2 : x);
  b.Output(b.Glu(gate, up, {.kind = ir::GluKind::kGeGluTanh}));
  if (read_gate) b.Output(gate);
  return Finish(b);
}

TEST(PlannerPatternTest, GateAndUpProductsJoinTheirGlu) {
  const ex::Registry r = Registry();
  const auto isolated = [&](ir::Graph graph, Policy policy = {}) {
    policy.disabled.push_back("vecq_inputs");
    Canonicalize(policy);
    return PlanOf(std::move(graph), r, policy);
  };
  auto exact = GluGraph(1, false, false, false);
  CheckMatcherRewrites("mul_mat_glu", exact, r);
  const StepPlan p = isolated(std::move(exact));
  EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"mul_mat_glu"});
  EXPECT_EQ(Names(p, r), std::vector<std::string>{"t.mul_mat_glu"});
  const ir::Node& fused = p.graph.nodes().back();
  EXPECT_EQ(fused.Params<ir::GluParams>().kind, ir::GluKind::kGeGluTanh);
  // Not past the implementation's rows (the two products then share their
  // prepared input instead), not with the gate read elsewhere, not over
  // two inputs, not where a product asks for F32 sums.
  EXPECT_EQ(Patterns(isolated(GluGraph(2, false, false, false))),
            std::vector<std::string_view>{"prepared_inputs"});
  EXPECT_TRUE(
      Patterns(isolated(GluGraph(1, true, false, false), Disabling({"prepared_inputs"}))).empty());
  EXPECT_TRUE(Patterns(isolated(GluGraph(1, false, true, false))).empty());
  EXPECT_TRUE(
      Patterns(isolated(GluGraph(1, false, false, true), Disabling({"prepared_inputs"}))).empty());
}

TEST(PlannerPatternTest, QualifiedI16ProductsTakePrecedenceOverGluFusion) {
  auto ordinary = Any(ir::Primitive(Op::kMatMul));
  auto sealed = ordinary;
  sealed.shape = {.max_rows = 16, .k_multiple = 32};
  sealed.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBlock32I16F32; };
  sealed.accepts = +[](const ex::CapabilityQuery& q) {
    ir::ProductParams p{};
    if (q.params.size() < sizeof(p)) return false;
    std::memcpy(&p, q.params.data(), sizeof(p));
    return p.arithmetic == ir::ProductArithmetic::kBlock32I16F32;
  };
  auto prepared = sealed;
  prepared.op = ir::Fused(FusedKind::kPreparedI16Product);
  const auto registry =
      Registry({Fake("t.product", ordinary), Fake("t.i16", sealed),
                Fake("t.prepare", Any(ir::Fused(FusedKind::kPrepareI16))),
                Fake("t.prepared", prepared), Fake("t.glu", Any(ir::Primitive(Op::kGlu))),
                Fake("t.fused", Any(ir::Fused(FusedKind::kMatMulGlu)))});
  const auto graph = [](Encoding encoding = Encoding::kQ8_0, std::uint64_t rows = 1) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(F32({64, rows}));
    const auto wg = b.Weight(
        {.encoding = encoding, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({64, 32})},
        W(0));
    const auto wu = b.Weight(
        {.encoding = encoding, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({64, 32})},
        {.component = 2, .role = 1});
    b.SetComponent(1);
    const auto gate = b.MatMul(wg, x);
    b.SetComponent(2);
    const auto up = b.MatMul(wu, x);
    b.SetComponent(3);
    b.Output(b.Glu(gate, up, {.kind = ir::GluKind::kGeGluTanh}));
    return Finish(b);
  };
  const auto qualified = [&](const ir::Graph& g, unsigned products) {
    constexpr std::array changes{NumericalChange::kBlock32I16ProductInput};
    auto policy = FixtureNumericalPolicy(g, {}, changes);
    std::vector<NumericalQualification> entries;
    for (const auto& entry : policy.numerical->entries()) {
      if ((entry.component == 1 && (products & 1)) || (entry.component == 2 && (products & 2)))
        entries.push_back(entry);
    }
    if (entries.empty()) {
      policy.numerical.reset();
    } else {
      auto bound =
          NumericalQualifications::Bind(entries, entries.front().source, entries.front().semantic);
      EXPECT_TRUE(bound) << (bound ? "" : bound.error());
      if (bound) policy.numerical = std::move(*bound);
    }
    return policy;
  };
  const auto g = graph();
  const auto both = qualified(g, 3);
  const SelectionView view(registry, kDevice, both, false, false);
  const MatchContext context(g, view);
  const auto glu = FindPattern("mul_mat_glu");
  ASSERT_NE(glu, nullptr);
  const auto gate = std::ranges::find_if(g.nodes(), [](const auto& n) {
    return n.key == ir::Primitive(Op::kMatMul) && n.component == 1;
  });
  ASSERT_NE(gate, g.nodes().end());
  const auto anchor = g.producer(gate->out[0]);
  EXPECT_FALSE(glu->match(context, anchor));
  const auto plan = PlanOf(g.Clone(), registry, both);
  EXPECT_EQ(std::ranges::count(Patterns(plan), "block32_i16_product"), 2);
  EXPECT_EQ(std::ranges::count(Patterns(plan), "shared_i16_inputs"), 1);
  EXPECT_EQ(std::ranges::count(Names(plan, registry), "t.prepared"), 2);
  EXPECT_EQ(std::ranges::count(Names(plan, registry), "t.glu"), 1);
  EXPECT_EQ(std::ranges::count(Names(plan, registry), "t.fused"), 0);
  for (const unsigned products : {0U, 1U, 2U}) {
    const auto policy = qualified(g, products);
    const SelectionView partial_view(registry, kDevice, policy, false, false);
    const MatchContext partial(g, partial_view);
    EXPECT_TRUE(glu->match(partial, anchor));
  }
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kBlock32I16ProductInput};
  EXPECT_EQ(Names(PlanOf(g.Clone(), registry, candidate), registry),
            (std::vector<std::string>{"t.fused"}));
  auto disabled = both;
  disabled.disabled = {"block32_i16_product"};
  EXPECT_EQ(Names(PlanOf(g.Clone(), registry, disabled), registry),
            (std::vector<std::string>{"t.fused"}));
  const auto no_i16 = Registry(
      {Fake("t.product", ordinary), Fake("t.fused", Any(ir::Fused(FusedKind::kMatMulGlu)))});
  EXPECT_EQ(Names(PlanOf(g.Clone(), no_i16, both), no_i16), (std::vector<std::string>{"t.fused"}));
  for (const auto& unsupported : {graph(Encoding::kQ4_0), graph(Encoding::kQ8_0, 17)}) {
    EXPECT_EQ(Names(PlanOf(unsupported.Clone(), registry, qualified(unsupported, 3)), registry),
              (std::vector<std::string>{"t.fused"}));
  }
}

// x [8, 2, rows] rotated, its rows stored at idx; `owners` stores of
// row slices.
ir::Graph RopeStoreGraph(int owners, int links = 1) {
  ir::Builder b;
  const std::uint64_t rows = 4;
  const TensorId x = b.Input(F32({8, 2, rows}));
  const TensorId pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({rows})));
  const ir::RopeParams rope{.mode = ir::RopeMode::kNeox, .dims = 8, .base = 10000.0f};
  TensorId r = b.Rope(x, pos, {}, rope);
  if (links != 0) r = b.Reshape(r, ir::ShapeOf({16, rows}));
  if (links == 2) r = b.View(r, ir::ShapeOf({16, rows}), b.tensor(r).nb, 0);
  const std::uint64_t each = rows / static_cast<std::uint64_t>(owners);
  for (int o = 0; o < owners; ++o) {
    const TensorId cache =
        b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 32})),
                {.stage = 0, .tensor = 0, .layer = 0, .segment = static_cast<std::uint8_t>(o)});
    const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({each})));
    const TensorId slice = owners == 1
                               ? r
                               : b.View(r, ir::ShapeOf({16, each}), b.tensor(r).nb,
                                        static_cast<std::uint64_t>(o) * each * b.tensor(r).nb[1]);
    b.Output(b.CacheStore(cache, slice, idx));
  }
  return Finish(b);
}

TEST(PlannerPatternTest, ARotationStoredWhole) {
  const ex::Registry r = Registry();
  auto exact = RopeStoreGraph(1);
  CheckMatcherRewrites("rope_store", exact, r);
  const StepPlan one = PlanOf(std::move(exact), r);
  EXPECT_EQ(Patterns(one), std::vector<std::string_view>{"rope_store"});
  EXPECT_EQ(Keys(one.graph), std::vector{ir::Fused(FusedKind::kRopeStore)});
  // The store's result is a view of its cache, as the fused one's is.
  EXPECT_TRUE(one.graph.tensor(one.graph.outputs()[0]).is_view());
  auto two_links = RopeStoreGraph(1, 2);
  CheckMatcherRewrites("rope_store", two_links, r);
  EXPECT_EQ(Patterns(PlanOf(std::move(two_links), r)), std::vector<std::string_view>{"rope_store"});
  // Two owners' slices: the rotation has two readers.
  const StepPlan two = PlanOf(RopeStoreGraph(2), r, Disabling({"grouped_stores"}));
  EXPECT_TRUE(Patterns(two).empty());
  EXPECT_TRUE(Patterns(PlanOf(RopeStoreGraph(1), r, Disabling({"rope_store"}))).empty());
}

// Products of one input: `weights` of them, and one of another input.
ir::Graph SharedGraph(int weights, std::uint64_t rows) {
  ir::Builder b;
  const TensorId x = b.Input(F32({64, rows}));
  for (int i = 0; i < weights; ++i) {
    b.Output(b.MatMul(b.Weight(Q8(64, 32), W(static_cast<std::uint16_t>(i))), x));
  }
  b.Output(b.MatMul(b.Weight(Q8(64, 32), W(9)), b.Input(F32({64, rows}))));
  return Finish(b);
}

TEST(PlannerPatternTest, ProductsOfOneInputShareItsPreparation) {
  const ex::Registry r = Registry();
  const auto isolated = [&](ir::Graph graph, Policy policy = {}) {
    policy.disabled.push_back("vecq_inputs");
    Canonicalize(policy);
    return PlanOf(std::move(graph), r, policy);
  };
  const ir::Graph shared = SharedGraph(3, 2);
  CheckMatcherRewrites("prepared_inputs", shared, r);
  const StepPlan p = isolated(SharedGraph(3, 2));
  EXPECT_EQ(Patterns(p), std::vector<std::string_view>{"prepared_inputs"});
  EXPECT_EQ(Names(p, r),
            (std::vector<std::string>{"t.q8_1", "t.mul_mat.prepared", "t.mul_mat.prepared",
                                      "t.mul_mat.prepared", "t.mul_mat.vector"}));
  ASSERT_EQ(p.applied.size(), 1U);
  EXPECT_EQ(p.applied[0].replaced.size(), 3U);
  EXPECT_EQ(p.applied[0].made.size(), 4U);
  const ir::TensorDesc& prepared = p.graph.tensor(p.graph.nodes()[p.applied[0].made[0].v].out[0]);
  EXPECT_EQ(prepared.format.encoding, Encoding::kQ8_1);
  // One product alone, or past the prepared products' rows: none.
  EXPECT_TRUE(Patterns(isolated(SharedGraph(1, 2))).empty());
  const StepPlan wide = isolated(SharedGraph(3, 16));
  EXPECT_TRUE(Patterns(wide).empty());
  EXPECT_EQ(Names(wide, r)[0], "t.mul_mat.tile");
  EXPECT_EQ(wide.steps[0].group, "t.mul_mat");
}

// ------------------------------------------------------------ batches

// Stores of rows into `caches` caches, each kept past the step.
ir::Graph KeptStoresGraph(int caches) {
  ir::Builder b;
  const TensorId src = b.Input(F32({16, 2}));
  const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({2})));
  for (int i = 0; i < caches; ++i) {
    const TensorId cache =
        b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 8})),
                {.stage = 0, .tensor = static_cast<std::uint16_t>(i), .layer = 0, .segment = 0});
    b.Keep(b.CacheStore(cache, src, idx));
  }
  return Finish(b);
}

std::vector<std::size_t> StepSizes(const StepPlan& p) {
  std::vector<std::size_t> out;
  for (const Selected& s : p.steps) out.push_back(s.nodes.size());
  return out;
}

TEST(PlannerBatchTest, GraphCandidateQueriesRequireMeasuredQualificationToo) {
  auto implementations = Everything();
  for (auto& implementation : implementations)
    if (implementation.name == "t.set_rows.grouped")
      implementation.capability->fusion_needs_measurement = true;
  const auto registry = Registry(std::move(implementations));
  // Grouping requires independent stores whose results are not externally
  // exposed. The separate kept-output control below must remain ungrouped.
  const auto graph = [] {
    ir::Builder b;
    const auto source = b.Input(F32({16, 2}));
    const auto ids = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({2})));
    for (std::uint16_t tensor = 0; tensor < 2; ++tensor) {
      const auto cache = b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 8})),
                                 {.stage = 0, .tensor = tensor, .layer = 0, .segment = 0});
      b.CacheStore(cache, source, ids);
    }
    return Finish(b);
  };
  EXPECT_EQ(StepSizes(PlanOf(graph(), registry)), (std::vector<std::size_t>{1, 1}));
  Policy measured;
  measured.ranks = {{.device_class = "test", .implementation = "t.set_rows.grouped", .rank = 0}};
  EXPECT_EQ(StepSizes(PlanOf(graph(), registry, measured)), std::vector<std::size_t>{2});
  EXPECT_EQ(StepSizes(PlanOf(KeptStoresGraph(2), registry, measured)),
            (std::vector<std::size_t>{1, 1}));
  measured.ranks[0].device_class = "different_device";
  EXPECT_EQ(StepSizes(PlanOf(graph(), registry, measured)), (std::vector<std::size_t>{1, 1}));
}

TEST(PlannerBatchTest, ConsecutiveStoresRunAsOne) {
  // Stores of rows into `caches` caches, a scale before the third when
  // `split`.
  const auto graph = [](int caches, bool split) {
    ir::Builder b;
    const TensorId src = b.Input(F32({16, 2}));
    const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({2})));
    for (int i = 0; i < caches; ++i) {
      const TensorId cache =
          b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 8})),
                  {.stage = 0, .tensor = static_cast<std::uint16_t>(i), .layer = 0, .segment = 0});
      if (split && i == 2) b.Output(b.Scale(src, 2.0f));
      b.CacheStore(cache, src, idx);
    }
    return Finish(b);
  };
  const ex::Registry r = Registry();
  CheckMatcherRewrites("grouped_stores", graph(3, false), r);
  const StepPlan three = PlanOf(graph(3, false), r);
  EXPECT_EQ(StepSizes(three), std::vector<std::size_t>{3});
  EXPECT_EQ(three.steps[0].batch, "grouped_stores");
  EXPECT_EQ(Names(three, r), std::vector<std::string>{"t.set_rows.grouped"});
  EXPECT_EQ(three.steps[0].singles.size(), 3U);
  EXPECT_TRUE(Patterns(three).empty());  // a batch rewrites nothing
  EXPECT_EQ(StepSizes(PlanOf(graph(3, false), r, Disabling({"grouped_stores"}))),
            (std::vector<std::size_t>{1, 1, 1}));
  EXPECT_EQ(StepSizes(PlanOf(graph(4, true), r)), (std::vector<std::size_t>{2, 1, 2}));
  // The implementation's batch bound.
  std::vector<ex::Implementation> two = Everything();
  for (auto& i : two) {
    if (i.name == "t.set_rows.grouped") i.capability->batch = 2;
  }
  EXPECT_EQ(StepSizes(PlanOf(graph(3, false), Registry(std::move(two)))),
            (std::vector<std::size_t>{2, 1}));
  // Stores read after the step stay apart.
  EXPECT_EQ(StepSizes(PlanOf(KeptStoresGraph(3), r)), (std::vector<std::size_t>{1, 1, 1}));
  // So does a store of rows read from a cache an earlier one writes.
  ir::Builder b;
  const TensorId src = b.Input(F32({16, 2}));
  const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({2})));
  const TensorId first = b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 8})),
                                 {.stage = 0, .tensor = 0, .layer = 0, .segment = 0});
  const TensorId second = b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 8})),
                                  {.stage = 0, .tensor = 1, .layer = 0, .segment = 0});
  b.CacheStore(first, src, idx);
  b.CacheStore(second, b.View(first, ir::ShapeOf({16, 2}), b.tensor(first).nb, 0), idx);
  EXPECT_EQ(StepSizes(PlanOf(Finish(b), r)), (std::vector<std::size_t>{1, 1}));
}

// ------------------------------------------------------------ selection

TEST(PlannerSelectionTest, MeasuredRanksOfTheDeviceClassComeFirst) {
  std::vector<ex::Implementation> v = Everything();
  v.push_back(Fake("t.scale.slow", Any(ir::Primitive(Op::kScale))));
  const ex::Registry r = Registry(std::move(v));
  const auto graph = [] {
    ir::Builder b;
    b.Output(b.Scale(b.Input(F32({4})), 2.0f));
    return Finish(b);
  };
  // Unmeasured: the ladder, then the name.
  EXPECT_EQ(Names(PlanOf(graph(), r), r), std::vector<std::string>{"t.scale"});
  Policy measured{.ranks = {{.device_class = "test", .implementation = "t.scale.slow", .rank = 0}}};
  EXPECT_EQ(Names(PlanOf(graph(), r, measured), r), std::vector<std::string>{"t.scale.slow"});
  Policy elsewhere{
      .ranks = {{.device_class = "other", .implementation = "t.scale.slow", .rank = 0}}};
  EXPECT_EQ(Names(PlanOf(graph(), r, elsewhere), r), std::vector<std::string>{"t.scale"});
}

TEST(PlannerSelectionTest, AnImplementationNeedingTuningNeedsItsShape) {
  std::vector<ex::Implementation> v = Everything();
  v.push_back(Fake("t.mul_mat.pinned", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                      .operands = kProductRules,
                                                      .priority = 9,
                                                      .needs_tuning = true}));
  const ex::Registry r = Registry(std::move(v));
  const auto graph = [] {
    ir::Builder b;
    b.Output(b.MatMul(b.Weight(Q8(64, 32), W(0)), b.Input(F32({64, 145}))));
    return Finish(b);
  };
  EXPECT_EQ(Names(PlanOf(graph(), r), r), std::vector<std::string>{"t.mul_mat.tile"});
  DeviceFacts tuned = kDevice;
  tuned.tuned = {{.implementation = "t.mul_mat.pinned", .rows = 145, .k = 64, .n = 32}};
  auto p = Plan(graph(), r, tuned, {});
  ASSERT_TRUE(p.has_value());
  EXPECT_EQ(Names(*p, r), std::vector<std::string>{"t.mul_mat.pinned"});
  tuned.tuned[0].rows = 144;
  EXPECT_EQ(Names(*Plan(graph(), r, tuned, {}), r), std::vector<std::string>{"t.mul_mat.tile"});
}

TEST(PlannerSelectionTest, RowInvariantPlansTakeRowInvariantImplementations) {
  std::vector<ex::Implementation> v;
  for (ex::Implementation& i : Everything()) {
    if (i.name != "t.mul_mat_glu" && i.name != "t.q8_1") i.capability->row_invariant = true;
    if (i.name == "t.mul_mat.vector") i.capability->row_invariant = false;
    v.push_back(std::move(i));
  }
  v.push_back(Fake("t.mul_mat.rows", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                    .operands = kProductRules,
                                                    .shape = {.max_rows = 8},
                                                    .row_invariant = true}));
  const ex::Registry r = Registry(std::move(v));
  // Fusion of the GLU and the shared preparation need implementations that
  // are not row-invariant: a verify's plan takes neither.
  const StepPlan plain = PlanOf(GluGraph(1, false, false, false), r);
  EXPECT_EQ(Patterns(plain), std::vector<std::string_view>{"mul_mat_glu"});
  const StepPlan verify = PlanOf(GluGraph(1, false, false, false), r, {}, {.row_invariant = true});
  EXPECT_TRUE(Patterns(verify).empty());
  EXPECT_EQ(Names(verify, r),
            (std::vector<std::string>{"t.mul_mat.rows", "t.mul_mat.rows", "t.glu"}));
  // The policy may ask for it too.
  EXPECT_EQ(Names(PlanOf(GluGraph(1, false, false, false), r, Policy{.row_invariant = true}), r),
            Names(verify, r));
  // The option preserving several one-row owners' scalar arithmetic must
  // not turn ordinary multirow verifications into scalar products. Exact
  // verifications still select row-invariant kernels independently.
  const Policy owners{.enabled = {"owner_row_invariant"}};
  for (const auto rows : {std::array{1U, 1U}, std::array{1U, 3U}, std::array{3U, 3U}}) {
    StepShape shape{.phase = Phase::kVerify,
                    .segments = {{.slot = 0, .rows = rows[0]}, {.slot = 1, .rows = rows[1]}}};
    const auto ordinary =
        PlanOf(GluGraph(rows[0] + rows[1], false, false, false), r, owners, {.shape = &shape});
    EXPECT_EQ(ordinary.owner_row_invariant, rows[0] == 1 && rows[1] == 1);
    const auto exact = PlanOf(GluGraph(rows[0] + rows[1], false, false, false), r, owners,
                              {.row_invariant = true, .shape = &shape});
    EXPECT_EQ(Names(exact, r), Names(verify, r));
    EXPECT_EQ(exact.owner_row_invariant, ordinary.owner_row_invariant);
  }
  // And capture: an implementation that cannot be recorded is left out.
  std::vector<ex::Implementation> w = Everything();
  for (auto& i : w) {
    if (i.name == "t.rms_norm_mul") i.capability->capturable = false;
  }
  const ex::Registry rw = Registry(std::move(w));
  NormGraph t;
  t.b.Output(t.m);
  EXPECT_TRUE(Patterns(PlanOf(Finish(t.b), rw, {}, {.capturable = true})).empty());
}

TEST(PlannerSelectionTest, AFusedNodeWithoutImplementationDecomposes) {
  ir::Builder b;
  const TensorId x = b.Input(F32({64, 3}));
  const TensorId w = b.Weight(F32({64}), W(0));
  b.Output(b.Fused(FusedKind::kRmsNormMul, std::array{x, w}, ir::NormParams{.eps = 1e-6f})[0]);
  const ex::Registry r = Without({"t.rms_norm_mul"});
  const StepPlan p = PlanOf(Finish(b), r);
  EXPECT_EQ(p.decomposed, std::vector<std::string>{"fused.rms_norm_mul"});
  EXPECT_EQ(Names(p, r), (std::vector<std::string>{"t.rms_norm", "t.mul"}));
  EXPECT_EQ(p.graph.outputs().size(), 1U);
  EXPECT_TRUE(p.tensors[x.v].valid());
}

TEST(PlannerSelectionTest, ANodeNothingComputesRefusesThePlan) {
  NormGraph t;
  t.b.Output(t.m);
  const auto p = Plan(Finish(t.b), Without({"t.rms_norm", "t.rms_norm_mul"}), kDevice, {});
  ASSERT_FALSE(p.has_value());
  EXPECT_EQ(p.error().error, PlanError::kNoImplementation);
  EXPECT_NE(p.error().detail.find("rms_norm"), std::string::npos);
  // A policy that breaks its rules refuses too.
  NormGraph u;
  u.b.Output(u.m);
  const auto bad = Plan(Finish(u.b), Registry(), kDevice, Policy{.disabled = {"nope"}});
  ASSERT_FALSE(bad.has_value());
  EXPECT_EQ(bad.error().error, PlanError::kPolicy);
}

// A small model step: norms, products, a GLU, stores and a residual.
ir::Graph LayerGraph(std::uint64_t rows) {
  ir::Builder b;
  TensorId x = b.Input(F32({64, rows}));
  const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({rows})));
  for (std::uint32_t layer = 0; layer < 2; ++layer) {
    const TensorId h = b.Mul(b.RmsNorm(x, 1e-6f), b.Weight(F32({64}), W(0, layer)));
    const TensorId k = b.MatMul(b.Weight(Q8(64, 64), W(1, layer)), h);
    const TensorId v = b.MatMul(b.Weight(Q8(64, 64), W(2, layer)), h);
    for (std::uint16_t s = 0; s < 2; ++s) {
      const TensorId cache = b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({64, 16})),
                                     {.stage = 0, .tensor = s, .layer = layer, .segment = 0});
      b.CacheStore(cache, s == 0 ? k : v, idx);
    }
    const TensorId gate = b.MatMul(b.Weight(Q8(64, 64), W(3, layer)), h);
    const TensorId up = b.MatMul(b.Weight(Q8(64, 64), W(4, layer)), h);
    const TensorId glu = b.Glu(gate, up, {.kind = ir::GluKind::kGeGluTanh});
    const TensorId d = b.MatMul(b.Weight(Q8(64, 64), W(5, layer)), glu);
    x = b.Add(b.Mul(b.RmsNorm(d, 1e-6f), b.Weight(F32({64}), W(6, layer))), x);
  }
  b.Output(x);
  return Finish(b);
}

TEST(PlannerSelectionTest, PlansAreDeterministic) {
  const ex::Registry r = Registry();
  for (const std::uint64_t rows : {1U, 4U, 32U}) {
    const StepPlan a = PlanOf(LayerGraph(rows), r);
    const StepPlan b = PlanOf(LayerGraph(rows), r);
    EXPECT_EQ(a.graph.Digest(), b.graph.Digest());
    EXPECT_EQ(a.steps, b.steps);
    EXPECT_EQ(a.placement.offsets, b.placement.offsets);
    EXPECT_EQ(a.placement.extent, b.placement.extent);
    EXPECT_EQ(a.from, b.from);
    EXPECT_EQ(a.tensors, b.tensors);
  }
  // At one row the GLU fuses and K and V share a preparation; each
  // down-product also prepares its singleton input. At 32 rows none apply.
  EXPECT_EQ(
      Patterns(PlanOf(LayerGraph(1), r)),
      (std::vector<std::string_view>{
          "rms_norm_mul", "prepared_inputs", "mul_mat_glu", "rms_norm_mul_add", "rms_norm_mul",
          "prepared_inputs", "mul_mat_glu", "rms_norm_mul_add", "vecq_inputs", "vecq_inputs"}));
  EXPECT_EQ(Patterns(PlanOf(LayerGraph(32), r)),
            (std::vector<std::string_view>{"rms_norm_mul", "rms_norm_mul_add", "rms_norm_mul",
                                           "rms_norm_mul_add"}));
}

// ------------------------------------------------------------ placement

// Every pair of placed tensors whose lifetimes meet holds disjoint bytes,
// lifetimes recomputed here from the steps.
void ExpectDisjoint(const StepPlan& p) {
  const ir::Graph& g = p.graph;
  std::map<std::uint32_t, std::pair<std::int64_t, std::int64_t>> life;  // root: first, last
  for (const auto& [t, offset] : p.placement.offsets) {
    life[t.v] = {g.tensor(t).role == ir::Role::kInput ? -1 : 1 << 30, -1};
  }
  const auto end = static_cast<std::int64_t>(p.steps.size());
  for (std::size_t s = 0; s < p.steps.size(); ++s) {
    const auto step = static_cast<std::int64_t>(s);
    for (const ir::NodeId id : p.steps[s].nodes) {
      const ir::Node& n = g.node(id);
      for (const TensorId o : n.outputs()) {
        if (life.contains(o.v)) life[o.v].first = std::min(life[o.v].first, step);
      }
      for (const TensorId src : n.sources()) {
        if (src.valid() && life.contains(g.root(src).v)) {
          auto& l = life[g.root(src).v];
          l.second = std::max(l.second, step);
        }
      }
    }
  }
  for (const TensorId o : g.outputs()) life[g.root(o).v].second = end;
  std::map<std::uint32_t, std::uint64_t> bytes;
  for (const auto& [t, offset] : p.placement.offsets) {
    bytes[t.v] = (RootBytes(g.tensor(t)).value() + 255) / 256 * 256;
  }
  for (const auto& [a, oa] : p.placement.offsets) {
    EXPECT_LE(oa + bytes[a.v], p.placement.extent);
    for (const auto& [b, ob] : p.placement.offsets) {
      if (a.v >= b.v) continue;
      auto la = life[a.v];
      auto lb = life[b.v];
      la.second = std::max(la.second, la.first);
      lb.second = std::max(lb.second, lb.first);
      if (la.first <= lb.second && lb.first <= la.second) {
        EXPECT_TRUE(oa + bytes[a.v] <= ob || ob + bytes[b.v] <= oa) << a.v << " and " << b.v;
      }
    }
  }
}

TEST(PlannerPlanTest, RepeatedExplicitAndAutomaticNodesRetainTheirSelectionContracts) {
  auto implementations = Everything();
  auto competitor = Any(ir::Fused(FusedKind::kRmsNormMul));
  competitor.priority = 100;
  competitor.fusion_needs_measurement = true;
  implementations.push_back(Fake("t.unmeasured_norm", competitor));
  const auto registry = Registry(std::move(implementations));
  for (const bool direct_first : {false, true}) {
    SCOPED_TRACE(direct_first);
    ir::Builder b;
    const auto x = b.Input(F32({64, 3}));
    const auto w = b.Weight(F32({64}), W(0));
    const auto direct = [&] {
      return b.Fused(FusedKind::kRmsNormMul, std::array{x, w}, ir::NormParams{.eps = 1e-6F})[0];
    };
    const auto automatic = [&] { return b.Mul(b.RmsNorm(x, 1e-6F), w); };
    const auto first = direct_first ? direct() : automatic();
    const auto second = direct_first ? automatic() : direct();
    b.Output(b.Add(b.Scale(first, 2.0F), b.Scale(second, 3.0F)));
    const auto plan = PlanOf(Finish(b), registry);
    const auto names = Names(plan, registry);
    EXPECT_EQ(std::ranges::count(names, "t.rms_norm_mul"), 1);
    EXPECT_EQ(std::ranges::count(names, "t.unmeasured_norm"), 1);
    ExpectDisjoint(plan);
  }
}

// Invariant inputs (PlanOptions::invariant): the steps that read only them
// and weights are the plan's prologue; what the rest reads from it stays
// in place the whole step, sharing its bytes with nothing.
TEST(PlannerPlanTest, InvariantInputsMakeAPrologueWhoseResultsStay) {
  const auto graph = [] {
    ir::Builder b;
    const TensorId fixed = b.Input(F32({64, 8}));
    const TensorId varying = b.Input(F32({64, 8}));
    const TensorId w = b.Weight(F32({64}), W(0));
    // The prologue: a scale of the invariant input, then its product with a
    // weight; a scale of it the step reads twice.
    const TensorId prepared = b.Mul(b.Scale(fixed, 2.0F), w);
    // The rest: what varies, a long chain the prepared value must survive.
    TensorId x = b.Add(b.Scale(varying, 3.0F), prepared);
    for (int i = 0; i < 6; ++i) x = b.Scale(b.Add(x, x), 0.5F);
    b.Output(b.Add(x, prepared));
    return Finish(b);
  };
  const ex::Registry r = Registry(Everything());
  const ir::Graph g = graph();
  const TensorId fixed = g.inputs()[0];
  const StepPlan plain = PlanOf(graph(), r);
  EXPECT_TRUE(plain.prologue.empty());
  const StepPlan p = PlanOf(graph(), r, {}, {.invariant = {fixed}});
  EXPECT_EQ(p.invariant, std::vector<TensorId>{fixed});
  ASSERT_EQ(p.prologue.size(), 2U);  // the scale and the product
  EXPECT_EQ(p.prologue, (std::vector<std::uint32_t>{0, 1}));
  ExpectDisjoint(p);
  // The product the rest reads shares its bytes with no other tensor.
  const ir::Node& made = p.graph.node(p.steps[1].nodes.front());
  const TensorId kept = made.out[0];
  std::uint64_t at = 0;
  for (const auto& [t, offset] : p.placement.offsets)
    if (t == kept) at = offset;
  const std::uint64_t bytes = (RootBytes(p.graph.tensor(kept)).value() + 255) / 256 * 256;
  for (const auto& [t, offset] : p.placement.offsets) {
    if (t == kept) continue;
    const std::uint64_t other = (RootBytes(p.graph.tensor(t)).value() + 255) / 256 * 256;
    EXPECT_TRUE(at + bytes <= offset || offset + other <= at) << t.v;
  }
  // The other input declared instead: its own scale alone.
  const StepPlan other = PlanOf(graph(), r, {}, {.invariant = {g.inputs()[1]}});
  EXPECT_EQ(other.prologue.size(), 1U);
  ExpectDisjoint(other);
  // Both: every step.
  const StepPlan both = PlanOf(graph(), r, {}, {.invariant = {fixed, g.inputs()[1]}});
  EXPECT_EQ(both.prologue.size(), both.steps.size());
}

// Never the prologue's: what reads a state, a store, and a collective
// reading an invariant input, which is then copied every run (not kept in
// StepPlan::invariant: an implementation may reduce in place). A store
// only reads its rows (L7): an invariant input it stores stays kept, and
// what else reads it is the prologue's, the store itself never.
TEST(PlannerPlanTest, AStateReadAStoreOrACollectiveIsNoPrologue) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.all_reduce", Any(ir::Primitive(Op::kAllReduce))));
  const ex::Registry r = Registry(std::move(implementations));
  {  // A state read beside the invariant input: only the scale is fixed.
    const auto graph = [] {
      ir::Builder b;
      const TensorId x = b.Input(F32({64, 8}));
      const TensorId state = b.State(F32({64, 8}), ir::StateRef{});
      const TensorId fixed = b.Scale(x, 2.0F);
      b.Output(b.Add(b.Mul(fixed, state), b.Scale(state, 3.0F)));
      return Finish(b);
    };
    const TensorId in = graph().inputs()[0];
    const StepPlan p = PlanOf(graph(), r, {}, {.invariant = {in}});
    EXPECT_EQ(p.prologue.size(), 1U);
    EXPECT_EQ(p.invariant, std::vector<TensorId>{in});
    ExpectDisjoint(p);
  }
  const auto stored = [](bool collective) {
    ir::Builder b;
    const TensorId x = b.Input(F32({128, 3}));
    const TensorId cache = b.State(F32({128, 8}), ir::StateRef{});
    const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({3})));
    if (collective) {
      b.Output(b.AllReduce(b.Scale(x, 2.0F), {}));
      b.Output(b.AllReduce(x, {}));
    } else {
      b.CacheStore(cache, x, idx);
      b.Output(b.Scale(x, 2.0F));
    }
    return Finish(b);
  };
  for (const bool collective : {false, true}) {
    SCOPED_TRACE(collective);
    const ir::Graph g = stored(collective);
    const TensorId x = g.inputs()[0];
    const StepPlan p = PlanOf(stored(collective), r, {}, {.invariant = {x}});
    if (collective) {
      // The input a collective reads may be reduced in place or is sent:
      // not kept, nothing is the prologue's, and it is copied every run.
      EXPECT_TRUE(p.prologue.empty());
      EXPECT_TRUE(p.invariant.empty());
    } else {
      // The store's rows stay kept and their scale is the prologue's; the
      // store, which writes the cache, is not.
      EXPECT_EQ(p.invariant, std::vector<TensorId>{x});
      ASSERT_EQ(p.prologue.size(), 1U);
      const auto& step = p.steps.at(p.prologue.front());
      EXPECT_EQ(p.graph.node(step.nodes.front()).key, ir::Primitive(Op::kScale));
    }
    ExpectDisjoint(p);
  }
}

TEST(PlannerPlanTest, NodesNothingReadsAreNotPlanned) {
  const auto graph = [](bool dead) {
    ir::Builder b;
    const TensorId x = b.Input(F32({64, 8}));
    const TensorId y = b.Input(F32({64, 8}));  // read only by the unread chain
    const TensorId w = b.Weight(F32({64}), W(0));
    const TensorId v = b.Weight(F32({64}), W(1));
    const TensorId kept = b.Mul(b.Scale(x, 2.0F), w);
    if (dead) {
      // Unread: a chain over the kept value, a weight and the other input,
      // and a view of it.
      const TensorId chain = b.Add(b.Mul(kept, v), b.Scale(y, 3.0F));
      (void)b.Reshape(b.Scale(chain, 0.5F), ir::ShapeOf({512}));
    }
    b.Output(b.Add(kept, x));
    return Finish(b);
  };
  const ex::Registry r = Registry(Everything());
  const StepPlan live = PlanOf(graph(false), r);
  const StepPlan pruned = PlanOf(graph(true), r);
  EXPECT_EQ(pruned.steps.size(), live.steps.size());
  // The leaves stay: the step's inputs and weights are its interface.
  EXPECT_EQ(pruned.graph.inputs().size(), 2U);
  std::size_t computed = 0, computed_live = 0;
  for (const auto& n : pruned.graph.nodes())
    computed += n.key.op != ir::Op::kInput && n.key.op != ir::Op::kWeight ? 1 : 0;
  for (const auto& n : live.graph.nodes())
    computed_live += n.key.op != ir::Op::kInput && n.key.op != ir::Op::kWeight ? 1 : 0;
  EXPECT_EQ(computed, computed_live);
  ExpectDisjoint(pruned);
}

TEST(PlannerPlanTest, ARepeatedNodeRunsOnce) {
  const auto graph = [](bool repeat, bool other) {
    ir::Builder b;
    const TensorId x = b.Input(F32({64, 8}));
    const TensorId y = b.Input(F32({64, 8}));
    const TensorId first = b.Concat(x, y, 1);
    // Again over the same sources, or over others.
    const TensorId again = repeat ? b.Concat(x, other ? x : y, 1) : first;
    b.Output(b.Add(b.Scale(first, 2.0F), b.Scale(again, 3.0F)));
    return Finish(b);
  };
  auto implementations = Everything();
  implementations.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  const ex::Registry r = Registry(std::move(implementations));
  const StepPlan once = PlanOf(graph(false, false), r);
  const StepPlan joined = PlanOf(graph(true, false), r);
  EXPECT_EQ(joined.steps.size(), once.steps.size());
  ExpectDisjoint(joined);
  const StepPlan distinct = PlanOf(graph(true, true), r);
  EXPECT_EQ(distinct.steps.size(), once.steps.size() + 1);
}

// Never joined: the step's outputs and kept tensors, stores, and reads of
// a root a store or a fused node's aliased output writes in place (the
// same read before and after a write sees different values).
TEST(PlannerPlanTest, NoRepeatJoinsAWriteInPlaceOrWhatTheStepReturns) {
  const ex::Registry r = Registry(Everything());
  const auto scales = [](const StepPlan& p) {
    return std::ranges::count(p.graph.nodes(), ir::Primitive(Op::kScale), &ir::Node::key);
  };
  const auto stores = [](const StepPlan& p) {
    return std::ranges::count(p.graph.nodes(), ir::Primitive(Op::kCacheStore), &ir::Node::key);
  };
  {  // Two outputs.
    ir::Builder b;
    const TensorId x = b.Input(F32({64, 8}));
    b.Output(b.Scale(x, 2.0F));
    b.Output(b.Scale(x, 2.0F));
    EXPECT_EQ(scales(PlanOf(Finish(b), r)), 2);
  }
  {  // One kept.
    ir::Builder b;
    const TensorId x = b.Input(F32({64, 8}));
    b.Keep(b.Scale(x, 2.0F));
    b.Output(b.Add(b.Scale(x, 2.0F), x));
    EXPECT_EQ(scales(PlanOf(Finish(b), r)), 2);
  }
  const auto stored = [](bool fused) {
    ir::Builder b;
    const TensorId cache = b.State(F32({128, 8}), ir::StateRef{});
    const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({3})));
    const TensorId before = b.Scale(cache, 2.0F);
    if (fused) {
      const TensorId x = b.Input(F32({64, 2, 3}));
      const TensorId pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
      const ir::RopeParams rope{.mode = ir::RopeMode::kNeox, .dims = 64, .base = 10000.0F};
      (void)b.Fused(FusedKind::kRopeStore, std::array{x, pos, cache, idx, TensorId{}}, rope);
    } else {
      // The same store twice: each a write, neither the other's repeat.
      const TensorId rows = b.Input(F32({128, 3}));
      b.CacheStore(cache, rows, idx);
      b.CacheStore(cache, rows, idx);
    }
    b.Output(b.Add(before, b.Scale(cache, 2.0F)));
    return Finish(b);
  };
  const StepPlan store = PlanOf(stored(false), r);
  EXPECT_EQ(scales(store), 2);
  EXPECT_EQ(stores(store), 2);
  EXPECT_EQ(scales(PlanOf(stored(true), r)), 2);
}

TEST(PlannerPlacementTest, AChainReusesBytesAndInputsLiveFromTheStart) {
  ir::Builder b;
  const TensorId x = b.Input(F32({64}));  // 256 bytes
  b.Output(b.Scale(b.Scale(b.Scale(x, 2.0f), 2.0f), 2.0f));
  const StepPlan p = PlanOf(Finish(b), Registry());
  EXPECT_EQ(p.placement.offsets.size(), 4U);
  EXPECT_EQ(p.placement.extent, 512U);  // two of them at a time
  EXPECT_EQ(p.placement.offsets[0], std::make_pair(p.tensors[x.v], std::uint64_t{0}));
  ExpectDisjoint(p);
  // Without staging the input, only the activations are placed.
  const StepPlan bare = PlanOf(
      [] {
        ir::Builder c;
        c.Output(c.Scale(c.Scale(c.Scale(c.Input(F32({64})), 2.0f), 2.0f), 2.0f));
        return Finish(c);
      }(),
      Registry(), {}, {.staged = std::vector<TensorId>{}});
  EXPECT_EQ(bare.placement.offsets.size(), 3U);
  EXPECT_EQ(bare.placement.extent, 512U);
}

// The scan PlaceActivations' fit was until F16: every placed interval in
// offset order, past each whose steps meet, until one starts beyond the
// candidate's end.
Fit ScanFit(std::span<const Interval> intervals) {
  struct Span {
    std::uint64_t offset, end;
    std::int64_t first, last;
  };
  std::vector<Span> placed;
  Fit fit;
  for (const Interval& v : intervals) {
    std::uint64_t offset = 0;
    for (const Span& b : placed) {
      if (b.offset >= offset + v.bytes) break;
      if (b.first <= v.last && v.first <= b.last) offset = std::max(offset, b.end);
    }
    fit.offsets.push_back(offset);
    fit.extent = std::max(fit.extent, offset + v.bytes);
    const Span span{offset, offset + v.bytes, v.first, v.last};
    placed.insert(std::ranges::lower_bound(placed, span.offset, {}, &Span::offset), span);
  }
  return fit;
}

TEST(PlannerPlacementTest, TheIndexedFitPlacesEveryIntervalWhereTheScanDid) {
  // Lifetimes as plans have them: mostly a step or a few, some to the end,
  // staged inputs from -1, long regions rare (the index by first step) or
  // common (the scan), some at the index's 32-step boundary, sizes largest
  // first with ties (alignment multiples), zero-byte roots; and the scan's
  // other cases (an interval ending before it begins, lifetimes far longer
  // than the intervals are many).
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  const auto next = [&](std::uint64_t bound) {
    state ^= state << 13U;
    state ^= state >> 7U;
    state ^= state << 17U;
    return bound == 0 ? 0 : state % bound;
  };
  for (int round = 0; round < 400; ++round) {
    SCOPED_TRACE(round);
    const std::size_t count = 1 + next(round < 300 ? 300 : 2000);
    const std::int64_t end = static_cast<std::int64_t>(1 + next(round % 7 == 6 ? 100000 : 900));
    // Long lifetimes rare (the index's plans) or common (the scan's).
    const std::uint64_t long_odds = round % 3 == 0 ? 4 : round % 3 == 1 ? 40 : 1000;
    std::vector<Interval> intervals;
    for (std::size_t i = 0; i < count; ++i) {
      std::int64_t first = static_cast<std::int64_t>(next(static_cast<std::uint64_t>(end)));
      if (next(long_odds) == 0) first = -1;
      std::int64_t last = first + static_cast<std::int64_t>(next(next(long_odds) == 0 ? 400 : 4));
      if (next(long_odds * 2) == 0) last = end;
      if (next(8) == 0) last = first + 32 + static_cast<std::int64_t>(next(2));  // the boundary
      last = std::min(last, end);
      if (round % 50 == 49 && next(30) == 0) std::swap(first, last);
      intervals.push_back({.first = first, .last = last, .bytes = 256 * next(64)});
    }
    std::ranges::stable_sort(intervals, std::ranges::greater{}, &Interval::bytes);
    const auto fit = FitIntervals(intervals);
    ASSERT_TRUE(fit) << fit.error();
    const Fit scan = ScanFit(intervals);
    ASSERT_EQ(fit->offsets, scan.offsets);
    ASSERT_EQ(fit->extent, scan.extent);
  }
  EXPECT_TRUE(FitIntervals({})->offsets.empty());
  const std::array overflow{Interval{.first = 0, .last = 0, .bytes = UINT64_MAX},
                            Interval{.first = 0, .last = 0, .bytes = 256}};
  EXPECT_FALSE(FitIntervals(overflow));
  // A lifetime over the whole int64 range (the sanitizer tier's check).
  const std::array wide{Interval{.first = INT64_MIN, .last = INT64_MAX, .bytes = 256},
                        Interval{.first = 0, .last = 0, .bytes = 256}};
  const auto wide_fit = FitIntervals(wide);
  ASSERT_TRUE(wide_fit) << wide_fit.error();
  EXPECT_EQ(wide_fit->offsets, ScanFit(wide).offsets);
}

TEST(PlannerPlacementTest, StepsNeverShareLiveBytes) {
  const ex::Registry r = Registry();
  for (const std::uint64_t rows : {1U, 4U, 32U}) {
    ExpectDisjoint(PlanOf(LayerGraph(rows), r));
  }
}

TEST(PlannerPlacementTest, APreparedInputKeepsItsSourceLive) {
  // x (512 bytes, the largest, placed first at 0) is read by the
  // preparation alone, but lives as long as the products of its prepared
  // form: none of them (256 bytes each, then summed) takes its bytes,
  // which they could if it died with the preparation.
  ir::Builder b;
  const TensorId x = b.Input(F32({64, 2}));
  TensorId sum{};
  for (std::uint16_t i = 0; i < 3; ++i) {
    const TensorId p = b.MatMul(b.Weight(Q8(64, 32), W(static_cast<std::uint16_t>(i))), x);
    sum = sum.valid() ? b.Add(sum, p) : p;
  }
  b.Output(sum);
  const StepPlan p = PlanOf(Finish(b), Registry());
  ASSERT_EQ(Patterns(p), std::vector<std::string_view>{"prepared_inputs"});
  std::map<std::uint32_t, std::uint64_t> offset;
  for (const auto& [t, o] : p.placement.offsets) offset[t.v] = o;
  EXPECT_EQ(offset.at(p.tensors[x.v].v), 0U);
  for (std::size_t s = 1; s <= 3; ++s) {  // the products
    const TensorId out = p.graph.node(p.steps[s].nodes[0]).out[0];
    EXPECT_GE(offset.at(out.v), 512U) << s;
  }
  ExpectDisjoint(p);
}

// ------------------------------------------------------------ lanes

TEST(PlannerLanesTest, TaggedOwnersRunOnTheirLanes) {
  ir::Builder b;
  const TensorId src = b.Input(F32({16, 2}));
  const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({2})));
  b.Output(b.Scale(src, 2.0f));  // node 2: untagged
  std::vector<ir::NodeId> stores;
  for (std::uint8_t o = 0; o < 2; ++o) {
    b.SetOwner(o);
    const TensorId cache = b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 8})),
                                   {.stage = 0, .tensor = 0, .layer = 0, .segment = o});
    stores.push_back(ir::NodeId{static_cast<std::uint32_t>(b.node_count())});
    b.CacheStore(cache, src, idx);
  }
  b.SetJoined();
  ir::Graph g = Finish(b);
  ASSERT_EQ(g.node(stores[0]).key, ir::Primitive(Op::kCacheStore));
  const ex::Registry r = Registry();
  PlanOptions options;
  options.lanes = {{stores[0], {.lane = 1, .region = 1}}, {stores[1], {.lane = 2, .region = 1}}};
  const StepPlan p = PlanOf(std::move(g), r, {}, options);
  // The batch splits across the lanes; each store runs alone on its lane,
  // inside one region.
  EXPECT_EQ(StepSizes(p), (std::vector<std::size_t>{1, 1, 1}));
  EXPECT_EQ(Names(p, r), (std::vector<std::string>{"t.scale", "t.set_rows", "t.set_rows"}));
  EXPECT_EQ(p.steps[0].lane, 0);
  EXPECT_EQ(p.steps[1].lane, 1);
  EXPECT_EQ(p.steps[2].lane, 2);
  EXPECT_EQ(p.regions, (std::vector<Region>{{.first = 1, .last = 2}}));
  // An implementation that stays on the stream keeps lane 0.
  options.on_stream = [](std::string_view name) { return name == "t.set_rows"; };
  ir::Builder c;
  const TensorId s2 = c.Input(F32({16, 2}));
  const TensorId i2 = c.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({2})));
  c.Output(c.Scale(s2, 2.0f));
  for (std::uint8_t o = 0; o < 2; ++o) {
    c.SetOwner(o);
    c.CacheStore(c.State(ir::Dense(Encoding::kF16, ir::ShapeOf({16, 8})),
                         {.stage = 0, .tensor = 0, .layer = 0, .segment = o}),
                 s2, i2);
  }
  const StepPlan q = PlanOf(Finish(c), r, {}, options);
  EXPECT_EQ(q.steps[1].lane, 0);
  EXPECT_EQ(q.steps[2].lane, 0);
}

// ------------------------------------------------------------ plan keys

TEST(PlannerKeyTest, KeysFollowWhatDecidesAPlan) {
  base::Sha256Digest spec{};
  spec[0] = 1;
  StepShape shape{
      .phase = Phase::kDecode,
      .segments = {{.slot = 0, .rows = 1, .past = 10, .read_cells = 256, .outputs = 1}}};
  const Policy policy{};
  const PlanKey key = KeyOf(spec, shape, policy);
  EXPECT_EQ(key, KeyOf(spec, shape, policy));
  EXPECT_EQ(key.patterns, PatternsDigest(policy));
  EXPECT_EQ(key.policy, Digest(policy));
  // A segment's past is the step's data, not its plan.
  StepShape later = shape;
  later.segments[0].past = 200;
  EXPECT_EQ(KeyOf(spec, later, policy), key);
  // Everything else that decides the plan does change it.
  base::Sha256Digest other = spec;
  other[0] = 2;
  EXPECT_NE(KeyOf(other, shape, policy), key);
  StepShape rows = shape;
  rows.segments[0].rows = 2;
  EXPECT_NE(KeyOf(spec, rows, policy), key);
  StepShape reads = shape;
  reads.segments[0].read_cells = 512;
  EXPECT_NE(KeyOf(spec, reads, policy), key);
  StepShape verify = shape;
  verify.phase = Phase::kVerify;
  verify.row_invariant = true;
  EXPECT_NE(KeyOf(spec, verify, policy), key);
  EXPECT_NE(KeyOf(spec, shape, Disabling({"rms_norm_mul"})), key);
  EXPECT_NE(KeyOf(spec, shape, policy, base::Sha256Digest{1}), key);
}

TEST(PlannerSelectionTest, RootAlignmentFactsOwnAnExactRootIdentitySeal) {
  const auto external = [](bool reverse) {
    ir::Builder b;
    const auto f = ir::Dense(Encoding::kF32, ir::ShapeOf({16}));
    ir::TensorId a, z;
    if (reverse) {
      z = b.State(f, {.tensor = 1});
      a = b.State(f, {.tensor = 0});
    } else {
      a = b.State(f, {.tensor = 0});
      z = b.State(f, {.tensor = 1});
    }
    b.Output(b.Add(a, z));
    return std::move(b).Finish();
  };
  auto original = external(false);
  auto reversed = external(true);
  ASSERT_TRUE(original);
  ASSERT_TRUE(reversed);
  ASSERT_EQ(original->Digest(), reversed->Digest());
  const std::array facts{RootAlignmentFact{.root = {0}, .alignment = 256},
                         RootAlignmentFact{.root = {1}, .alignment = 4}};
  auto aligned = GraphRootAlignments(*original, facts);
  ASSERT_TRUE(aligned);
  EXPECT_EQ(aligned(*original, {0}), 256);
  EXPECT_EQ(aligned(*original, {1}), 4);
  EXPECT_EQ(aligned(*reversed, {0}), 0);
  EXPECT_EQ(aligned(*reversed, {1}), 0);
  auto clone_result = original->Clone();
  ASSERT_TRUE(clone_result);
  auto clone = std::move(*clone_result);
  EXPECT_EQ(aligned(clone, {0}), 256);
  clone = std::move(*reversed);  // same Graph address, different root meanings
  EXPECT_EQ(aligned(clone, {0}), 0);
  EXPECT_EQ(aligned(*original, original->outputs()[0]), 0);  // no arena guarantee
  EXPECT_EQ(aligned(*original, {999}), 0);
  for (const auto& bad : std::vector<std::vector<RootAlignmentFact>>{
           {{{0}, 0}}, {{{0}, 3}}, {{{999}, 16}}, {{{0}, 16}, {{0}, 16}}})
    EXPECT_FALSE(GraphRootAlignments(*original, bad));

  ir::Builder views;
  const auto root = views.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({32})));
  const auto view = views.View(root, ir::ShapeOf({16}), {4, 64, 64, 64}, 4);
  views.Output(view);
  auto graph = std::move(views).Finish();
  ASSERT_TRUE(graph);
  EXPECT_FALSE(GraphRootAlignments(*graph, std::array{RootAlignmentFact{view, 256}}));
  auto owner = GraphRootAlignments(*graph, std::array{RootAlignmentFact{root, 256}});
  auto moved = std::move(*graph);
  EXPECT_EQ(owner(moved, root), 256);
  EXPECT_EQ(owner(moved, view), 0);
}

// A graph's identity is its own: a clone or another build has another, a
// move carries it (the moved-from graph has none), and the alignment
// cache keys on it, so a graph built where a freed one was (equal counts,
// often the same node storage) is authenticated afresh, never served the
// freed graph's facts.
TEST(PlannerSelectionTest, RootAlignmentCacheKeysOnGraphIdentity) {
  const auto build = [](bool reverse) {
    ir::Builder b;
    const ir::StateRef first{.tensor = 0}, second{.tensor = 1};
    const auto f = ir::Dense(Encoding::kF32, ir::ShapeOf({16}));
    const auto a = b.State(f, reverse ? second : first);
    const auto z = b.State(f, reverse ? first : second);
    b.Output(b.Add(a, z));
    return std::move(b).Finish();
  };
  auto first = build(false);
  ASSERT_TRUE(first);
  const std::uint64_t identity = first->identity();
  EXPECT_NE(identity, 0U);
  auto clone_result = first->Clone();
  ASSERT_TRUE(clone_result);
  auto clone = std::move(*clone_result);
  EXPECT_NE(clone.identity(), 0U);
  EXPECT_NE(clone.identity(), identity);
  ir::Graph moved = std::move(*first);
  EXPECT_EQ(moved.identity(), identity);
  EXPECT_EQ(first->identity(), 0U);  // NOLINT(bugprone-use-after-move): its identity is gone
  const auto aligned =
      GraphRootAlignments(moved, std::array{RootAlignmentFact{.root = {0}, .alignment = 256}});
  ASSERT_TRUE(aligned);
  for (int attempt = 0; attempt < 8; ++attempt) {
    auto held_clone = clone.Clone();
    ASSERT_TRUE(held_clone);
    std::optional<ir::Graph> held(std::move(*held_clone));
    EXPECT_EQ(aligned(*held, {0}), 256U);
    const ir::Node* storage = held->nodes().data();
    held.reset();
    auto other = build(true);  // the same counts, its roots' meanings swapped
    ASSERT_TRUE(other);
    EXPECT_NE(other->identity(), identity);
    SCOPED_TRACE(other->nodes().data() == storage ? "reused storage" : "new storage");
    EXPECT_EQ(aligned(*other, {0}), 0U);
  }
  EXPECT_EQ(aligned(moved, {0}), 256U);
  EXPECT_EQ(aligned(*first, {0}), 0U);
  EXPECT_FALSE(GraphRootAlignments(*first, std::array{RootAlignmentFact{{0}, 256}}));
}

TEST(PlannerSelectionTest, RootAlignmentQueriesDoNotLendFactsToHypotheticalDescriptors) {
  ir::Builder b;
  const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({16})));
  const auto y = b.Unary(x, ir::UnaryFn::kRelu);
  b.Output(y);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph);
  auto cap = Any(ir::Primitive(Op::kUnary));
  cap.accepts = [](const ex::CapabilityQuery& q) {
    return q.operands[0].memory && q.operands[0].memory->root_alignment >= 16;
  };
  auto registry = ex::Registry::Create({Fake("aligned", cap)});
  ASSERT_TRUE(registry);
  const DeviceFacts device;
  const Policy policy;
  const SelectionView view(*registry, device, policy, false, false, {},
                           GraphRootAlignments(*graph, std::array{RootAlignmentFact{x, 256}}));
  const auto& node = graph->node(graph->producer(y));
  EXPECT_EQ(view.Candidates(*graph, node).size(), 1);
  const std::array sources{&graph->tensor(x)}, outputs{&graph->tensor(y)};
  EXPECT_TRUE(view.Candidates(node.key, sources, outputs, node.params).empty());

  ir::Builder inserted;
  const auto before = inserted.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({16})));
  const auto original_input = inserted.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({16})));
  inserted.Keep(before);
  const auto later = inserted.Unary(original_input, ir::UnaryFn::kRelu);
  inserted.Output(later);
  auto changed = std::move(inserted).Finish();
  ASSERT_TRUE(changed);
  EXPECT_TRUE(view.Candidates(*changed, changed->node(changed->producer(later))).empty());
}

TEST(PlannerSelectionTest, RootAlignmentFactsFailClosedAcrossPatternAndExpansionGraphs) {
  ir::Builder b;
  const auto x = b.Input(F32({16, 2}));
  const auto weight = b.Input(F32({16}));
  const auto y = b.Mul(b.RmsNorm(x, 1e-5F), weight);
  b.Output(y);
  auto graph = Finish(b);
  const auto facts = GraphRootAlignments(graph, std::array{RootAlignmentFact{x, 256}});
  const auto registry = Registry();
  const Policy policy;
  const SelectionView selection(registry, kDevice, policy, false, false, {}, facts);
  auto rewritten = ApplyPatterns(graph, selection, nullptr);
  ASSERT_TRUE(rewritten);
  ASSERT_EQ(rewritten->applied.size(), 1U);
  EXPECT_EQ(facts(rewritten->graph, rewritten->tensors.at(x.v)), 0U);
  const auto rewritten_x = rewritten->tensors.at(x.v);
  const auto rewritten_facts =
      GraphRootAlignments(rewritten->graph, std::array{RootAlignmentFact{rewritten_x, 256}});
  auto expanded = ir::ExpandWithMap(rewritten->graph, true);
  ASSERT_TRUE(expanded);
  EXPECT_EQ(rewritten_facts(expanded->graph, expanded->map.at(rewritten_x.v)), 0U);
  EXPECT_EQ(facts(CloneOf(graph), x), 256U);
}

TEST(PlannerSelectionTest, RootFactsForwardOnlyThroughAuthenticatedLeafMaps) {
  const auto make = [](bool reverse, bool extra) {
    ir::Builder b;
    TensorId a, z;
    if (reverse) {
      z = b.State(F32({16}), {.tensor = 1});
      a = b.State(F32({16}), {.tensor = 0});
    } else {
      a = b.State(F32({16}), {.tensor = 0});
      z = b.State(F32({16}), {.tensor = 1});
    }
    const auto sum = b.Add(a, z);
    b.Output(extra ? b.Unary(sum, ir::UnaryFn::kRelu) : sum);
    return Finish(b);
  };
  const auto original = make(false, false), changed = make(true, true);
  const auto facts = GraphRootAlignments(
      original, std::array{RootAlignmentFact{{0}, 256}, RootAlignmentFact{{1}, 4},
                           RootAlignmentFact{{2}, 256}});
  const std::array map{TensorId{1}, TensorId{0}, TensorId{2}};
  auto moved = ForwardRootAlignments(original, changed, map, facts);
  ASSERT_TRUE(moved);
  EXPECT_EQ(moved(changed, {0}), 4U);
  EXPECT_EQ(moved(changed, {1}), 256U);
  // The carried facts are sealed to `changed`'s identity, which a move keeps
  // and a clone does not (a planner pass's graph is never hashed for them).
  ir::Graph kept = CloneOf(changed);
  const auto kept_facts = ForwardRootAlignments(original, kept, map, facts);
  ir::Graph moved_on = std::move(kept);
  EXPECT_EQ(kept_facts(moved_on, {0}), 4U);
  EXPECT_EQ(kept_facts(CloneOf(moved_on), {0}), 0U);
  EXPECT_EQ(moved(changed, {2}), 0U);  // computed root cannot inherit old placement
  // An unchanged graph (an equal clone: another identity, the same digest
  // and roots) keeps its computed root's fact; a changed one does not.
  const std::array identity_map{TensorId{0}, TensorId{1}, TensorId{2}};
  const ir::Graph same = CloneOf(original);
  const auto unchanged = ForwardRootAlignments(original, same, identity_map, facts);
  ASSERT_TRUE(unchanged);
  EXPECT_EQ(unchanged(same, {2}), 256U);
  EXPECT_EQ(unchanged(same, {0}), 256U);
  const ir::Graph extended = make(false, true);
  const auto altered = ForwardRootAlignments(original, extended, identity_map, facts);
  ASSERT_TRUE(altered);
  EXPECT_EQ(altered(extended, {2}), 0U);
  EXPECT_EQ(altered(extended, {0}), 256U);  // the leaf itself is unchanged
  EXPECT_EQ(moved(changed, {3}), 0U);
  const std::array wrong{TensorId{0}, TensorId{1}, TensorId{2}};
  auto rejected = ForwardRootAlignments(original, changed, wrong, facts);
  EXPECT_EQ(rejected(changed, {0}), 0U);
  EXPECT_EQ(rejected(changed, {1}), 0U);
  const std::array duplicate{TensorId{1}, TensorId{1}, TensorId{2}};
  rejected = ForwardRootAlignments(original, changed, duplicate, facts);
  EXPECT_EQ(rejected(changed, {1}), 0U);
  EXPECT_FALSE(ForwardRootAlignments(original, changed, std::span(map).first(2), facts));
  EXPECT_EQ(moved(make(false, true), {0}), 0U);  // equal-shape root IDs differ again
}

TEST(PlannerSelectionTest, ActivationFactsFollowMappedStagingAndExcludeContainedRoots) {
  ir::Builder b;
  const auto x = b.Input(F32({16, 2}));
  const auto not_staged = b.Input(F32({16}));
  const auto n = b.RmsNorm(x, 1e-5F);
  const auto output = b.Mul(n, not_staged);
  b.Output(output);
  auto graph = Finish(b);
  const auto registry = Registry();
  const Policy policy;
  SelectionView view(registry, kDevice, policy, false, false, {}, {},
                     {.base = 65536, .offset = 256, .staged = std::vector{x}});
  EXPECT_EQ(view.Alignment(graph, x), 256U);
  EXPECT_EQ(view.Alignment(graph, not_staged), 0U);
  EXPECT_EQ(view.Alignment(graph, n), 256U);
  const auto view_tensor = graph.root(output);
  EXPECT_EQ(view.Alignment(graph, view_tensor), 256U);
  auto rewritten = ApplyPatterns(graph, view);
  ASSERT_TRUE(rewritten);
  ASSERT_EQ(rewritten->applied.size(), 1U);
  view.Forward(graph, rewritten->graph, rewritten->tensors);
  EXPECT_EQ(view.Alignment(rewritten->graph, rewritten->tensors[x.v]), 256U);
  EXPECT_EQ(view.Alignment(rewritten->graph, rewritten->tensors[not_staged.v]), 0U);
  auto expanded = ir::ExpandWithMap(rewritten->graph, true);
  ASSERT_TRUE(expanded);
  view.Forward(rewritten->graph, expanded->graph, expanded->map);
  EXPECT_EQ(view.Alignment(expanded->graph, expanded->map.at(rewritten->tensors[x.v].v)), 256U);
  for (const auto id : expanded->graph.outputs())
    EXPECT_EQ(view.Alignment(expanded->graph, expanded->graph.root(id)), 256U);
  SelectionView contained(registry, kDevice, policy, false, false, {}, {},
                          {.base = 65536,
                           .offset = 256,
                           .staged = std::vector{x},
                           .within = [n, output](const ir::Graph&, TensorId id) {
                             return id == output ? n : TensorId{};
                           }});
  EXPECT_EQ(contained.Alignment(graph, output), 0U);
  EXPECT_EQ(contained.Alignment(graph, n), 256U);
  SelectionView unknown(registry, kDevice, policy, false, false);
  EXPECT_EQ(unknown.Alignment(graph, x), 0U);
  EXPECT_EQ(unknown.Alignment(graph, output), 0U);
}

TEST(PlannerTest, AlignmentFactsSurviveFallbackAndAreAuditedAgainstFinalPlacement) {
  ir::Builder b;
  const auto x = b.Input(F32({16, 2}));
  const auto weight = b.Input(F32({16}));
  b.Output(b.Fused(FusedKind::kRmsNormMul, std::array{x, weight}, ir::NormParams{.eps = 1e-5F})[0]);
  auto graph = Finish(b);
  auto registry = Without({"t.rms_norm_mul"});
  auto plan = Plan(graph.Clone(), registry, kDevice, {}, {.activation_alignment = 65536});
  ASSERT_TRUE(plan) << plan.error().detail;
  EXPECT_EQ(plan->decomposed, std::vector<std::string>{"fused.rms_norm_mul"});
  EXPECT_FALSE(plan->root_alignments.empty());
  for (const auto& fact : plan->root_alignments) EXPECT_EQ(fact.alignment, 256U);
  auto unsupported = Plan(graph.Clone(), registry, kDevice, {}, {.activation_alignment = 3});
  ASSERT_FALSE(unsupported);
  EXPECT_EQ(unsupported.error().error, PlanError::kPlacement);
  // A caller cannot claim a stronger guarantee than its actual offsets.
  const auto too_strong = GraphRootAlignments(
      graph, std::array{RootAlignmentFact{x, 65536}, RootAlignmentFact{weight, 65536}});
  auto invalid = Plan(graph.Clone(), registry, kDevice, {}, {.root_alignment = too_strong});
  ASSERT_FALSE(invalid);
  EXPECT_EQ(invalid.error().error, PlanError::kPlacement);
}

TEST(PlannerTest, ExternalSaveInputsDoNotInheritTheArenaPromise) {
  ir::Builder b;
  const auto staged = b.Input(F32({16}));
  const auto saved = b.Input(F32({16}));
  b.Output(b.Add(staged, saved));
  auto graph = Finish(b);
  const auto registry = Registry();
  auto plan = Plan(graph.Clone(), registry, kDevice, {},
                   {.staged = std::vector{staged, saved},
                    .activation_alignment = 65536,
                    .alignment_staged = std::vector{staged}});
  ASSERT_TRUE(plan) << plan.error().detail;
  EXPECT_TRUE(std::ranges::any_of(plan->root_alignments, [&](const auto& fact) {
    return fact.root == plan->tensors[staged.v] && fact.alignment == 256;
  }));
  EXPECT_FALSE(std::ranges::any_of(plan->root_alignments, [&](const auto& fact) {
    return fact.root == plan->tensors[saved.v];
  }));
  EXPECT_TRUE(std::ranges::any_of(plan->placement.offsets, [&](const auto& place) {
    return place.first == plan->tensors[saved.v];  // legacy placement unchanged
  }));
  auto invalid = Plan(graph.Clone(), registry, kDevice, {},
                      {.staged = std::vector{staged},
                       .activation_alignment = 65536,
                       .alignment_staged = std::vector{saved}});
  ASSERT_FALSE(invalid);
  EXPECT_EQ(invalid.error().error, PlanError::kPlacement);
}

TEST(PlannerPlacementTest, PhysicalContractOmitsProofStorageAndRejectsUnfundedReads) {
  ir::Builder b;
  const auto x = b.Input(F32({64}));
  const auto proof = b.Fill(ir::ShapeOf({4096}), 0.0F);
  const auto y = b.Add(x, x);
  b.Output(y);
  auto graph = Finish(b);
  std::vector<Selected> steps;
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i)
    if (!LaunchesNothing(graph.nodes()[i].key)) steps.push_back({.nodes = {ir::NodeId{i}}});
  const std::array staged{x};
  auto logical = PlaceActivations(graph, steps, {}, staged);
  ASSERT_TRUE(logical);
  PhysicalStorage physical;
  physical.materialized.resize(graph.tensor_count(), true);
  physical.materialized[proof.v] = false;
  for (const auto& n : graph.nodes())
    physical.reads.emplace_back(n.sources().begin(), n.sources().end());
  auto real = PlaceActivations(graph, steps, {}, staged, 256, {}, {}, {}, &physical);
  ASSERT_TRUE(real) << real.error();
  EXPECT_LT(real->extent, logical->extent);
  EXPECT_FALSE(std::ranges::any_of(real->offsets, [&](const auto& p) { return p.first == proof; }));
  physical.reads[graph.producer(y).v].push_back(proof);
  auto invalid = PlaceActivations(graph, steps, {}, staged, 256, {}, {}, {}, &physical);
  ASSERT_FALSE(invalid);
  EXPECT_EQ(invalid.error(), "a physical read names an absent materialization");
}

TEST(PlannerPlacementTest, SkipIfDisjointAtMostAssignsDisjointOffsetsWhenWithinFloor) {
  ir::Builder b;
  const auto x = b.Input(F32({64, 4}));
  const auto y = b.Input(F32({32, 4}));
  const auto z = b.Add(x, b.Repeat(y, ir::ShapeOf({64, 4})));
  b.Output(z);
  const auto graph = Finish(b);

  std::vector<Selected> steps;
  for (std::uint32_t i = 0; i < graph.nodes().size(); ++i)
    if (!LaunchesNothing(graph.nodes()[i].key)) steps.push_back({.nodes = {ir::NodeId{i}}});
  const std::array staged{x, y};

  auto base = PlaceActivations(graph, steps, {}, staged);
  ASSERT_TRUE(base) << base.error();

  std::uint64_t disjoint_sum = 0;
  for (const auto& [tid, _] : base->offsets) {
    auto bytes = RootBytes(graph.tensor(tid));
    ASSERT_TRUE(bytes);
    disjoint_sum += (*bytes + 255) / 256 * 256;
  }
  EXPECT_GT(disjoint_sum, 0U);

  // When skip_if_disjoint_at_most >= disjoint_sum: fast-path disjoint placement
  auto fast = PlaceActivations(graph, steps, {}, staged, 256, {}, {}, {}, nullptr, disjoint_sum);
  ASSERT_TRUE(fast) << fast.error();
  EXPECT_EQ(fast->extent, disjoint_sum);
  std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
  for (const auto& [tid, off] : fast->offsets) {
    EXPECT_EQ(off % 256, 0U);
    auto bytes = RootBytes(graph.tensor(tid));
    ASSERT_TRUE(bytes);
    intervals.push_back({off, off + (*bytes + 255) / 256 * 256});
  }
  std::ranges::sort(intervals);
  for (std::size_t i = 1; i < intervals.size(); ++i) {
    EXPECT_GE(intervals[i].first, intervals[i - 1].second);
  }

  // When skip_if_disjoint_at_most < disjoint_sum: runs FitIntervals and matches base
  auto fitted =
      PlaceActivations(graph, steps, {}, staged, 256, {}, {}, {}, nullptr, disjoint_sum - 1);
  ASSERT_TRUE(fitted) << fitted.error();
  EXPECT_EQ(fitted->extent, base->extent);
  EXPECT_EQ(fitted->offsets, base->offsets);
}

TEST(PlannerPlacementTest, PostPlanFusionWindowsPreserveInputNonAliasing) {
  const auto offset_of = [](const Placement& p, ir::TensorId t) -> std::uint64_t {
    const auto it = std::ranges::find_if(p.offsets, [t](const auto& kv) { return kv.first == t; });
    EXPECT_NE(it, p.offsets.end());
    return it == p.offsets.end() ? ~std::uint64_t{0} : it->second;
  };
  const auto range_of = [&](const ir::Graph& g, const Placement& p,
                            ir::TensorId t) -> std::pair<std::uint64_t, std::uint64_t> {
    const std::uint64_t off = offset_of(p, t);
    const auto bytes = RootBytes(g.tensor(t));
    EXPECT_TRUE(bytes.has_value());
    return {off, off + (bytes ? *bytes : 0U)};
  };
  const auto disjoint = [](std::pair<std::uint64_t, std::uint64_t> a,
                           std::pair<std::uint64_t, std::uint64_t> b) {
    return a.second <= b.first || b.second <= a.first;
  };
  const auto f32_desc = [](std::initializer_list<std::uint64_t> dims) {
    ir::TensorDesc d{.role = ir::Role::kActivation, .format = F32(dims)};
    d.nb = ir::NaturalStrides(d.format);
    return d;
  };
  const auto place_all = [](const ir::Graph& g, std::span<const ir::TensorId> staged) {
    std::vector<Selected> steps;
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i) {
      if (!LaunchesNothing(g.nodes()[i].key)) steps.push_back({.nodes = {ir::NodeId{i}}});
    }
    return PlaceActivations(g, steps, {}, staged);
  };

  // 1. Add -> RmsNormMul -> Convert(F16): add inputs must not alias convert or norm-mul outputs.
  {
    ir::Builder b;
    const auto a = b.Input(F32({64, 4}));
    const auto c = b.Input(F32({64, 4}));
    const auto w = b.Weight(F32({64}), W(0));
    const auto add_out = b.Add(a, c);
    const std::array norm_srcs{add_out, w};
    const std::array norm_outs{f32_desc({64, 4})};
    const auto norm_mul =
        b.Emit(ir::Fused(FusedKind::kRmsNormMul), ir::ToBytes(ir::NormParams{.eps = 1e-5F}),
               norm_srcs, norm_outs)[0];
    const auto f16_out = b.Convert(norm_mul, Encoding::kF16);
    b.Output(f16_out);
    const auto g = Finish(b);
    const std::array staged{a, c};
    const auto p = place_all(g, staged);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, f16_out), range_of(g, *p, a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, f16_out), range_of(g, *p, c)));
    EXPECT_TRUE(disjoint(range_of(g, *p, f16_out), range_of(g, *p, add_out)));
    EXPECT_TRUE(disjoint(range_of(g, *p, norm_mul), range_of(g, *p, a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, norm_mul), range_of(g, *p, c)));
  }

  // 2. RmsNormMul -> Prepare(Q8_1): norm input must not alias q8 output.
  {
    ir::Builder b;
    const auto x = b.Input(F32({64, 4}));
    const auto w = b.Weight(F32({64}), W(0));
    const std::array norm_srcs{x, w};
    const std::array norm_outs{f32_desc({64, 4})};
    const auto norm_mul =
        b.Emit(ir::Fused(FusedKind::kRmsNormMul), ir::ToBytes(ir::NormParams{.eps = 1e-5F}),
               norm_srcs, norm_outs)[0];
    const auto q8 = b.Prepare(norm_mul, Encoding::kQ8_1, Layout::kGgmlBlocks);
    b.Output(q8);
    const auto g = Finish(b);
    const std::array staged{x};
    const auto p = place_all(g, staged);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, q8), range_of(g, *p, x)));
  }

  // 3. Cont -> RmsNormMul: cont source must not alias norm-mul output.
  {
    ir::Builder b;
    const auto src = b.Input(F32({64, 4}));
    const auto w = b.Weight(F32({64}), W(0));
    const auto cont = b.Cont(src);
    const std::array norm_srcs{cont, w};
    const std::array norm_outs{f32_desc({64, 4})};
    const auto norm_mul =
        b.Emit(ir::Fused(FusedKind::kRmsNormMul), ir::ToBytes(ir::NormParams{.eps = 1e-5F}),
               norm_srcs, norm_outs)[0];
    b.Output(norm_mul);
    const auto g = Finish(b);
    const std::array staged{src};
    const auto p = place_all(g, staged);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, norm_mul), range_of(g, *p, src)));
  }

  // 4. Add -> Unary(softplus) -> Mul: add inputs must not alias mul output.
  {
    ir::Builder b;
    const auto a = b.Input(F32({64, 4}));
    const auto c = b.Input(F32({64, 4}));
    const auto s = b.Input(F32({64, 4}));
    const auto added = b.Add(a, c);
    const auto sp = b.Unary(added, ir::UnaryFn::kSoftplus);
    const auto mul = b.Mul(sp, s);
    b.Output(mul);
    const auto g = Finish(b);
    const std::array staged{a, c, s};
    const auto p = place_all(g, staged);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, mul), range_of(g, *p, a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, mul), range_of(g, *p, c)));
  }

  // 5. MoeCombine -> Add: combine inputs must not alias add output.
  {
    ir::Builder b;
    const auto expert_out = b.Input(F32({64, 2, 4}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 4})));
    const auto weights = b.Input(F32({2, 4}));
    const auto shared = b.Input(F32({64, 4}));
    const auto res = b.Input(F32({64, 4}));
    const std::array comb_srcs{expert_out, ids, weights, shared};
    const std::array comb_outs{f32_desc({64, 4})};
    const auto comb = b.Emit(ir::Fused(FusedKind::kMoeCombine), {}, comb_srcs, comb_outs)[0];
    const auto added = b.Add(comb, res);
    b.Output(added);
    const auto g = Finish(b);
    const std::array staged{expert_out, ids, weights, shared, res};
    const auto p = place_all(g, staged);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, added), range_of(g, *p, expert_out)));
    EXPECT_TRUE(disjoint(range_of(g, *p, added), range_of(g, *p, weights)));
    EXPECT_TRUE(disjoint(range_of(g, *p, added), range_of(g, *p, shared)));
  }
}

TEST(PlannerPatternCoverageTest, SplitGatedResidualRequiresTanhAndPrivateIntermediates) {
  const auto registry =
      Registry({Fake("test.split", Any(ir::Fused(FusedKind::kGatedResidualSplit)))});
  for (unsigned mutation = 0; mutation != 4; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    const auto carry = b.Input(F32({8, 3}));
    const auto branch = b.Input(F32({8, 3}));
    const auto side = b.Repeat(b.Input(F32({8})), ir::ShapeOf({8, 3}));
    const auto gate = b.Unary(side, mutation == 1 ? ir::UnaryFn::kSigmoid : ir::UnaryFn::kTanh);
    const auto gated = b.Mul(branch, gate);
    b.Output(b.Add(carry, gated));
    if (mutation == 2) b.Output(gate);
    if (mutation == 3) b.Output(gated);
    const auto graph = Finish(b);
    CheckRegisteredRewrite("split_gated_residual", graph, registry, mutation == 0);
  }
}

TEST(PlannerPatternCoverageTest, FoldReadersReuseOnlyTheMatchingEncoding) {
  for (const bool prepared : {false, true}) {
    for (const bool available : {false, true}) {
      ir::Builder b;
      const auto x = b.Input(F32({512, 2}));
      const auto gate = b.Input(F32({512, 2}));
      const auto fold = b.Fused(
          FusedKind::kHcFold, std::array{x, gate},
          ir::HcFoldParams{
              .streams = 2, .prepared = prepared && available, .rounded = !prepared && available});
      const auto read = prepared ? b.Prepare(fold[0], Encoding::kMxfp8, Layout::kScaleAtoms)
                                 : b.Convert(fold[0], Encoding::kBF16);
      b.Output(read);
      auto graph = Finish(b);
      CheckRegisteredRewrite("hc_fold_inputs", graph, Registry(), available);
      if (available) CheckMatcherRewrites("hc_fold_inputs", graph, Registry());
    }
  }
}

TEST(PlannerPatternCoverageTest, Bf16RowsRequireOnlyPermittedConsumers) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.product", Any(ir::Primitive(Op::kMatMul))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    b.SetComponent(1);
    const auto x = b.Input(F32({256, 2}));
    const auto input = b.Prepare(x, Encoding::kMxfp8, Layout::kScaleAtoms);
    const auto w = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({256, 8})), W(0));
    const auto product = b.MatMul(w, input);
    const auto shaped = b.Reshape(product, ir::ShapeOf({4, 2, 2}));
    const auto rows = b.Input(F32({4, 2, 2}));
    const auto norm = b.Weight(F32({4}), W(1));
    const auto result = b.Fused(FusedKind::kNormGate, std::array{rows, norm, shaped},
                                ir::NormGateParams{.eps = 1e-6F})[0];
    b.Output(result);
    if (mutation == 1) b.Output(product);  // returning F32 is an observable rounding contract
    if (mutation == 2) b.Output(b.Add(product, b.Input(F32({8, 2}))));
    auto graph = Finish(b);
    CheckRegisteredRewrite("bf16_rows", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("bf16_rows", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, Bf16RowsAcceptsFusedGdnChunkWhenSupported) {
  for (const bool accept_bf16_chunk : {true, false}) {
    auto implementations = Everything();
    implementations.push_back(Fake("test.product", Any(ir::Primitive(Op::kMatMul))));
    auto chunk_cap = Any(ir::Fused(FusedKind::kGdnChunk));
    chunk_cap.accepts = accept_bf16_chunk
                            ? +[](const execution::CapabilityQuery&) { return true; }
                            : +[](const execution::CapabilityQuery& q) {
                                for (const auto& op : q.operands) {
                                  if (op.operand == 0 && op.encoding == Encoding::kBF16)
                                    return false;
                                }
                                return true;
                              };
    implementations.push_back(Fake("test.gdn_chunk", chunk_cap));
    const auto registry = Registry(std::move(implementations));

    ir::Builder b;
    b.SetComponent(1);
    constexpr std::uint64_t kCh = 8, kN = 4, kHv = 2, kD = 2;
    const auto x = b.Input(ir::Dense(Encoding::kBF16, ir::ShapeOf({16, kN})));
    const auto w = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({16, kCh})), W(0));
    const auto product = b.MatMul(w, x);
    const auto rows = b.Reshape(product, ir::ShapeOf({kCh, kN, 1}));
    const auto history = b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = 0});
    const auto cw = b.Weight(F32({4, kCh}), W(1));
    const auto gate = b.Input(F32({1, kHv, kN, 1}));
    const auto beta = b.Input(F32({1, kHv, kN, 1}));
    const auto state = b.State(F32({kD, kD, kHv, 1}), ir::StateRef{.tensor = 1});
    const auto ran = b.Fused(
        FusedKind::kGdnChunk, std::array{rows, history, cw, gate, beta, state},
        ir::GdnChunkParams{.conv = {.eps = 1e-6F, .scale = 0.5F, .qk_channels = 4, .head = kD}});
    b.Output(ran[0]);
    b.Output(ran[1]);
    auto graph = Finish(b);
    CheckRegisteredRewrite("bf16_rows", graph, registry, accept_bf16_chunk);
    if (accept_bf16_chunk) CheckMatcherRewrites("bf16_rows", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, TrellisProductsRequireContiguousInputAndAvailableConversion) {
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    auto implementations = Everything();
    implementations.push_back(Fake("test.product", Any(ir::Primitive(Op::kMatMul))));
    if (mutation != 2)
      implementations.push_back(Fake("test.convert", Any(ir::Primitive(Op::kConvert))));
    const auto registry = Registry(std::move(implementations));
    ir::Builder b;
    auto x = mutation == 1 ? b.Transpose(b.Input(F32({2, 256}))) : b.Input(F32({256, 2}));
    format::TensorFormat encoded{.encoding = Encoding::kExl3Trellis,
                                 .layout = Layout::kExl3Tiles,
                                 .shape = ir::ShapeOf({256, 32})};
    encoded.params.k_bits = 4;
    encoded.params.codebook = format::Codebook::kMcg;
    const auto w = b.Weight(encoded, W(0));
    b.Output(b.MatMul(w, x));
    auto graph = Finish(b);
    CheckRegisteredRewrite("trellis_products", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("trellis_products", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, BatchedTrellisConvertsPermutedInputWithoutF32Copy) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.product", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("test.convert", Any(ir::Primitive(Op::kConvert))));
  const auto registry = Registry(std::move(implementations));
  for (const bool observed : {false, true}) {
    ir::Builder b;
    const auto x = b.Cont(b.Permute(b.Input(F32({256, 4, 128})), {0, 2, 1, 3}));
    format::TensorFormat encoded{.encoding = Encoding::kExl3Trellis,
                                 .layout = Layout::kExl3Tiles,
                                 .shape = ir::ShapeOf({256, 128, 4})};
    encoded.params.k_bits = 8;
    encoded.params.codebook = format::Codebook::kMcg;
    b.Output(b.MatMul(b.Weight(encoded, W(0)), x));
    if (observed) b.Output(x);
    auto graph = Finish(b);
    CheckRegisteredRewrite("trellis_products", graph, registry, !observed);
    if (!observed) CheckMatcherRewrites("trellis_products", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, TrellisProductsGdnRowsF16HandlesConvHistoryOwnersAndRefusals) {
  auto f16_src0_cap = [](ir::OpKey op) {
    ex::Capability cap = Any(op);
    cap.accepts = [](const ex::CapabilityQuery& q) {
      return !q.operands.empty() &&
             (q.operands[0].encoding == Encoding::kF32 || q.operands[0].encoding == Encoding::kF16);
    };
    return cap;
  };
  auto implementations = Everything();
  implementations.push_back(Fake("test.product", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("test.convert", Any(ir::Primitive(Op::kConvert))));
  implementations.push_back(Fake("test.gdn_conv", f16_src0_cap(ir::Fused(FusedKind::kGdnConv))));
  implementations.push_back(Fake("test.gdn_hist", f16_src0_cap(ir::Fused(FusedKind::kGdnHistory))));
  implementations.push_back(
      Fake("test.gdn_owners_conv", f16_src0_cap(ir::Fused(FusedKind::kGdnOwnersConv))));
  implementations.push_back(
      Fake("test.gdn_owners_step", Any(ir::Fused(FusedKind::kGdnOwnersStep))));
  implementations.push_back(Fake("test.gdn_step", Any(ir::Fused(FusedKind::kGdnStep))));
  implementations.push_back(Fake("test.gdn", Any(ir::Primitive(Op::kGatedDeltaNet))));
  const auto registry = Registry(std::move(implementations));

  format::TensorFormat encoded{.encoding = Encoding::kExl3Trellis,
                               .layout = Layout::kExl3Tiles,
                               .shape = ir::ShapeOf({256, 3 * 128})};
  encoded.params.k_bits = 4;
  encoded.params.codebook = format::Codebook::kMcg;
  constexpr std::uint64_t kCh = 3 * 128;

  // 1. Single-owner kGdnConv + kGdnHistory ingest F16 directly without F16->F32 Convert.
  //    Also verifies KDA prefill (vector gate ne[0]==128, rows>=64) keeps F16 rows, whereas
  //    scalar GDN prefill (gate ne[0]==1, rows>=64) falls back to F32 for gdn_chunk.
  for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{64}}) {
    for (const bool scalar_gdn : {false, true}) {
      if (rows < 64 && scalar_gdn) continue;
      ir::Builder b;
      const auto x = b.Input(F32({256, rows}));
      const auto mm = b.MatMul(b.Weight(encoded, W(0)), x);
      const auto qkv = b.Reshape(mm, ir::ShapeOf({kCh, rows, 1}));
      const auto rs = b.Reshape(qkv, ir::ShapeOf({kCh, rows}));
      const auto hist = b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = 0});
      const auto cw = b.Weight(F32({4, kCh}), W(1));
      const auto conv = b.Fused(
          FusedKind::kGdnConv, std::array{rs, hist, cw},
          ir::GdnConvParams{.eps = 1e-6F, .scale = 0.5F, .qk_channels = 256, .head = 128})[0];
      const std::array<ir::TensorId, 2> hist_srcs{rs, hist};
      const auto next_h =
          b.Fused(FusedKind::kGdnHistory, std::span(hist_srcs).first(rows < 3 ? 2U : 1U),
                  ir::GdnHistoryParams{.taps = 3})[0];
      const auto q = b.View(conv, ir::ShapeOf({128, 1, rows, 1}), {4, 128 * 4, kCh * 4, 0}, 0);
      const auto k =
          b.View(conv, ir::ShapeOf({128, 1, rows, 1}), {4, 128 * 4, kCh * 4, 0}, 128 * 4);
      const auto v =
          b.View(conv, ir::ShapeOf({128, 1, rows, 1}), {4, 128 * 4, kCh * 4, 0}, 256 * 4);
      const auto g = b.Input(F32({scalar_gdn ? 1U : 128U, 1, rows, 1}));
      const auto beta = b.Input(F32({1, 1, rows, 1}));
      const auto st = b.State(F32({128, 128, 1, 1}), ir::StateRef{.tensor = 1});
      const auto gdn = b.GatedDeltaNet(q, k, v, g, beta, st);
      b.Output(gdn[0]);
      b.Output(next_h);
      const auto plan = PlanOf(Finish(b), registry);
      const bool expect_f16 = !(rows >= 64 && scalar_gdn);
      bool saw_conv = false;
      bool saw_hist = false;
      std::size_t converts = 0;
      for (const ir::Node& node : plan.graph.nodes()) {
        if (node.key == ir::Fused(FusedKind::kGdnConv)) {
          saw_conv = true;
          EXPECT_EQ(plan.graph.tensor(node.src[0]).format.encoding,
                    expect_f16 ? Encoding::kF16 : Encoding::kF32);
        } else if (node.key == ir::Fused(FusedKind::kGdnHistory)) {
          saw_hist = true;
          EXPECT_EQ(plan.graph.tensor(node.src[0]).format.encoding,
                    expect_f16 ? Encoding::kF16 : Encoding::kF32);
        } else if (node.key == ir::Primitive(Op::kConvert)) {
          ++converts;
          EXPECT_EQ(plan.graph.tensor(node.out[0]).format.encoding, Encoding::kF16);
          EXPECT_EQ(plan.graph.tensor(node.src[0]).ne(0), 256U);
        }
      }
      EXPECT_TRUE(saw_conv);
      EXPECT_TRUE(saw_hist);
      EXPECT_EQ(converts, 1U);
    }
  }

  // 2. External saved qkv (verify path) refuses kGdnRowsF16 and keeps F32 qkv.
  {
    ir::Builder b;
    const auto x = b.Input(F32({256, 4}));
    const auto mm = b.MatMul(b.Weight(encoded, W(0)), x);
    const auto qkv = b.Reshape(mm, ir::ShapeOf({kCh, 4, 1}));
    const auto rs = b.Reshape(qkv, ir::ShapeOf({kCh, 4}));
    const auto hist = b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = 0});
    const auto cw = b.Weight(F32({4, kCh}), W(1));
    const auto conv =
        b.Fused(FusedKind::kGdnConv, std::array{rs, hist, cw},
                ir::GdnConvParams{.eps = 1e-6F, .scale = 0.5F, .qk_channels = 256, .head = 128})[0];
    b.Output(conv);
    b.Output(b.Reshape(qkv, ir::ShapeOf({kCh, 4})));
    const auto plan = PlanOf(Finish(b), registry);
    for (const ir::Node& node : plan.graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kGdnConv)) {
        EXPECT_EQ(plan.graph.tensor(node.src[0]).format.encoding, Encoding::kF32);
      }
    }
  }

  // 3. Multi-owner round-0 trellis_products (kGdnRowsF16) + round-1 gdn_owners -> F16
  // GdnOwnersConv.
  {
    ir::Builder b;
    const auto x = b.Input(F32({256, 2}));
    const auto mm = b.MatMul(b.Weight(encoded, W(0)), x);
    const auto qkv = b.Reshape(mm, ir::ShapeOf({kCh, 2, 1}));
    const auto cw = b.Weight(F32({4, kCh}), W(1));
    const auto gate = b.Input(F32({128, 1, 2, 1}));
    const auto beta = b.Input(F32({1, 1, 2, 1}));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    std::array<ir::TensorId, 2> attns{};
    for (std::uint8_t o = 0; o < 2; ++o) {
      const auto v_rows = b.View(qkv, ir::ShapeOf({kCh, 1, 1}), {4, kCh * 4, kCh * 4, kCh * 4},
                                 std::uint64_t{o} * kCh * 4);
      const auto rs = b.Reshape(v_rows, ir::ShapeOf({kCh, 1}));
      const auto hist = b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = 0, .segment = o});
      const auto conv = b.Fused(
          FusedKind::kGdnConv, std::array{rs, hist, cw},
          ir::GdnConvParams{.eps = 1e-6F, .scale = 0.5F, .qk_channels = 256, .head = 128})[0];
      const auto next_h =
          b.Fused(FusedKind::kGdnHistory, std::array{rs, hist}, ir::GdnHistoryParams{.taps = 3})[0];
      b.CacheStore(hist, next_h, idx);
      const auto q = b.View(conv, ir::ShapeOf({128, 1, 1, 1}), {4, 128 * 4, kCh * 4, kCh * 4}, 0);
      const auto k =
          b.View(conv, ir::ShapeOf({128, 1, 1, 1}), {4, 128 * 4, kCh * 4, kCh * 4}, 128 * 4);
      const auto v =
          b.View(conv, ir::ShapeOf({128, 1, 1, 1}), {4, 128 * 4, kCh * 4, kCh * 4}, 256 * 4);
      const auto go = b.View(gate, ir::ShapeOf({128, 1, 1, 1}), {4, 128 * 4, 128 * 4, 256 * 4},
                             std::uint64_t{o} * 128 * 4);
      const auto bo = b.View(beta, ir::ShapeOf({1, 1, 1, 1}), {4, 4, 4, 8}, std::uint64_t{o} * 4);
      const auto st = b.State(F32({128 * 128, 1}), ir::StateRef{.tensor = 1, .segment = o});
      const auto step = b.Fused(FusedKind::kGdnStep, std::array{q, k, v, go, bo, st, idx},
                                ir::GdnStepParams{.write = true});
      attns[o] = step[0];
    }
    b.Output(b.Concat(attns[0], attns[1], 2));
    const auto plan = PlanOf(Finish(b), registry);
    bool saw_owners_conv = false;
    bool saw_owners_step = false;
    std::size_t converts = 0;
    for (const ir::Node& node : plan.graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kGdnOwnersConv)) {
        saw_owners_conv = true;
        EXPECT_EQ(plan.graph.tensor(node.src[0]).format.encoding, Encoding::kF16);
      } else if (node.key == ir::Fused(FusedKind::kGdnOwnersStep)) {
        saw_owners_step = true;
      } else if (node.key == ir::Primitive(Op::kConvert)) {
        ++converts;
        EXPECT_EQ(plan.graph.tensor(node.out[0]).format.encoding, Encoding::kF16);
        EXPECT_EQ(plan.graph.tensor(node.src[0]).ne(0), 256U);
      }
    }
    EXPECT_TRUE(saw_owners_conv);
    EXPECT_TRUE(saw_owners_step);
    EXPECT_EQ(converts, 1U);
  }
}

TEST(PlannerPatternCoverageTest, FloatProductAddPreservesExplicitArithmeticAndShape) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.fused_add", Any(ir::Fused(FusedKind::kMatMulAdd))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 4; ++mutation) {
    ir::Builder b;
    const auto x = b.Input(F32({8, 2}));
    const auto w = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({8, 4})), W(0));
    ir::ProductParams params;
    if (mutation == 1) params.accumulate = ir::Accumulate::kF32;
    const auto product = b.MatMul(w, x, params);
    const auto residual = b.Input(F32({4, mutation == 2 ? 1U : 2U}));
    b.Output(b.Add(product, residual));
    if (mutation == 3) b.Output(product);
    auto graph = Finish(b);
    CheckRegisteredRewrite("float_mul_mat_add", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("float_mul_mat_add", graph, registry);
  }
}

// XM4: a product of a private two-source GLU takes the GLU, and its sole
// same-shape add where an implementation takes the four-source form.
TEST(PlannerPatternCoverageTest, GluProductTakesItsPrivateGluAndResidual) {
  for (unsigned mutation = 0; mutation != 5; ++mutation) {
    auto implementations = Everything();
    implementations.push_back(Fake("test.glu_product", Any(ir::Fused(FusedKind::kGluMatMul))));
    const auto registry = Registry(std::move(implementations));
    ir::Builder b;
    const auto gate = b.Input(F32({8, 2}));
    const auto up = b.Input(F32({8, 2}));
    const auto glu = b.Glu(gate, up, ir::GluParams{.kind = ir::GluKind::kSwiGlu});
    const auto w = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({8, 4})), W(0));
    ir::ProductParams params;
    if (mutation == 2) params.accumulate = ir::Accumulate::kF32;
    const auto product = b.MatMul(w, glu, params);
    const auto residual = b.Input(F32({4, 2}));
    b.Output(mutation == 3 ? product : b.Add(residual, product));
    if (mutation == 1) b.Output(glu);      // the GLU read elsewhere stays
    if (mutation == 4) b.Output(product);  // the add's product read elsewhere: no add
    auto graph = Finish(b);
    CheckRegisteredRewrite("glu_product", graph, registry,
                           mutation == 0 || mutation == 3 || mutation == 4);
    if (mutation == 0) CheckMatcherRewrites("glu_product", graph, registry);
  }
}

// XM4: a product and the sole same-shape add reading it, in either order.
TEST(PlannerPatternCoverageTest, ProductAddTakesASoleSameShapeResidual) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.product_add", Any(ir::Fused(FusedKind::kMatMulAdd))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 6; ++mutation) {
    ir::Builder b;
    const auto x = b.Input(F32({8, 2}));
    const auto w = b.Weight(
        ir::Dense(mutation == 5 ? Encoding::kF16 : Encoding::kBF16, ir::ShapeOf({8, 4})), W(0));
    ir::ProductParams params;
    if (mutation == 1) params.accumulate = ir::Accumulate::kF32;
    const auto product = b.MatMul(w, x, params);
    const auto residual = b.Input(F32({4, mutation == 2 ? 1U : 2U}));
    // GGML's add broadcasts its second operand: the narrower residual goes second.
    b.Output(mutation == 2 || mutation == 4 ? b.Add(product, residual) : b.Add(residual, product));
    if (mutation == 3) b.Output(product);
    auto graph = Finish(b);
    CheckRegisteredRewrite("product_add", graph, registry, mutation == 0 || mutation == 4);
    if (mutation == 0) CheckMatcherRewrites("product_add", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, ProductBiasFusesBroadcastBiasAtMultiRow) {
  std::vector<ex::Implementation> implementations = Everything();
  implementations.push_back(Fake("test.product_bias", Any(ir::Fused(FusedKind::kMatMulAdd))));
  const auto registry = Registry(std::move(implementations));

  for (int mutation = 0; mutation <= 5; ++mutation) {
    ir::Builder b;
    const std::uint64_t rows = mutation == 1 ? 1 : 4;
    const TensorId w = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({64, 32})), W(0));
    const TensorId x = b.Input(F32({64, rows}));
    const TensorId bias = b.Input(mutation == 3 ? F32({1, rows}) : F32({32, 1}));
    const TensorId product = b.MatMul(
        w, x, {.accumulate = mutation == 2 ? ir::Accumulate::kF32 : ir::Accumulate::kDefault});
    if (mutation == 4) b.Output(product);
    b.Output(b.Add(product, bias));
    const ir::Graph graph = Finish(b);
    if (mutation == 5) {
      CheckRegisteredRewrite("product_bias", graph, Registry(), false);
    } else {
      CheckRegisteredRewrite("product_bias", graph, registry, mutation == 0);
      if (mutation == 0) CheckMatcherRewrites("product_bias", graph, registry);
    }
  }
}

// Round 1: a prepared MXFP8 product (produced by round 0's mxfp8_inputs) fused
// with its sole same-shape residual add in either operand order.
TEST(PlannerPatternCoverageTest, PreparedProductAddFusesPreparedMxfp8ProductWithSoleResidual) {
  auto implementations = Everything();
  implementations.push_back(
      Fake("test.prepared_product_add", Any(ir::Fused(FusedKind::kMatMulAdd))));
  const auto registry = Registry(std::move(implementations));
  const format::TensorFormat mxfp8_weight{
      .encoding = Encoding::kMxfp8, .layout = Layout::kScaleAtoms, .shape = ir::ShapeOf({256, 64})};
  for (unsigned mutation = 0; mutation != 6; ++mutation) {
    ir::Builder b;
    const auto x = b.Input(F32({256, 32}));
    const auto prepared = b.Prepare(x, Encoding::kMxfp8, Layout::kScaleAtoms);
    const auto w = b.Weight(
        mutation == 5 ? ir::Dense(Encoding::kF16, ir::ShapeOf({256, 64})) : mxfp8_weight, W(0));
    ir::ProductParams params;
    if (mutation == 1) params.accumulate = ir::Accumulate::kF32;
    const auto product = b.MatMul(w, prepared, params);
    const auto residual = b.Input(F32({64, mutation == 2 ? 1U : 32U}));
    // GGML's add broadcasts its second operand: the narrower residual goes second.
    b.Output(mutation == 2 || mutation == 4 ? b.Add(product, residual) : b.Add(residual, product));
    if (mutation == 3) b.Output(product);
    auto graph = Finish(b);
    CheckRegisteredRewrite("prepared_product_add", graph, registry, mutation == 0 || mutation == 4);
    if (mutation == 0) CheckMatcherRewrites("prepared_product_add", graph, registry);
  }
  // Without a MatMulAdd implementation, prepared_product_add refuses.
  {
    const auto no_fused_registry = Registry(Everything());
    ir::Builder b;
    const auto x = b.Input(F32({256, 32}));
    const auto prepared = b.Prepare(x, Encoding::kMxfp8, Layout::kScaleAtoms);
    const auto w = b.Weight(mxfp8_weight, W(0));
    const auto product = b.MatMul(w, prepared);
    const auto residual = b.Input(F32({64, 32}));
    b.Output(b.Add(residual, product));
    auto graph = Finish(b);
    CheckRegisteredRewrite("prepared_product_add", graph, no_fused_registry, false);
  }
  // End-to-end two-round firing: round 0 (mxfp8_inputs) prepares the input, then
  // round 1 (prepared_product_add) fuses the prepared product with its residual.
  {
    ex::Capability prepared_add_cap = Any(ir::Fused(FusedKind::kMatMulAdd));
    prepared_add_cap.accepts = +[](const ex::CapabilityQuery& q) {
      return q.operands.size() >= 3 && q.operands[0].encoding == Encoding::kMxfp8 &&
             q.operands[1].encoding == Encoding::kMxfp8 &&
             q.operands[1].layout == Layout::kScaleAtoms &&
             q.operands[2].encoding == Encoding::kF32;
    };
    const auto two_round_registry = Registry({
        Fake("test.prepare", Any(ir::Primitive(Op::kPrepare))),
        Fake("test.product", Any(ir::Primitive(Op::kMatMul))),
        Fake("test.add", Any(ir::Primitive(Op::kAdd))),
        Fake("test.mxfp8_gemm_add", prepared_add_cap),
    });
    for (const bool observed_product : {false, true}) {
      ir::Builder b;
      b.SetComponent(1);
      const auto x = b.Input(F32({256, 32}));
      const auto w = b.Weight(mxfp8_weight, W(0));
      const auto product = b.MatMul(w, x);
      const auto residual = b.Input(F32({64, 32}));
      b.Output(b.Add(residual, product));
      if (observed_product) b.Output(product);
      auto graph = Finish(b);
      const std::array changes{NumericalChange::kMxfp8ProductInput};
      Policy policy = FixtureNumericalPolicy(graph, {}, changes);
      policy.enabled = {"mxfp8_inputs", "prepared_product_add"};
      Canonicalize(policy);
      const SelectionView view(two_round_registry, kDevice, policy, false, false);
      const auto planned = ApplyPatternTable(llmp::planner::Patterns(), graph, view, nullptr);
      ASSERT_TRUE(planned) << planned.error().detail;
      EXPECT_TRUE(std::ranges::contains(planned->applied, "mxfp8_inputs", &Applied::pattern));
      EXPECT_EQ(std::ranges::contains(planned->applied, "prepared_product_add", &Applied::pattern),
                !observed_product);
    }
  }
}

TEST(PlannerPatternCoverageTest, GdnNormGatePreservesGateFunctionAndNormReaders) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.norm_gate", Any(ir::Fused(FusedKind::kNormGate))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 4; ++mutation) {
    ir::Builder b;
    const auto x = b.Input(F32({4, 2}));
    const auto z = b.Input(F32({4, 2}));
    const auto w = b.Weight(F32({4}), W(0));
    const auto norm = b.RmsNorm(x, 1e-6F);
    const auto scaled = b.Mul(norm, w);
    const auto gate = b.Unary(z, mutation == 1   ? ir::UnaryFn::kSilu
                                 : mutation == 3 ? ir::UnaryFn::kRelu
                                                 : ir::UnaryFn::kSigmoid);
    b.Output(b.Mul(scaled, gate));
    if (mutation == 2) b.Output(norm);
    auto graph = Finish(b);
    CheckRegisteredRewrite("gdn_norm_gate", graph, registry, mutation <= 1);
    if (mutation == 0) CheckMatcherRewrites("gdn_norm_gate", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, GdnStepCannotDiscardAnObservedNextState) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.gdn_step", Any(ir::Fused(FusedKind::kGdnStep))));
  const auto registry = Registry(std::move(implementations));
  for (const bool observed_state : {false, true}) {
    ir::Builder b;
    const auto q = b.Input(F32({4, 2, 3, 1}));
    const auto k = b.Input(F32({4, 2, 3, 1}));
    const auto v = b.Input(F32({4, 4, 3, 1}));
    const auto g = b.Input(F32({1, 4, 3, 1}));
    const auto beta = b.Input(F32({1, 4, 3, 1}));
    const auto state = b.State(F32({64, 1}), ir::StateRef{.tensor = 1});
    const auto shaped = b.Reshape(state, ir::ShapeOf({4, 4, 4, 1}));
    const auto step = b.GatedDeltaNet(q, k, v, g, beta, shaped);
    b.Output(step[0]);
    if (observed_state) b.Output(step[1]);
    auto graph = Finish(b);
    CheckRegisteredRewrite("gdn_step", graph, registry, !observed_state);
    if (!observed_state) CheckMatcherRewrites("gdn_step", graph, registry);
  }
}

// Q35-C8: an F16 recurrent state reaches the recurrence through its
// widening conversion, which gdn_step takes into llmp.gdn.step's loads (its
// store, or a verify's none); a widening something else reads keeps the
// unfused form.
TEST(PlannerPatternCoverageTest, GdnStepTakesAnF16StatesWidening) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.gdn_step", Any(ir::Fused(FusedKind::kGdnStep))));
  const auto registry = Registry(std::move(implementations));
  for (int mutation = 0; mutation != 3; ++mutation) {
    SCOPED_TRACE(std::format("mutation {}", mutation));
    ir::Builder b;
    const auto q = b.Input(F32({4, 2, 3, 1}));
    const auto k = b.Input(F32({4, 2, 3, 1}));
    const auto v = b.Input(F32({4, 4, 3, 1}));
    const auto g = b.Input(F32({1, 4, 3, 1}));
    const auto beta = b.Input(F32({1, 4, 3, 1}));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const auto state =
        b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({64, 1})), ir::StateRef{.tensor = 1});
    const auto wide = b.Convert(b.Reshape(state, ir::ShapeOf({4, 4, 4, 1})), Encoding::kF32);
    const auto step = b.GatedDeltaNet(q, k, v, g, beta, wide);
    // Mutation 2: a verify's recurrence (no store).
    if (mutation != 2) b.CacheStore(state, b.Reshape(step[1], ir::ShapeOf({64, 1})), idx);
    b.Output(step[0]);
    // Mutation 1: the widened state observed.
    if (mutation == 1) b.Output(wide);
    auto graph = Finish(b);
    CheckRegisteredRewrite("gdn_step", graph, registry, mutation != 1);
    if (mutation != 1) CheckMatcherRewrites("gdn_step", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, GdnStepTakesAQ16_0StatesWidening) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.gdn_step", Any(ir::Fused(FusedKind::kGdnStep))));
  const auto registry = Registry(std::move(implementations));
  ir::Builder b;
  const auto q = b.Input(F32({128, 2, 1, 1}));
  const auto k = b.Input(F32({128, 2, 1, 1}));
  const auto v = b.Input(F32({128, 4, 1, 1}));
  const auto g = b.Input(F32({1, 4, 1, 1}));
  const auto beta = b.Input(F32({1, 4, 1, 1}));
  const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
  const format::TensorFormat state_fmt{.encoding = Encoding::kQ16_0,
                                       .layout = format::Layout::kGgmlBlocks,
                                       .shape = ir::ShapeOf({128 * 128 * 4, 1})};
  const auto state = b.State(state_fmt, ir::StateRef{.tensor = 1});
  const auto wide = b.Convert(b.Reshape(state, ir::ShapeOf({128, 128, 4, 1})), Encoding::kF32);
  const auto step = b.GatedDeltaNet(q, k, v, g, beta, wide);
  b.CacheStore(state, b.Reshape(step[1], ir::ShapeOf({128 * 128 * 4, 1})), idx);
  b.Output(step[0]);
  auto graph = Finish(b);
  CheckRegisteredRewrite("gdn_step", graph, registry, true);
  CheckMatcherRewrites("gdn_step", graph, registry);
}

TEST(PlannerPatternCoverageTest, GdnStepElidesGroupedKeysForVerifyAndCommit) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.cont", Any(ir::Primitive(Op::kCont))));
  implementations.push_back(Fake("test.repeat", Any(ir::Primitive(Op::kRepeat))));
  implementations.push_back(Fake("test.gdn_step", Any(ir::Fused(FusedKind::kGdnStep))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t kD = 128, kHk = 4, kHv = 12;
  constexpr std::uint64_t kCh = ((2 * kHk) + kHv) * kD;
  constexpr std::uint64_t kE = sizeof(float);
  for (const std::uint64_t rows : {1ULL, 8ULL}) {
    for (const bool write : {false, true}) {
      for (const int mutation : {0, 1, 2}) {
        // mutation 0: matched GroupedKeys (elided, grouped=true)
        // mutation 1: stride mismatch between q and k (not elided, grouped=false)
        // mutation 2: extra reader on q's Repeat output (not elided, grouped=false)
        SCOPED_TRACE(std::format("rows={} write={} mutation={}", rows, write, mutation));
        ir::Builder b;
        const auto conv = b.Input(F32({kCh, rows}));
        const std::array<std::uint64_t, 4> nb{kE, kD * kE, kCh * kE, kCh * rows * kE};
        const auto q_view = b.View(conv, ir::ShapeOf({kD, kHk, rows, 1}), nb, 0);
        const auto k_view = mutation == 1
                                ? b.Input(F32({kD, kHk, rows, 1}))
                                : b.View(conv, ir::ShapeOf({kD, kHk, rows, 1}), nb, kHk * kD * kE);
        const auto v_view = b.View(conv, ir::ShapeOf({kD, kHv, rows, 1}), nb, 2 * kHk * kD * kE);
        const auto grouped = [&](TensorId t, bool leak_repeat) {
          const auto one = b.Cont(t, ir::ShapeOf({kD, 1, kHk, rows}));
          const auto rep = b.Repeat(one, ir::ShapeOf({kD, kHv / kHk, kHk, rows}));
          if (leak_repeat) b.Output(rep);
          return b.Reshape(rep, ir::ShapeOf({kD, kHv, rows, 1}));
        };
        const auto q = grouped(q_view, mutation == 2);
        const auto k = grouped(k_view, false);
        const auto g = b.Input(F32({1, kHv, rows, 1}));
        const auto beta = b.Input(F32({1, kHv, rows, 1}));
        const auto state = b.State(F32({kD * kD * kHv, 1}), ir::StateRef{.tensor = 1});
        const auto shaped = b.Reshape(state, ir::ShapeOf({kD, kD, kHv, 1}));
        const auto step = b.GatedDeltaNet(q, k, v_view, g, beta, shaped);
        if (write) {
          const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
          b.CacheStore(state, b.Reshape(step[1], ir::ShapeOf({kD * kD * kHv, 1})), idx);
        }
        b.Output(step[0]);
        auto graph = Finish(b);
        CheckRegisteredRewrite("gdn_step", graph, registry, true);
        if (mutation == 0) CheckMatcherRewrites("gdn_step", graph, registry);
        const auto plan = Plan(graph.Clone(), registry, DeviceFacts{}, {});
        ASSERT_TRUE(plan.has_value()) << plan.error().detail;
        const ir::Node* fused = nullptr;
        std::size_t conts = 0, repeats = 0;
        for (const ir::Node& n : plan->graph.nodes()) {
          if (n.key == ir::Fused(FusedKind::kGdnStep)) fused = &n;
          if (n.key == ir::Primitive(Op::kCont)) ++conts;
          if (n.key == ir::Primitive(Op::kRepeat)) ++repeats;
        }
        ASSERT_NE(fused, nullptr);
        const auto p = fused->Params<ir::GdnStepParams>();
        EXPECT_EQ(p.write, write);
        EXPECT_EQ(p.grouped, mutation == 0);
        if (mutation == 0) {
          EXPECT_EQ(conts, 0U);
          EXPECT_EQ(repeats, 0U);
          EXPECT_EQ(plan->graph.tensor(fused->src[0]).ne(1), kHk);
          EXPECT_EQ(plan->graph.tensor(fused->src[1]).ne(1), kHk);
        } else {
          EXPECT_EQ(conts, 2U);
          EXPECT_EQ(repeats, 2U);
          EXPECT_EQ(plan->graph.tensor(fused->src[0]).ne(1), kHv);
          EXPECT_EQ(plan->graph.tensor(fused->src[1]).ne(1), kHv);
        }
      }
    }
  }
}

// gdn_owners: one Gated DeltaNet layer's decode chains as round 0 leaves
// them (gdn_conv's and gdn_step's), per owner, become the owner cohort's
// two kernels (groups of kGdnOwnersMax), tiled and key-grouped; a chain
// that leaks an owner's attention or next state, a verify's (no history
// store), owners sharing a state or rows out of owner order keep the
// per-owner forms.
TEST(PlannerPatternCoverageTest, GdnOwnersJoinOnlyClosedDecodeChainsOfDistinctOwners) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.owners_conv", Any(ir::Fused(FusedKind::kGdnOwnersConv))));
  implementations.push_back(Fake("t.owners_step", Any(ir::Fused(FusedKind::kGdnOwnersStep))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t d = 2, hk = 1, hv = 2, ch = ((2 * hk) + hv) * d;
  for (const std::uint64_t owners : {1U, 3U, 4U, 9U}) {
    for (const std::uint64_t n : {1U, 2U}) {
      for (const bool grouped : {false, true}) {
        for (int mutation = 0; mutation != 6; ++mutation) {
          if (owners == 1 && mutation != 0 && mutation != 2 && mutation != 4) continue;
          SCOPED_TRACE(std::format("{} owners, {} rows, grouped {}, mutation {}", owners, n,
                                   grouped, mutation));
          ir::Builder b;
          const std::uint64_t rows = owners * n;
          const TensorId x = b.Reshape(b.Input(F32({ch, rows})), ir::ShapeOf({ch, rows, 1}));
          // Source-encoded convolution weights are widened once by F32Parameters.
          const TensorId w =
              owners == 4
                  ? b.Convert(b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({4, ch})), W(0)),
                              Encoding::kF32)
                  : b.Weight(F32({4, ch}), W(0));
          const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
          const TensorId gate = b.Input(F32({1, hv, rows, 1}));
          const TensorId beta = b.Input(F32({1, hv, rows, 1}));
          std::vector<TensorId> attn;
          TensorId shared{};
          for (std::uint64_t o = 0; o < owners; ++o) {
            const auto seg = static_cast<std::uint8_t>(o);
            const TensorId history =
                b.State(F32({3 * ch, 1}), ir::StateRef{.tensor = 0, .segment = seg});
            TensorId state =
                b.State(F32({d * d * hv, 1}), ir::StateRef{.tensor = 1, .segment = seg});
            if (o == 0) shared = state;
            if (mutation == 3 && o == 1) state = shared;
            // Mutation 5: owner 1's rows at owner 2's place.
            const std::uint64_t at =
                mutation == 5 && o == 1 ? 2 : (mutation == 5 && o == 2 ? 1 : o);
            const TensorId mine =
                owners == 1 ? x
                            : b.View(x, ir::ShapeOf({ch, n, 1}),
                                     {4, ch * 4, ch * n * 4, ch * n * 4}, at * n * ch * 4);
            const TensorId r = b.Reshape(mine, ir::ShapeOf({ch, n}));
            const TensorId conv =
                b.Fused(FusedKind::kGdnConv, std::array{r, history, w},
                        ir::GdnConvParams{
                            .eps = 1e-6F, .scale = 0.5F, .qk_channels = 2 * hk * d, .head = d})[0];
            // Mutation 2: owner 0's verify (no history stored).
            if (mutation != 2 || o != 0) {
              const TensorId next =
                  b.Fused(FusedKind::kGdnHistory, std::array{r, n < 3 ? history : TensorId{}},
                          ir::GdnHistoryParams{.taps = 3})[0];
              b.CacheStore(history, next, idx);
            }
            const std::array<std::uint64_t, 4> nb{4, d * 4, ch * 4, ch * n * 4};
            TensorId q = b.View(conv, ir::ShapeOf({d, hk, n, 1}), nb, 0);
            TensorId k = b.View(conv, ir::ShapeOf({d, hk, n, 1}), nb, hk * d * 4);
            const TensorId v = b.View(conv, ir::ShapeOf({d, hv, n, 1}), nb, 2 * hk * d * 4);
            if (grouped) {
              const auto rep = [&](TensorId t) {
                const TensorId one = b.Cont(t, ir::ShapeOf({d, 1, hk, n}));
                return b.Reshape(b.Repeat(one, ir::ShapeOf({d, hv / hk, hk, n})),
                                 ir::ShapeOf({d, hv, n, 1}));
              };
              q = rep(q);
              k = rep(k);
            }
            const auto rows_of = [&](TensorId t) {
              if (owners == 1) return t;
              return b.View(t, ir::ShapeOf({1, hv, n, 1}), {4, 4, hv * 4, hv * n * 4},
                            o * n * hv * 4);
            };
            const ir::Outputs step = b.Fused(
                FusedKind::kGdnStep, std::array{q, k, v, rows_of(gate), rows_of(beta), state, idx},
                ir::GdnStepParams{.write = true});
            if (mutation == 4 && o == 0) b.Output(step[1]);
            attn.push_back(step[0]);
          }
          TensorId out = attn[0];
          for (std::size_t o = 1; o < attn.size(); ++o) out = b.Concat(out, attn[o], 2);
          b.Output(out);
          if (mutation == 1) b.Output(attn[1]);
          const auto g = Finish(b);
          const bool matches =
              mutation == 0 && n == 1 && owners > 1;  // decode rows of several owners
          CheckRegisteredRewrite("gdn_owners", g, registry, matches);
          if (!matches) continue;
          CheckMatcherRewrites("gdn_owners", g, registry);
          const Policy default_policy{};
          const SelectionView view(registry, kDevice, default_policy, false, false);
          auto rewritten =
              ApplyPatternTable(std::span(FindPattern("gdn_owners"), 1), g, view, nullptr);
          ASSERT_TRUE(rewritten) << rewritten.error().detail;
          std::size_t convs = 0, steps = 0, per_owner = 0, concats = 0;
          for (const ir::Node& node : rewritten->graph.nodes()) {
            convs += node.key == ir::Fused(FusedKind::kGdnOwnersConv) ? 1U : 0U;
            steps += node.key == ir::Fused(FusedKind::kGdnOwnersStep) ? 1U : 0U;
            per_owner += node.key == ir::Fused(FusedKind::kGdnConv) ||
                                 node.key == ir::Fused(FusedKind::kGdnStep) ||
                                 node.key == ir::Fused(FusedKind::kGdnHistory) ||
                                 node.key == ir::Primitive(Op::kCacheStore)
                             ? 1U
                             : 0U;
            concats += node.key == ir::Primitive(Op::kConcat) ? 1U : 0U;
            if (node.key == ir::Fused(FusedKind::kGdnOwnersStep)) {
              EXPECT_EQ(node.Params<ir::GdnOwnersStepParams>().grouped, grouped);
            }
          }
          const std::uint64_t groups = (owners + ir::kGdnOwnersMax - 1) / ir::kGdnOwnersMax;
          EXPECT_EQ(convs, groups);
          EXPECT_EQ(steps, groups);
          EXPECT_EQ(per_owner, 0U);
          EXPECT_EQ(concats, groups - 1);
        }
      }
    }
  }
}

// Multi-owner kVerify (read_only = true, n > 1) exports each owner's gate/beta
// Op::kView (and conv output) for kCommit. GdnOwnersMatch must fuse the cohort
// into kGdnOwnersConv + kGdnOwnersStep while leaving the exported gate/beta
// views intact in the graph.
TEST(PlannerPatternCoverageTest, GdnOwnersFusesMultiOwnerVerifyWithExportedGateAndBetaViews) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.owners_conv", Any(ir::Fused(FusedKind::kGdnOwnersConv))));
  implementations.push_back(Fake("t.owners_step", Any(ir::Fused(FusedKind::kGdnOwnersStep))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t d = 2, hk = 1, hv = 2, ch = ((2 * hk) + hv) * d, n = 4;
  for (const std::uint64_t owners : {2U, 4U}) {
    for (const std::uint64_t g_dim : {std::uint64_t{1}, d}) {
      SCOPED_TRACE(std::format("owners={}, g_dim={}", owners, g_dim));
      ir::Builder b;
      const std::uint64_t rows = owners * n;
      const TensorId x = b.Reshape(b.Input(F32({ch, rows})), ir::ShapeOf({ch, rows, 1}));
      const TensorId w = b.Weight(F32({4, ch}), W(0));
      const TensorId gate = b.Input(F32({g_dim, hv, rows, 1}));
      const TensorId beta = b.Input(F32({1, hv, rows, 1}));
      std::vector<TensorId> attn;
      std::vector<TensorId> exported_gates;
      std::vector<TensorId> exported_betas;
      for (std::uint64_t o = 0; o < owners; ++o) {
        const auto seg = static_cast<std::uint8_t>(o);
        const TensorId history =
            b.State(F32({3 * ch, 1}), ir::StateRef{.tensor = 0, .segment = seg});
        const TensorId state =
            b.State(F32({d * d * hv, 1}), ir::StateRef{.tensor = 1, .segment = seg});
        const TensorId mine =
            b.View(x, ir::ShapeOf({ch, n, 1}), {4, ch * 4, ch * n * 4, ch * n * 4}, o * n * ch * 4);
        const TensorId r = b.Reshape(mine, ir::ShapeOf({ch, n}));
        const TensorId conv =
            b.Fused(FusedKind::kGdnConv, std::array{r, history, w},
                    ir::GdnConvParams{
                        .eps = 1e-6F, .scale = 0.5F, .qk_channels = 2 * hk * d, .head = d})[0];
        b.Output(conv);
        const std::array<std::uint64_t, 4> nb{4, d * 4, ch * 4, ch * n * 4};
        const TensorId q = b.View(conv, ir::ShapeOf({d, hk, n, 1}), nb, 0);
        const TensorId k = b.View(conv, ir::ShapeOf({d, hk, n, 1}), nb, hk * d * 4);
        const TensorId v = b.View(conv, ir::ShapeOf({d, hv, n, 1}), nb, 2 * hk * d * 4);
        const TensorId g_view =
            b.View(gate, ir::ShapeOf({g_dim, hv, n, 1}),
                   {4, g_dim * 4, g_dim * hv * 4, g_dim * hv * n * 4}, o * n * g_dim * hv * 4);
        const TensorId b_view =
            b.View(beta, ir::ShapeOf({1, hv, n, 1}), {4, 4, hv * 4, hv * n * 4}, o * n * hv * 4);
        // Export each owner's gate and beta views as kVerify does for kCommit.
        b.Output(g_view);
        b.Output(b_view);
        exported_gates.push_back(g_view);
        exported_betas.push_back(b_view);
        const ir::Outputs step =
            b.Fused(FusedKind::kGdnStep, std::array{q, k, v, g_view, b_view, state},
                    ir::GdnStepParams{.write = false});
        attn.push_back(step[0]);
      }
      TensorId out = attn[0];
      for (std::size_t o = 1; o < attn.size(); ++o) out = b.Concat(out, attn[o], 2);
      b.Output(out);
      const auto g = Finish(b);

      CheckRegisteredRewrite("gdn_owners", g, registry, true);
      const Policy default_policy{};
      const SelectionView view(registry, kDevice, default_policy, false, false);
      auto rewritten = ApplyPatternTable(std::span(FindPattern("gdn_owners"), 1), g, view, nullptr);
      ASSERT_TRUE(rewritten) << rewritten.error().detail;

      std::size_t convs = 0, steps = 0, per_owner = 0;
      for (const ir::Node& node : rewritten->graph.nodes()) {
        if (node.key == ir::Fused(FusedKind::kGdnOwnersConv)) {
          ++convs;
          EXPECT_TRUE(node.Params<ir::GdnOwnersConvParams>().read_only);
        } else if (node.key == ir::Fused(FusedKind::kGdnOwnersStep)) {
          ++steps;
          EXPECT_TRUE(node.Params<ir::GdnOwnersStepParams>().read_only);
        } else if (node.key == ir::Fused(FusedKind::kGdnConv) ||
                   node.key == ir::Fused(FusedKind::kGdnStep)) {
          ++per_owner;
        }
      }
      EXPECT_EQ(convs, 1U);
      EXPECT_EQ(steps, 1U);
      EXPECT_EQ(per_owner, 0U);
      // Every exported gate/beta view must remain a live Op::kView output in the rewritten graph.
      std::size_t gate_beta_view_outputs = 0;
      for (const TensorId out_t : rewritten->graph.outputs()) {
        const ir::Node& prod = rewritten->graph.node(rewritten->graph.producer(out_t));
        if (prod.key == ir::Primitive(Op::kView) &&
            (rewritten->graph.tensor(out_t).shape().ne == ir::ShapeOf({g_dim, hv, n, 1}).ne ||
             rewritten->graph.tensor(out_t).shape().ne == ir::ShapeOf({1, hv, n, 1}).ne)) {
          ++gate_beta_view_outputs;
        }
      }
      EXPECT_EQ(gate_beta_view_outputs, 2 * owners);
    }
  }
}

// gdn_chunk: a Gated DeltaNet prefill's chain as round 0 leaves it
// (gdn_conv's convolution and history store, the convolution's q, k and v
// views, q and k repeated when key-grouped, the recurrence) becomes
// kGdnChunk at the recurrence, then the history and its store; a chain whose
// convolution is read elsewhere, a verify's (no history store), or one with
// a read of the history between the convolution and the recurrence keeps
// its nodes.
TEST(PlannerPatternCoverageTest, GdnChunkFoldsAPrefillConvolutionIntoTheRecurrence) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.chunk", Any(ir::Fused(FusedKind::kGdnChunk))));
  implementations.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t d = 2, hk = 1, hv = 2, ch = ((2 * hk) + hv) * d, n = 4;
  for (const bool grouped : {false, true}) {
    for (int mutation = 0; mutation != 4; ++mutation) {
      SCOPED_TRACE(std::format("grouped {}, mutation {}", grouped, mutation));
      ir::Builder b;
      const TensorId r = b.Reshape(b.Input(F32({ch, n})), ir::ShapeOf({ch, n}));
      const TensorId w = b.Weight(F32({4, ch}), W(0));
      const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
      const TensorId gate = b.Input(F32({1, hv, n, 1}));
      const TensorId beta = b.Input(F32({1, hv, n, 1}));
      const TensorId history = b.State(F32({3 * ch, 1}), ir::StateRef{.tensor = 0});
      const TensorId state = b.State(F32({d * d * hv, 1}), ir::StateRef{.tensor = 1});
      const TensorId conv = b.Fused(
          FusedKind::kGdnConv, std::array{r, history, w},
          ir::GdnConvParams{.eps = 1e-6F, .scale = 0.5F, .qk_channels = 2 * hk * d, .head = d})[0];
      // Mutation 2: a verify (no history stored).
      if (mutation != 2) {
        const TensorId next = b.Fused(FusedKind::kGdnHistory, std::array{r, TensorId{}},
                                      ir::GdnHistoryParams{.taps = 3})[0];
        b.CacheStore(history, next, idx);
      }
      // Mutation 1: the convolution observed.
      if (mutation == 1) b.Output(conv);
      // Mutation 3: the history read before the recurrence.
      if (mutation == 3) b.Output(b.Scale(history, 2.0F));
      const std::array<std::uint64_t, 4> nb{4, d * 4, ch * 4, ch * n * 4};
      TensorId q = b.View(conv, ir::ShapeOf({d, hk, n, 1}), nb, 0);
      TensorId k = b.View(conv, ir::ShapeOf({d, hk, n, 1}), nb, hk * d * 4);
      const TensorId v = b.View(conv, ir::ShapeOf({d, hv, n, 1}), nb, 2 * hk * d * 4);
      if (grouped) {
        const auto rep = [&](TensorId t) {
          const TensorId one = b.Cont(t, ir::ShapeOf({d, 1, hk, n}));
          return b.Reshape(b.Repeat(one, ir::ShapeOf({d, hv / hk, hk, n})),
                           ir::ShapeOf({d, hv, n, 1}));
        };
        q = rep(q);
        k = rep(k);
      }
      const ir::Outputs ran =
          b.GatedDeltaNet(q, k, v, gate, beta, b.Reshape(state, ir::ShapeOf({d, d, hv, 1})));
      b.CacheStore(state, b.Reshape(ran[1], ir::ShapeOf({d * d * hv, 1})), idx);
      b.Output(ran[0]);
      const auto g = Finish(b);
      const bool matches = mutation == 0;
      CheckRegisteredRewrite("gdn_chunk", g, registry, matches);
      if (!matches) continue;
      CheckMatcherRewrites("gdn_chunk", g, registry);
      const Policy default_policy{};
      const SelectionView view(registry, kDevice, default_policy, false, false);
      auto rewritten = ApplyPatternTable(std::span(FindPattern("gdn_chunk"), 1), g, view, nullptr);
      ASSERT_TRUE(rewritten) << rewritten.error().detail;
      std::size_t chunks = 0, unfused = 0, histories = 0;
      std::size_t chunk_at = 0, history_store_at = 0, at = 0;
      for (const ir::Node& node : rewritten->graph.nodes()) {
        if (node.key == ir::Fused(FusedKind::kGdnChunk)) {
          ++chunks;
          chunk_at = at;
          EXPECT_EQ(node.Params<ir::GdnChunkParams>().grouped, grouped);
        }
        unfused += node.key == ir::Fused(FusedKind::kGdnConv) ||
                           node.key == ir::Primitive(Op::kGatedDeltaNet) ||
                           node.key == ir::Primitive(Op::kRepeat)
                       ? 1U
                       : 0U;
        histories += node.key == ir::Fused(FusedKind::kGdnHistory) ? 1U : 0U;
        if (node.key == ir::Primitive(Op::kCacheStore) &&
            rewritten->graph.tensor(node.src[0]).ne(0) == 3 * ch)
          history_store_at = at;
        ++at;
      }
      EXPECT_EQ(chunks, 1U);
      EXPECT_EQ(unfused, 0U);
      EXPECT_EQ(histories, 1U);
      EXPECT_GT(history_store_at, chunk_at);
    }
  }
}

// gdn_chunk_gate (GDNP3): a prefill's kGdnChunk whose attention only a
// gated norm (kNormGate) reads becomes the gated kGdnChunk at the norm, the
// chunk's tail (the history's update and store, the state's store) after
// it; an attention read elsewhere, a read of the history between them, or
// a norm that is another chunk's keeps its nodes.
TEST(PlannerPatternCoverageTest, GdnChunkGateFoldsTheGatedNormIntoTheRecurrence) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.chunk", Any(ir::Fused(FusedKind::kGdnChunk))));
  implementations.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t d = 2, hk = 1, hv = 2, ch = ((2 * hk) + hv) * d, n = 4;
  for (const bool silu : {false, true}) {
    for (int mutation = 0; mutation != 3; ++mutation) {
      SCOPED_TRACE(std::format("silu {}, mutation {}", silu, mutation));
      ir::Builder b;
      const TensorId r = b.Reshape(b.Input(F32({ch, n})), ir::ShapeOf({ch, n}));
      const TensorId w = b.Weight(F32({4, ch}), W(0));
      const TensorId nw = b.Weight(F32({d}), W(1));
      const TensorId idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
      const TensorId gate = b.Input(F32({1, hv, n, 1}));
      const TensorId beta = b.Input(F32({1, hv, n, 1}));
      const TensorId zin = b.Input(F32({d, hv, n, 1}));
      const TensorId history = b.State(F32({3 * ch, 1}), ir::StateRef{.tensor = 0});
      const TensorId state = b.State(F32({d * d * hv, 1}), ir::StateRef{.tensor = 1});
      const ir::GdnChunkParams cp{
          .conv = {.eps = 1e-6F, .scale = 0.5F, .qk_channels = 2 * hk * d, .head = d}};
      const ir::Outputs ran = b.Fused(
          FusedKind::kGdnChunk,
          std::array{r, history, w, gate, beta, b.Reshape(state, ir::ShapeOf({d, d, hv, 1}))}, cp);
      const TensorId next = b.Fused(FusedKind::kGdnHistory, std::array{r, TensorId{}},
                                    ir::GdnHistoryParams{.taps = 3})[0];
      b.CacheStore(history, next, idx);
      b.CacheStore(state, b.Reshape(ran[1], ir::ShapeOf({d * d * hv, 1})), idx);
      // Mutation 2: the history read between the chunk and the norm.
      if (mutation == 2) b.Output(b.Scale(history, 2.0F));
      // z made between them (the gate's product in the component).
      const TensorId z = b.Scale(zin, 0.5F);
      // Mutation 1: the attention observed.
      if (mutation == 1) b.Output(ran[0]);
      const TensorId gated = b.Fused(
          FusedKind::kNormGate, std::array{ran[0], nw, z},
          ir::NormGateParams{.eps = 1e-5F,
                             .gate = silu ? ir::NormGateFn::kSilu : ir::NormGateFn::kSigmoid})[0];
      b.Output(gated);
      const auto g = Finish(b);
      const bool matches = mutation == 0;
      CheckRegisteredRewrite("gdn_chunk_gate", g, registry, matches);
      if (!matches) continue;
      CheckMatcherRewrites("gdn_chunk_gate", g, registry);
      const Policy default_policy{};
      const SelectionView view(registry, kDevice, default_policy, false, false);
      auto rewritten =
          ApplyPatternTable(std::span(FindPattern("gdn_chunk_gate"), 1), g, view, nullptr);
      ASSERT_TRUE(rewritten) << rewritten.error().detail;
      std::size_t chunks = 0, norms = 0, histories = 0, stores = 0;
      std::size_t chunk_at = 0, first_store_at = 0, at = 0;
      for (const ir::Node& node : rewritten->graph.nodes()) {
        if (node.key == ir::Fused(FusedKind::kGdnChunk)) {
          ++chunks;
          chunk_at = at;
          const auto p = node.Params<ir::GdnChunkParams>();
          EXPECT_EQ(p.gate, silu ? 2 : 1);
          EXPECT_EQ(p.norm_eps, 1e-5F);
          EXPECT_EQ(node.nsrc, 8U);
        }
        norms += node.key == ir::Fused(FusedKind::kNormGate) ? 1U : 0U;
        histories += node.key == ir::Fused(FusedKind::kGdnHistory) ? 1U : 0U;
        if (node.key == ir::Primitive(Op::kCacheStore) && stores++ == 0) first_store_at = at;
        ++at;
      }
      EXPECT_EQ(chunks, 1U);
      EXPECT_EQ(norms, 0U);
      EXPECT_EQ(histories, 1U);
      EXPECT_EQ(stores, 2U);
      EXPECT_GT(first_store_at, chunk_at);
    }
  }
}

TEST(PlannerPatternCoverageTest, GdnChunkBf16OutFusesGatedOutputIntoBf16MatMul) {
  auto implementations = Everything();
  std::erase_if(implementations, [](const ex::Implementation& impl) {
    return impl.operation == ir::Primitive(Op::kMatMul);
  });
  implementations.push_back(Fake("t.chunk", Any(ir::Fused(FusedKind::kGdnChunk))));
  implementations.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  ex::Implementation mm_bf16 = Fake("t.mm.bf16", Any(ir::Primitive(Op::kMatMul)));
  mm_bf16.capability->product_arithmetic = [](const ex::CapabilityQuery&) {
    return ir::ProductArithmetic::kBf16F32;
  };
  implementations.push_back(std::move(mm_bf16));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t d = 2, hk = 1, hv = 2, ch = ((2 * hk) + hv) * d, n = 4;
  for (int mutation = 0; mutation != 3; ++mutation) {
    SCOPED_TRACE(std::format("mutation {}", mutation));
    ir::Builder b;
    const TensorId r = b.Input(F32({ch, n}));
    const TensorId w = b.Weight(F32({4, ch}), W(0));
    const TensorId nw = b.Weight(F32({d}), W(1));
    const TensorId wo = b.Weight(F32({d * hv, d}), W(2));
    const TensorId gate = b.Input(F32({1, hv, n, 1}));
    const TensorId beta = b.Input(F32({1, hv, n, 1}));
    const TensorId zin = b.Input(F32({d, hv, n, 1}));
    const TensorId history = b.State(F32({3 * ch, 1}), ir::StateRef{.tensor = 0});
    const TensorId state = b.State(F32({d * d * hv, 1}), ir::StateRef{.tensor = 1});
    const ir::GdnChunkParams cp{
        .conv = {.eps = 1e-6F, .scale = 0.5F, .qk_channels = 2 * hk * d, .head = d},
        .gate = static_cast<std::uint8_t>(mutation == 2 ? 0 : 2),
        .norm_eps = mutation == 2 ? 0.0F : 1e-5F};
    const ir::Outputs ran =
        mutation == 2 ? b.Fused(FusedKind::kGdnChunk,
                                std::array{r, history, w, gate, beta,
                                           b.Reshape(state, ir::ShapeOf({d, d, hv, 1}))},
                                cp)
                      : b.Fused(FusedKind::kGdnChunk,
                                std::array{r, history, w, gate, beta,
                                           b.Reshape(state, ir::ShapeOf({d, d, hv, 1})), zin, nw},
                                cp);
    // Mutation 1: the gated attention output is observed externally.
    if (mutation == 1) b.Output(ran[0]);
    const TensorId flat = b.Reshape(ran[0], ir::ShapeOf({d * hv, n}));
    const TensorId proj = b.MatMul(wo, flat);
    b.Output(proj);
    b.Output(ran[1]);
    const auto g = Finish(b);
    const bool matches = mutation == 0;
    CheckRegisteredRewrite("gdn_chunk_bf16_out", g, registry, matches);
    if (!matches) continue;
    CheckMatcherRewrites("gdn_chunk_bf16_out", g, registry);
    const Policy default_policy{};
    const SelectionView view(registry, kDevice, default_policy, false, false);
    auto rewritten =
        ApplyPatternTable(std::span(FindPattern("gdn_chunk_bf16_out"), 1), g, view, nullptr);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    bool saw_bf16_chunk = false;
    bool saw_bf16_mm = false;
    for (const ir::Node& node : rewritten->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kGdnChunk)) {
        saw_bf16_chunk = rewritten->graph.tensor(node.out[0]).format.encoding == Encoding::kBF16;
      }
      if (node.key == ir::Primitive(Op::kMatMul)) {
        saw_bf16_mm =
            rewritten->graph.tensor(node.src[1]).format.encoding == Encoding::kBF16 &&
            node.Params<ir::ProductParams>().arithmetic == ir::ProductArithmetic::kBf16F32;
      }
    }
    EXPECT_TRUE(saw_bf16_chunk);
    EXPECT_TRUE(saw_bf16_mm);
  }
}

TEST(PlannerPatternCoverageTest, GdnChunkBf16OutFusesMultiOwnerConcatTree) {
  auto implementations = Everything();
  std::erase_if(implementations, [](const ex::Implementation& impl) {
    return impl.operation == ir::Primitive(Op::kMatMul);
  });
  implementations.push_back(Fake("t.chunk", Any(ir::Fused(FusedKind::kGdnChunk))));
  implementations.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  ex::Implementation mm_bf16 = Fake("t.mm.bf16", Any(ir::Primitive(Op::kMatMul)));
  mm_bf16.capability->product_arithmetic = [](const ex::CapabilityQuery&) {
    return ir::ProductArithmetic::kBf16F32;
  };
  implementations.push_back(std::move(mm_bf16));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t d = 2, hk = 1, hv = 2, ch = ((2 * hk) + hv) * d, n = 4;
  for (const std::size_t owners :
       {std::size_t{2}, std::size_t{4}, std::size_t{6}, std::size_t{9}}) {
    SCOPED_TRACE(std::format("owners {}", owners));
    ir::Builder b;
    const TensorId w = b.Weight(F32({4, ch}), W(0));
    const TensorId nw = b.Weight(F32({d}), W(1));
    const TensorId wo = b.Weight(F32({d * hv, d}), W(2));
    const ir::GdnChunkParams cp{
        .conv = {.eps = 1e-6F, .scale = 0.5F, .qk_channels = 2 * hk * d, .head = d},
        .gate = 2,
        .norm_eps = 1e-5F};
    std::vector<TensorId> flats;
    flats.reserve(owners);
    for (std::size_t s = 0; s < owners; ++s) {
      const TensorId r = b.Input(F32({ch, n}));
      const TensorId gate = b.Input(F32({1, hv, n, 1}));
      const TensorId beta = b.Input(F32({1, hv, n, 1}));
      const TensorId zin = b.Input(F32({d, hv, n, 1}));
      const TensorId history =
          b.State(F32({3 * ch, 1}), ir::StateRef{.tensor = static_cast<std::uint16_t>(2 * s)});
      const TensorId state = b.State(
          F32({d * d * hv, 1}), ir::StateRef{.tensor = static_cast<std::uint16_t>((2 * s) + 1)});
      const ir::Outputs ran =
          b.Fused(FusedKind::kGdnChunk,
                  std::array{r, history, w, gate, beta,
                             b.Reshape(state, ir::ShapeOf({d, d, hv, 1})), zin, nw},
                  cp);
      flats.push_back(b.Reshape(ran[0], ir::ShapeOf({d * hv, n})));
      b.Output(ran[1]);
    }
    // Join with an 8-ary chunked concat tree (matches JoinSegmentOutputs).
    std::vector<TensorId> level = std::move(flats);
    while (level.size() > 1) {
      std::vector<TensorId> next;
      for (std::size_t first = 0; first < level.size(); first += 8) {
        const std::size_t end = std::min(first + 8, level.size());
        TensorId acc = level[first];
        for (std::size_t k = first + 1; k < end; ++k) acc = b.Concat(acc, level[k], 1);
        next.push_back(acc);
      }
      level = std::move(next);
    }
    const TensorId proj = b.MatMul(wo, level.front());
    b.Output(proj);
    const auto g = Finish(b);
    const Policy default_policy{};
    const SelectionView view(registry, kDevice, default_policy, false, false);
    auto rewritten =
        ApplyPatternTable(std::span(FindPattern("gdn_chunk_bf16_out"), 1), g, view, nullptr);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    EXPECT_EQ(std::ranges::count(rewritten->applied, "gdn_chunk_bf16_out", &Applied::pattern), 1);
    std::size_t bf16_chunks = 0;
    std::size_t bf16_concats = 0;
    bool saw_bf16_mm = false;
    for (const ir::Node& node : rewritten->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kGdnChunk)) {
        EXPECT_EQ(rewritten->graph.tensor(node.out[0]).format.encoding, Encoding::kBF16);
        ++bf16_chunks;
      } else if (node.key == ir::Primitive(Op::kConcat)) {
        EXPECT_EQ(rewritten->graph.tensor(node.out[0]).format.encoding, Encoding::kBF16);
        ++bf16_concats;
      } else if (node.key == ir::Primitive(Op::kMatMul)) {
        saw_bf16_mm =
            rewritten->graph.tensor(node.src[1]).format.encoding == Encoding::kBF16 &&
            node.Params<ir::ProductParams>().arithmetic == ir::ProductArithmetic::kBf16F32;
      }
    }
    EXPECT_EQ(bf16_chunks, owners);
    EXPECT_EQ(bf16_concats, owners - 1);
    EXPECT_TRUE(saw_bf16_mm);
  }
}

TEST(PlannerPatternCoverageTest, GdnChunkBf16OutFp8FusesGatedOutputIntoFp8MatMulAndAdd) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.gdn_chunk", Any(ir::Fused(FusedKind::kGdnChunk))));
  implementations.push_back(Fake("t.fp8_mm", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("t.mm_add", Any(ir::Fused(FusedKind::kMatMulAdd))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t d = 8, hk = 1, hv = 2, ch = ((2 * hk) + hv) * d, n = 4;
  // Mutation 0: plain MatMul with fp8_inputs weight (matches).
  // Mutation 1: fused.mul_mat_add with fp8_inputs weight (matches).
  // Mutation 2: gated output observed externally (refused).
  // Mutation 3: ungated chunk (refused).
  // Mutation 4: weight without fp8_inputs (refused).
  for (int mutation = 0; mutation != 5; ++mutation) {
    SCOPED_TRACE(std::format("mutation {}", mutation));
    const auto make_graph = [&]() {
      ir::Builder b;
      const TensorId r = b.Input(F32({ch, n}));
      const TensorId w = b.Weight(F32({4, ch}), W(0));
      const TensorId nw = b.Weight(F32({d}), W(1));
      format::TensorFormat wf{.encoding = Encoding::kFp8Scaled,
                              .layout = format::Layout::kSplit,
                              .stacked = 1,
                              .shape = ir::ShapeOf({d * hv, d})};
      wf.params.block_rows = 128;
      wf.params.block_cols = 128;
      wf.params.fp8_inputs = (mutation != 4);
      const TensorId wo = b.Weight(wf, W(2));
      const TensorId gate = b.Input(F32({1, hv, n, 1}));
      const TensorId beta = b.Input(F32({1, hv, n, 1}));
      const TensorId zin = b.Input(F32({d, hv, n, 1}));
      const TensorId res = b.Input(F32({d, n}));
      const TensorId history = b.State(F32({3 * ch, 1}), ir::StateRef{.tensor = 0});
      const TensorId state = b.State(F32({d * d * hv, 1}), ir::StateRef{.tensor = 1});
      const ir::GdnChunkParams cp{
          .conv = {.eps = 1e-6F, .scale = 0.5F, .qk_channels = 2 * hk * d, .head = d},
          .gate = static_cast<std::uint8_t>(mutation == 3 ? 0 : 2),
          .norm_eps = mutation == 3 ? 0.0F : 1e-5F};
      const ir::Outputs ran =
          mutation == 3 ? b.Fused(FusedKind::kGdnChunk,
                                  std::array{r, history, w, gate, beta,
                                             b.Reshape(state, ir::ShapeOf({d, d, hv, 1}))},
                                  cp)
                        : b.Fused(FusedKind::kGdnChunk,
                                  std::array{r, history, w, gate, beta,
                                             b.Reshape(state, ir::ShapeOf({d, d, hv, 1})), zin, nw},
                                  cp);
      if (mutation == 2) b.Output(ran[0]);
      const TensorId flat = b.Reshape(ran[0], ir::ShapeOf({d * hv, n}));
      const TensorId proj = mutation == 1
                                ? b.Fused(FusedKind::kMatMulAdd, std::array{wo, flat, res})[0]
                                : b.MatMul(wo, flat);
      b.Output(proj);
      b.Output(ran[1]);
      return Finish(b);
    };
    const bool matches = (mutation == 0 || mutation == 1);
    // Without numerical authority, gdn_chunk_bf16_out_fp8 stays blocked (D-126).
    EXPECT_EQ(std::ranges::count(Patterns(PlanOf(make_graph(), registry, Policy{})),
                                 "gdn_chunk_bf16_out_fp8"),
              0);
    Policy bf16_policy;
    bf16_policy.numerical_candidates = {NumericalChange::kBf16ProductInputAndResult};
    const auto plan = PlanOf(make_graph(), registry, bf16_policy);
    EXPECT_EQ(std::ranges::count(Patterns(plan), "gdn_chunk_bf16_out_fp8"), matches ? 1 : 0);
  }
}

TEST(PlannerPatternCoverageTest, SsmGateNormBf16OutFusesOutputIntoBf16MatMul) {
  auto implementations = Everything();
  std::erase_if(implementations, [](const ex::Implementation& impl) {
    return impl.operation == ir::Primitive(Op::kMatMul);
  });
  implementations.push_back(Fake("t.ssm_gn", Any(ir::Fused(FusedKind::kSsmGateNorm))));
  ex::Implementation mm_bf16 = Fake("t.mm.bf16", Any(ir::Primitive(Op::kMatMul)));
  mm_bf16.capability->product_arithmetic = [](const ex::CapabilityQuery&) {
    return ir::ProductArithmetic::kBf16F32;
  };
  implementations.push_back(std::move(mm_bf16));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t dim = 8, rows = 4;
  for (int mutation = 0; mutation != 2; ++mutation) {
    SCOPED_TRACE(std::format("mutation {}", mutation));
    ir::Builder b;
    const TensorId y = b.Input(F32({dim, rows}));
    const TensorId z = b.Input(F32({dim, rows}));
    const TensorId nw = b.Weight(F32({dim}), W(0));
    const TensorId wo = b.Weight(F32({dim, dim}), W(1));
    const ir::SsmGateNormParams p{.eps = 1e-5F, .groups = 2};
    const TensorId gn = b.Fused(FusedKind::kSsmGateNorm, std::array{y, z, nw}, p)[0];
    // Mutation 1: the gated norm output is observed externally.
    if (mutation == 1) b.Output(gn);
    const TensorId proj = b.MatMul(wo, gn);
    b.Output(proj);
    const auto g = Finish(b);
    const bool matches = mutation == 0;
    CheckRegisteredRewrite("ssm_gate_norm_bf16_out", g, registry, matches);
    if (!matches) continue;
    CheckMatcherRewrites("ssm_gate_norm_bf16_out", g, registry);
    const Policy default_policy{};
    const SelectionView view(registry, kDevice, default_policy, false, false);
    auto rewritten =
        ApplyPatternTable(std::span(FindPattern("ssm_gate_norm_bf16_out"), 1), g, view, nullptr);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    bool saw_bf16_gn = false;
    bool saw_bf16_mm = false;
    for (const ir::Node& node : rewritten->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSsmGateNorm)) {
        saw_bf16_gn = rewritten->graph.tensor(node.out[0]).format.encoding == Encoding::kBF16;
      }
      if (node.key == ir::Primitive(Op::kMatMul)) {
        saw_bf16_mm =
            rewritten->graph.tensor(node.src[1]).format.encoding == Encoding::kBF16 &&
            node.Params<ir::ProductParams>().arithmetic == ir::ProductArithmetic::kBf16F32;
      }
    }
    EXPECT_TRUE(saw_bf16_gn);
    EXPECT_TRUE(saw_bf16_mm);
  }
}

TEST(PlannerPatternCoverageTest, GdnGatesRequireVerifyAndSoftplus) {
  const auto registry = Registry({Fake("test.gates", Any(ir::Fused(FusedKind::kGdnGates)))});
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto x = b.Input(F32({8, 3}));
    const auto wa = b.Weight(F32({8, 4}), W(0));
    const auto wb = b.Weight(F32({8, 4}), W(1));
    const auto dt = b.Weight(F32({4}), W(2));
    const auto a = b.Weight(F32({4}), W(3));
    auto alpha = b.Reshape(b.MatMul(wa, x), ir::ShapeOf({4, 3, 1}));
    alpha = b.Add(alpha, dt);
    alpha = b.Unary(alpha, mutation == 2 ? ir::UnaryFn::kSilu : ir::UnaryFn::kSoftplus);
    alpha = b.Reshape(b.Mul(alpha, a), ir::ShapeOf({1, 4, 3, 1}));
    const auto beta =
        b.Unary(b.Reshape(b.MatMul(wb, x), ir::ShapeOf({1, 4, 3, 1})), ir::UnaryFn::kSigmoid);
    b.Output(alpha);
    b.Output(beta);
    auto graph = Finish(b);
    StepShape shape;
    shape.phase = mutation == 1 ? Phase::kDecode : Phase::kVerify;
    CheckRegisteredRewrite("gdn_gates", graph, registry, mutation == 0, &shape);
    if (mutation == 0) CheckMatcherRewrites("gdn_gates", graph, registry, nullptr, &shape);
  }
}

// gdn_gate_products (GDNP3): the gates chain with both products of one
// input becomes kGdnGateProducts in any phase; beta's product of another
// input, or an observed product, keeps the nodes.
TEST(PlannerPatternCoverageTest, GdnGateProductsTakeBothProductsOfOneInput) {
  const auto registry =
      Registry({Fake("test.gate_products", Any(ir::Fused(FusedKind::kGdnGateProducts)))});
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    SCOPED_TRACE(std::format("mutation {}", mutation));
    ir::Builder b;
    const auto x = b.Input(F32({8, 3}));
    const auto other = b.Input(F32({8, 3}));
    const auto wa = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({8, 4})), W(0));
    const auto wb = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({8, 4})), W(1));
    const auto dt = b.Weight(F32({4}), W(2));
    const auto a = b.Weight(F32({4}), W(3));
    const auto pa = b.MatMul(wa, x);
    if (mutation == 2) b.Output(pa);
    auto alpha = b.Reshape(pa, ir::ShapeOf({4, 3, 1}));
    alpha = b.Add(alpha, dt);
    alpha = b.Unary(alpha, ir::UnaryFn::kSoftplus);
    alpha = b.Reshape(b.Mul(alpha, a), ir::ShapeOf({1, 4, 3, 1}));
    const auto beta =
        b.Unary(b.Reshape(b.MatMul(wb, mutation == 1 ? other : x), ir::ShapeOf({1, 4, 3, 1})),
                ir::UnaryFn::kSigmoid);
    b.Output(alpha);
    b.Output(beta);
    auto graph = Finish(b);
    StepShape shape;
    shape.phase = Phase::kPrefill;
    CheckRegisteredRewrite("gdn_gate_products", graph, registry, mutation == 0, &shape);
    if (mutation == 0) CheckMatcherRewrites("gdn_gate_products", graph, registry, nullptr, &shape);
  }
}

TEST(PlannerPatternCoverageTest, RoundedMaskRequiresTheScoresVisibilityDomain) {
  const auto registry = Registry({Fake("test.mask", Any(ir::Fused(FusedKind::kRoundedIndexMask)))});
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto q = b.Input(F32({128, 64, 3}));
    const auto k = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({128, 1, 5})));
    const auto w = b.Input(F32({64, 3}));
    const auto counts = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
    const auto other_counts = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
    const auto raw = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({4, 3})));
    const auto score = b.RoundedIndexScore(q, k, w, counts);
    const auto top = b.VisibleTopK(score, mutation == 1 ? other_counts : counts, 2);
    b.Output(b.SelectedMask(raw, top, {.raw_cells = 4, .cells = 5}));
    if (mutation == 2) b.Output(score);
    auto graph = Finish(b);
    CheckRegisteredRewrite("rounded_index_mask", graph, registry, mutation == 0);
  }
}

TEST(PlannerPatternCoverageTest, Mxfp8InputsRequireEncodedWeightsAndPreparation) {
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    std::vector<ex::Implementation> implementations = {
        Fake("test.product", Any(ir::Primitive(Op::kMatMul)))};
    if (mutation != 2)
      implementations.push_back(Fake("test.prepare", Any(ir::Primitive(Op::kPrepare))));
    const auto registry = Registry(std::move(implementations));
    ir::Builder b;
    b.SetComponent(1);
    const auto x = b.Input(F32({256, 2}));
    const format::TensorFormat encoded{.encoding = Encoding::kMxfp8,
                                       .layout = Layout::kScaleAtoms,
                                       .shape = ir::ShapeOf({256, 32})};
    const auto w = b.Weight(mutation == 1 ? F32({256, 32}) : encoded, W(0));
    b.Output(b.MatMul(w, x));
    auto graph = Finish(b);
    CheckRegisteredRewrite("mxfp8_inputs", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("mxfp8_inputs", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, MoeRouterPreservesGateComponentAndReaders) {
  const auto registry = Registry({Fake("test.router", Any(ir::Fused(FusedKind::kMoeRouter)))});
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto x = b.Input(F32({8, 2}));
    const auto w = b.Weight(F32({8, 4}), W(0));
    const auto gate = b.Weight(F32({8}), W(1));
    const auto logits = b.MatMul(w, x);
    const auto route =
        b.Route(logits, {}, {}, {}, {.kind = ir::RouteKind::kSoftmaxTopK, .experts = 4, .used = 2});
    if (mutation == 1) b.SetComponent(2);
    const auto multiplied = b.Mul(x, gate);
    b.Output(b.SumRows(multiplied));
    if (mutation == 2) b.Output(multiplied);
    b.Output(route[0]);
    b.Output(route[1]);
    auto graph = Finish(b);
    CheckRegisteredRewrite("moe_router", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("moe_router", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, MoeCombinePreservesReductionReadersAndAddOrder) {
  const auto registry = Registry({Fake("test.combine", Any(ir::Fused(FusedKind::kMoeCombine)))});
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto expert = b.Input(F32({8, 2, 3}));
    const auto weights = b.Input(F32({2, 3}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
    const auto shared = b.Input(F32({8, 3}));
    const auto reduce = b.ExpertReduce(expert, weights, ids, {});
    b.Output(mutation == 1 ? b.Add(shared, reduce) : b.Add(reduce, shared));
    if (mutation == 2) b.Output(reduce);
    auto graph = Finish(b);
    CheckRegisteredRewrite("moe_combine", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("moe_combine", graph, registry);
  }
}

// moe_combine's down scale, gathered as EmitExperts gathers it: from a weight
// or a parameter derived from one (Gemma 4's BF16 per_expert_scale converted
// by F32Parameters), never from an activation.
TEST(PlannerPatternCoverageTest, MoeCombineTakesItsDownScaleFromAParameterOnly) {
  const auto registry = Registry({Fake("test.combine", Any(ir::Fused(FusedKind::kMoeCombine)))});
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    const auto expert = b.Input(F32({8, 2, 3}));
    const auto weights = b.Input(F32({2, 3}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
    const auto shared = b.Input(F32({8, 3}));
    const auto scale = mutation == 0 ? b.Weight(F32({4}), W(0))
                       : mutation == 1
                           ? b.Convert(b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({4})), W(0)),
                                       Encoding::kF32)
                           : b.Input(F32({4}));
    const auto gathered =
        b.GetRows(b.Repeat(b.Reshape(scale, ir::ShapeOf({1, 4, 1})), ir::ShapeOf({1, 4, 3})), ids);
    const auto logit = b.Input(F32({1, 3}));
    const auto reduce = b.ExpertReduce(expert, weights, ids, gathered);
    // A scaled reduction combines with the gated shared expert (SharedSumAt).
    b.Output(b.Add(reduce, b.Mul(shared, b.Unary(logit, ir::UnaryFn::kSigmoid))));
    auto graph = Finish(b);
    CheckRegisteredRewrite("moe_combine", graph, registry, mutation != 2);
    if (mutation != 2) CheckMatcherRewrites("moe_combine", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, MoeGluAndExpertsRequireTheirOwnRoutingScales) {
  for (const bool stacked : {false, true}) {
    const auto name = stacked ? "moe_experts" : "moe_glu";
    const auto kind = stacked ? FusedKind::kMoeExperts : FusedKind::kMoeGlu;
    const auto registry = Registry({Fake("test.moe", Any(ir::Fused(kind)))});
    for (unsigned mutation = 0; mutation != 3; ++mutation) {
      ir::Builder b;
      b.SetComponent(1);
      const auto x = b.Input(F32({8, 3}));
      const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
      const auto other_ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
      const auto sg = b.Weight(F32({4}), W(0));
      const auto su = b.Weight(F32({4}), W(1));
      const auto sd = b.Weight(F32({4}), W(2));
      const auto gathered = [&](TensorId scales, TensorId selected) {
        return b.GetRows(
            b.Repeat(b.Reshape(scales, ir::ShapeOf({1, 4, 1})), ir::ShapeOf({1, 4, 3})), selected);
      };
      const auto input = b.Reshape(x, ir::ShapeOf({8, 1, 3}));
      TensorId gate, up;
      if (stacked) {
        const auto pair = b.MatMulId(b.Weight(F32({8, 10, 4}), W(3)), input, ids);
        const auto strides = b.tensor(pair).nb;
        gate = b.View(pair, ir::ShapeOf({5, 2, 3}), strides, 0);
        up = b.View(pair, ir::ShapeOf({5, 2, 3}), strides, 20);
      } else {
        gate = b.MatMulId(b.Weight(F32({8, 5, 4}), W(3)), input, ids);
        up = b.MatMulId(b.Weight(F32({8, 5, 4}), W(4)), input, ids);
      }
      gate = b.Mul(gate, gathered(sg, ids));
      up = b.Mul(up, gathered(su, mutation == 1 ? other_ids : ids));
      const auto activated = b.Glu(gate, up, {});
      if (mutation == 2) b.Output(gate);
      if (stacked) {
        const auto down = b.MatMulId(b.Weight(F32({5, 8, 4}), W(5)), activated, ids);
        const auto reduce = b.ExpertReduce(down, b.Input(F32({2, 3})), ids, gathered(sd, ids));
        const auto shared = b.Input(F32({8, 3}));
        const auto logit = b.Input(F32({1, 3}));
        b.Output(b.Add(reduce, b.Mul(shared, b.Unary(logit, ir::UnaryFn::kSigmoid))));
      } else {
        b.Output(activated);
      }
      auto graph = Finish(b);
      CheckRegisteredRewrite(name, graph, registry, mutation == 0);
      if (mutation == 0) CheckMatcherRewrites(name, graph, registry);
    }
  }
}

// moe_combine's plain form (DeepSeek V4's) keeps an ungated shared
// expert's product, a MatMul of the reduce's component, which moe_experts'
// ungated form also takes.
TEST(PlannerPatternCoverageTest, MoeCombineKeepsAnUngatedSharedProduct) {
  const auto registry = Registry({Fake("test.combine", Any(ir::Fused(FusedKind::kMoeCombine)))});
  ir::Builder b;
  b.SetComponent(1);
  const auto x = b.Input(F32({8, 3}));
  const auto expert = b.Input(F32({8, 2, 3}));
  const auto weights = b.Input(F32({2, 3}));
  const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
  const auto reduce = b.ExpertReduce(expert, weights, ids, {});
  b.Output(b.Add(reduce, b.MatMul(b.Weight(F32({8, 8}), W(0)), x)));
  auto graph = Finish(b);
  CheckRegisteredRewrite("moe_combine", graph, registry, true);
}

// moe_experts also takes components/moe.cc EmitExperts' input-scaled
// routing (each slot's input times its weight, the reduce over a Fill of
// exactly ones) and an ungated shared expert (its down product, a MatMul
// of the reduce's component, added as it is), with a gate and up scale
// tied to one gathered chain; never a reduce over other weights, a residual
// add of another tensor, or a product of another component.
TEST(PlannerPatternCoverageTest, MoeExpertsTakeInputScaledRoutingAndAnUngatedSharedExpert) {
  const auto registry = Registry({Fake("test.moe", Any(ir::Fused(FusedKind::kMoeExperts)))});
  for (unsigned mutation = 0; mutation != 8; ++mutation) {
    SCOPED_TRACE(mutation);
    // Mutations 0, 2, 3, 4, 6, 7 match: 0/3/6/7 with a shared expert (0 input-scaled
    // ungated, 3 tied scale chain, 6 gated, 7 ungated without input scaling), and
    // 2/4 as shared-less routed experts without consuming the residual add or another
    // component's product. Mutations 1 and 5 (bad scale_input reduce weights) never match.
    const bool has_shared = mutation == 0 || mutation == 3 || mutation == 6 || mutation == 7;
    const bool matches = has_shared || mutation == 2 || mutation == 4;
    const bool scale_input = mutation != 7;
    const bool gated = mutation == 6;
    ir::Builder b;
    b.SetComponent(1);
    const auto x = b.Input(F32({8, 3}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
    const auto weights = b.Input(F32({2, 3}));
    const auto sg = b.Weight(F32({4}), W(0));
    const auto su = mutation == 3 ? sg : b.Weight(F32({4}), W(1));
    const auto sd = b.Weight(F32({4}), W(2));
    const auto gathered = [&](TensorId scales) {
      return b.GetRows(b.Repeat(b.Reshape(scales, ir::ShapeOf({1, 4, 1})), ir::ShapeOf({1, 4, 3})),
                       ids);
    };
    TensorId input = b.Reshape(x, ir::ShapeOf({8, 1, 3}));
    if (scale_input) {
      input = b.Mul(b.Repeat(input, ir::ShapeOf({8, 2, 3})),
                    b.Reshape(weights, ir::ShapeOf({1, 2, 3})));
    }
    const auto pair = b.MatMulId(b.Weight(F32({8, 10, 4}), W(3)), input, ids);
    const auto strides = b.tensor(pair).nb;
    const auto gate_s = gathered(sg);
    const auto gate = b.Mul(b.View(pair, ir::ShapeOf({5, 2, 3}), strides, 0), gate_s);
    const auto up = b.Mul(b.View(pair, ir::ShapeOf({5, 2, 3}), strides, 20),
                          mutation == 3 ? gate_s : gathered(su));
    const auto down = b.MatMulId(b.Weight(F32({5, 8, 4}), W(5)), b.Glu(gate, up, {}), ids);
    const auto reduce_weights = !scale_input ? weights
                                : mutation == 5
                                    ? weights
                                    : b.Fill(ir::ShapeOf({2, 3}), mutation == 1 ? 0.5F : 1.0F);
    const auto reduce = b.ExpertReduce(down, reduce_weights, ids, gathered(sd));
    if (mutation == 4) b.SetComponent(2);
    const auto shared = b.MatMul(b.Weight(F32({8, 8}), W(6)), x);
    b.SetComponent(1);
    TensorId out{};
    if (mutation == 2) {
      out = b.Add(reduce, x);  // a residual add alone
    } else if (gated) {
      const auto logit = b.Input(F32({1, 3}));
      out = b.Add(reduce, b.Mul(shared, b.Unary(logit, ir::UnaryFn::kSigmoid)));
    } else {
      out = b.Add(reduce, shared);
    }
    b.Output(b.Add(out, x));
    if (mutation == 2) b.Output(shared);
    auto graph = Finish(b);
    CheckRegisteredRewrite("moe_experts", graph, registry, matches);
    if (!matches) continue;
    CheckMatcherRewrites("moe_experts", graph, registry);
    // The fused node's flag, gate and routing weights.
    const std::array changes{NumericalChange::kNvfp4ExpertIntermediates};
    Policy policy = FixtureNumericalPolicy(graph, {}, changes);
    policy.enabled.emplace_back("moe_experts");
    const SelectionView view(registry, kDevice, policy, false, false);
    const auto rewritten =
        ApplyPatternTable(std::span(FindPattern("moe_experts"), 1), graph, view, nullptr);
    ASSERT_TRUE(rewritten) << rewritten.error().detail;
    const auto fused = std::ranges::find(rewritten->graph.nodes(),
                                         ir::Fused(FusedKind::kMoeExperts), &ir::Node::key);
    ASSERT_NE(fused, rewritten->graph.nodes().end());
    const auto params = fused->Params<ir::MoeExpertsParams>();
    EXPECT_EQ(params.scale_input, scale_input);
    EXPECT_EQ(params.hidden, 5U);
    EXPECT_EQ(fused->source(5).valid(), has_shared);
    EXPECT_EQ(fused->source(6).valid(), gated);
    EXPECT_EQ(rewritten->graph.tensor(fused->src[4]).ne(0), 2U);
    // The tied scale is one source twice.
    EXPECT_EQ(fused->src[7] == fused->src[8], mutation == 3);
  }
}

// moe_experts accepts a computed 1D F32 per-expert down scale (e.g. expert
// scale times NVFP4 tensor scale) and kGeGluTanh without a shared expert.
TEST(PlannerPatternCoverageTest, MoeExpertsTakeComputedDownScaleAndGeGlu) {
  const auto registry = Registry({Fake("test.moe", Any(ir::Fused(FusedKind::kMoeExperts)))});
  ir::Builder b;
  b.SetComponent(1);
  const auto x = b.Input(F32({8, 3}));
  const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
  const auto weights = b.Input(F32({2, 3}));
  const auto sg = b.Weight(F32({4}), W(0));
  const auto su = b.Weight(F32({4}), W(1));
  const auto sd = b.Mul(b.Weight(F32({4}), W(2)), b.Weight(F32({4}), W(6)));
  const auto gathered = [&](TensorId scales) {
    return b.GetRows(b.Repeat(b.Reshape(scales, ir::ShapeOf({1, 4, 1})), ir::ShapeOf({1, 4, 3})),
                     ids);
  };
  const auto input = b.Reshape(x, ir::ShapeOf({8, 1, 3}));
  const auto pair = b.MatMulId(b.Weight(F32({8, 10, 4}), W(3)), input, ids);
  const auto strides = b.tensor(pair).nb;
  const auto gate = b.Mul(b.View(pair, ir::ShapeOf({5, 2, 3}), strides, 0), gathered(sg));
  const auto up = b.Mul(b.View(pair, ir::ShapeOf({5, 2, 3}), strides, 20), gathered(su));
  const auto down = b.MatMulId(b.Weight(F32({5, 8, 4}), W(5)),
                               b.Glu(gate, up, {.kind = ir::GluKind::kGeGluTanh}), ids);
  const auto reduce = b.ExpertReduce(down, weights, ids, gathered(sd));
  b.Output(b.Add(reduce, x));
  auto graph = Finish(b);
  CheckRegisteredRewrite("moe_experts", graph, registry, true);
  CheckMatcherRewrites("moe_experts", graph, registry);
  const std::array changes{NumericalChange::kNvfp4ExpertIntermediates};
  Policy policy = FixtureNumericalPolicy(graph, {}, changes);
  policy.enabled.emplace_back("moe_experts");
  const SelectionView view(registry, kDevice, policy, false, false);
  const auto rewritten =
      ApplyPatternTable(std::span(FindPattern("moe_experts"), 1), graph, view, nullptr);
  ASSERT_TRUE(rewritten) << rewritten.error().detail;
  const auto fused = std::ranges::find(rewritten->graph.nodes(), ir::Fused(FusedKind::kMoeExperts),
                                       &ir::Node::key);
  ASSERT_NE(fused, rewritten->graph.nodes().end());
  const auto params = fused->Params<ir::MoeExpertsParams>();
  EXPECT_EQ(params.glu.kind, ir::GluKind::kGeGluTanh);
  EXPECT_FALSE(params.scale_input);
  EXPECT_FALSE(params.ungated_relu2);
  EXPECT_FALSE(fused->source(5).valid());
  EXPECT_FALSE(fused->source(6).valid());
}

TEST(PlannerPatternCoverageTest, MoeExpertsTakeUngatedRelu2) {
  const auto registry = Registry({Fake("test.moe", Any(ir::Fused(FusedKind::kMoeExperts)))});
  ir::Builder b;
  b.SetComponent(1);
  const auto x = b.Input(F32({8, 3}));
  const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
  const auto weights = b.Input(F32({2, 3}));
  const auto su = b.Weight(F32({4}), W(1));
  const auto sd = b.Weight(F32({4}), W(2));
  const auto gathered = [&](TensorId scales) {
    return b.GetRows(b.Repeat(b.Reshape(scales, ir::ShapeOf({1, 4, 1})), ir::ShapeOf({1, 4, 3})),
                     ids);
  };
  const auto input = b.Reshape(x, ir::ShapeOf({8, 1, 3}));
  const auto up = b.Mul(b.MatMulId(b.Weight(F32({8, 5, 4}), W(3)), input, ids), gathered(su));
  const auto r = b.Unary(up, ir::UnaryFn::kRelu);
  const auto act = b.Mul(r, r);
  const auto down = b.MatMulId(b.Weight(F32({5, 8, 4}), W(5)), act, ids);
  const auto reduce = b.ExpertReduce(down, weights, ids, gathered(sd));
  b.Output(reduce);
  auto graph = Finish(b);
  CheckRegisteredRewrite("moe_experts", graph, registry, true);
  CheckMatcherRewrites("moe_experts", graph, registry);
  const std::array changes{NumericalChange::kNvfp4ExpertIntermediates};
  Policy policy = FixtureNumericalPolicy(graph, {}, changes);
  policy.enabled.emplace_back("moe_experts");
  const SelectionView view(registry, kDevice, policy, false, false);
  const auto rewritten =
      ApplyPatternTable(std::span(FindPattern("moe_experts"), 1), graph, view, nullptr);
  ASSERT_TRUE(rewritten) << rewritten.error().detail;
  const auto fused = std::ranges::find(rewritten->graph.nodes(), ir::Fused(FusedKind::kMoeExperts),
                                       &ir::Node::key);
  ASSERT_NE(fused, rewritten->graph.nodes().end());
  const auto params = fused->Params<ir::MoeExpertsParams>();
  EXPECT_TRUE(params.ungated_relu2);
  EXPECT_EQ(params.hidden, 5U);
  EXPECT_FALSE(params.scale_input);
  EXPECT_FALSE(fused->source(5).valid());
  EXPECT_FALSE(fused->source(6).valid());
  EXPECT_FALSE(fused->source(7).valid());
  EXPECT_TRUE(fused->source(8).valid());
  EXPECT_TRUE(fused->source(9).valid());
}

TEST(PlannerPatternCoverageTest, MoeExpertsTakeUnscaledMxfp8Experts) {
  const auto registry = Registry({Fake("test.mxfp8_moe", Any(ir::Fused(FusedKind::kMoeExperts)))});
  ir::Builder b;
  b.SetComponent(1);
  const auto x = b.Input(F32({128, 24}));
  const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({4, 24})));
  const auto weights = b.Input(F32({4, 24}));
  auto w13_fmt = ir::Dense(Encoding::kMxfp8, ir::ShapeOf({128, 256, 8}));
  w13_fmt.layout = format::Layout::kScaleAtoms;
  auto w2_fmt = ir::Dense(Encoding::kMxfp8, ir::ShapeOf({128, 128, 8}));
  w2_fmt.layout = format::Layout::kScaleAtoms;
  auto w13_ref = W(1);
  w13_ref.expert_array = true;
  auto w2_ref = W(2);
  w2_ref.expert_array = true;
  const auto input = b.Reshape(x, ir::ShapeOf({128, 1, 24}));
  const auto pair = b.MatMulId(b.Weight(w13_fmt, w13_ref), input, ids);
  const auto nb = b.tensor(pair).nb;
  const auto half = ir::ShapeOf({128, 4, 24});
  const std::array<std::uint64_t, 4> strides{nb[0], nb[1], nb[2], nb[2] * 24};
  const auto gate = b.View(pair, half, strides, 0);
  const auto up = b.View(pair, half, strides, 128 * nb[0]);
  const auto act =
      b.Glu(gate, up, {.kind = ir::GluKind::kSwiGluSoftcap, .limit = 7.0F, .up_limit = 7.0F});
  const auto down = b.MatMulId(b.Weight(w2_fmt, w2_ref), act, ids);
  const auto reduce = b.ExpertReduce(down, weights, ids, {});
  b.Output(reduce);
  auto graph = Finish(b);
  const std::array changes{NumericalChange::kMxfp8ProductInput};
  Policy policy = FixtureNumericalPolicy(graph, {}, changes);
  policy.enabled.emplace_back("moe_experts");
  const SelectionView view(registry, kDevice, policy, false, false);
  const auto rewritten =
      ApplyPatternTable(std::span(FindPattern("moe_experts"), 1), graph, view, nullptr);
  ASSERT_TRUE(rewritten) << rewritten.error().detail;
  const auto fused = std::ranges::find(rewritten->graph.nodes(), ir::Fused(FusedKind::kMoeExperts),
                                       &ir::Node::key);
  ASSERT_NE(fused, rewritten->graph.nodes().end());
  const auto params = fused->Params<ir::MoeExpertsParams>();
  EXPECT_EQ(params.glu.kind, ir::GluKind::kSwiGluSoftcap);
  EXPECT_EQ(params.hidden, 128U);
  EXPECT_FALSE(params.scale_input);
  EXPECT_FALSE(params.ungated_relu2);
  EXPECT_FALSE(fused->source(5).valid());
  EXPECT_FALSE(fused->source(6).valid());
  EXPECT_FALSE(fused->source(7).valid());
  EXPECT_FALSE(fused->source(8).valid());
  EXPECT_FALSE(fused->source(9).valid());
}

// routed_experts takes components/moe.cc EmitExperts' gated, separate form
// whose only scale is the reduce's (with or without that scale, and with or
// without expert biases and 128-padded trellis pad/slice pairs), and nothing
// else: a gate or up product scale, a stacked gate_up, a reduce over other ids
// or an observed intermediate keep their other forms.
TEST(PlannerPatternCoverageTest, RoutedExpertsTakeOnlyTheUnbiasedSeparateForm) {
  const auto registry = Registry({Fake("test.routed", Any(ir::Fused(FusedKind::kRoutedExperts)))});
  for (unsigned mutation = 0; mutation != 8; ++mutation) {
    SCOPED_TRACE(mutation);
    ir::Builder b;
    b.SetComponent(1);
    const auto x = b.Input(F32({8, 3}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
    const auto other_ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 3})));
    const auto weights = b.Input(F32({2, 3}));
    // Mutation 7: a source-encoded scale, converted to F32 (F32Parameters).
    const auto scale = mutation == 7
                           ? b.Convert(b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({4})), W(0)),
                                       Encoding::kF32)
                           : b.Weight(F32({4}), W(0));
    const auto gathered = [&](TensorId scales, TensorId selected) {
      return b.GetRows(b.Repeat(b.Reshape(scales, ir::ShapeOf({1, 4, 1})), ir::ShapeOf({1, 4, 3})),
                       selected);
    };
    const auto input = b.Reshape(x, ir::ShapeOf({8, 1, 3}));
    TensorId gate, up;
    if (mutation == 4) {
      const auto pair = b.MatMulId(b.Weight(F32({8, 10, 4}), W(3)), input, ids);
      const auto strides = b.tensor(pair).nb;
      gate = b.View(pair, ir::ShapeOf({5, 2, 3}), strides, 0);
      up = b.View(pair, ir::ShapeOf({5, 2, 3}), strides, 20);
    } else {
      gate = b.MatMulId(b.Weight(F32({8, 5, 4}), W(3)), input, ids);
      up = b.MatMulId(b.Weight(F32({8, 5, 4}), W(4)), input, ids);
    }
    if (mutation == 2) gate = b.Mul(gate, gathered(b.Weight(F32({4}), W(1)), ids));
    if (mutation == 3) {
      const std::array<TensorId, 3> sources{up, b.Weight(F32({5, 4}), W(2)), ids};
      up = b.Fused(FusedKind::kAddId, sources).ids[0];
    }
    const auto activated = b.Glu(gate, up, {.kind = ir::GluKind::kGeGluTanh});
    const auto down = b.MatMulId(b.Weight(F32({5, 8, 4}), W(5)), activated, ids);
    const auto reduce = b.ExpertReduce(down, weights, mutation == 5 ? other_ids : ids,
                                       mutation == 1 ? TensorId{} : gathered(scale, ids));
    b.Output(reduce);
    if (mutation == 6) b.Output(activated);
    auto graph = Finish(b);
    const bool matches = mutation <= 1 || mutation == 3 || mutation == 7;
    CheckRegisteredRewrite("routed_experts", graph, registry, matches);
    if (matches) CheckMatcherRewrites("routed_experts", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, RoutedExpertsMatchesPaddedBiasedSwiGluOai) {
  const auto registry = Registry({Fake("test.routed", Any(ir::Fused(FusedKind::kRoutedExperts)))});
  ir::Builder b;
  b.SetComponent(1);
  constexpr std::uint64_t kW = 12, kWPad = 16, kF = 10, kFPad = 16, kE = 4, kU = 2, kT = 3;
  const auto x = b.Input(F32({kW, kT}));
  const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kU, kT})));
  const auto weights = b.Input(F32({kU, kT}));
  const auto pad_dim0 = [&](TensorId t, std::uint64_t target) {
    ir::PadParams p{};
    p.hi[0] = static_cast<std::uint32_t>(target - b.tensor(t).ne(0));
    return b.Pad(t, p);
  };
  const auto slice_dim0 = [&](TensorId t, std::uint64_t target) {
    const auto td = b.tensor(t);
    const auto shape = ir::ShapeOf({target, td.ne(1), td.ne(2), td.ne(3)});
    const std::array<std::uint64_t, 4> nb{td.nb[0], td.nb[1], td.nb[2], td.nb[2] * td.ne(2)};
    return b.Cont(b.View(t, shape, nb, 0));
  };
  const auto add_f16_bias = [&](TensorId t, std::uint64_t dim, std::uint16_t role) {
    const auto raw = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({dim, kE})), W(role));
    const auto cv = b.Convert(raw, Encoding::kF32);
    const auto flat = b.Reshape(cv, ir::ShapeOf({dim, kE}));
    const std::array<TensorId, 3> sources{t, flat, ids};
    return b.Fused(FusedKind::kAddId, sources).ids[0];
  };
  const auto in = pad_dim0(b.Reshape(x, ir::ShapeOf({kW, 1, kT})), kWPad);
  auto g = slice_dim0(b.MatMulId(b.Weight(F32({kWPad, kFPad, kE}), W(0)), in, ids), kF);
  auto u = slice_dim0(b.MatMulId(b.Weight(F32({kWPad, kFPad, kE}), W(1)), in, ids), kF);
  g = add_f16_bias(g, kF, 3);
  u = add_f16_bias(u, kF, 4);
  const auto act = pad_dim0(b.Glu(g, u, {.kind = ir::GluKind::kSwiGluOai, .limit = 7.0F}), kFPad);
  auto d = slice_dim0(b.MatMulId(b.Weight(F32({kFPad, kWPad, kE}), W(2)), act, ids), kW);
  d = add_f16_bias(d, kW, 5);
  const auto out = b.ExpertReduce(d, weights, ids, TensorId{});
  b.Output(out);
  auto graph = Finish(b);
  CheckRegisteredRewrite("routed_experts", graph, registry, true);
  CheckMatcherRewrites("routed_experts", graph, registry);
}

TEST(PlannerPatternCoverageTest, QkAttentionKeepsMaskSemanticsAndProductReaders) {
  std::vector<ex::Implementation> implementations;
  for (const auto op : {Op::kMatMul, Op::kConvert})
    implementations.push_back(Fake(std::string(ir::OpName(op)), Any(ir::Primitive(op))));
  for (const auto kind : {FusedKind::kRmsNormMulRopeSections, FusedKind::kAttentionMaskPack,
                          FusedKind::kRopeTable, FusedKind::kQkAttention})
    implementations.push_back(Fake(std::string(ir::FusedKindName(kind)), Any(ir::Fused(kind))));
  const auto registry = Registry(std::move(implementations));
  const Pattern* qk_pattern = FindPattern("qk_attention");
  ASSERT_NE(qk_pattern, nullptr);
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    b.SetComponent(1);
    const auto x = b.Input(F32({8, 17}));
    const auto positions = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({17})));
    const auto norm = b.Weight(F32({4}), W(0));
    const auto mask = b.Input(F32({17, 17}));
    std::array<TensorId, 3> heads;
    for (std::uint16_t i = 0; i < heads.size(); ++i) {
      const auto weight = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({8, 8})), W(i + 1));
      const auto product = b.MatMul(weight, x);
      if (mutation == 2 && i == 0) b.Output(product);
      auto h = b.Reshape(product, ir::ShapeOf({4, 2, 17}));
      if (i != 2) {
        h = b.Fused(FusedKind::kRmsNormMulRopeSections, std::array{h, norm, positions},
                    ir::RopeSectionsParams{.eps = 1e-6F, .sections = 1, .dims = {4, 0, 0}})[0];
      }
      h = b.Permute(h, {0, 2, 1, 3});
      heads[i] = i != 2 ? b.Cont(h) : h;
    }
    b.Output(b.Attention(heads[0], heads[1], heads[2], mask, {},
                         {.scale = 0.5F, .softcap = mutation == 1 ? 2.0F : 0.0F}));
    auto graph = Finish(b);
    CheckRegisteredRewrite("qk_attention", graph, registry, mutation == 0);
    if (mutation == 0) {
      std::vector<NumericalChange> changes;
      if (qk_pattern->numerical_change) changes.push_back(*qk_pattern->numerical_change);
      Policy policy = FixtureNumericalPolicy(graph, {}, changes);
      policy.enabled = {"qk_attention"};
      Canonicalize(policy);
      const SelectionView view(registry, kDevice, policy, false, false);
      const MatchContext context(graph, view, nullptr);
      const auto anchor =
          std::ranges::find(graph.nodes(), ir::Primitive(Op::kAttention), &ir::Node::key);
      ASSERT_NE(anchor, graph.nodes().end());
      const auto index = static_cast<std::uint32_t>(anchor - graph.nodes().begin());
      ASSERT_TRUE(qk_pattern->match(context, ir::NodeId{index}));
      const auto rewritten = ApplyPatternTable(std::span(qk_pattern, 1), graph, view);
      ASSERT_TRUE(rewritten) << rewritten.error().detail;
      ASSERT_EQ(rewritten->applied.size(), 1U);
      EXPECT_EQ(rewritten->applied.front().pattern, "qk_attention");
    }
  }
}

TEST(PlannerPatternCoverageTest, PairedAndFloatingGluPreserveSharedInputAndVisibleProducts) {
  for (const std::string_view name : {"paired_glu_products", "float_mul_mat_glu"}) {
    const auto kind =
        name == "paired_glu_products" ? FusedKind::kPreparedProducts : FusedKind::kMatMulGlu;
    const auto registry = Registry({Fake("test.pair", Any(ir::Fused(kind)))});
    for (unsigned mutation = 0; mutation != 3; ++mutation) {
      ir::Builder b;
      const auto x = b.Input(F32({8, 2}));
      const auto other = b.Input(F32({8, 2}));
      const auto wg = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({8, 4})), W(0));
      const auto wu = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({8, 4})), W(1));
      const auto gate = b.MatMul(wg, x);
      const auto up = b.MatMul(wu, mutation == 1 ? other : x);
      b.Output(b.Glu(gate, up, {}));
      if (mutation == 2) b.Output(gate);
      auto graph = Finish(b);
      CheckRegisteredRewrite(name, graph, registry, mutation == 0);
      if (mutation == 0 && name == "paired_glu_products")
        CheckMatcherRewrites(name, graph, registry);
    }
  }
}

TEST(PlannerPatternTest, OwnerAttentionMultiCarrierCohortRewritesIntoGroups) {
  const auto registry = Registry({Fake("test.owners", Any(ir::Fused(FusedKind::kOwnerAttention)))});
  ir::Builder b;
  b.SetJoined();
  constexpr std::uint32_t kCohort = 6;
  const auto joined = b.Input(F32({4, 2, kCohort}));
  std::vector<TensorId> outputs(kCohort), masks(kCohort);
  for (std::uint8_t owner = 0; owner != kCohort; ++owner) {
    b.SetOwner(owner);
    const auto qpos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
    const auto cells = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({4})));
    masks[owner] = b.MaskBuild(qpos, cells, 1, {.exact_rows = true});
  }
  for (std::uint8_t owner = 0; owner != kCohort; ++owner) {
    b.SetOwner(owner);
    const auto cache_format = ir::Dense(Encoding::kF16, ir::ShapeOf({4, 2, 4}));
    const auto k = b.State(cache_format, {.tensor = 0, .segment = owner});
    const auto v = b.State(cache_format, {.tensor = 1, .segment = owner});
    const auto qview = b.View(joined, ir::ShapeOf({4, 2, 1}), b.tensor(joined).nb, owner * 32);
    const auto key = b.View(k, ir::ShapeOf({4, 2, 4}), b.tensor(k).nb, 0);
    const auto value = b.View(v, ir::ShapeOf({4, 2, 4}), b.tensor(v).nb, 0);
    const auto q = b.Permute(qview, {0, 2, 1, 3});
    const auto attention =
        b.Attention(q, b.Permute(key, {0, 2, 1, 3}), b.Permute(value, {0, 2, 1, 3}), masks[owner],
                    {}, {.scale = 0.5F});
    outputs[owner] = b.Reshape(attention, ir::ShapeOf({8, 1}));
  }
  b.SetJoined();
  TensorId cat = outputs[0];
  for (std::size_t i = 1; i < kCohort; ++i) cat = b.Concat(cat, outputs[i], 1);
  b.Output(cat);
  auto graph = Finish(b);
  StepShape shape;
  shape.phase = Phase::kDecode;
  for (std::uint32_t i = 0; i < kCohort; ++i) {
    shape.segments.push_back({.slot = static_cast<std::uint8_t>(i), .rows = 1, .outputs = 1});
  }
  CheckRegisteredRewrite("owner_attention", graph, registry, true, &shape);
}

TEST(PlannerPatternTest, OwnerAttentionFusesFp8MlaDecodeAndVerifyCohorts) {
  const auto registry = Registry({Fake("test.owners", Any(ir::Fused(FusedKind::kOwnerAttention)))});
  constexpr std::uint32_t kOwners = 4;
  constexpr std::uint64_t kKd = 576;
  constexpr std::uint64_t kVd = 512;
  constexpr std::uint64_t kHeads = 8;
  constexpr std::uint64_t kFp8CellBytes = 656;

  const auto run_case = [&](std::uint32_t rows, Phase phase, bool mla_fp8_split,
                            bool expect_fused) {
    ir::Builder b;
    b.SetJoined();
    const auto joined = b.Input(F32({kKd, kHeads, static_cast<std::uint64_t>(rows) * kOwners}));
    std::vector<TensorId> outputs(kOwners), masks(kOwners);
    const std::array<std::uint64_t, kOwners> reads = {16, 24, 32, 20};
    for (std::uint8_t owner = 0; owner != kOwners; ++owner) {
      b.SetOwner(owner);
      const auto qpos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({rows})));
      const auto cells = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({reads[owner]})));
      masks[owner] = b.MaskBuild(qpos, cells, rows, {.exact_rows = true});
    }
    const auto q_nb = b.tensor(joined).nb;
    for (std::uint8_t owner = 0; owner != kOwners; ++owner) {
      b.SetOwner(owner);
      format::TensorFormat cache_format =
          ir::Dense(Encoding::kF8E4M3, ir::ShapeOf({kFp8CellBytes, 1, reads[owner]}));
      cache_format.params.mla_fp8_split = mla_fp8_split;
      const auto latents = b.State(cache_format, {.tensor = 0, .segment = owner});
      const auto qview = b.View(joined, ir::ShapeOf({kKd, kHeads, rows}), q_nb,
                                static_cast<std::uint64_t>(owner) * rows * q_nb[2]);
      const std::array<std::uint64_t, format::kMaxDims> k_nb = {1, kKd, kFp8CellBytes,
                                                                kFp8CellBytes * reads[owner]};
      const std::array<std::uint64_t, format::kMaxDims> v_nb = {1, kVd, kFp8CellBytes,
                                                                kFp8CellBytes * reads[owner]};
      const auto key = b.View(latents, ir::ShapeOf({kKd, 1, reads[owner], 1}), k_nb, 0);
      const auto value = b.View(latents, ir::ShapeOf({kVd, 1, reads[owner], 1}), v_nb, 0);
      const auto q = b.Permute(qview, {0, 2, 1, 3});
      const auto attention =
          b.Attention(q, b.Permute(key, {0, 2, 1, 3}), b.Permute(value, {0, 2, 1, 3}), masks[owner],
                      {}, {.scale = 0.125F});
      outputs[owner] = b.Reshape(attention, ir::ShapeOf({kVd * kHeads, rows}));
    }
    b.SetJoined();
    TensorId cat = outputs[0];
    for (std::size_t i = 1; i < kOwners; ++i) cat = b.Concat(cat, outputs[i], 1);
    b.Output(cat);
    auto graph = Finish(b);
    StepShape shape;
    shape.phase = phase;
    for (std::uint32_t i = 0; i < kOwners; ++i) {
      shape.segments.push_back(
          {.slot = static_cast<std::uint8_t>(i), .rows = rows, .outputs = rows});
    }
    CheckRegisteredRewrite("owner_attention", graph, registry, expect_fused, &shape);
  };

  run_case(/*rows=*/1U, Phase::kDecode, /*mla_fp8_split=*/true, /*expect_fused=*/true);
  run_case(/*rows=*/4U, Phase::kVerify, /*mla_fp8_split=*/true, /*expect_fused=*/true);
  run_case(/*rows=*/8U, Phase::kVerify, /*mla_fp8_split=*/true, /*expect_fused=*/true);
  run_case(/*rows=*/4U, Phase::kVerify, /*mla_fp8_split=*/false, /*expect_fused=*/false);
}

TEST(PlannerPatternTest, OwnerAttentionHybridSwaAndGlobalLayersIsolatePerLayerParams) {
  std::vector<ex::Implementation> impls = Everything();
  impls.push_back(Fake("t.mask", Any(ir::Primitive(Op::kMaskBuild))));
  impls.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  impls.push_back(Fake("test.owners", Any(ir::Fused(FusedKind::kOwnerAttention))));
  const auto registry = Registry(std::move(impls));
  ir::Builder b;
  b.SetJoined();
  const auto joined0 = b.Input(F32({4, 2, 2}));
  const auto joined1 = b.Input(F32({4, 2, 2}));
  const auto sink0 = b.Weight(F32({2}), W(0));
  std::array<TensorId, 2> masks0{}, masks1{}, out0{}, out1{};
  for (std::uint8_t owner = 0; owner != 2; ++owner) {
    b.SetOwner(owner);
    const auto qpos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
    const auto cells0 = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({4})));
    const auto cells1 = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({4})));
    masks0[owner] = b.MaskBuild(qpos, cells0, 1,
                                {.kind = ir::MaskKind::kWindow, .exact_rows = true, .window = 128});
    masks1[owner] = b.MaskBuild(qpos, cells1, 1, {.exact_rows = true});
  }
  // Layer 0: SWA (window = 128) with attention sinks.
  for (std::uint8_t owner = 0; owner != 2; ++owner) {
    b.SetOwner(owner);
    const auto cache_format = ir::Dense(Encoding::kF16, ir::ShapeOf({4, 2, 4}));
    const auto k = b.State(cache_format, {.tensor = 0, .segment = owner});
    const auto v = b.State(cache_format, {.tensor = 1, .segment = owner});
    const auto qview = b.View(joined0, ir::ShapeOf({4, 2, 1}), b.tensor(joined0).nb, owner * 32);
    const auto key = b.View(k, ir::ShapeOf({4, 2, 4}), b.tensor(k).nb, 0);
    const auto value = b.View(v, ir::ShapeOf({4, 2, 4}), b.tensor(v).nb, 0);
    const auto attention = b.Attention(b.Permute(qview, {0, 2, 1, 3}), b.Permute(key, {0, 2, 1, 3}),
                                       b.Permute(value, {0, 2, 1, 3}), masks0[owner], sink0,
                                       {.scale = 0.5F, .window = 128, .sinks = true});
    out0[owner] = b.Reshape(attention, ir::ShapeOf({8, 1}));
  }
  b.SetJoined();
  b.Output(b.Concat(out0[0], out0[1], 1));
  // Layer 1: global attention (window = 0) with no sinks.
  for (std::uint8_t owner = 0; owner != 2; ++owner) {
    b.SetOwner(owner);
    const auto cache_format = ir::Dense(Encoding::kF16, ir::ShapeOf({4, 2, 4}));
    const auto k = b.State(cache_format, {.tensor = 2, .segment = owner});
    const auto v = b.State(cache_format, {.tensor = 3, .segment = owner});
    const auto qview = b.View(joined1, ir::ShapeOf({4, 2, 1}), b.tensor(joined1).nb, owner * 32);
    const auto key = b.View(k, ir::ShapeOf({4, 2, 4}), b.tensor(k).nb, 0);
    const auto value = b.View(v, ir::ShapeOf({4, 2, 4}), b.tensor(v).nb, 0);
    const auto attention =
        b.Attention(b.Permute(qview, {0, 2, 1, 3}), b.Permute(key, {0, 2, 1, 3}),
                    b.Permute(value, {0, 2, 1, 3}), masks1[owner], {}, {.scale = 0.25F});
    out1[owner] = b.Reshape(attention, ir::ShapeOf({8, 1}));
  }
  b.SetJoined();
  b.Output(b.Concat(out1[0], out1[1], 1));
  auto graph = Finish(b);
  StepShape shape;
  shape.phase = Phase::kDecode;
  shape.segments.push_back({.slot = 0, .rows = 1, .outputs = 1});
  shape.segments.push_back({.slot = 1, .rows = 1, .outputs = 1});
  const StepPlan planned = PlanOf(graph.Clone(), registry, {}, PlanOptions{.shape = &shape});
  EXPECT_EQ(std::ranges::count(Patterns(planned), "owner_attention"), 1);
  std::vector<const ir::Node*> fused_nodes;
  for (const ir::Node& n : planned.graph.nodes()) {
    if (n.key == ir::Fused(FusedKind::kOwnerAttention)) {
      fused_nodes.push_back(&n);
    }
  }
  ASSERT_EQ(fused_nodes.size(), 2U);
  const auto p0 = fused_nodes[0]->Params<ir::OwnerAttnParams>();
  const auto p1 = fused_nodes[1]->Params<ir::OwnerAttnParams>();
  EXPECT_EQ(p0.attn.window, 128U);
  EXPECT_FLOAT_EQ(p0.attn.scale, 0.5F);
  EXPECT_TRUE(p0.attn.sinks);
  EXPECT_EQ(fused_nodes[0]->nsrc, 7U);  // q, mask, 2*k, 2*v, sink
  EXPECT_EQ(p1.attn.window, 0U);
  EXPECT_FLOAT_EQ(p1.attn.scale, 0.25F);
  EXPECT_FALSE(p1.attn.sinks);
  EXPECT_EQ(fused_nodes[1]->nsrc, 6U);  // q, mask, 2*k, 2*v (no sink)
}

TEST(PlannerPatternTest, OwnerAttentionAcceptsWholeRootReshapeQueries) {
  const auto registry = Registry({Fake("test.owners", Any(ir::Fused(FusedKind::kOwnerAttention)))});
  constexpr std::uint32_t kOwners = 4;
  constexpr std::uint64_t kKd = 4, kHeads = 2, kCells = 4, kEl = 4;
  StepShape shape;
  shape.phase = Phase::kDecode;
  for (std::uint32_t o = 0; o < kOwners; ++o) {
    shape.segments.push_back({.slot = static_cast<std::uint8_t>(o), .rows = 1, .outputs = 1});
  }

  // Case 0: whole-root zero-offset Reshape of q_full [kd*heads, owners] -> [kd, heads, owners]
  //         (Nemotron-H NoPE attention) must match owner_attention.
  // Case 1: Reshape of a partial slice (fewer elements than root) must be rejected.
  // Case 2: Reshape of a non-zero-offset view must be rejected.
  for (int mode = 0; mode < 3; ++mode) {
    ir::Builder b;
    b.SetJoined();
    ir::TensorId joined{};
    if (mode == 0) {
      const auto q_full = b.Input(F32({kKd * kHeads, kOwners}));
      joined = b.Reshape(q_full, ir::ShapeOf({kKd, kHeads, kOwners}));
    } else if (mode == 1) {
      const auto qkv = b.Input(F32({kKd * kHeads * 2, kOwners}));
      const auto q_slice = b.View(
          qkv, ir::ShapeOf({kKd * kHeads, kOwners}),
          {kEl, kKd * kHeads * kEl, kKd * kHeads * kOwners * kEl, kKd * kHeads * kOwners * kEl}, 0);
      joined = b.Reshape(q_slice, ir::ShapeOf({kKd, kHeads, kOwners}));
    } else {
      const auto qkv = b.Input(F32({kKd * kHeads, kOwners * 2}));
      const auto q_slice = b.View(
          qkv, ir::ShapeOf({kKd * kHeads, kOwners}),
          {kEl, kKd * kHeads * kEl, kKd * kHeads * kOwners * kEl, kKd * kHeads * kOwners * kEl},
          kKd * kHeads * kOwners * kEl);
      joined = b.Reshape(q_slice, ir::ShapeOf({kKd, kHeads, kOwners}));
    }
    std::array<TensorId, kOwners> outputs{}, masks{};
    for (std::uint8_t owner = 0; owner != kOwners; ++owner) {
      b.SetOwner(owner);
      const auto qpos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
      const auto cells = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kCells})));
      masks[owner] = b.MaskBuild(qpos, cells, 1, {.exact_rows = true});
    }
    for (std::uint8_t owner = 0; owner != kOwners; ++owner) {
      b.SetOwner(owner);
      const auto cache_format = ir::Dense(Encoding::kF16, ir::ShapeOf({kKd, kHeads, kCells}));
      const auto k = b.State(cache_format, {.tensor = 0, .segment = owner});
      const auto v = b.State(cache_format, {.tensor = 1, .segment = owner});
      const auto qview = b.View(joined, ir::ShapeOf({kKd, kHeads, 1}), b.tensor(joined).nb,
                                owner * b.tensor(joined).nb[2]);
      const auto key = b.View(k, ir::ShapeOf({kKd, kHeads, kCells}), b.tensor(k).nb, 0);
      const auto value = b.View(v, ir::ShapeOf({kKd, kHeads, kCells}), b.tensor(v).nb, 0);
      const auto attention =
          b.Attention(b.Permute(qview, {0, 2, 1, 3}), b.Permute(key, {0, 2, 1, 3}),
                      b.Permute(value, {0, 2, 1, 3}), masks[owner], {}, {.scale = 0.5F});
      outputs[owner] = b.Reshape(attention, ir::ShapeOf({kKd * kHeads, 1}));
    }
    b.SetJoined();
    TensorId cat = outputs[0];
    for (std::uint32_t owner = 1; owner != kOwners; ++owner) {
      cat = b.Concat(cat, outputs[owner], 1);
    }
    b.Output(cat);
    auto graph = Finish(b);
    CheckRegisteredRewrite("owner_attention", graph, registry, mode == 0, &shape);
    if (mode == 0) {
      const Policy default_policy{};
      const SelectionView view(registry, kDevice, default_policy, false, false);
      auto planned =
          ApplyPatternTable(std::span(FindPattern("owner_attention"), 1), graph, view, &shape);
      ASSERT_TRUE(planned) << planned.error().detail;
      int owner_attn_nodes = 0;
      for (const auto& node : planned->graph.nodes()) {
        if (node.key == ir::Fused(FusedKind::kOwnerAttention)) {
          ++owner_attn_nodes;
          EXPECT_EQ(node.Params<ir::OwnerAttnParams>().owners, kOwners);
        }
      }
      EXPECT_EQ(owner_attn_nodes, 1);
    }
  }
}

TEST(PlannerPatternTest, OwnerAttentionAcceptsZeroCopyPermutedQueries) {
  const auto registry = Registry({Fake("test.owners", Any(ir::Fused(FusedKind::kOwnerAttention)))});
  constexpr std::uint32_t kOwners = 4;
  constexpr std::uint64_t kKd = 512, kVd = 512, kHeads = 8, kCells = 64, kEl = 4;

  // Mode 0: C4 decode (rows=1) with zero-copy q_lat = Permute(q_abs, {0, 2, 1, 3}) -> fuses.
  // Mode 1: C4 MLA verify (rows=4) with zero-copy q_lat = Permute(q_abs, {0, 2, 1, 3}) -> fuses.
  // Mode 2: wrong permute axes ({0, 1, 2, 3} over a non-contiguous view) -> rejected.
  for (int mode = 0; mode < 3; ++mode) {
    const std::uint64_t rows = mode == 1 ? 4 : 1;
    StepShape shape;
    shape.phase = Phase::kDecode;
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      shape.segments.push_back({.slot = static_cast<std::uint8_t>(o),
                                .rows = static_cast<std::uint32_t>(rows),
                                .outputs = static_cast<std::uint32_t>(rows)});
    }

    ir::Builder b;
    b.SetJoined();
    ir::TensorId joined{};
    if (mode < 2) {
      const auto q_abs = b.Input(F32({kKd, rows * kOwners, kHeads, 1}));
      joined = b.Permute(q_abs, {0, 2, 1, 3});
    } else {
      const auto q_raw = b.Input(F32({kKd, kHeads, rows * kOwners * 2, 1}));
      const auto q_strided = b.View(
          q_raw, ir::ShapeOf({kKd, kHeads, rows * kOwners, 1}),
          {kEl, kKd * kEl, kKd * kHeads * 2 * kEl, kKd * kHeads * 2 * rows * kOwners * kEl}, 0);
      joined = b.Permute(q_strided, {0, 1, 2, 3});
    }
    std::array<TensorId, kOwners> outputs{}, masks{};
    for (std::uint8_t owner = 0; owner != kOwners; ++owner) {
      b.SetOwner(owner);
      const auto qpos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({rows})));
      const auto cells = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kCells})));
      masks[owner] = b.MaskBuild(qpos, cells, rows, {.exact_rows = true});
    }
    for (std::uint8_t owner = 0; owner != kOwners; ++owner) {
      b.SetOwner(owner);
      const auto cache_format = ir::Dense(Encoding::kF16, ir::ShapeOf({kKd, 1, kCells}));
      const auto k = b.State(cache_format, {.tensor = 0, .segment = owner});
      const auto v = b.State(cache_format, {.tensor = 1, .segment = owner});
      const auto qview = b.View(joined, ir::ShapeOf({kKd, kHeads, rows, 1}), b.tensor(joined).nb,
                                owner * rows * b.tensor(joined).nb[2]);
      const auto key = b.View(k, ir::ShapeOf({kKd, 1, kCells}), b.tensor(k).nb, 0);
      const auto value = b.View(v, ir::ShapeOf({kVd, 1, kCells}), b.tensor(v).nb, 0);
      const auto attention =
          b.Attention(b.Permute(qview, {0, 2, 1, 3}), b.Permute(key, {0, 2, 1, 3}),
                      b.Permute(value, {0, 2, 1, 3}), masks[owner], {}, {.scale = 0.5F});
      outputs[owner] = b.Reshape(attention, ir::ShapeOf({kVd * kHeads, rows}));
    }
    b.SetJoined();
    TensorId cat = outputs[0];
    for (std::uint32_t owner = 1; owner != kOwners; ++owner) {
      cat = b.Concat(cat, outputs[owner], 1);
    }
    b.Output(cat);
    auto graph = Finish(b);
    CheckRegisteredRewrite("owner_attention", graph, registry, mode < 2, &shape);
    if (mode < 2) {
      const Policy default_policy{};
      const SelectionView view(registry, kDevice, default_policy, false, false);
      auto planned =
          ApplyPatternTable(std::span(FindPattern("owner_attention"), 1), graph, view, &shape);
      ASSERT_TRUE(planned) << planned.error().detail;
      int owner_attn_nodes = 0;
      for (const auto& node : planned->graph.nodes()) {
        if (node.key == ir::Fused(FusedKind::kOwnerAttention)) {
          ++owner_attn_nodes;
          EXPECT_EQ(node.Params<ir::OwnerAttnParams>().owners, kOwners);
          const ir::TensorDesc& packed = planned->graph.tensor(node.src[0]);
          EXPECT_EQ(packed.shape(), ir::ShapeOf({kKd, rows, kHeads, kOwners}));
          const std::array<std::uint64_t, 4> want_nb{kEl, kEl * kKd, kEl * kKd * rows * kOwners,
                                                     kEl * kKd * rows};
          EXPECT_EQ(packed.nb, want_nb);
        }
      }
      EXPECT_EQ(owner_attn_nodes, 1);
    }
  }
}

TEST(PlannerPatternCoverageTest, OwnerAttentionRequiresCompatibleOwnersAndPrivateQueries) {
  const auto registry = Registry({Fake("test.owners", Any(ir::Fused(FusedKind::kOwnerAttention)))});
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    b.SetJoined();
    const auto joined = b.Input(F32({4, 2, 4}));
    std::array<TensorId, 2> outputs, masks;
    // Masks precede all query views: the rewrite joins them once before
    // the layer's owner group begins.
    for (std::uint8_t owner = 0; owner != 2; ++owner) {
      b.SetOwner(owner);
      const auto qpos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2})));
      const auto cells = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({4})));
      masks[owner] = b.MaskBuild(qpos, cells, 2, {.exact_rows = true});
    }
    for (std::uint8_t owner = 0; owner != 2; ++owner) {
      b.SetOwner(owner);
      const auto cache_format = ir::Dense(Encoding::kF16, ir::ShapeOf({4, 2, 4}));
      const auto k = b.State(cache_format, {.tensor = 0, .segment = owner});
      const auto v = b.State(cache_format, {.tensor = 1, .segment = owner});
      const auto qview = b.View(joined, ir::ShapeOf({4, 2, 2}), b.tensor(joined).nb, owner * 64);
      const auto key = b.View(k, ir::ShapeOf({4, 2, 4}), b.tensor(k).nb, 0);
      const auto value = b.View(v, ir::ShapeOf({4, 2, 4}), b.tensor(v).nb, 0);
      const auto q = b.Permute(qview, {0, 2, 1, 3});
      if (mutation == 2 && owner == 0) b.Output(q);
      const auto attention =
          b.Attention(q, b.Permute(key, {0, 2, 1, 3}), b.Permute(value, {0, 2, 1, 3}), masks[owner],
                      {}, {.scale = mutation == 1 && owner == 1 ? 0.25F : 0.5F});
      outputs[owner] = b.Reshape(attention, ir::ShapeOf({8, 2}));
    }
    b.SetJoined();
    b.Output(b.Concat(outputs[0], outputs[1], 1));
    auto graph = Finish(b);
    CheckRegisteredRewrite("owner_attention", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("owner_attention", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, InterleavedNormRopeCannotElideAnObservedNorm) {
  const auto registry = Registry();
  for (const bool observed : {false, true}) {
    ir::Builder b;
    const auto x = b.Input(F32({64, 2, 3}));
    const auto w = b.Weight(F32({64}), W(0));
    const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
    const auto norm = b.RmsNorm(x, 1e-6F);
    b.Output(b.Rope(b.Mul(norm, w), pos, {}, {.mode = ir::RopeMode::kNeox, .dims = 64}));
    if (observed) b.Output(norm);
    auto graph = Finish(b);
    CheckRegisteredRewrite("interleaved_norm_rope", graph, registry, !observed);
    if (!observed) CheckMatcherRewrites("interleaved_norm_rope", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, InverseGroupedProductCannotEraseObservableRotation) {
  const auto registry =
      Registry({Fake("test.inverse", Any(ir::Fused(FusedKind::kInverseRopeGroupedMatMul)))});
  for (const bool observed : {false, true}) {
    ir::Builder b;
    const auto weight = b.Input(F32({128, 384, 2}));
    const auto heads = b.Input(F32({64, 4, 5}));
    const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({5})));
    const auto rotated = b.Rope(
        heads, pos, {}, {.mode = ir::RopeMode::kNormal, .inverse = true, .dims = 32, .offset = 32});
    const auto reshaped = b.Reshape(rotated, ir::ShapeOf({128, 2, 5}));
    const auto low = b.MatMul(weight, b.Permute(reshaped, {0, 2, 1, 3}));
    b.Output(b.Cont(b.Permute(low, {0, 2, 1, 3}), ir::ShapeOf({768, 5})));
    if (observed) b.Output(rotated);
    auto graph = Finish(b);
    CheckRegisteredRewrite("inverse_rope_grouped_mul_mat", graph, registry, !observed);
    if (!observed) CheckMatcherRewrites("inverse_rope_grouped_mul_mat", graph, registry);
  }
}

// Explicit audit inventory: each rewrite/batch registration must name the
// synthetic positive and refusal controls that own its contract. Policy options
// and composites have no matcher and are tested by the policy/selection suites.
// Test names are checked against GTest registration even under a filtered run;
// the normal planner_test run executes every listed control.
TEST(PlannerPatternCoverageTest, I16ProductRequiresOrdinaryQ8ShapeAndExplicitNumericalAuthority) {
  std::vector implementations{Fake("t.product", Any(ir::Primitive(Op::kMatMul)))};
  ex::Capability i16{.op = ir::Primitive(Op::kMatMul),
                     .operands = kProductRules,
                     .shape = {.max_rows = 16, .k_multiple = 32}};
  i16.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBlock32I16F32; };
  i16.accepts = +[](const ex::CapabilityQuery& q) {
    ir::ProductParams params{};
    if (q.params.size() < sizeof(params)) return false;
    std::memcpy(&params, q.params.data(), sizeof(params));
    return params.arithmetic == ir::ProductArithmetic::kBlock32I16F32;
  };
  implementations.push_back(Fake("t.i16", i16));
  const auto registry = Registry(std::move(implementations));
  const auto graph = [](Encoding encoding, std::uint64_t rows, std::uint64_t batches,
                        bool explicit_arithmetic = false) {
    ir::Builder b;
    b.SetOwner(0);
    const auto w =
        b.Weight({.encoding = encoding,
                  .layout = encoding == Encoding::kQ8_0 ? Layout::kGgmlBlocks : Layout::kDense,
                  .shape = ir::ShapeOf({64, 32})},
                 W(0));
    const auto x = b.Input(F32({64, rows, batches}));
    b.Output(
        b.MatMul(w, x,
                 {.arithmetic = explicit_arithmetic ? ir::ProductArithmetic::kBf16F32
                                                    : ir::ProductArithmetic::kImplementation}));
    return Finish(b);
  };
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kBlock32I16ProductInput};
  const auto positive = graph(Encoding::kQ8_0, 2, 1);
  ASSERT_NO_FATAL_FAILURE(
      CheckMatcherRewrites("block32_i16_product", positive, registry, &candidate));
  const auto pattern = FindPattern("block32_i16_product");
  ASSERT_NE(pattern, nullptr);
  const auto planned = PlanOf(positive.Clone(), registry, candidate);
  ASSERT_EQ(planned.applied.size(), 1U);
  EXPECT_EQ(planned.applied[0].pattern, "block32_i16_product");
  EXPECT_TRUE(planned.applied[0].numerical_candidate);
  EXPECT_EQ(Names(planned, registry), (std::vector<std::string>{"t.i16"}));
  const auto defaults = PlanOf(positive.Clone(), registry);
  EXPECT_TRUE(defaults.applied.empty());
  EXPECT_NE(Names(defaults, registry), (std::vector<std::string>{"t.i16"}));
  const SelectionView view(registry, kDevice, candidate, false, false);
  for (const auto& bad :
       std::array{graph(Encoding::kF16, 2, 1), graph(Encoding::kQ8_0, 17, 1),
                  graph(Encoding::kQ8_0, 2, 2), graph(Encoding::kQ8_0, 2, 1, true)}) {
    const MatchContext context(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i)
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
  }
  // A sealed arithmetic request also needs a concrete implementation.
  const auto ordinary = Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul)))});
  const SelectionView no_recipe(ordinary, kDevice, candidate, false, false);
  const MatchContext context(positive, no_recipe);
  for (std::uint32_t i = 0; i < positive.nodes().size(); ++i)
    if (positive.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
      EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
}

// G5: tf32_product seals a float product the graph computes in F32 (F32
TEST(PlannerPatternCoverageTest, SelectedMxfp8InputsRequireAuthorityAndDeclaredFp8Inputs) {
  static constexpr std::array kMxfp8Arr = {Encoding::kMxfp8};
  static constexpr std::array kMxfp8Layouts = {Layout::kSplit, Layout::kScaleAtoms};
  static constexpr std::array kI32Arr = {Encoding::kI32};
  static constexpr std::array kRules = {
      ex::OperandRule{.operand = 0, .encodings = kMxfp8Arr, .layouts = kMxfp8Layouts},
      ex::OperandRule{.operand = 1, .encodings = kF32},
      ex::OperandRule{.operand = 2, .encodings = kI32Arr}};
  std::vector implementations{
      Fake("t.experts", Any(ir::Primitive(Op::kMatMulId)), ir::Primitive(Op::kMatMulId))};
  ex::Capability cutlass{.op = ir::Primitive(Op::kMatMulId), .operands = kRules};
  cutlass.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kMxfp8F32; };
  cutlass.accepts = +[](const ex::CapabilityQuery& q) {
    ir::ProductParams params{};
    if (q.params.size() < sizeof(params)) return false;
    std::memcpy(&params, q.params.data(), sizeof(params));
    return params.arithmetic == ir::ProductArithmetic::kMxfp8F32 && q.policy.options &&
           std::ranges::contains(*q.policy.options, ex::kDeclaredFp8Inputs);
  };
  implementations.push_back(Fake("t.mxfp8_experts", cutlass, ir::Primitive(Op::kMatMulId)));
  const auto registry = Registry(std::move(implementations));

  const auto make_graph = [](Encoding weight_enc, bool expert_array) {
    ir::Builder b;
    b.SetOwner(0);
    format::TensorFormat wf{
        .encoding = weight_enc, .layout = Layout::kSplit, .shape = ir::ShapeOf({256, 128, 4})};
    ir::WeightRef ref = W(0);
    ref.expert_array = expert_array;
    const auto w = b.Weight(wf, ref);
    const auto x = b.Input(F32({256, 1, 32}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 32})));
    b.Output(b.MatMulId(w, x, ids));
    return Finish(b);
  };
  const auto positive = make_graph(Encoding::kMxfp8, true);

  // Granted with D-126 authority + D-130 declared_fp8_inputs.
  Policy granted;
  granted.products.declared_fp8_inputs = true;
  granted.numerical_candidates = {NumericalChange::kMxfp8ProductInput};
  ASSERT_NO_FATAL_FAILURE(
      CheckMatcherRewrites("selected_mxfp8_inputs", positive, registry, &granted));
  const auto planned = PlanOf(positive.Clone(), registry, granted);
  ASSERT_EQ(planned.applied.size(), 1U);
  EXPECT_EQ(planned.applied[0].pattern, "selected_mxfp8_inputs");
  EXPECT_TRUE(planned.applied[0].numerical_candidate);
  EXPECT_EQ(Names(planned, registry), (std::vector<std::string>{"t.mxfp8_experts"}));

  // Refused without D-126 authority (even with declared_fp8_inputs).
  Policy no_auth;
  no_auth.products.declared_fp8_inputs = true;
  const auto ungranted = PlanOf(positive.Clone(), registry, no_auth);
  EXPECT_TRUE(ungranted.applied.empty());
  EXPECT_EQ(Names(ungranted, registry), (std::vector<std::string>{"t.experts"}));

  // Refused with D-126 authority when fp8_activation_encoding = "bf16" opt-out clears
  // declared_fp8_inputs.
  Policy bf16_opt_out;
  bf16_opt_out.products.declared_fp8_inputs = false;
  bf16_opt_out.numerical_candidates = {NumericalChange::kMxfp8ProductInput};
  const auto opted_out = PlanOf(positive.Clone(), registry, bf16_opt_out);
  EXPECT_TRUE(opted_out.applied.empty());
  EXPECT_EQ(Names(opted_out, registry), (std::vector<std::string>{"t.experts"}));

  // Non-expert-array or non-MXFP8 weights do not match.
  const auto pattern = FindPattern("selected_mxfp8_inputs");
  ASSERT_NE(pattern, nullptr);
  const SelectionView view(registry, kDevice, granted, false, false);
  for (const auto& bad :
       std::array{make_graph(Encoding::kMxfp8, false), make_graph(Encoding::kNvfp4, true)}) {
    const MatchContext context(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i) {
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMulId)) {
        EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
      }
    }
  }
}

// weights, or F16/BF16 weights under F32 accumulation) as kTf32F32, only under
// numerical authority and only where an implementation claims that arithmetic.
TEST(PlannerPatternCoverageTest, Tf32ProductRequiresAnF32ProductAndExplicitNumericalAuthority) {
  static constexpr std::array kFloats = {Encoding::kF32, Encoding::kF16, Encoding::kBF16};
  static constexpr std::array kFloatRules = {ex::OperandRule{.operand = 0, .encodings = kFloats},
                                             ex::OperandRule{.operand = 1, .encodings = kF32}};
  std::vector implementations{Fake("t.product", Any(ir::Primitive(Op::kMatMul)))};
  ex::Capability tf32{.op = ir::Primitive(Op::kMatMul), .operands = kFloatRules};
  tf32.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kTf32F32; };
  tf32.accepts = +[](const ex::CapabilityQuery& q) {
    ir::ProductParams params{};
    if (q.params.size() < sizeof(params)) return false;
    std::memcpy(&params, q.params.data(), sizeof(params));
    return params.arithmetic == ir::ProductArithmetic::kTf32F32;
  };
  implementations.push_back(Fake("t.tf32", tf32));
  const auto registry = Registry(std::move(implementations));
  const auto graph = [](Encoding weight, ir::Accumulate accumulate,
                        ir::ProductHint hint = ir::ProductHint::kNone) {
    ir::Builder b;
    b.SetOwner(0);
    const auto w = b.Weight(ir::Dense(weight, ir::ShapeOf({64, 64})), W(0));
    const auto x = b.Input(F32({64, 512}));
    b.Output(b.MatMul(w, x, {.accumulate = accumulate, .hint = hint}));
    return Finish(b);
  };
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kTf32ProductInput};
  for (const auto& positive : std::array{graph(Encoding::kF32, ir::Accumulate::kDefault),
                                         graph(Encoding::kBF16, ir::Accumulate::kF32),
                                         graph(Encoding::kF16, ir::Accumulate::kF32)}) {
    ASSERT_NO_FATAL_FAILURE(CheckMatcherRewrites("tf32_product", positive, registry, &candidate));
    const auto planned = PlanOf(positive.Clone(), registry, candidate);
    ASSERT_EQ(planned.applied.size(), 1U);
    EXPECT_EQ(planned.applied[0].pattern, "tf32_product");
    EXPECT_TRUE(planned.applied[0].numerical_candidate);
    EXPECT_EQ(Names(planned, registry), (std::vector<std::string>{"t.tf32"}));
    // Without authority nothing changes.
    const auto defaults = PlanOf(positive.Clone(), registry);
    EXPECT_TRUE(defaults.applied.empty());
    EXPECT_NE(Names(defaults, registry), (std::vector<std::string>{"t.tf32"}));
  }
  const auto pattern = FindPattern("tf32_product");
  ASSERT_NE(pattern, nullptr);
  const SelectionView view(registry, kDevice, candidate, false, false);
  // BF16 weights in their own compute type, a Hadamard hint, quantized weights.
  for (const auto& bad :
       std::array{graph(Encoding::kBF16, ir::Accumulate::kDefault),
                  graph(Encoding::kF16, ir::Accumulate::kDefault),
                  graph(Encoding::kF32, ir::Accumulate::kDefault, ir::ProductHint::kHadamard)}) {
    const MatchContext context(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i)
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
  }
  // Neither an exact (row-invariant) step nor a step of several one-row owners
  // under owner_row_invariant takes it: each owner keeps its solo arithmetic.
  const auto positive = graph(Encoding::kF32, ir::Accumulate::kDefault);
  {
    const SelectionView exact(registry, kDevice, candidate, /*row_invariant=*/true, false);
    const MatchContext context(positive, exact);
    for (std::uint32_t i = 0; i < positive.nodes().size(); ++i)
      if (positive.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
  }
  Policy owners = candidate;
  owners.enabled = {"owner_row_invariant"};
  const auto one_row_owners = [&](std::uint32_t rows) {
    ir::Builder b;
    b.SetOwner(0);
    const auto w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 64})), W(0));
    b.Output(b.MatMul(w, b.Input(F32({64, 2 * rows}))));
    return Finish(b);
  };
  for (const std::uint32_t rows : {1U, 3U}) {
    StepShape shape{.segments = {{.slot = 0, .rows = rows}, {.slot = 1, .rows = rows}}};
    const auto planned = PlanOf(one_row_owners(rows), registry, owners, {.shape = &shape});
    EXPECT_EQ(planned.applied.empty(), rows == 1) << rows;
  }
  // The arithmetic needs an implementation that claims it.
  const auto ordinary = Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul)))});
  const SelectionView no_recipe(ordinary, kDevice, candidate, false, false);
  const MatchContext context(positive, no_recipe);
  for (std::uint32_t i = 0; i < positive.nodes().size(); ++i)
    if (positive.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
      EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
}

// VEncFA: f16_attention_operands converts a qualified maskless F32 attention's
// K and V to F16 for an implementation of that attention (a flash kernel's),
// only under numerical authority, with no mask, sinks or softcap, and only
// where both conversions and the rewritten attention have an implementation.
TEST(PlannerPatternCoverageTest, F16AttentionOperandsRequireAMasklessQualifiedFlashCandidate) {
  static constexpr std::array kF16 = {Encoding::kF16};
  static constexpr std::array kFlashRules = {ex::OperandRule{.operand = 0, .encodings = kF32},
                                             ex::OperandRule{.operand = 1, .encodings = kF16},
                                             ex::OperandRule{.operand = 2, .encodings = kF16}};
  static constexpr std::array kExactRules = {ex::OperandRule{.operand = 0, .encodings = kF32},
                                             ex::OperandRule{.operand = 1, .encodings = kF32},
                                             ex::OperandRule{.operand = 2, .encodings = kF32}};
  ex::Capability flash{.op = ir::Primitive(Op::kAttention), .operands = kFlashRules};
  flash.accepts = +[](const ex::CapabilityQuery& q) { return q.k == 72 || q.k == 64; };
  const auto registry =
      Registry({Fake("t.convert", Any(ir::Primitive(Op::kConvert))), Fake("t.flash", flash),
                Fake("t.attention", ex::Capability{.op = ir::Primitive(Op::kAttention),
                                                   .operands = kExactRules})});
  // The towers' shape: Q, K [D, pixels, heads], V a transposed view.
  const auto graph = [](std::uint64_t dim, bool mask = false, float softcap = 0) {
    constexpr std::uint64_t kPixels = 64, kHeads = 4;
    ir::Builder b;
    b.SetComponent(1);
    b.SetOwner(0);
    const auto q = b.Input(F32({dim, kPixels, kHeads}));
    const auto k = b.Input(F32({dim, kPixels, kHeads}));
    const auto v = b.Transpose(b.Input(F32({kPixels, dim, kHeads})));
    const auto m =
        mask ? b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kPixels, kPixels}))) : TensorId{};
    b.Output(b.Attention(q, k, v, m, {}, {.scale = 0.125F, .softcap = softcap}));
    return Finish(b);
  };
  const auto positive = graph(72);
  ASSERT_NO_FATAL_FAILURE(CheckMatcherRewrites("f16_attention_operands", positive, registry));
  const auto planned =
      NumericalPlanOf(CloneOf(positive), registry, {}, {NumericalChange::kF16AttentionOperands});
  ASSERT_EQ(planned.applied.size(), 1U);
  EXPECT_EQ(planned.applied[0].pattern, "f16_attention_operands");
  EXPECT_FALSE(planned.applied[0].numerical_candidate);
  EXPECT_EQ(Names(planned, registry),
            (std::vector<std::string>{"t.convert", "t.convert", "t.flash"}));
  // Unqualified: the exact attention stays.
  const auto defaults = PlanOf(positive.Clone(), registry);
  EXPECT_TRUE(defaults.applied.empty());
  EXPECT_EQ(Names(defaults, registry), (std::vector<std::string>{"t.attention"}));
  const auto pattern = FindPattern("f16_attention_operands");
  ASSERT_NE(pattern, nullptr);
  const auto refused = [&](const ir::Graph& bad, const ex::Registry& with) {
    const auto policy =
        FixtureNumericalPolicy(bad, {}, std::array{NumericalChange::kF16AttentionOperands});
    const SelectionView view(with, kDevice, policy, false, false);
    const MatchContext context(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i)
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kAttention) &&
          pattern->match(context, ir::NodeId{i}))
        return false;
    return true;
  };
  // A mask, a softcap, or a head size no flash implementation takes.
  EXPECT_TRUE(refused(graph(72, true), registry));
  EXPECT_TRUE(refused(graph(72, false, 30), registry));
  EXPECT_TRUE(refused(graph(384), registry));
  EXPECT_FALSE(refused(graph(64), registry));
  // Without a conversion's implementation, nothing changes either.
  const auto no_convert =
      Registry({Fake("t.flash", flash),
                Fake("t.attention", ex::Capability{.op = ir::Primitive(Op::kAttention),
                                                   .operands = kExactRules})});
  EXPECT_TRUE(refused(positive, no_convert));
  // Qualified for another head size's graph: not this one's.
  const auto other =
      FixtureNumericalPolicy(graph(64), {}, std::array{NumericalChange::kF16AttentionOperands});
  const SelectionView view(registry, kDevice, other, false, false);
  const MatchContext context(positive, view);
  for (std::uint32_t i = 0; i < positive.nodes().size(); ++i)
    if (positive.node(ir::NodeId{i}).key == ir::Primitive(Op::kAttention))
      EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
}

TEST(PlannerPatternCoverageTest, F16AttentionIntermediatesRequiresMultiRowQualifiedFlashCandidate) {
  static constexpr std::array kF16 = {Encoding::kF16};
  static constexpr std::array kFlashRules = {ex::OperandRule{.operand = 0, .encodings = kF32},
                                             ex::OperandRule{.operand = 1, .encodings = kF16},
                                             ex::OperandRule{.operand = 2, .encodings = kF16}};
  static constexpr std::array kExactRules = {ex::OperandRule{.operand = 0, .encodings = kF32},
                                             ex::OperandRule{.operand = 1, .encodings = kF32},
                                             ex::OperandRule{.operand = 2, .encodings = kF32}};
  ex::Capability flash{.op = ir::Primitive(Op::kAttention), .operands = kFlashRules};
  flash.accepts = +[](const ex::CapabilityQuery& q) { return q.k == 64; };
  const auto registry =
      Registry({Fake("t.convert", Any(ir::Primitive(Op::kConvert))), Fake("t.flash", flash),
                Fake("t.attention", ex::Capability{.op = ir::Primitive(Op::kAttention),
                                                   .operands = kExactRules})});
  const auto graph = [](std::uint64_t q_rows) {
    constexpr std::uint64_t kDim = 64, kKv = 64, kHeads = 4;
    ir::Builder b;
    b.SetComponent(1);
    b.SetOwner(0);
    const auto q = b.Input(F32({kDim, q_rows, kHeads}));
    const auto k = b.Input(F32({kDim, kKv, kHeads}));
    const auto v = b.Transpose(b.Input(F32({kKv, kDim, kHeads})));
    b.Output(b.Attention(q, k, v, {}, {}, {.scale = 0.125F}));
    return Finish(b);
  };
  const auto multi = graph(64);
  const auto planned =
      NumericalPlanOf(CloneOf(multi), registry, {}, {NumericalChange::kF16AttentionIntermediates});
  ASSERT_EQ(planned.applied.size(), 1U);
  EXPECT_EQ(planned.applied[0].pattern, "f16_attention_intermediates");
  EXPECT_EQ(Names(planned, registry),
            (std::vector<std::string>{"t.convert", "t.convert", "t.flash"}));

  // Single-row decode (q_rows < 16) stays on exact attention (avoids per-step KV conversion).
  const auto decode = graph(1);
  const auto planned_dec =
      NumericalPlanOf(CloneOf(decode), registry, {}, {NumericalChange::kF16AttentionIntermediates});
  EXPECT_TRUE(planned_dec.applied.empty());
  EXPECT_EQ(Names(planned_dec, registry), (std::vector<std::string>{"t.attention"}));
}

TEST(PlannerPatternCoverageTest, Tf32AttentionRequiresQualifiedCandidate) {
  static constexpr std::array kExactRules = {ex::OperandRule{.operand = 0, .encodings = kF32},
                                             ex::OperandRule{.operand = 1, .encodings = kF32},
                                             ex::OperandRule{.operand = 2, .encodings = kF32}};
  const auto accepts_tf32 = +[](const ex::CapabilityQuery& q) {
    ir::AttnParams p{};
    if (q.params.size() < sizeof(p)) return false;
    std::memcpy(&p, q.params.data(), sizeof(p));
    return p.tf32;
  };
  const auto accepts_exact = +[](const ex::CapabilityQuery& q) {
    ir::AttnParams p{};
    if (q.params.size() < sizeof(p)) return false;
    std::memcpy(&p, q.params.data(), sizeof(p));
    return !p.tf32;
  };
  const auto registry =
      Registry({Fake("t.tf32_flash", ex::Capability{.op = ir::Primitive(Op::kAttention),
                                                    .operands = kExactRules,
                                                    .accepts = accepts_tf32}),
                Fake("t.exact", ex::Capability{.op = ir::Primitive(Op::kAttention),
                                               .operands = kExactRules,
                                               .accepts = accepts_exact})});
  const auto make_graph = [](float softcap) {
    constexpr std::uint64_t kDim = 72, kKv = 64, kHeads = 8;
    ir::Builder b;
    b.SetComponent(1);
    b.SetOwner(0);
    const auto q = b.Input(F32({kDim, kKv, kHeads}));
    const auto k = b.Input(F32({kDim, kKv, kHeads}));
    const auto v = b.Transpose(b.Input(F32({kKv, kDim, kHeads})));
    b.Output(b.Attention(q, k, v, {}, {}, {.scale = 0.125F, .softcap = softcap}));
    return Finish(b);
  };
  const auto positive = make_graph(0.0F);
  // Without grant or candidate: exact path stays.
  const auto exact_plan = NumericalPlanOf(CloneOf(positive), registry, {}, {});
  EXPECT_TRUE(exact_plan.applied.empty());
  EXPECT_EQ(Names(exact_plan, registry), (std::vector<std::string>{"t.exact"}));
  // With candidate: tf32_attention fires and selects t.tf32_flash.
  const auto tf32_plan =
      NumericalPlanOf(CloneOf(positive), registry, {}, {NumericalChange::kTf32Attention});
  ASSERT_EQ(tf32_plan.applied.size(), 1U);
  EXPECT_EQ(tf32_plan.applied[0].pattern, "tf32_attention");
  EXPECT_EQ(Names(tf32_plan, registry), (std::vector<std::string>{"t.tf32_flash"}));
  // Softcapped attention is refused.
  const auto softcapped = make_graph(50.0F);
  const auto refused =
      NumericalPlanOf(CloneOf(softcapped), registry, {}, {NumericalChange::kTf32Attention});
  EXPECT_TRUE(refused.applied.empty());
}

TEST(PlannerPatternCoverageTest, SharedI16RequiresMultipleUnwrittenIndividuallySealedProducts) {
  auto ordinary = Any(ir::Primitive(Op::kMatMul));
  auto sealed = ordinary;
  sealed.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBlock32I16F32; };
  sealed.accepts = +[](const ex::CapabilityQuery& q) {
    ir::ProductParams p{};
    if (q.params.size() < sizeof(p)) return false;
    std::memcpy(&p, q.params.data(), sizeof(p));
    return p.arithmetic == ir::ProductArithmetic::kBlock32I16F32;
  };
  auto prepared = sealed;
  prepared.op = ir::Fused(ir::FusedKind::kPreparedI16Product);
  const auto registry = Registry({Fake("t.product", ordinary), Fake("t.i16", sealed),
                                  Fake("t.prepare", Any(ir::Fused(ir::FusedKind::kPrepareI16))),
                                  Fake("t.prepared", prepared)});
  const auto graph = [](unsigned readers, bool same_x, bool sealed_input,
                        bool write_between = false) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x = write_between ? b.State(F32({64, 2}), ir::StateRef{}) : b.Input(F32({64, 2}));
    for (unsigned i = 0; i < readers; ++i) {
      if (write_between && i == 1)
        b.CacheStore(x, b.Input(F32({64, 1})),
                     b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1}))));
      const auto w = b.Weight({.encoding = Encoding::kQ8_0,
                               .layout = Layout::kGgmlBlocks,
                               .shape = ir::ShapeOf({64, 32})},
                              W(static_cast<std::uint16_t>(i)));
      const auto input = same_x ? x : b.Input(F32({64, 2}));
      b.Output(b.MatMul(w, input,
                        {.arithmetic = sealed_input ? ir::ProductArithmetic::kBlock32I16F32
                                                    : ir::ProductArithmetic::kImplementation}));
    }
    return Finish(b);
  };
  Policy policy;
  policy.numerical_candidates = {NumericalChange::kBlock32I16ProductInput};
  const auto pattern = FindPattern("shared_i16_inputs");
  ASSERT_NE(pattern, nullptr);
  for (const unsigned readers : {2U, 3U}) {
    const auto positive = graph(readers, true, true);
    ASSERT_NO_FATAL_FAILURE(CheckMatcherRewrites("shared_i16_inputs", positive, registry, &policy));
    const auto planned = PlanOf(graph(readers, true, false), registry, policy);
    EXPECT_EQ(std::ranges::count(Names(planned, registry), "t.prepare"), 1);
    EXPECT_EQ(std::ranges::count(Names(planned, registry), "t.prepared"), readers);
    std::string streamed;
    StreamPlanReport(planned, registry, [&](std::string_view part) { streamed.append(part); });
    const auto bytes = PlanReportInventory::StorageBytes(planned, registry);
    ASSERT_TRUE(bytes);
    const auto snapshot = PlanReportInventory::Capture(planned, registry, *bytes);
    ASSERT_TRUE(snapshot);
    std::string saved;
    snapshot->Stream([&](std::string_view part) { saved.append(part); });
    EXPECT_EQ(saved, streamed);
    EXPECT_NE(streamed.find("\"product_arithmetic\":\"block32_i16_f32\""), std::string::npos);
    EXPECT_TRUE(std::ranges::all_of(planned.applied, [](const auto& a) {
      return a.pattern != "shared_i16_inputs" || a.numerical_candidate;
    }));
  }
  const SelectionView view(registry, kDevice, policy, false, false);
  for (const auto& negative : {graph(1, true, true), graph(2, false, true), graph(2, true, false),
                               graph(2, true, true, true)}) {
    const MatchContext context(negative, view);
    for (std::uint32_t i = 0; i < negative.nodes().size(); ++i)
      if (negative.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
  }
  // The extra pass must be a byte-for-byte semantic/provenance no-op when
  // there is no shared preparation, including existing round1 seals.
  std::vector<Pattern> two_rounds;
  for (const auto& p : llmp::planner::Patterns())
    if (p.round < 2) two_rounds.push_back(p);
  for (const auto& unchanged : {graph(1, true, false), graph(2, false, false)}) {
    const auto before = ApplyPatternTable(two_rounds, unchanged, view);
    const auto after = ApplyPatterns(unchanged, view);
    ASSERT_TRUE(before) << before.error().detail;
    ASSERT_TRUE(after) << after.error().detail;
    EXPECT_EQ(before->graph.Digest(), after->graph.Digest());
    EXPECT_EQ(before->from, after->from);
    EXPECT_EQ(before->tensors, after->tensors);
    ASSERT_EQ(before->applied.size(), after->applied.size());
    for (std::size_t i = 0; i < before->applied.size(); ++i) {
      EXPECT_EQ(before->applied[i].pattern, after->applied[i].pattern);
      EXPECT_EQ(before->applied[i].made, after->applied[i].made);
      EXPECT_EQ(before->applied[i].replaced, after->applied[i].replaced);
    }
  }
  const auto defaults = PlanOf(graph(2, true, false), registry);
  EXPECT_EQ(std::ranges::count(Names(defaults, registry), "t.prepare"), 0);
}

// XM1: the block-FP8 products of one input share one quantization where
// both prepared forms have candidates (prefill rows of a declared-FP8
// weight): one prepare_fp8_rows, each product a prepared_fp8_product at its
// place. Decode rows, other formats, a lone product, a write between and a
// product a round-0 fusion took (product_add) keep their own.
// Q35FUSE: grouped_glu takes a routed gate and up of one reshaped F32 input
// and the same IDs, read only by their GLU, where a mul_mat_id_glu
// candidate takes the rows; otherwise every node keeps its own.
void CheckGroupedGluExpertScales(bool canonical) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.grouped", Any(ir::Fused(FusedKind::kMatMulIdGlu))));
  const auto registry = Registry(std::move(implementations));
  for (bool stacked : {false, true}) {
    SCOPED_TRACE(stacked);
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(F32({256, 64}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 64})));
    const auto in = b.Reshape(x, ir::ShapeOf({256, 1, 64}));
    const format::TensorFormat f{.encoding = Encoding::kNvfp4,
                                 .layout = Layout::kSplit,
                                 .stacked = 1,
                                 .shape = ir::ShapeOf({256, stacked ? 256U : 128U, 4})};
    const auto product = b.MatMulId(b.Weight(f, W(0)), in, ids);
    const auto nb = b.tensor(product).nb;
    const auto half = ir::ShapeOf({128, 2, 64});
    const auto gate = stacked ? b.View(product, half, nb, 0) : product;
    const auto up =
        stacked ? b.View(product, half, nb, 128 * nb[0]) : b.MatMulId(b.Weight(f, W(1)), in, ids);
    const auto scale = [&](TensorId y) {
      auto sc =
          b.Reshape(b.Input(F32({4})), canonical ? ir::ShapeOf({1, 4, 1}) : ir::ShapeOf({1, 1, 4}));
      return b.Mul(y, b.GetRows(b.Repeat(sc, ir::ShapeOf({1, 4, 64})), ids));
    };
    const auto g = scale(gate);
    const auto u = scale(up);
    b.Output(b.Glu(g, u, {.kind = ir::GluKind::kSwiGluClamp, .limit = 7.0F}));
    Policy policy;
    policy.enabled = {"grouped_glu"};
    const auto graph = Finish(b);
    const auto result =
        ApplyPatterns(graph, SelectionView(registry, kDevice, policy, false, false), nullptr);
    ASSERT_TRUE(result) << result.error().detail;
    ASSERT_TRUE(result->dropped.empty()) << result->dropped.front().detail;
    const auto& fused = result->graph.node(result->graph.producer(result->graph.outputs()[0]));
    if (!canonical) {
      EXPECT_EQ(fused.key, ir::Primitive(Op::kGlu));
      continue;
    }
    ASSERT_EQ(fused.key, ir::Fused(FusedKind::kMatMulIdGlu));
    EXPECT_EQ(fused.nsrc, 6);
    EXPECT_EQ(fused.Params<ir::MoeExpertsParams>().stacked_gate_up, stacked);
    EXPECT_TRUE(fused.Params<ir::MoeExpertsParams>().expert_scales);
  }
}

TEST(PlannerPatternCoverageTest, GroupedGluFoldsStackedAndSeparateExpertScales) {
  CheckGroupedGluExpertScales(true);
}

TEST(PlannerPatternCoverageTest, GroupedGluRejectsTokenIndexedScales) {
  CheckGroupedGluExpertScales(false);
}

TEST(PlannerPatternCoverageTest, GroupedGluTakesOnlyBothRoutedProductsOfOneInput) {
  auto fused = Any(ir::Fused(FusedKind::kMatMulIdGlu));
  fused.shape.min_rows = 17;
  const auto registry =
      Registry({Fake("t.id", Any(ir::Primitive(Op::kMatMulId))),
                Fake("t.glu", Any(ir::Primitive(Op::kGlu))), Fake("t.fused", fused)});
  struct Shape {
    std::uint64_t rows = 64;
    bool other_input = false, other_ids = false, gate_read = false;
  };
  const auto graph = [](Shape g) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(F32({64, g.rows}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, g.rows})));
    const auto ids2 = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, g.rows})));
    const auto in = b.Reshape(x, ir::ShapeOf({64, 1, g.rows}));
    const auto in2 = b.Reshape(b.Input(F32({64, g.rows})), ir::ShapeOf({64, 1, g.rows}));
    const format::TensorFormat f{.encoding = Encoding::kF16,
                                 .layout = Layout::kDense,
                                 .stacked = 1,
                                 .shape = ir::ShapeOf({64, 32, 4})};
    const auto gate = b.MatMulId(b.Weight(f, W(0)), in, ids);
    const auto up =
        b.MatMulId(b.Weight(f, W(1)), g.other_input ? in2 : in, g.other_ids ? ids2 : ids);
    b.Output(b.Glu(gate, up, {}));
    if (g.gate_read) b.Output(gate);
    return Finish(b);
  };
  const Policy policy;
  const auto planned = PlanOf(graph({}), registry, policy);
  EXPECT_EQ(std::ranges::count(Patterns(planned), "grouped_glu"), 1);
  EXPECT_EQ(std::ranges::count(Names(planned, registry), "t.fused"), 1);
  EXPECT_EQ(std::ranges::count(Names(planned, registry), "t.glu"), 0);
  for (const Shape negative : {Shape{.rows = 16}, Shape{.other_input = true},
                               Shape{.other_ids = true}, Shape{.gate_read = true}}) {
    const auto kept = PlanOf(graph(negative), registry, policy);
    EXPECT_EQ(std::ranges::count(Patterns(kept), "grouped_glu"), 0);
    EXPECT_EQ(std::ranges::count(Names(kept, registry), "t.fused"), 0);
    EXPECT_EQ(std::ranges::count(Names(kept, registry), "t.id"), 2);
  }
}

// Track 2AD: grouped_glu matches scaled ungated ReLU^2 (MatMulId -> Mul(Gathered(up_scale)) ->
// Relu -> Mul(r, r)) with BF16 output directly into down's MatMulId, winning over moe_glu when
// kMatMulIdGlu accepts the 5-source form and falling back to moe_glu otherwise.
TEST(PlannerPatternCoverageTest, GroupedGluMatchesScaledUngatedRelu2WithBf16Output) {
  auto id_cap = Any(ir::Primitive(Op::kMatMulId));
  id_cap.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kBf16F32; };
  auto fused_cap = Any(ir::Fused(FusedKind::kMatMulIdGlu));
  fused_cap.shape.min_rows = 17;
  auto moe_glu_cap = Any(ir::Fused(FusedKind::kMoeGlu));

  const auto registry = Registry({
      Fake("t.id", id_cap),
      Fake("t.fused", fused_cap),
      Fake("t.moe_glu", moe_glu_cap),
      Fake("t.mul", Any(ir::Primitive(Op::kMul))),
      Fake("t.unary", Any(ir::Primitive(Op::kUnary))),
      Fake("t.get_rows", Any(ir::Primitive(Op::kGetRows))),
      Fake("t.repeat", Any(ir::Primitive(Op::kRepeat))),
      Fake("t.reshape", Any(ir::Primitive(Op::kReshape))),
  });
  const auto build_graph = [](std::uint64_t rows) {
    ir::Builder b;
    b.SetOwner(0);
    constexpr std::uint64_t kExperts = 4;
    const auto x = b.Input(F32({64, rows}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, rows})));
    const auto up_scale = b.Input(F32({kExperts}));
    const auto in = b.Reshape(x, ir::ShapeOf({64, 1, rows}));
    const format::TensorFormat f_up{.encoding = Encoding::kF16,
                                    .layout = Layout::kDense,
                                    .stacked = 1,
                                    .shape = ir::ShapeOf({64, 32, kExperts})};
    const format::TensorFormat f_down{.encoding = Encoding::kF16,
                                      .layout = Layout::kDense,
                                      .stacked = 1,
                                      .shape = ir::ShapeOf({32, 64, kExperts})};
    const auto up = b.MatMulId(b.Weight(f_up, W(0)), in, ids);
    const auto table = b.Repeat(b.Reshape(up_scale, ir::ShapeOf({1, kExperts, 1})),
                                ir::ShapeOf({1, kExperts, rows}));
    const auto scaled = b.Mul(up, b.GetRows(table, ids));
    const auto r = b.Unary(scaled, ir::UnaryFn::kRelu);
    const auto act = b.Mul(r, r);
    b.Output(b.MatMulId(b.Weight(f_down, W(1)), act, ids));
    return Finish(b);
  };

  const Policy policy;
  // Prefill rows (>= 17): grouped_glu wins over moe_glu and emits BF16 into down's MatMulId.
  const auto prefill = PlanOf(build_graph(64), registry, policy);
  EXPECT_EQ(std::ranges::count(Patterns(prefill), "grouped_glu"), 1);
  EXPECT_EQ(std::ranges::count(Patterns(prefill), "moe_glu"), 0);
  EXPECT_EQ(std::ranges::count(Names(prefill, registry), "t.fused"), 1);
  bool saw_bf16_glu_with_scale = false;
  for (const auto& n : prefill.graph.nodes()) {
    if (n.key == ir::Fused(FusedKind::kMatMulIdGlu)) {
      EXPECT_EQ(n.nsrc, 5U);
      EXPECT_EQ(prefill.graph.tensor(n.out[0]).format.encoding, Encoding::kBF16);
      saw_bf16_glu_with_scale = true;
    }
  }
  EXPECT_TRUE(saw_bf16_glu_with_scale);

  // Decode rows (< 17): grouped_glu declines and moe_glu still matches.
  const auto decode = PlanOf(build_graph(4), registry, policy);
  EXPECT_EQ(std::ranges::count(Patterns(decode), "grouped_glu"), 0);
  EXPECT_EQ(std::ranges::count(Patterns(decode), "moe_glu"), 1);
}

TEST(PlannerPatternCoverageTest, SharedFp8RequiresMultipleUnwrittenPreparedCandidates) {
  constexpr std::uint32_t kMinRows = 32;
  const auto fp8_weight = +[](const ex::CapabilityQuery& q) {
    const auto w = std::ranges::find(q.operands, 0, &ex::OperandFormat::operand);
    return w != q.operands.end() && w->encoding == Encoding::kFp8Scaled;
  };
  auto prepare = Any(ir::Fused(ir::FusedKind::kPrepareFp8Rows));
  prepare.shape.min_rows = kMinRows;
  auto prepared = Any(ir::Fused(ir::FusedKind::kPreparedFp8Product));
  prepared.shape.min_rows = kMinRows;
  prepared.accepts = fp8_weight;
  prepared.device.min_arch = 121;
  prepared.splits = "t.gemm";
  // The quantizing GEMM the prepared form splits (the same device needs),
  // ahead of the generic product where it runs.
  auto gemm = Any(ir::Primitive(Op::kMatMul));
  gemm.shape.min_rows = kMinRows;
  gemm.accepts = fp8_weight;
  gemm.device.min_arch = 121;
  gemm.priority = 5;
  const auto registry =
      Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul))), Fake("t.gemm", gemm),
                Fake("t.prepare", prepare), Fake("t.prepared", prepared),
                Fake("t.add", Any(ir::Fused(FusedKind::kMatMulAdd))),
                Fake("t.plus", Any(ir::Primitive(Op::kAdd)))});
  // A product whose first candidate is another implementation keeps it.
  auto generic = Any(ir::Primitive(Op::kMatMul));
  generic.priority = 9;
  const auto elsewhere = Registry({Fake("t.product", generic), Fake("t.gemm", gemm),
                                   Fake("t.prepare", prepare), Fake("t.prepared", prepared)});
  // An incumbent of equal provenance and needs that is not the GEMM the
  // prepared form splits keeps its products (it is another implementation's
  // bits).
  const auto other_gemm =
      Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul))), Fake("t.gemm_other", gemm),
                Fake("t.prepare", prepare), Fake("t.prepared", prepared)});
  struct Shape {
    unsigned fp8 = 2, q8 = 0;
    std::uint64_t rows = 64;
    bool same_x = true, write_between = false, residual = false;
  };
  const auto graph = [](Shape g) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x =
        g.write_between ? b.State(F32({256, g.rows}), ir::StateRef{}) : b.Input(F32({256, g.rows}));
    std::uint16_t role = 0;
    const auto product = [&](Encoding encoding) {
      if (g.write_between && role == 1)
        b.CacheStore(x, b.Input(F32({256, 1})),
                     b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1}))));
      format::TensorFormat f{
          .encoding = encoding,
          .layout = encoding == Encoding::kFp8Scaled ? Layout::kSplit : Layout::kGgmlBlocks,
          .stacked = 1,
          .shape = ir::ShapeOf({256, 128})};
      if (encoding == Encoding::kFp8Scaled) {
        f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
        f.params.fp8_inputs = true;
      }
      const auto w = b.Weight(f, W(role++));
      return b.MatMul(w, g.same_x ? x : b.Input(F32({256, g.rows})));
    };
    for (unsigned i = 0; i < g.fp8; ++i) b.Output(product(Encoding::kFp8Scaled));
    for (unsigned i = 0; i < g.q8; ++i) b.Output(product(Encoding::kQ8_0));
    if (g.residual) b.Output(b.Add(product(Encoding::kFp8Scaled), b.Input(F32({128, g.rows}))));
    return Finish(b);
  };
  const auto pattern = FindPattern("shared_fp8_inputs");
  ASSERT_NE(pattern, nullptr);
  EXPECT_FALSE(pattern->numerical_change.has_value());
  EXPECT_EQ(pattern->round, 2);
  const Policy policy;
  const auto count = [&](const StepPlan& plan, std::string_view name) {
    return std::ranges::count(Names(plan, registry), name);
  };
  for (const unsigned readers : {2U, 3U}) {
    ASSERT_NO_FATAL_FAILURE(
        CheckMatcherRewrites("shared_fp8_inputs", graph({.fp8 = readers}), registry, &policy));
    const auto planned = PlanOf(graph({.fp8 = readers}), registry, policy);
    EXPECT_EQ(std::ranges::count(Patterns(planned), "shared_fp8_inputs"), 1);
    EXPECT_EQ(count(planned, "t.prepare"), 1);
    EXPECT_EQ(count(planned, "t.prepared"), readers);
    EXPECT_EQ(count(planned, "t.product"), 0);
    const auto kept = PlanOf(graph({.fp8 = readers}), elsewhere, policy);
    EXPECT_EQ(std::ranges::count(Names(kept, elsewhere), "t.prepared"), 0);
    EXPECT_EQ(std::ranges::count(Names(kept, elsewhere), "t.product"), readers);
    const auto renamed = PlanOf(graph({.fp8 = readers}), other_gemm, policy);
    EXPECT_EQ(std::ranges::count(Names(renamed, other_gemm), "t.prepared"), 0);
    EXPECT_EQ(std::ranges::count(Names(renamed, other_gemm), "t.prepare"), 0);
    EXPECT_EQ(std::ranges::count(Names(renamed, other_gemm), "t.gemm_other"), readers);
  }
  // Another format's sibling keeps its own product; the FP8 pair shares.
  const auto mixed = PlanOf(graph({.fp8 = 2, .q8 = 1}), registry, policy);
  EXPECT_EQ(count(mixed, "t.prepare"), 1);
  EXPECT_EQ(count(mixed, "t.prepared"), 2);
  EXPECT_EQ(count(mixed, "t.product"), 1);
  // product_add (round 0) keeps its product; the other two share.
  const auto added = PlanOf(graph({.fp8 = 2, .residual = true}), registry, policy);
  EXPECT_EQ(count(added, "t.add"), 1);
  EXPECT_EQ(count(added, "t.prepare"), 1);
  EXPECT_EQ(count(added, "t.prepared"), 2);
  // XM1 review follow-up: a measured rank putting the split GEMM itself first
  // still shares; a measured rank putting another implementation first refuses.
  {
    Policy measured_self = policy;
    measured_self.ranks = {
        {.device_class = kDevice.device_class, .implementation = "t.gemm", .rank = 0}};
    const auto self_plan = PlanOf(graph({.fp8 = 2}), registry, measured_self);
    EXPECT_EQ(count(self_plan, "t.prepare"), 1);
    EXPECT_EQ(count(self_plan, "t.prepared"), 2);

    Policy measured_other = policy;
    measured_other.ranks = {
        {.device_class = kDevice.device_class, .implementation = "t.product", .rank = 0}};
    const auto other_plan = PlanOf(graph({.fp8 = 2}), registry, measured_other);
    EXPECT_EQ(count(other_plan, "t.prepare"), 0);
    EXPECT_EQ(count(other_plan, "t.prepared"), 0);
    EXPECT_EQ(count(other_plan, "t.product"), 2);
  }
  // Round-3 rms_norm_prepare_fp8: 1-output when only FP8 siblings read the
  // norm, 2-output when another reader also needs the normed F32 rows.
  {
    auto norm_prep = Any(ir::Fused(FusedKind::kRmsNormPrepareFp8));
    norm_prep.shape.min_rows = kMinRows;
    const auto norm_reg =
        Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul))), Fake("t.gemm", gemm),
                  Fake("t.prepare", prepare), Fake("t.prepared", prepared),
                  Fake("t.rms_norm_mul", Any(ir::Fused(FusedKind::kRmsNormMul))),
                  Fake("t.norm_prep", norm_prep)});
    const auto make_norm_graph = [](bool extra_reader) {
      ir::Builder b;
      b.SetOwner(0);
      const auto x = b.Input(F32({256, 64}));
      const auto nw = b.Input(F32({256}));
      const auto y = b.Mul(b.RmsNorm(x, 1e-6f), nw);
      format::TensorFormat f{.encoding = Encoding::kFp8Scaled,
                             .layout = Layout::kSplit,
                             .stacked = 1,
                             .shape = ir::ShapeOf({256, 128})};
      f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
      f.params.fp8_inputs = true;
      b.Output(b.MatMul(b.Weight(f, W(0)), y));
      b.Output(b.MatMul(b.Weight(f, W(1)), y));
      if (extra_reader) {
        format::TensorFormat q8{.encoding = Encoding::kQ8_0,
                                .layout = Layout::kGgmlBlocks,
                                .stacked = 1,
                                .shape = ir::ShapeOf({256, 128})};
        b.Output(b.MatMul(b.Weight(q8, W(2)), y));
      }
      return Finish(b);
    };
    const auto one_out = PlanOf(make_norm_graph(false), norm_reg, policy);
    EXPECT_EQ(std::ranges::count(Names(one_out, norm_reg), "t.norm_prep"), 1);
    EXPECT_EQ(std::ranges::count(Names(one_out, norm_reg), "t.prepare"), 0);
    EXPECT_EQ(std::ranges::count(Names(one_out, norm_reg), "t.rms_norm_mul"), 0);
    EXPECT_EQ(std::ranges::count(Names(one_out, norm_reg), "t.prepared"), 2);
    const auto two_out = PlanOf(make_norm_graph(true), norm_reg, policy);
    EXPECT_EQ(std::ranges::count(Names(two_out, norm_reg), "t.norm_prep"), 1);
    EXPECT_EQ(std::ranges::count(Names(two_out, norm_reg), "t.prepare"), 0);
    EXPECT_EQ(std::ranges::count(Names(two_out, norm_reg), "t.rms_norm_mul"), 0);
    EXPECT_EQ(std::ranges::count(Names(two_out, norm_reg), "t.prepared"), 2);
    EXPECT_EQ(std::ranges::count(Names(two_out, norm_reg), "t.product"), 1);
    // When the only non-FP8 reader is Convert(y -> BF16), fold it into norm_bf16.
    const auto bf16_reg = Registry(
        {Fake("t.product", Any(ir::Primitive(Op::kMatMul))), Fake("t.gemm", gemm),
         Fake("t.prepare", prepare), Fake("t.prepared", prepared),
         Fake("t.rms_norm_mul", Any(ir::Fused(FusedKind::kRmsNormMul))),
         Fake("t.norm_prep", norm_prep), Fake("t.convert", Any(ir::Primitive(Op::kConvert)))});
    {
      ir::Builder b;
      b.SetOwner(0);
      const auto x = b.Input(F32({256, 64}));
      const auto nw = b.Input(F32({256}));
      const auto y = b.Mul(b.RmsNorm(x, 1e-6f), nw);
      format::TensorFormat f{.encoding = Encoding::kFp8Scaled,
                             .layout = Layout::kSplit,
                             .stacked = 1,
                             .shape = ir::ShapeOf({256, 128})};
      f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
      f.params.fp8_inputs = true;
      b.Output(b.MatMul(b.Weight(f, W(0)), y));
      b.Output(b.MatMul(b.Weight(f, W(1)), y));
      b.Output(b.Convert(y, Encoding::kBF16));
      const auto folded = PlanOf(Finish(b), bf16_reg, policy);
      EXPECT_EQ(std::ranges::count(Names(folded, bf16_reg), "t.norm_prep"), 1);
      EXPECT_EQ(std::ranges::count(Names(folded, bf16_reg), "t.convert"), 0);
    }
    // Multiple Convert(y -> BF16) readers (e.g. GDN alpha & beta) also fold into norm_bf16.
    {
      ir::Builder b;
      b.SetOwner(0);
      const auto x = b.Input(F32({256, 64}));
      const auto nw = b.Input(F32({256}));
      const auto y = b.Mul(b.RmsNorm(x, 1e-6f), nw);
      format::TensorFormat f{.encoding = Encoding::kFp8Scaled,
                             .layout = Layout::kSplit,
                             .stacked = 1,
                             .shape = ir::ShapeOf({256, 128})};
      f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
      f.params.fp8_inputs = true;
      b.Output(b.MatMul(b.Weight(f, W(0)), y));
      b.Output(b.MatMul(b.Weight(f, W(1)), y));
      b.Output(b.Convert(y, Encoding::kBF16));
      b.Output(b.Convert(y, Encoding::kBF16));
      const auto folded = PlanOf(Finish(b), bf16_reg, policy);
      EXPECT_EQ(std::ranges::count(Names(folded, bf16_reg), "t.norm_prep"), 1);
      EXPECT_EQ(std::ranges::count(Names(folded, bf16_reg), "t.convert"), 0);
      const auto norm_it = std::ranges::find_if(folded.graph.nodes(), [](const ir::Node& n) {
        return n.key == ir::Fused(FusedKind::kRmsNormPrepareFp8);
      });
      ASSERT_NE(norm_it, folded.graph.nodes().end());
      const auto np = norm_it->Params<ir::NormPrepareParams>();
      EXPECT_TRUE(np.emit_norm);
      EXPECT_TRUE(np.norm_bf16);
    }
  }
  // glu_product also matches Mul(up, Unary(gate, kSigmoid)) [+ residual].
  {
    const auto sig_reg = Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul))),
                                   Fake("t.unary", Any(ir::Primitive(Op::kUnary))),
                                   Fake("t.mul", Any(ir::Primitive(Op::kMul))),
                                   Fake("t.add", Any(ir::Primitive(Op::kAdd))),
                                   Fake("t.glu_mm", Any(ir::Fused(FusedKind::kGluMatMul)))});
    ir::Builder b;
    b.SetOwner(0);
    const auto att = b.Input(F32({256, 64}));
    const auto gate = b.Input(F32({256, 64}));
    const auto res = b.Input(F32({128, 64}));
    format::TensorFormat f{.encoding = Encoding::kFp8Scaled,
                           .layout = Layout::kSplit,
                           .stacked = 1,
                           .shape = ir::ShapeOf({256, 128})};
    f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
    f.params.fp8_inputs = true;
    const auto gated = b.Mul(att, b.Unary(gate, ir::UnaryFn::kSigmoid));
    b.Output(b.Add(res, b.MatMul(b.Weight(f, W(0)), gated)));
    const auto sig_plan = PlanOf(Finish(b), sig_reg, policy);
    EXPECT_EQ(std::ranges::count(Names(sig_plan, sig_reg), "t.glu_mm"), 1);
    EXPECT_EQ(std::ranges::count(Names(sig_plan, sig_reg), "t.unary"), 0);
    EXPECT_EQ(std::ranges::count(Names(sig_plan, sig_reg), "t.mul"), 0);
  }
  // Round-3 bf16_fp8_rows: requires kBf16ProductInputAndResult authority and
  // only accepts permitted BF16 consumer slots (src[0] of kGdnHistory/kGdnConv).
  {
    const auto gdn_reg =
        Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul))), Fake("t.gemm", gemm),
                  Fake("t.hist", Any(ir::Fused(FusedKind::kGdnHistory)))});
    const auto make_gdn = [&](bool wrong_slot) {
      ir::Builder b;
      b.SetOwner(0);
      const auto x = b.Input(F32({256, 64}));
      format::TensorFormat f{.encoding = Encoding::kFp8Scaled,
                             .layout = Layout::kSplit,
                             .stacked = 1,
                             .shape = ir::ShapeOf({256, 128})};
      f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
      f.params.fp8_inputs = true;
      const auto p = b.MatMul(b.Weight(f, W(0)), x);
      const ir::GdnHistoryParams hp{.taps = 3};
      if (wrong_slot) {
        const auto rows = b.Input(F32({128, 2}));
        const auto h = b.Fused(FusedKind::kGdnHistory,
                               std::array{rows, b.View(p, ir::ShapeOf({128, 3}),
                                                       ir::NaturalStrides(F32({128, 3})), 0)},
                               hp);
        b.Output(h[0]);
      } else {
        const auto h = b.Fused(FusedKind::kGdnHistory, std::array{p, ir::TensorId{}}, hp);
        b.Output(h[0]);
      }
      return Finish(b);
    };
    EXPECT_EQ(
        std::ranges::count(Patterns(PlanOf(make_gdn(false), gdn_reg, policy)), "bf16_fp8_rows"), 0);
    Policy bf16_policy = policy;
    bf16_policy.numerical_candidates = {NumericalChange::kBf16ProductInputAndResult};
    EXPECT_EQ(std::ranges::count(Patterns(PlanOf(make_gdn(false), gdn_reg, bf16_policy)),
                                 "bf16_fp8_rows"),
              1);
    EXPECT_EQ(
        std::ranges::count(Patterns(PlanOf(make_gdn(true), gdn_reg, bf16_policy)), "bf16_fp8_rows"),
        0);
  }
  // Refusals: decode rows, one product, other inputs, other formats, a write
  // between: no prepare, every product its own.
  const SelectionView view(registry, kDevice, policy, false, false);
  for (const Shape negative :
       {Shape{.rows = kMinRows - 1}, Shape{.rows = 4}, Shape{.fp8 = 1}, Shape{.same_x = false},
        Shape{.fp8 = 0, .q8 = 3}, Shape{.write_between = true}}) {
    const auto g = graph(negative);
    const MatchContext context(g, view);
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i)
      if (g.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
    if (negative.write_between) continue;  // the fake registry stores nothing
    const auto plan = PlanOf(graph(negative), registry, policy);
    EXPECT_EQ(count(plan, "t.prepare"), 0);
    EXPECT_EQ(count(plan, "t.prepared"), 0);
  }
}

// NV4P: the declared-W4A4 NVFP4 products of one input share one
// quantization likewise (shared_fp4_inputs: prepare_fp4_rows and
// prepared_fp4_product, the same matcher over the FP4 kind); a lone product,
// decode rows and an FP8 sibling keep their own.
TEST(PlannerPatternCoverageTest, SharedQ8RequiresMultipleUnwrittenPreparedCandidates) {
  auto q8_vec = Any(ir::Primitive(Op::kMatMul));
  q8_vec.priority = 4;
  q8_vec.shape.max_rows = 16;
  q8_vec.accepts = [](const execution::CapabilityQuery& q) {
    return q.operands.size() >= 2 &&
           (q.operands[0].encoding == Encoding::kQ1_0 ||
            q.operands[0].encoding == Encoding::kPq2_0) &&
           q.operands[0].layout == Layout::kGgmlBlocks;
  };
  auto prepare = Any(ir::Fused(FusedKind::kPrepareQ8Rows));
  prepare.splits = "t.q8_vec";
  prepare.priority = 4;
  prepare.shape.max_rows = 16;
  auto prepared = Any(ir::Fused(FusedKind::kPreparedQ8Product));
  prepared.splits = "t.q8_vec";
  prepared.priority = 4;
  prepared.shape.max_rows = 16;
  prepared.accepts = q8_vec.accepts;
  const auto registry =
      Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul))), Fake("t.q8_vec", q8_vec),
                Fake("t.prepare", prepare), Fake("t.prepared", prepared),
                Fake("t.store", Any(ir::Primitive(Op::kCacheStore)))});
  struct Shape {
    unsigned q1 = 2;
    unsigned pq2 = 0;
    std::uint64_t rows = 1;
    bool same_x = true, write_between = false;
  };
  const auto graph = [](Shape g) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x =
        g.write_between ? b.State(F32({256, g.rows}), ir::StateRef{}) : b.Input(F32({256, g.rows}));
    std::uint16_t role = 0;
    for (unsigned i = 0; i < g.q1; ++i) {
      if (g.write_between && role == 1)
        b.CacheStore(x, b.Input(F32({256, 1})),
                     b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1}))));
      const format::TensorFormat f{.encoding = Encoding::kQ1_0,
                                   .layout = Layout::kGgmlBlocks,
                                   .stacked = 1,
                                   .shape = ir::ShapeOf({256, 128})};
      b.Output(b.MatMul(b.Weight(f, W(role++)), g.same_x ? x : b.Input(F32({256, g.rows}))));
    }
    for (unsigned i = 0; i < g.pq2; ++i) {
      const format::TensorFormat f{.encoding = Encoding::kPq2_0,
                                   .layout = Layout::kGgmlBlocks,
                                   .stacked = 1,
                                   .shape = ir::ShapeOf({256, 128})};
      b.Output(b.MatMul(b.Weight(f, W(role++)), g.same_x ? x : b.Input(F32({256, g.rows}))));
    }
    return Finish(b);
  };
  const auto pattern = FindPattern("shared_q8_inputs");
  ASSERT_NE(pattern, nullptr);
  EXPECT_FALSE(pattern->numerical_change.has_value());
  EXPECT_EQ(pattern->round, 2);
  const Policy policy;
  const auto count = [&](const StepPlan& plan, std::string_view name) {
    return std::ranges::count(Names(plan, registry), name);
  };
  for (const unsigned readers : {2U, 3U}) {
    for (const bool is_pq2 : {false, true}) {
      const Shape s = is_pq2 ? Shape{.q1 = 0, .pq2 = readers} : Shape{.q1 = readers, .pq2 = 0};
      ASSERT_NO_FATAL_FAILURE(
          CheckMatcherRewrites("shared_q8_inputs", graph(s), registry, &policy));
      const auto planned = PlanOf(graph(s), registry, policy);
      EXPECT_EQ(std::ranges::count(Patterns(planned), "shared_q8_inputs"), 1);
      EXPECT_EQ(count(planned, "t.prepare"), 1);
      EXPECT_EQ(count(planned, "t.prepared"), readers);
      EXPECT_EQ(count(planned, "t.q8_vec"), 0);
    }
  }
  for (const Shape refusal : {Shape{.q1 = 1}, Shape{.q1 = 0, .pq2 = 1}, Shape{.q1 = 1, .pq2 = 1},
                              Shape{.q1 = 2, .same_x = false},
                              Shape{.q1 = 2, .write_between = true}, Shape{.q1 = 2, .rows = 32}}) {
    const auto planned = PlanOf(graph(refusal), registry, policy);
    EXPECT_EQ(std::ranges::count(Patterns(planned), "shared_q8_inputs"), 0);
    EXPECT_EQ(count(planned, "t.prepare"), 0);
    EXPECT_EQ(count(planned, "t.prepared"), 0);
  }
}

TEST(PlannerPatternCoverageTest, SharedFp4RequiresMultipleUnwrittenPreparedCandidates) {
  constexpr std::uint32_t kMinRows = 4;
  const auto fp4_weight = +[](const ex::CapabilityQuery& q) {
    const auto w = std::ranges::find(q.operands, 0, &ex::OperandFormat::operand);
    return w != q.operands.end() && w->encoding == Encoding::kNvfp4;
  };
  auto prepare = Any(ir::Fused(ir::FusedKind::kPrepareFp4Rows));
  prepare.shape.min_rows = kMinRows;
  auto prepared = Any(ir::Fused(ir::FusedKind::kPreparedFp4Product));
  prepared.shape.min_rows = kMinRows;
  prepared.accepts = fp4_weight;
  prepared.device.min_arch = 121;
  prepared.splits = "t.gemm";
  auto gemm = Any(ir::Primitive(Op::kMatMul));
  gemm.shape.min_rows = kMinRows;
  gemm.accepts = fp4_weight;
  gemm.device.min_arch = 121;
  gemm.priority = 5;
  const auto registry =
      Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul))), Fake("t.gemm", gemm),
                Fake("t.prepare", prepare), Fake("t.prepared", prepared)});
  const auto graph = [](unsigned fp4, std::uint64_t rows, bool fp8_sibling) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(F32({256, rows}));
    std::uint16_t role = 0;
    for (unsigned i = 0; i < fp4 + (fp8_sibling ? 1 : 0); ++i) {
      const bool nvfp4 = i < fp4;
      format::TensorFormat f{.encoding = nvfp4 ? Encoding::kNvfp4 : Encoding::kFp8Scaled,
                             .layout = nvfp4 ? Layout::kScaleAtoms : Layout::kSplit,
                             .stacked = 1,
                             .shape = ir::ShapeOf({256, 128})};
      if (nvfp4) {
        f.params.tensor_scale = true;
        f.params.fp4_inputs = true;
      } else {
        f.params = format::EncodingParams{.block_rows = 128, .block_cols = 128};
        f.params.fp8_inputs = true;
      }
      b.Output(b.MatMul(b.Weight(f, W(role++)), x));
    }
    return Finish(b);
  };
  const auto pattern = FindPattern("shared_fp4_inputs");
  ASSERT_NE(pattern, nullptr);
  EXPECT_FALSE(pattern->numerical_change.has_value());
  EXPECT_EQ(pattern->round, 2);
  const Policy policy;
  const auto count = [&](const StepPlan& plan, std::string_view name) {
    return std::ranges::count(Names(plan, registry), name);
  };
  for (const unsigned readers : {2U, 3U}) {
    ASSERT_NO_FATAL_FAILURE(
        CheckMatcherRewrites("shared_fp4_inputs", graph(readers, 64, false), registry, &policy));
    const auto planned = PlanOf(graph(readers, 64, false), registry, policy);
    EXPECT_EQ(std::ranges::count(Patterns(planned), "shared_fp4_inputs"), 1);
    EXPECT_EQ(count(planned, "t.prepare"), 1);
    EXPECT_EQ(count(planned, "t.prepared"), readers);
  }
  // An FP8 sibling is not an FP4 product: the NVFP4 pair shares alone.
  const auto mixed = PlanOf(graph(2, 64, true), registry, policy);
  EXPECT_EQ(count(mixed, "t.prepare"), 1);
  EXPECT_EQ(count(mixed, "t.prepared"), 2);
  // Round-3 rms_norm_prepare_fp4 + bf16_glu_inputs over an NVFP4 MLP block.
  {
    auto norm_prep = Any(ir::Fused(FusedKind::kRmsNormPrepareFp4));
    norm_prep.shape.min_rows = kMinRows;
    auto glu_mm = Any(ir::Fused(FusedKind::kGluMatMul));
    glu_mm.shape.min_rows = kMinRows;
    const auto mlp_reg =
        Registry({Fake("t.product", Any(ir::Primitive(Op::kMatMul))), Fake("t.gemm", gemm),
                  Fake("t.prepare", prepare), Fake("t.prepared", prepared),
                  Fake("t.rms_norm_mul", Any(ir::Fused(FusedKind::kRmsNormMul))),
                  Fake("t.norm_prep", norm_prep), Fake("t.glu_mm", glu_mm)});
    const auto make_mlp = [&]() {
      ir::Builder b;
      b.SetOwner(0);
      const auto x = b.Input(F32({256, 64}));
      const auto nw = b.Input(F32({256}));
      const auto y = b.Mul(b.RmsNorm(x, 1e-6f), nw);
      format::TensorFormat f_up{.encoding = Encoding::kNvfp4,
                                .layout = Layout::kScaleAtoms,
                                .stacked = 1,
                                .shape = ir::ShapeOf({256, 128})};
      f_up.params.tensor_scale = true;
      f_up.params.fp4_inputs = true;
      format::TensorFormat f_down = f_up;
      f_down.shape = ir::ShapeOf({128, 256});
      const auto g = b.MatMul(b.Weight(f_up, W(0)), y);
      const auto u = b.MatMul(b.Weight(f_up, W(1)), y);
      b.Output(b.MatMul(b.Weight(f_down, W(2)),
                        b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGlu})));
      return Finish(b);
    };
    // Without numerical authority, bit-identical rms_norm_prepare_fp4 fires
    // while bf16_glu_inputs stays blocked (D-126).
    const auto exact_plan = PlanOf(make_mlp(), mlp_reg, policy);
    EXPECT_EQ(std::ranges::count(Names(exact_plan, mlp_reg), "t.norm_prep"), 1);
    EXPECT_EQ(std::ranges::count(Names(exact_plan, mlp_reg), "t.prepared"), 2);
    EXPECT_EQ(std::ranges::count(Names(exact_plan, mlp_reg), "t.glu_mm"), 1);
    EXPECT_EQ(std::ranges::count(Patterns(exact_plan), "rms_norm_prepare_fp4"), 1);
    EXPECT_EQ(std::ranges::count(Patterns(exact_plan), "bf16_glu_inputs"), 0);
    Policy bf16_policy = policy;
    bf16_policy.numerical_candidates = {NumericalChange::kBf16ProductInputAndResult};
    const auto mlp_plan = PlanOf(make_mlp(), mlp_reg, bf16_policy);
    EXPECT_EQ(std::ranges::count(Patterns(mlp_plan), "rms_norm_prepare_fp4"), 1);
    EXPECT_EQ(std::ranges::count(Patterns(mlp_plan), "bf16_glu_inputs"), 1);
  }
  const SelectionView view(registry, kDevice, policy, false, false);
  for (const auto [fp4, rows] :
       {std::pair{1U, std::uint64_t{64}}, std::pair{2U, std::uint64_t{kMinRows - 1}}}) {
    const auto negative = graph(fp4, rows, false);
    const MatchContext context(negative, view);
    for (std::uint32_t i = 0; i < negative.nodes().size(); ++i)
      if (negative.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pattern->match(context, ir::NodeId{i}));
    const auto plan = PlanOf(graph(fp4, rows, false), registry, policy);
    EXPECT_EQ(count(plan, "t.prepare"), 0);
    EXPECT_EQ(count(plan, "t.prepared"), 0);
  }
}

TEST(PlannerPatternCoverageTest, GroupedDownCombineFusesRoutedDownAndRefusesIncompatible) {
  static constexpr std::array kAffineEnc = {Encoding::kAffine};
  static constexpr std::array kI32Enc = {Encoding::kI32};
  static constexpr std::array kF32OrBf16 = {Encoding::kF32, Encoding::kBF16};
  static constexpr std::array kF32Enc = {Encoding::kF32};
  static constexpr std::array kIdRules = {
      ex::OperandRule{.operand = 0, .encodings = kAffineEnc},
      ex::OperandRule{.operand = 1, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = 2, .encodings = kI32Enc},
  };
  static constexpr std::array kDownCombineRules = {
      ex::OperandRule{.operand = 0, .encodings = kAffineEnc},
      ex::OperandRule{.operand = 1, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = 2, .encodings = kI32Enc},
      ex::OperandRule{.operand = 3, .encodings = kF32Enc},
  };
  ex::Capability down_combine_cap{.op = ir::Fused(FusedKind::kMatMulIdCombine),
                                  .operands = kDownCombineRules};
  ex::Capability id_cap{.op = ir::Primitive(Op::kMatMulId), .operands = kIdRules};
  ex::Capability id_tf32_cap{.op = ir::Primitive(Op::kMatMulId), .operands = kIdRules};
  id_tf32_cap.product_arithmetic =
      +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kTf32F32; };
  const auto registry = Registry({Fake("t.down_combine", down_combine_cap), Fake("t.id", id_cap),
                                  Fake("t.id.tf32", id_tf32_cap),
                                  Fake("t.combine", Any(ir::Fused(FusedKind::kMoeCombine))),
                                  Fake("t.reduce", Any(ir::Primitive(Op::kExpertReduce))),
                                  Fake("t.add", Any(ir::Primitive(Op::kAdd)))});
  struct Shape {
    bool with_shared = true;
    bool with_down_scale = false;
    bool down_read_elsewhere = false;
    ir::ProductParams params{};
  };
  const auto graph = [](Shape s) {
    ir::Builder b;
    b.SetOwner(0);
    format::TensorFormat w_fmt{
        .encoding = Encoding::kAffine,
        .params = {.bits = 4, .group = 64, .scale = format::AffineScale::kBF16},
        .layout = Layout::kSplit,
        .stacked = 1,
        .shape = ir::ShapeOf({64, 64, 4})};
    const auto x = b.Input(ir::Dense(Encoding::kBF16, ir::ShapeOf({64, 2, 64})));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 64})));
    const auto weights = b.Input(F32({2, 64}));
    const auto down = b.MatMulId(b.Weight(w_fmt, W(0)), x, ids, s.params);
    const auto down_scale = s.with_down_scale ? b.Weight(F32({4}), W(1)) : ir::TensorId{};
    const auto reduce = b.ExpertReduce(down, weights, ids, down_scale);
    if (s.with_shared) {
      const auto shared = b.Input(F32({64, 64}));
      b.Output(b.Add(reduce, shared));
    } else {
      b.Output(reduce);
    }
    if (s.down_read_elsewhere) b.Output(down);
    return Finish(b);
  };

  // Positive controls: both kMoeCombine (with shared) and standalone kExpertReduce fuse.
  EXPECT_EQ(std::ranges::count(Patterns(PlanOf(graph({.with_shared = true}), registry, Policy{})),
                               "grouped_down_combine"),
            1);
  EXPECT_EQ(std::ranges::count(Patterns(PlanOf(graph({.with_shared = false}), registry, Policy{})),
                               "grouped_down_combine"),
            1);
  // Refusal: per-expert down_scale is unsupported.
  EXPECT_EQ(
      std::ranges::count(Patterns(PlanOf(graph({.with_shared = true, .with_down_scale = true}),
                                         registry, Policy{})),
                         "grouped_down_combine"),
      0);
  EXPECT_EQ(
      std::ranges::count(Patterns(PlanOf(graph({.with_shared = false, .with_down_scale = true}),
                                         registry, Policy{})),
                         "grouped_down_combine"),
      0);
  // Refusal: non-default ProductParams (accumulate, disallowed arithmetic).
  EXPECT_EQ(
      std::ranges::count(Patterns(PlanOf(graph({.params = {.accumulate = ir::Accumulate::kF32}}),
                                         registry, Policy{})),
                         "grouped_down_combine"),
      0);
  EXPECT_EQ(std::ranges::count(
                Patterns(PlanOf(graph({.params = {.arithmetic = ir::ProductArithmetic::kTf32F32}}),
                                registry, Policy{})),
                "grouped_down_combine"),
            0);
  // Refusal: multi-consumer (down output is observed elsewhere).
  EXPECT_EQ(
      std::ranges::count(Patterns(PlanOf(graph({.down_read_elsewhere = true}), registry, Policy{})),
                         "grouped_down_combine"),
      0);
}

TEST(PlannerPatternCoverageTest, Bf16MoeDownRequiresQualifiedAuthorityAndCombineOnly) {
  static constexpr std::array kAffineEnc = {Encoding::kAffine};
  static constexpr std::array kI32Enc = {Encoding::kI32};
  static constexpr std::array kF32OrBf16 = {Encoding::kF32, Encoding::kBF16};
  static constexpr std::array kIdRules = {
      ex::OperandRule{.operand = 0, .encodings = kAffineEnc},
      ex::OperandRule{.operand = 1, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = 2, .encodings = kI32Enc},
  };
  static constexpr std::array kCombineRules = {
      ex::OperandRule{.operand = 0, .encodings = kF32OrBf16},
  };
  ex::Capability id_cap{.op = ir::Primitive(Op::kMatMulId), .operands = kIdRules};
  id_cap.accepts = +[](const ex::CapabilityQuery& q) {
    const auto out = std::ranges::find(q.operands, ex::kOutputOperand, &ex::OperandFormat::operand);
    return out == q.operands.end() || out->encoding == Encoding::kF32 ||
           (out->encoding == Encoding::kBF16 && q.rows >= 32);
  };
  ex::Capability combine_cap{.op = ir::Fused(FusedKind::kMoeCombine), .operands = kCombineRules};
  const auto registry = Registry({Fake("t.id", id_cap), Fake("t.combine", combine_cap),
                                  Fake("t.reduce", Any(ir::Primitive(Op::kExpertReduce))),
                                  Fake("t.add", Any(ir::Primitive(Op::kAdd)))});
  struct Shape {
    std::uint64_t rows = 64;
    bool down_read_elsewhere = false;
  };
  const auto graph = [](Shape g) {
    ir::Builder b;
    b.SetOwner(0);
    format::TensorFormat w_fmt{
        .encoding = Encoding::kAffine,
        .params = {.bits = 4, .group = 64, .scale = format::AffineScale::kBF16},
        .layout = Layout::kSplit,
        .stacked = 1,
        .shape = ir::ShapeOf({64, 64, 4})};
    const auto x = b.Input(ir::Dense(Encoding::kBF16, ir::ShapeOf({64, 2, g.rows})));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, g.rows})));
    const auto weights = b.Input(F32({2, g.rows}));
    const auto shared = b.Input(F32({64, g.rows}));
    const auto down = b.MatMulId(b.Weight(w_fmt, W(0)), x, ids);
    const auto reduce = b.ExpertReduce(down, weights, ids, {});
    b.Output(b.Add(reduce, shared));
    if (g.down_read_elsewhere) b.Output(down);
    return Finish(b);
  };
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kBf16ProductInputAndResult};
  const auto planned = PlanOf(graph({}), registry, candidate);
  EXPECT_EQ(std::ranges::count(Patterns(planned), "bf16_moe_down"), 1);
  // Refusals: missing numerical authority, too few rows, or observable down product.
  EXPECT_EQ(std::ranges::count(Patterns(PlanOf(graph({}), registry, Policy{})), "bf16_moe_down"),
            0);
  EXPECT_EQ(std::ranges::count(Patterns(PlanOf(graph({.rows = 4}), registry, candidate)),
                               "bf16_moe_down"),
            0);
  EXPECT_EQ(std::ranges::count(
                Patterns(PlanOf(graph({.down_read_elsewhere = true}), registry, candidate)),
                "bf16_moe_down"),
            0);
}

TEST(PlannerPatternCoverageTest, Bf16MoeActOutFusesGluIntoBf16DownAndRefusesObserved) {
  static constexpr std::array kF32OrBf16 = {Encoding::kF32, Encoding::kBF16};
  static constexpr std::array kNvfp4Enc = {Encoding::kNvfp4};
  static constexpr std::array kI32Enc = {Encoding::kI32};
  static constexpr std::array kIdRules = {
      ex::OperandRule{.operand = 0, .encodings = kNvfp4Enc},
      ex::OperandRule{.operand = 1, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = 2, .encodings = kI32Enc},
  };
  static constexpr std::array kGluRules = {
      ex::OperandRule{.operand = 0, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = 1, .encodings = kF32OrBf16},
      ex::OperandRule{.operand = ex::kOutputOperand, .encodings = kF32OrBf16},
  };
  ex::Capability id_cap{.op = ir::Primitive(Op::kMatMulId), .operands = kIdRules};
  id_cap.accepts = +[](const ex::CapabilityQuery& q) {
    const auto x = std::ranges::find(q.operands, std::uint8_t{1}, &ex::OperandFormat::operand);
    return x == q.operands.end() || x->encoding == Encoding::kF32 ||
           (x->encoding == Encoding::kBF16 && q.rows >= 32);
  };
  id_cap.product_arithmetic = +[](const ex::CapabilityQuery& q) {
    return q.rows >= 32 ? ir::ProductArithmetic::kBf16F32 : ir::ProductArithmetic::kImplementation;
  };
  ex::Capability glu_cap{.op = ir::Primitive(Op::kGlu), .operands = kGluRules};
  const auto registry = Registry({Fake("t.id", id_cap), Fake("t.glu", glu_cap)});
  struct Geometry {
    std::uint64_t rows = 64;
    bool act_observed = false;
  };
  const auto graph = [](Geometry g) {
    ir::Builder b;
    const format::TensorFormat w_fmt{.encoding = Encoding::kNvfp4,
                                     .layout = Layout::kScaleAtoms,
                                     .stacked = 1,
                                     .shape = ir::ShapeOf({64, 64, 4})};
    const auto gate = b.Input(F32({64, 2, g.rows}));
    const auto up = b.Input(F32({64, 2, g.rows}));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, g.rows})));
    const auto act = b.Glu(gate, up, {.kind = ir::GluKind::kGeGluTanh});
    const auto down = b.MatMulId(b.Weight(w_fmt, W(0)), act, ids);
    b.Output(down);
    if (g.act_observed) b.Output(act);
    return Finish(b);
  };
  const auto planned = PlanOf(graph({}), registry, Policy{});
  EXPECT_EQ(std::ranges::count(Patterns(planned), "bf16_moe_act_out"), 1);
  EXPECT_EQ(std::ranges::count(Patterns(PlanOf(graph({.rows = 4}), registry, Policy{})),
                               "bf16_moe_act_out"),
            0);
  EXPECT_EQ(std::ranges::count(Patterns(PlanOf(graph({.act_observed = true}), registry, Policy{})),
                               "bf16_moe_act_out"),
            0);
}

TEST(PlannerPatternCoverageTest,
     MatMulRelu2FusesProductAndSquaredReluAndRefusesObservedOrNonDefault) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.matmul_relu2", Any(ir::Fused(FusedKind::kMatMulRelu2))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 6; ++mutation) {
    ir::Builder b;
    const auto w = b.Weight(F32({16, 8}), W(0));
    const auto x = b.Input(F32({16, 4}));
    ir::ProductParams params{};
    if (mutation == 5) params.accumulate = ir::Accumulate::kF32;
    const auto u = b.MatMul(w, x, params);
    const auto r = b.Unary(u, mutation == 1 ? ir::UnaryFn::kSilu : ir::UnaryFn::kRelu);
    b.Output(b.Mul(r, mutation == 4 ? u : r));
    if (mutation == 2) b.Output(u);
    if (mutation == 3) b.Output(r);
    auto graph = Finish(b);
    CheckRegisteredRewrite("matmul_relu2", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("matmul_relu2", graph, registry);
  }
  // Without a registered kMatMulRelu2 implementation, the matcher must refuse.
  {
    const auto no_fused = Registry(Everything());
    ir::Builder b;
    const auto w = b.Weight(F32({16, 8}), W(0));
    const auto x = b.Input(F32({16, 4}));
    const auto r = b.Unary(b.MatMul(w, x), ir::UnaryFn::kRelu);
    b.Output(b.Mul(r, r));
    auto graph = Finish(b);
    CheckRegisteredRewrite("matmul_relu2", graph, no_fused, false);
  }
}

TEST(PlannerPatternCoverageTest, Relu2FusesUnaryReluAndSelfMulAndRefusesObservedRelu) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.relu2", Any(ir::Fused(FusedKind::kRelu2))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto x = b.Input(F32({16, 4}));
    const auto r = b.Unary(x, mutation == 1 ? ir::UnaryFn::kSilu : ir::UnaryFn::kRelu);
    b.Output(b.Mul(r, r));
    if (mutation == 2) b.Output(r);
    auto graph = Finish(b);
    CheckRegisteredRewrite("relu2", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("relu2", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, ClampedRelu2FusesTanhClampBf16Relu2AndRefusesMismatchedScale) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.clamped_relu2", Any(ir::Fused(FusedKind::kClampedRelu2))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 4; ++mutation) {
    ir::Builder b;
    const auto x = b.Input(F32({16, 4}));
    const float c = 16.0F;
    const auto s0 = b.Scale(x, mutation == 1 ? (1.0F / 8.0F) : (1.0F / c));
    const auto th = b.Unary(s0, mutation == 2 ? ir::UnaryFn::kSilu : ir::UnaryFn::kTanh);
    const auto s1 = b.Scale(th, c);
    const auto bf = b.Convert(b.Convert(s1, Encoding::kBF16), Encoding::kF32);
    const auto r = b.Unary(bf, ir::UnaryFn::kRelu);
    b.Output(b.Mul(r, r));
    if (mutation == 3) b.Output(th);
    auto graph = Finish(b);
    CheckRegisteredRewrite("clamped_relu2", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("clamped_relu2", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, SsmScanStateFoldsPackedStateAndRefusesObserved) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto q = b.Input(F32({128, 2, 4, 1}));
    const auto k = b.Input(F32({128, 2, 4, 1}));
    const auto v = b.Input(F32({64, 4, 4, 1}));
    const auto g = b.Input(F32({1, 4, 4, 1}));
    const auto beta = b.Input(F32({1, 4, 4, 1}));
    const auto state_raw =
        b.Input(format::TensorFormat{.encoding = mutation == 1 ? Encoding::kBF16 : Encoding::kF16,
                                     .layout = format::Layout::kDense,
                                     .shape = ir::ShapeOf({128, 64, 4, 1})});
    const auto widened = b.Convert(state_raw, Encoding::kF32);
    const auto ran =
        b.Fused(FusedKind::kSsmScan, std::array{q, k, v, g, beta, widened}, ir::SsmScanParams{});
    b.Output(ran[0]);
    b.Output(ran[1]);
    if (mutation == 2) b.Output(widened);
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_scan_state", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("ssm_scan_state", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, SsmDtFusesBiasSoftplusClampAndRefusesObserved) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_dt", Any(ir::Fused(FusedKind::kSsmDt))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto raw = b.Input(F32({8, 4, 1}));
    const auto bias = b.Weight(F32({8}), W(0));
    const auto added = b.Add(raw, bias);
    const auto sp = b.Unary(added, mutation == 1 ? ir::UnaryFn::kSilu : ir::UnaryFn::kSoftplus);
    const auto clamped = b.Clamp(sp, 0.001F, 0.1F);
    b.Output(clamped);
    if (mutation == 2) b.Output(added);
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_dt", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("ssm_dt", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, SsmScanMulAFoldsGateMulAndComposesWithPackedState) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto q = b.Input(F32({128, 2, 4, 1}));
    const auto k = b.Input(F32({128, 2, 4, 1}));
    const auto v = b.Input(F32({64, 4, 4, 1}));
    const auto dt = b.Input(F32({1, 4, 4, 1}));
    const auto a = b.Weight(F32({4}), W(0));
    const auto a_r = b.Reshape(a, ir::ShapeOf({1, 4, 1, 1}));
    const auto gate = mutation == 1 ? b.Add(dt, a_r) : b.Mul(dt, a_r);
    const auto state_raw = b.Input(format::TensorFormat{.encoding = Encoding::kF16,
                                                        .layout = format::Layout::kDense,
                                                        .shape = ir::ShapeOf({128, 64, 4, 1})});
    const auto widened = b.Convert(state_raw, Encoding::kF32);
    const auto ran =
        b.Fused(FusedKind::kSsmScan, std::array{q, k, v, gate, dt, widened}, ir::SsmScanParams{});
    b.Output(ran[0]);
    b.Output(ran[1]);
    if (mutation == 2) b.Output(gate);
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_scan_mul_a", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("ssm_scan_mul_a", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, SsmGateNormPreservesSiluGateAndNormReaders) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_gate_norm", Any(ir::Fused(FusedKind::kSsmGateNorm))));
  const auto registry = Registry(std::move(implementations));
  for (unsigned mutation = 0; mutation != 3; ++mutation) {
    ir::Builder b;
    const auto y = b.Input(F32({8, 4}));
    const auto z = b.Input(F32({8, 4}));
    const auto w = b.Weight(F32({8}), W(0));
    const auto gate =
        b.Unary(b.Cont(z), mutation == 1 ? ir::UnaryFn::kSigmoid : ir::UnaryFn::kSilu);
    const auto gated = b.Mul(y, gate);
    const auto g3 = b.Reshape(gated, ir::ShapeOf({4, 2, 4}));
    const auto norm = b.RmsNorm(g3, 1e-5F);
    const auto flat = b.Reshape(norm, ir::ShapeOf({8, 4}));
    b.Output(b.Mul(flat, w));
    if (mutation == 2) b.Output(norm);
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_gate_norm", graph, registry, mutation == 0);
    if (mutation == 0) CheckMatcherRewrites("ssm_gate_norm", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, SsmChunkFoldsMamba2PrefillAndRefusesObservedConv) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  implementations.push_back(Fake("test.ssm_chunk", Any(ir::Fused(FusedKind::kSsmChunk))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t kHeads = 2, kHd = 64, kSk = 128, kGroups = 1, kRows = 64;
  constexpr std::uint64_t kInner = kHeads * kHd;
  constexpr std::uint64_t kCh = kInner + (2 * kGroups * kSk);
  constexpr std::uint64_t kEl = 4;
  for (const bool observed_conv : {false, true}) {
    ir::Builder b;
    const auto xbc = b.Input(F32({kCh, kRows, 1}));
    const auto gate = b.Input(F32({1, kHeads, kRows, 1}));
    const auto dt = b.Input(F32({1, kHeads, kRows, 1}));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const auto cw = b.Weight(F32({4, kCh}), W(0));
    const auto cb = b.Weight(F32({kCh}), W(1));
    const auto dw = b.Weight(F32({kHeads}), W(2));
    const auto hist_s = b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = 0});
    const auto rec_s = b.State(F32({kSk * kHd * kHeads, 1}), ir::StateRef{.tensor = 1});
    const auto h3 = b.Reshape(hist_s, ir::ShapeOf({3, kCh, 1}));
    const auto inp = b.Concat(h3, b.Cont(b.Transpose(xbc)), 0);
    const auto tail = b.View(
        inp, ir::ShapeOf({3, kCh, 1}),
        {kEl, (3 + kRows) * kEl, (3 + kRows) * kCh * kEl, (3 + kRows) * kCh * kEl}, kRows * kEl);
    b.CacheStore(hist_s, b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);
    const auto raw = b.Add(b.SsmConv(inp, cw), b.Reshape(cb, ir::ShapeOf({kCh, 1, 1})));
    const auto conv = b.Unary(raw, ir::UnaryFn::kSilu);
    const auto x_ssm = b.View(conv, ir::ShapeOf({kHd, kHeads, kRows, 1}),
                              {kEl, kHd * kEl, kCh * kEl, kCh * kRows * kEl}, 0);
    const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, kRows, 1}),
                              {kEl, kSk * kEl, kCh * kEl, kCh * kRows * kEl}, kInner * kEl);
    const auto c_ssm =
        b.View(conv, ir::ShapeOf({kSk, kGroups, kRows, 1}),
               {kEl, kSk * kEl, kCh * kEl, kCh * kRows * kEl}, (kInner + (kGroups * kSk)) * kEl);
    const auto state = b.Reshape(rec_s, ir::ShapeOf({kSk, kHd, kHeads, 1}));
    const auto ran =
        b.Fused(FusedKind::kSsmScan,
                std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), gate, dt, state},
                ir::SsmScanParams{});
    b.CacheStore(rec_s, b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
    const auto with_skip =
        b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1}))));
    b.Output(with_skip);
    if (observed_conv) b.Output(conv);
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_chunk", graph, registry, !observed_conv);
    if (!observed_conv) CheckMatcherRewrites("ssm_chunk", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, SsmOwnersJoinClosedMamba2DecodeChains) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  implementations.push_back(
      Fake("test.ssm_owners_conv", Any(ir::Fused(FusedKind::kSsmOwnersConv))));
  implementations.push_back(
      Fake("test.ssm_owners_scan", Any(ir::Fused(FusedKind::kSsmOwnersScan))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t kHeads = 2, kHd = 64, kSk = 128, kGroups = 1, kOwners = 2;
  constexpr std::uint64_t kInner = kHeads * kHd;
  constexpr std::uint64_t kCh = kInner + (2 * kGroups * kSk);
  constexpr std::uint64_t kEl = 4;
  for (const bool same_state : {false, true}) {
    ir::Builder b;
    const auto xbc = b.Input(F32({kCh, kOwners, 1}));
    const auto gate = b.Input(F32({1, kHeads, kOwners, 1}));
    const auto dt = b.Input(F32({1, kHeads, kOwners, 1}));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const auto cw = b.Weight(F32({4, kCh}), W(0));
    const auto dw = b.Weight(F32({kHeads}), W(1));
    std::array<ir::TensorId, kOwners> hist_s{}, rec_s{}, inps{}, outs{};
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      hist_s[o] = (same_state && o > 0)
                      ? hist_s[0]
                      : b.State(F32({3 * kCh, 1}),
                                ir::StateRef{.tensor = static_cast<std::uint16_t>(2 * o)});
      rec_s[o] = (same_state && o > 0)
                     ? rec_s[0]
                     : b.State(F32({kSk * kHd * kHeads, 1}),
                               ir::StateRef{.tensor = static_cast<std::uint16_t>((2 * o) + 1)});
      const auto h3 = b.Reshape(hist_s[o], ir::ShapeOf({3, kCh, 1}));
      const auto x_o = b.View(xbc, ir::ShapeOf({kCh, 1, 1}), {kEl, kCh * kEl, kCh * kEl, kCh * kEl},
                              o * kCh * kEl);
      inps[o] = b.Concat(h3, b.Cont(b.Transpose(x_o)), 0);
      const auto tail = b.View(inps[o], ir::ShapeOf({3, kCh, 1}),
                               {kEl, 4 * kEl, 4 * kCh * kEl, 4 * kCh * kEl}, kEl);
      b.CacheStore(hist_s[o], b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);
    }
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      const auto conv = b.Unary(b.SsmConv(inps[o], cw), ir::UnaryFn::kSilu);
      const auto x_ssm =
          b.View(conv, ir::ShapeOf({kHd, kHeads, 1, 1}), {kEl, kHd * kEl, kCh * kEl, kCh * kEl}, 0);
      const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}),
                                {kEl, kSk * kEl, kCh * kEl, kCh * kEl}, kInner * kEl);
      const auto c_ssm =
          b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}), {kEl, kSk * kEl, kCh * kEl, kCh * kEl},
                 (kInner + (kGroups * kSk)) * kEl);
      const auto g_o = b.View(gate, ir::ShapeOf({1, kHeads, 1, 1}),
                              {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
      const auto dt_o = b.View(dt, ir::ShapeOf({1, kHeads, 1, 1}),
                               {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
      const auto state = b.Reshape(rec_s[o], ir::ShapeOf({kSk, kHd, kHeads, 1}));
      const auto ran =
          b.Fused(FusedKind::kSsmScan,
                  std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), g_o, dt_o, state},
                  ir::SsmScanParams{});
      b.CacheStore(rec_s[o], b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
      outs[o] = b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1}))));
    }
    b.Output(b.Concat(outs[0], outs[1], 2));
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_owners", graph, registry, !same_state);
    if (!same_state) CheckMatcherRewrites("ssm_owners", graph, registry);
  }
}

TEST(PlannerPatternCoverageTest, SsmChunkAbsorbsFusedDtGateAndRefusesObservedDt) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  implementations.push_back(Fake("test.ssm_chunk", Any(ir::Fused(FusedKind::kSsmChunk))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t kHeads = 2, kHd = 64, kSk = 128, kGroups = 1, kRows = 64;
  constexpr std::uint64_t kInner = kHeads * kHd;
  constexpr std::uint64_t kCh = kInner + (2 * kGroups * kSk);
  constexpr std::uint64_t kEl = 4;
  // mode 0: finite clamp, mode 1: no clamp, mode 2: observed dt (refuses fused_dt).
  for (const int mode : {0, 1, 2}) {
    ir::Builder b;
    const auto xbc = b.Input(F32({kCh, kRows, 1}));
    const auto dt_raw = b.Input(F32({kHeads, kRows, 1}));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const auto cw = b.Weight(F32({4, kCh}), W(0));
    const auto cb = b.Weight(F32({kCh}), W(1));
    const auto dw = b.Weight(F32({kHeads}), W(2));
    const auto dt_bias = b.Weight(F32({kHeads}), W(3));
    const auto a_w = b.Weight(F32({kHeads}), W(4));
    const auto hist_s = b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = 0});
    const auto rec_s = b.State(F32({kSk * kHd * kHeads, 1}), ir::StateRef{.tensor = 1});

    ir::TensorId dt = b.Unary(b.Add(dt_raw, dt_bias), ir::UnaryFn::kSoftplus);
    if (mode != 1) {
      dt = b.Clamp(dt, 0.001F, 0.1F);
    }
    const auto dt_heads = b.Reshape(dt, ir::ShapeOf({1, kHeads, kRows, 1}));
    const auto a_head = b.Reshape(a_w, ir::ShapeOf({1, kHeads, 1, 1}));
    const auto gate = b.Mul(dt_heads, a_head);

    const auto h3 = b.Reshape(hist_s, ir::ShapeOf({3, kCh, 1}));
    const auto inp = b.Concat(h3, b.Cont(b.Transpose(xbc)), 0);
    const auto tail = b.View(
        inp, ir::ShapeOf({3, kCh, 1}),
        {kEl, (3 + kRows) * kEl, (3 + kRows) * kCh * kEl, (3 + kRows) * kCh * kEl}, kRows * kEl);
    b.CacheStore(hist_s, b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);
    const auto raw = b.Add(b.SsmConv(inp, cw), b.Reshape(cb, ir::ShapeOf({kCh, 1, 1})));
    const auto conv = b.Unary(raw, ir::UnaryFn::kSilu);
    const auto x_ssm = b.View(conv, ir::ShapeOf({kHd, kHeads, kRows, 1}),
                              {kEl, kHd * kEl, kCh * kEl, kCh * kRows * kEl}, 0);
    const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, kRows, 1}),
                              {kEl, kSk * kEl, kCh * kEl, kCh * kRows * kEl}, kInner * kEl);
    const auto c_ssm =
        b.View(conv, ir::ShapeOf({kSk, kGroups, kRows, 1}),
               {kEl, kSk * kEl, kCh * kEl, kCh * kRows * kEl}, (kInner + (kGroups * kSk)) * kEl);
    const auto state = b.Reshape(rec_s, ir::ShapeOf({kSk, kHd, kHeads, 1}));
    const auto ran =
        b.Fused(FusedKind::kSsmScan,
                std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), gate, dt_heads, state},
                ir::SsmScanParams{});
    b.CacheStore(rec_s, b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
    const auto with_skip =
        b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1}))));
    b.Output(with_skip);
    if (mode == 2) b.Output(dt);
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_chunk", graph, registry, true);
    CheckMatcherRewrites("ssm_chunk", graph, registry);

    const Policy default_policy{};
    const SelectionView view(registry, kDevice, default_policy, false, false);
    auto planned = ApplyPatternTable(std::span(FindPattern("ssm_chunk"), 1), graph, view, nullptr);
    ASSERT_TRUE(planned) << planned.error().detail;
    int chunk_nodes = 0;
    int softplus_nodes = 0;
    bool got_fused_dt = false;
    bool got_has_clamp = false;
    for (const auto& node : planned->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSsmChunk)) {
        ++chunk_nodes;
        const auto p = node.Params<ir::SsmChunkParams>();
        got_fused_dt = p.fused_dt;
        got_has_clamp = p.has_dt_clamp;
      }
      if (node.key == ir::Primitive(ir::Op::kUnary) &&
          node.Params<ir::UnaryParams>().fn == ir::UnaryFn::kSoftplus) {
        ++softplus_nodes;
      }
    }
    EXPECT_EQ(chunk_nodes, 1);
    EXPECT_EQ(got_fused_dt, mode != 2);
    EXPECT_EQ(got_has_clamp, mode == 0);
    EXPECT_EQ(softplus_nodes, mode == 2 ? 1 : 0);
  }
}

TEST(PlannerPatternCoverageTest, SsmChunkAbsorbsFusedDtGateMultiSegmentJoinedPrefill) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  implementations.push_back(Fake("test.ssm_chunk", Any(ir::Fused(FusedKind::kSsmChunk))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t kHeads = 2, kHd = 64, kSk = 128, kGroups = 1, kSegRows = 64;
  constexpr std::uint64_t kSegs = 4, kTotalRows = kSegs * kSegRows;
  constexpr std::uint64_t kInner = kHeads * kHd;
  constexpr std::uint64_t kCh = kInner + (2 * kGroups * kSk);
  constexpr std::uint64_t kEl = 4;

  ir::Builder b;
  const auto xbc_all = b.Input(F32({kCh, kTotalRows, 1}));
  const auto dt_raw_all = b.Input(F32({kHeads, kTotalRows, 1}));
  const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
  const auto cw = b.Weight(F32({4, kCh}), W(0));
  const auto cb = b.Weight(F32({kCh}), W(1));
  const auto dw = b.Weight(F32({kHeads}), W(2));
  const auto dt_bias = b.Weight(F32({kHeads}), W(3));
  const auto a_w = b.Weight(F32({kHeads}), W(4));

  std::vector<ir::TensorId> outputs;
  for (std::uint64_t s = 0; s < kSegs; ++s) {
    const auto hist_s =
        b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = static_cast<std::uint16_t>(2 * s)});
    const auto rec_s = b.State(F32({kSk * kHd * kHeads, 1}),
                               ir::StateRef{.tensor = static_cast<std::uint16_t>((2 * s) + 1)});
    const auto xbc = b.View(xbc_all, ir::ShapeOf({kCh, kSegRows, 1}),
                            {kEl, kCh * kEl, kCh * kSegRows * kEl, kCh * kSegRows * kEl},
                            s * kSegRows * kCh * kEl);
    const auto dt_raw =
        b.View(dt_raw_all, ir::ShapeOf({kHeads, kSegRows, 1}),
               {kEl, kHeads * kEl, kHeads * kSegRows * kEl, kHeads * kSegRows * kEl},
               s * kSegRows * kHeads * kEl);

    ir::TensorId dt =
        b.Clamp(b.Unary(b.Add(dt_raw, dt_bias), ir::UnaryFn::kSoftplus), 0.001F, 0.1F);
    const auto dt_heads = b.Reshape(dt, ir::ShapeOf({1, kHeads, kSegRows, 1}));
    const auto a_head = b.Reshape(a_w, ir::ShapeOf({1, kHeads, 1, 1}));
    const auto gate = b.Mul(dt_heads, a_head);

    const auto h3 = b.Reshape(hist_s, ir::ShapeOf({3, kCh, 1}));
    const auto inp = b.Concat(h3, b.Cont(b.Transpose(xbc)), 0);
    const auto tail =
        b.View(inp, ir::ShapeOf({3, kCh, 1}),
               {kEl, (3 + kSegRows) * kEl, (3 + kSegRows) * kCh * kEl, (3 + kSegRows) * kCh * kEl},
               kSegRows * kEl);
    b.CacheStore(hist_s, b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);
    const auto raw = b.Add(b.SsmConv(inp, cw), b.Reshape(cb, ir::ShapeOf({kCh, 1, 1})));
    const auto conv = b.Unary(raw, ir::UnaryFn::kSilu);
    const auto x_ssm = b.View(conv, ir::ShapeOf({kHd, kHeads, kSegRows, 1}),
                              {kEl, kHd * kEl, kCh * kEl, kCh * kSegRows * kEl}, 0);
    const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, kSegRows, 1}),
                              {kEl, kSk * kEl, kCh * kEl, kCh * kSegRows * kEl}, kInner * kEl);
    const auto c_ssm =
        b.View(conv, ir::ShapeOf({kSk, kGroups, kSegRows, 1}),
               {kEl, kSk * kEl, kCh * kEl, kCh * kSegRows * kEl}, (kInner + (kGroups * kSk)) * kEl);
    const auto state = b.Reshape(rec_s, ir::ShapeOf({kSk, kHd, kHeads, 1}));
    const auto ran =
        b.Fused(FusedKind::kSsmScan,
                std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), gate, dt_heads, state},
                ir::SsmScanParams{});
    b.CacheStore(rec_s, b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
    outputs.push_back(b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1})))));
  }
  const auto c01 = b.Concat(outputs[0], outputs[1], 2);
  const auto c23 = b.Concat(outputs[2], outputs[3], 2);
  b.Output(b.Concat(c01, c23, 2));
  auto graph = Finish(b);

  const Policy default_policy{};
  const SelectionView view(registry, kDevice, default_policy, false, false);
  auto planned = ApplyPatternTable(std::span(FindPattern("ssm_chunk"), 1), graph, view, nullptr);
  ASSERT_TRUE(planned) << planned.error().detail;
  int chunk_nodes = 0;
  int fused_dt_nodes = 0;
  int softplus_nodes = 0;
  for (const auto& node : planned->graph.nodes()) {
    if (node.key == ir::Fused(FusedKind::kSsmChunk)) {
      ++chunk_nodes;
      if (node.Params<ir::SsmChunkParams>().fused_dt) ++fused_dt_nodes;
    }
    if (node.key == ir::Primitive(ir::Op::kUnary) &&
        node.Params<ir::UnaryParams>().fn == ir::UnaryFn::kSoftplus) {
      ++softplus_nodes;
    }
  }
  EXPECT_EQ(chunk_nodes, 4);
  EXPECT_EQ(fused_dt_nodes, 4);
  EXPECT_EQ(softplus_nodes, 0);
}

TEST(PlannerPatternCoverageTest, SsmOwnersAbsorbsFusedDtGateMultiOwner) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  implementations.push_back(
      Fake("test.ssm_owners_conv", Any(ir::Fused(FusedKind::kSsmOwnersConv))));
  implementations.push_back(
      Fake("test.ssm_owners_scan", Any(ir::Fused(FusedKind::kSsmOwnersScan))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t kHeads = 2, kHd = 64, kSk = 128, kGroups = 1, kOwners = 4;
  constexpr std::uint64_t kInner = kHeads * kHd;
  constexpr std::uint64_t kCh = kInner + (2 * kGroups * kSk);
  constexpr std::uint64_t kEl = 4;
  for (const bool with_clamp : {true, false}) {
    ir::Builder b;
    const auto xbc = b.Input(F32({kCh, kOwners, 1}));
    const auto dt_raw = b.Input(F32({kHeads, kOwners, 1}));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const auto cw = b.Weight(F32({4, kCh}), W(0));
    const auto dw = b.Weight(F32({kHeads}), W(1));
    const auto dt_bias = b.Weight(F32({kHeads}), W(2));
    const auto a_w = b.Weight(F32({kHeads}), W(3));

    ir::TensorId dt = b.Unary(b.Add(dt_raw, dt_bias), ir::UnaryFn::kSoftplus);
    if (with_clamp) {
      dt = b.Clamp(dt, 0.001F, 0.1F);
    }
    const auto dt_heads = b.Reshape(dt, ir::ShapeOf({1, kHeads, kOwners, 1}));
    const auto gate = b.Mul(dt_heads, b.Reshape(a_w, ir::ShapeOf({1, kHeads, 1, 1})));

    std::array<ir::TensorId, kOwners> hist_s{}, rec_s{}, inps{}, outs{};
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      hist_s[o] =
          b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = static_cast<std::uint16_t>(2 * o)});
      rec_s[o] = b.State(F32({kSk * kHd * kHeads, 1}),
                         ir::StateRef{.tensor = static_cast<std::uint16_t>((2 * o) + 1)});
      const auto h3 = b.Reshape(hist_s[o], ir::ShapeOf({3, kCh, 1}));
      const auto x_o = b.View(xbc, ir::ShapeOf({kCh, 1, 1}), {kEl, kCh * kEl, kCh * kEl, kCh * kEl},
                              o * kCh * kEl);
      inps[o] = b.Concat(h3, b.Cont(b.Transpose(x_o)), 0);
      const auto tail = b.View(inps[o], ir::ShapeOf({3, kCh, 1}),
                               {kEl, 4 * kEl, 4 * kCh * kEl, 4 * kCh * kEl}, kEl);
      b.CacheStore(hist_s[o], b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);
    }
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      const auto conv = b.Unary(b.SsmConv(inps[o], cw), ir::UnaryFn::kSilu);
      const auto x_ssm =
          b.View(conv, ir::ShapeOf({kHd, kHeads, 1, 1}), {kEl, kHd * kEl, kCh * kEl, kCh * kEl}, 0);
      const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}),
                                {kEl, kSk * kEl, kCh * kEl, kCh * kEl}, kInner * kEl);
      const auto c_ssm =
          b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}), {kEl, kSk * kEl, kCh * kEl, kCh * kEl},
                 (kInner + (kGroups * kSk)) * kEl);
      const auto g_o = b.View(gate, ir::ShapeOf({1, kHeads, 1, 1}),
                              {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
      const auto dt_o = b.View(dt_heads, ir::ShapeOf({1, kHeads, 1, 1}),
                               {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
      const auto state = b.Reshape(rec_s[o], ir::ShapeOf({kSk, kHd, kHeads, 1}));
      const auto ran =
          b.Fused(FusedKind::kSsmScan,
                  std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), g_o, dt_o, state},
                  ir::SsmScanParams{});
      b.CacheStore(rec_s[o], b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
      outs[o] = b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1}))));
    }
    ir::TensorId joined = outs[0];
    for (std::uint64_t o = 1; o < kOwners; ++o) joined = b.Concat(joined, outs[o], 2);
    b.Output(joined);
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_owners", graph, registry, true);
    CheckMatcherRewrites("ssm_owners", graph, registry);

    const Policy default_policy{};
    const SelectionView view(registry, kDevice, default_policy, false, false);
    auto planned = ApplyPatternTable(std::span(FindPattern("ssm_owners"), 1), graph, view, nullptr);
    ASSERT_TRUE(planned) << planned.error().detail;
    int scan_nodes = 0;
    int softplus_nodes = 0;
    bool got_fused_dt = false;
    bool got_has_clamp = false;
    for (const auto& node : planned->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSsmOwnersScan)) {
        ++scan_nodes;
        const auto p = node.Params<ir::SsmOwnersScanParams>();
        got_fused_dt = p.fused_dt;
        got_has_clamp = p.has_dt_clamp;
      }
      if (node.key == ir::Primitive(ir::Op::kUnary) &&
          node.Params<ir::UnaryParams>().fn == ir::UnaryFn::kSoftplus) {
        ++softplus_nodes;
      }
    }
    EXPECT_EQ(scan_nodes, 1);
    EXPECT_TRUE(got_fused_dt);
    EXPECT_EQ(got_has_clamp, with_clamp);
    EXPECT_EQ(softplus_nodes, 0);
  }
}

TEST(PlannerPatternCoverageTest, SsmOwnersMultiOwnerWithNonZeroXbcViewOffset) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  implementations.push_back(
      Fake("test.ssm_owners_conv", Any(ir::Fused(FusedKind::kSsmOwnersConv))));
  implementations.push_back(
      Fake("test.ssm_owners_scan", Any(ir::Fused(FusedKind::kSsmOwnersScan))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t kHeads = 2, kHd = 64, kSk = 128, kGroups = 1, kOwners = 4;
  constexpr std::uint64_t kInner = kHeads * kHd;
  constexpr std::uint64_t kCh = kInner + (2 * kGroups * kSk);
  constexpr std::uint64_t kTot = kInner + kCh + kHeads;
  constexpr std::uint64_t kEl = 4;
  for (const bool with_clamp : {true, false}) {
    ir::Builder b;
    // Mirror mamba2.cc:272-279: proj [tot, owners], xbc view at offset d_inner*4,
    // dt_raw view at offset (d_inner + conv_ch)*4.
    const auto proj = b.Input(F32({kTot, kOwners}));
    const auto xbc =
        b.View(proj, ir::ShapeOf({kCh, kOwners, 1}),
               {kEl, kTot * kEl, kTot * kOwners * kEl, kTot * kOwners * kEl}, kInner * kEl);
    const auto dt_raw =
        b.View(proj, ir::ShapeOf({kHeads, kOwners, 1}),
               {kEl, kTot * kEl, kTot * kOwners * kEl, kTot * kOwners * kEl}, (kInner + kCh) * kEl);
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const auto cw = b.Weight(F32({4, kCh}), W(0));
    const auto dw = b.Weight(F32({kHeads}), W(1));
    const auto dt_bias = b.Weight(F32({kHeads}), W(2));
    const auto a_w = b.Weight(F32({kHeads}), W(3));

    ir::TensorId dt = b.Unary(b.Add(dt_raw, dt_bias), ir::UnaryFn::kSoftplus);
    if (with_clamp) {
      dt = b.Clamp(dt, 0.001F, 0.1F);
    }
    const auto dt_heads = b.Reshape(dt, ir::ShapeOf({1, kHeads, kOwners, 1}));
    const auto gate = b.Mul(dt_heads, b.Reshape(a_w, ir::ShapeOf({1, kHeads, 1, 1})));

    std::array<ir::TensorId, kOwners> hist_s{}, rec_s{}, inps{}, outs{};
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      hist_s[o] =
          b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = static_cast<std::uint16_t>(2 * o)});
      rec_s[o] = b.State(F32({kSk * kHd * kHeads, 1}),
                         ir::StateRef{.tensor = static_cast<std::uint16_t>((2 * o) + 1)});
      const auto h3 = b.Reshape(hist_s[o], ir::ShapeOf({3, kCh, 1}));
      const auto x_o = b.View(xbc, ir::ShapeOf({kCh, 1, 1}),
                              {kEl, kTot * kEl, kTot * kEl, kTot * kEl}, o * kTot * kEl);
      inps[o] = b.Concat(h3, b.Cont(b.Transpose(x_o)), 0);
      const auto tail = b.View(inps[o], ir::ShapeOf({3, kCh, 1}),
                               {kEl, 4 * kEl, 4 * kCh * kEl, 4 * kCh * kEl}, kEl);
      b.CacheStore(hist_s[o], b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);
    }
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      const auto conv = b.Unary(b.SsmConv(inps[o], cw), ir::UnaryFn::kSilu);
      const auto x_ssm =
          b.View(conv, ir::ShapeOf({kHd, kHeads, 1, 1}), {kEl, kHd * kEl, kCh * kEl, kCh * kEl}, 0);
      const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}),
                                {kEl, kSk * kEl, kCh * kEl, kCh * kEl}, kInner * kEl);
      const auto c_ssm =
          b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}), {kEl, kSk * kEl, kCh * kEl, kCh * kEl},
                 (kInner + (kGroups * kSk)) * kEl);
      const auto g_o = b.View(gate, ir::ShapeOf({1, kHeads, 1, 1}),
                              {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
      const auto dt_o = b.View(dt_heads, ir::ShapeOf({1, kHeads, 1, 1}),
                               {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
      const auto state = b.Reshape(rec_s[o], ir::ShapeOf({kSk, kHd, kHeads, 1}));
      const auto ran =
          b.Fused(FusedKind::kSsmScan,
                  std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), g_o, dt_o, state},
                  ir::SsmScanParams{});
      b.CacheStore(rec_s[o], b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
      outs[o] = b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1}))));
    }
    ir::TensorId joined = outs[0];
    for (std::uint64_t o = 1; o < kOwners; ++o) joined = b.Concat(joined, outs[o], 2);
    b.Output(joined);
    auto graph = Finish(b);
    CheckRegisteredRewrite("ssm_owners", graph, registry, true);
    CheckMatcherRewrites("ssm_owners", graph, registry);

    const Policy default_policy{};
    const SelectionView view(registry, kDevice, default_policy, false, false);
    auto planned = ApplyPatternTable(std::span(FindPattern("ssm_owners"), 1), graph, view, nullptr);
    ASSERT_TRUE(planned) << planned.error().detail;
    int conv_nodes = 0;
    int scan_nodes = 0;
    int concat_nodes = 0;
    int softplus_nodes = 0;
    std::uint32_t conv_owners = 0;
    std::uint32_t scan_owners = 0;
    bool got_fused_dt = false;
    bool got_has_clamp = false;
    for (const auto& node : planned->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSsmOwnersConv)) {
        ++conv_nodes;
        conv_owners = node.Params<ir::SsmOwnersConvParams>().owners;
      }
      if (node.key == ir::Fused(FusedKind::kSsmOwnersScan)) {
        ++scan_nodes;
        const auto p = node.Params<ir::SsmOwnersScanParams>();
        scan_owners = p.owners;
        got_fused_dt = p.fused_dt;
        got_has_clamp = p.has_dt_clamp;
      }
      if (node.key == ir::Primitive(ir::Op::kConcat)) {
        ++concat_nodes;
      }
      if (node.key == ir::Primitive(ir::Op::kUnary) &&
          node.Params<ir::UnaryParams>().fn == ir::UnaryFn::kSoftplus) {
        ++softplus_nodes;
      }
    }
    EXPECT_EQ(conv_nodes, 1);
    EXPECT_EQ(conv_owners, kOwners);
    EXPECT_EQ(scan_nodes, 1);
    EXPECT_EQ(scan_owners, kOwners);
    EXPECT_TRUE(got_fused_dt);
    EXPECT_EQ(got_has_clamp, with_clamp);
    EXPECT_EQ(concat_nodes, 0);
    EXPECT_EQ(softplus_nodes, 0);
  }
}

TEST(PlannerPatternCoverageTest, SsmOwnersChunksCohortsPastMaxOwners) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  implementations.push_back(
      Fake("test.ssm_owners_conv", Any(ir::Fused(FusedKind::kSsmOwnersConv))));
  implementations.push_back(
      Fake("test.ssm_owners_scan", Any(ir::Fused(FusedKind::kSsmOwnersScan))));
  const auto registry = Registry(std::move(implementations));
  constexpr std::uint64_t kHeads = 2, kHd = 64, kSk = 128, kGroups = 1;
  constexpr std::uint64_t kInner = kHeads * kHd;
  constexpr std::uint64_t kCh = kInner + (2 * kGroups * kSk);
  constexpr std::uint64_t kEl = 4;

  for (const std::uint64_t kOwners : {std::uint64_t{6}, std::uint64_t{8}, std::uint64_t{12}}) {
    for (const bool fused_dt : {false, true}) {
      SCOPED_TRACE("owners=" + std::to_string(kOwners) + " fused_dt=" + std::to_string(fused_dt));
      ir::Builder b;
      const auto xbc = b.Input(F32({kCh, kOwners, 1}));
      const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
      const auto cw = b.Weight(F32({4, kCh}), W(0));
      const auto dw = b.Weight(F32({kHeads}), W(1));

      ir::TensorId dt_heads{};
      ir::TensorId gate{};
      if (fused_dt) {
        const auto dt_raw = b.Input(F32({kHeads, kOwners, 1}));
        const auto dt_bias = b.Weight(F32({kHeads}), W(2));
        const auto a_w = b.Weight(F32({kHeads}), W(3));
        const auto dt = b.Unary(b.Add(dt_raw, dt_bias), ir::UnaryFn::kSoftplus);
        dt_heads = b.Reshape(dt, ir::ShapeOf({1, kHeads, kOwners, 1}));
        gate = b.Mul(dt_heads, b.Reshape(a_w, ir::ShapeOf({1, kHeads, 1, 1})));
      } else {
        gate = b.Input(F32({1, kHeads, kOwners, 1}));
        dt_heads = b.Input(F32({1, kHeads, kOwners, 1}));
      }

      std::vector<ir::TensorId> hist_s(kOwners), rec_s(kOwners), inps(kOwners), outs(kOwners);
      for (std::uint64_t o = 0; o < kOwners; ++o) {
        hist_s[o] =
            b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = static_cast<std::uint16_t>(2 * o)});
        rec_s[o] = b.State(F32({kSk * kHd * kHeads, 1}),
                           ir::StateRef{.tensor = static_cast<std::uint16_t>((2 * o) + 1)});
        const auto h3 = b.Reshape(hist_s[o], ir::ShapeOf({3, kCh, 1}));
        const auto x_o = b.View(xbc, ir::ShapeOf({kCh, 1, 1}),
                                {kEl, kCh * kEl, kCh * kEl, kCh * kEl}, o * kCh * kEl);
        inps[o] = b.Concat(h3, b.Cont(b.Transpose(x_o)), 0);
        const auto tail = b.View(inps[o], ir::ShapeOf({3, kCh, 1}),
                                 {kEl, 4 * kEl, 4 * kCh * kEl, 4 * kCh * kEl}, kEl);
        b.CacheStore(hist_s[o], b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);
      }
      for (std::uint64_t o = 0; o < kOwners; ++o) {
        const auto conv = b.Unary(b.SsmConv(inps[o], cw), ir::UnaryFn::kSilu);
        const auto x_ssm = b.View(conv, ir::ShapeOf({kHd, kHeads, 1, 1}),
                                  {kEl, kHd * kEl, kCh * kEl, kCh * kEl}, 0);
        const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}),
                                  {kEl, kSk * kEl, kCh * kEl, kCh * kEl}, kInner * kEl);
        const auto c_ssm =
            b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}), {kEl, kSk * kEl, kCh * kEl, kCh * kEl},
                   (kInner + (kGroups * kSk)) * kEl);
        const auto g_o = b.View(gate, ir::ShapeOf({1, kHeads, 1, 1}),
                                {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
        const auto dt_o = b.View(dt_heads, ir::ShapeOf({1, kHeads, 1, 1}),
                                 {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
        const auto state = b.Reshape(rec_s[o], ir::ShapeOf({kSk, kHd, kHeads, 1}));
        const auto ran =
            b.Fused(FusedKind::kSsmScan,
                    std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), g_o, dt_o, state},
                    ir::SsmScanParams{});
        b.CacheStore(rec_s[o], b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
        outs[o] = b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1}))));
      }
      ir::TensorId joined = outs[0];
      for (std::uint64_t o = 1; o < kOwners; ++o) joined = b.Concat(joined, outs[o], 2);
      b.Output(joined);
      auto graph = Finish(b);

      const Policy default_policy{};
      const SelectionView view(registry, kDevice, default_policy, false, false);
      auto planned =
          ApplyPatternTable(std::span(FindPattern("ssm_owners"), 1), graph, view, nullptr);
      ASSERT_TRUE(planned) << planned.error().detail;
      std::vector<std::uint32_t> conv_chunks;
      std::vector<std::uint32_t> scan_chunks;
      for (const auto& node : planned->graph.nodes()) {
        if (node.key == ir::Fused(FusedKind::kSsmOwnersConv)) {
          conv_chunks.push_back(node.Params<ir::SsmOwnersConvParams>().owners);
        }
        if (node.key == ir::Fused(FusedKind::kSsmOwnersScan)) {
          const auto p = node.Params<ir::SsmOwnersScanParams>();
          scan_chunks.push_back(p.owners);
          EXPECT_EQ(p.fused_dt, fused_dt);
        }
      }
      const std::size_t expected_chunks =
          static_cast<std::size_t>((kOwners + ir::kSsmOwnersMax - 1) / ir::kSsmOwnersMax);
      ASSERT_EQ(conv_chunks.size(), expected_chunks);
      ASSERT_EQ(scan_chunks.size(), expected_chunks);
      std::uint64_t total_owners = 0;
      for (std::size_t i = 0; i < expected_chunks; ++i) {
        EXPECT_EQ(conv_chunks[i], scan_chunks[i]);
        EXPECT_LE(conv_chunks[i], ir::kSsmOwnersMax);
        total_owners += conv_chunks[i];
      }
      EXPECT_EQ(total_owners, kOwners);
    }
  }
}

TEST(PlannerPatternCoverageTest, SsmChunkAndOwnersFoldMamba2WithQ16_0State) {
  auto implementations = Everything();
  implementations.push_back(Fake("test.ssm_scan", Any(ir::Fused(FusedKind::kSsmScan))));
  implementations.push_back(Fake("test.ssm_chunk", Any(ir::Fused(FusedKind::kSsmChunk))));
  implementations.push_back(
      Fake("test.ssm_owners_conv", Any(ir::Fused(FusedKind::kSsmOwnersConv))));
  implementations.push_back(
      Fake("test.ssm_owners_scan", Any(ir::Fused(FusedKind::kSsmOwnersScan))));
  const auto registry = Registry(std::move(implementations));

  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kHd = 64;
  constexpr std::uint64_t kSk = 128;
  constexpr std::uint64_t kGroups = 2;
  constexpr std::uint64_t kInner = kHeads * kHd;
  constexpr std::uint64_t kCh = kInner + (2 * kGroups * kSk);
  constexpr std::uint64_t kEl = 4;
  const Policy default_policy{};
  const SelectionView view(registry, kDevice, default_policy, false, false);
  const auto q16_state_fmt = format::TensorFormat{
      .encoding = Encoding::kQ16_0,
      .layout = format::Layout::kGgmlBlocks,
      .shape = ir::ShapeOf({kSk * kHd * kHeads, 1}),
  };

  // 1. Prefill (rows == 64) with Q16_0 recurrent state folds into kSsmChunk and absorbs Convert.
  {
    constexpr std::uint64_t kRows = 64;
    ir::Builder b;
    const auto xbc = b.Input(F32({kCh, kRows, 1}));
    const auto cw = b.Weight(F32({4, kCh}), W(0));
    const auto dt_raw = b.Input(F32({kHeads, kRows, 1}));
    const auto dt_bias = b.Weight(F32({kHeads}), W(1));
    const auto a_w = b.Weight(F32({kHeads}), W(2));
    const auto dw = b.Weight(F32({kHeads}), W(3));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const auto hist_s = b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = 0});
    const auto rec_s = b.State(q16_state_fmt, ir::StateRef{.tensor = 1});

    const auto dt = b.Unary(b.Add(dt_raw, dt_bias), ir::UnaryFn::kSoftplus);
    const auto dt_heads = b.Reshape(dt, ir::ShapeOf({1, kHeads, kRows, 1}));
    const auto gate = b.Mul(dt_heads, b.Reshape(a_w, ir::ShapeOf({1, kHeads, 1, 1})));

    const auto inp =
        b.Concat(b.Reshape(hist_s, ir::ShapeOf({3, kCh, 1})), b.Cont(b.Transpose(xbc)), 0);
    const auto tail = b.View(
        inp, ir::ShapeOf({3, kCh, 1}),
        {kEl, (kRows + 3) * kEl, (kRows + 3) * kCh * kEl, (kRows + 3) * kCh * kEl}, kRows * kEl);
    b.CacheStore(hist_s, b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);

    const auto conv = b.Unary(b.SsmConv(inp, cw), ir::UnaryFn::kSilu);
    const auto x_ssm = b.View(conv, ir::ShapeOf({kHd, kHeads, kRows, 1}),
                              {kEl, kHd * kEl, kCh * kEl, kCh * kRows * kEl}, 0);
    const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, kRows, 1}),
                              {kEl, kSk * kEl, kCh * kEl, kCh * kRows * kEl}, kInner * kEl);
    const auto c_ssm =
        b.View(conv, ir::ShapeOf({kSk, kGroups, kRows, 1}),
               {kEl, kSk * kEl, kCh * kEl, kCh * kRows * kEl}, (kInner + (kGroups * kSk)) * kEl);
    const auto state =
        b.Convert(b.Reshape(rec_s, ir::ShapeOf({kSk, kHd, kHeads, 1})), Encoding::kF32);
    const auto ran =
        b.Fused(FusedKind::kSsmScan,
                std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), gate, dt_heads, state},
                ir::SsmScanParams{});
    b.CacheStore(rec_s, b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
    const auto out = b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1}))));
    b.Output(out);
    auto graph = Finish(b);

    auto planned = ApplyPatternTable(std::span(FindPattern("ssm_chunk"), 1), graph, view, nullptr);
    ASSERT_TRUE(planned) << planned.error().detail;
    bool saw_chunk = false;
    bool saw_convert = false;
    for (const auto& node : planned->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSsmChunk)) {
        saw_chunk = true;
        EXPECT_EQ(planned->graph.tensor(node.src[5]).format.encoding, Encoding::kQ16_0);
      }
      if (node.key == ir::Primitive(Op::kConvert)) saw_convert = true;
    }
    EXPECT_TRUE(saw_chunk);
    EXPECT_FALSE(saw_convert);
  }

  // 2. Decode (C4 owners, rows == 1) with Q16_0 recurrent state folds into kSsmOwnersScan.
  {
    constexpr std::uint64_t kOwners = 4;
    ir::Builder b;
    const auto xbc = b.Input(F32({kCh, kOwners, 1}));
    const auto cw = b.Weight(F32({4, kCh}), W(0));
    const auto dt_raw = b.Input(F32({kHeads, kOwners, 1}));
    const auto dt_bias = b.Weight(F32({kHeads}), W(1));
    const auto a_w = b.Weight(F32({kHeads}), W(2));
    const auto dw = b.Weight(F32({kHeads}), W(3));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const auto dt = b.Unary(b.Add(dt_raw, dt_bias), ir::UnaryFn::kSoftplus);
    const auto dt_heads = b.Reshape(dt, ir::ShapeOf({1, kHeads, kOwners, 1}));
    const auto gate = b.Mul(dt_heads, b.Reshape(a_w, ir::ShapeOf({1, kHeads, 1, 1})));

    std::array<ir::TensorId, kOwners> hist_s{};
    std::array<ir::TensorId, kOwners> rec_s{};
    std::array<ir::TensorId, kOwners> inps{};
    std::array<ir::TensorId, kOwners> outs{};
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      hist_s[o] =
          b.State(F32({3 * kCh, 1}), ir::StateRef{.tensor = static_cast<std::uint16_t>(2 * o)});
      rec_s[o] =
          b.State(q16_state_fmt, ir::StateRef{.tensor = static_cast<std::uint16_t>((2 * o) + 1)});
      const auto x_o = b.View(xbc, ir::ShapeOf({kCh, 1, 1}), {kEl, kCh * kEl, kCh * kEl, kCh * kEl},
                              o * kCh * kEl);
      inps[o] =
          b.Concat(b.Reshape(hist_s[o], ir::ShapeOf({3, kCh, 1})), b.Cont(b.Transpose(x_o)), 0);
      const auto tail = b.View(inps[o], ir::ShapeOf({3, kCh, 1}),
                               {kEl, 4 * kEl, 4 * kCh * kEl, 4 * kCh * kEl}, kEl);
      b.CacheStore(hist_s[o], b.Reshape(b.Cont(tail), ir::ShapeOf({3 * kCh, 1})), idx);
    }
    for (std::uint64_t o = 0; o < kOwners; ++o) {
      const auto conv = b.Unary(b.SsmConv(inps[o], cw), ir::UnaryFn::kSilu);
      const auto x_ssm =
          b.View(conv, ir::ShapeOf({kHd, kHeads, 1, 1}), {kEl, kHd * kEl, kCh * kEl, kCh * kEl}, 0);
      const auto b_ssm = b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}),
                                {kEl, kSk * kEl, kCh * kEl, kCh * kEl}, kInner * kEl);
      const auto c_ssm =
          b.View(conv, ir::ShapeOf({kSk, kGroups, 1, 1}), {kEl, kSk * kEl, kCh * kEl, kCh * kEl},
                 (kInner + (kGroups * kSk)) * kEl);
      const auto g_o = b.View(gate, ir::ShapeOf({1, kHeads, 1, 1}),
                              {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
      const auto dt_o = b.View(dt_heads, ir::ShapeOf({1, kHeads, 1, 1}),
                               {kEl, kEl, kHeads * kEl, kHeads * kEl}, o * kHeads * kEl);
      const auto state =
          b.Convert(b.Reshape(rec_s[o], ir::ShapeOf({kSk, kHd, kHeads, 1})), Encoding::kF32);
      const auto ran =
          b.Fused(FusedKind::kSsmScan,
                  std::array{b.Cont(c_ssm), b.Cont(b_ssm), b.Cont(x_ssm), g_o, dt_o, state},
                  ir::SsmScanParams{});
      b.CacheStore(rec_s[o], b.Reshape(ran[1], ir::ShapeOf({kSk * kHd * kHeads, 1})), idx);
      outs[o] = b.Add(ran[0], b.Mul(x_ssm, b.Reshape(dw, ir::ShapeOf({1, kHeads, 1, 1}))));
    }
    ir::TensorId joined = outs[0];
    for (std::uint64_t o = 1; o < kOwners; ++o) joined = b.Concat(joined, outs[o], 2);
    b.Output(joined);
    auto graph = Finish(b);

    auto planned = ApplyPatternTable(std::span(FindPattern("ssm_owners"), 1), graph, view, nullptr);
    ASSERT_TRUE(planned) << planned.error().detail;
    bool saw_scan = false;
    bool saw_convert = false;
    for (const auto& node : planned->graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kSsmOwnersScan)) {
        saw_scan = true;
        for (std::uint64_t o = 0; o < kOwners; ++o) {
          EXPECT_EQ(planned->graph.tensor(node.src[6 + o]).format.encoding, Encoding::kQ16_0);
        }
      }
      if (node.key == ir::Primitive(Op::kConvert)) saw_convert = true;
    }
    EXPECT_TRUE(saw_scan);
    EXPECT_FALSE(saw_convert);
  }
}

TEST(PlannerPatternCoverageTest, EveryRegisteredMatcherHasPositiveAndRefusalControls) {
  struct Coverage {
    std::string_view pattern;
    std::string_view positive;
    std::string_view refusal;
  };
  constexpr Coverage coverage[] = {
      {"shared_i16_inputs",
       "PlannerPatternCoverageTest.SharedI16RequiresMultipleUnwrittenIndividuallySealedProducts",
       "PlannerPatternCoverageTest.SharedI16RequiresMultipleUnwrittenIndividuallySealedProducts"},
      {"prepared_i16_glu",
       "PlannerPatternCoverageTest.PreparedI16GluFusesSiblingPreparedProductsAndRefusesMismatch",
       "PlannerPatternCoverageTest.PreparedI16GluFusesSiblingPreparedProductsAndRefusesMismatch"},
      {"shared_fp8_inputs",
       "PlannerPatternCoverageTest.SharedFp8RequiresMultipleUnwrittenPreparedCandidates",
       "PlannerPatternCoverageTest.SharedFp8RequiresMultipleUnwrittenPreparedCandidates"},
      {"shared_fp4_inputs",
       "PlannerPatternCoverageTest.SharedFp4RequiresMultipleUnwrittenPreparedCandidates",
       "PlannerPatternCoverageTest.SharedFp4RequiresMultipleUnwrittenPreparedCandidates"},
      {"shared_q8_inputs",
       "PlannerPatternCoverageTest.SharedQ8RequiresMultipleUnwrittenPreparedCandidates",
       "PlannerPatternCoverageTest.SharedQ8RequiresMultipleUnwrittenPreparedCandidates"},
      {"rms_norm_prepare_fp8",
       "PlannerPatternCoverageTest.SharedFp8RequiresMultipleUnwrittenPreparedCandidates",
       "PlannerPatternCoverageTest.SharedFp8RequiresMultipleUnwrittenPreparedCandidates"},
      {"rms_norm_prepare_fp4",
       "PlannerPatternCoverageTest.SharedFp4RequiresMultipleUnwrittenPreparedCandidates",
       "PlannerPatternCoverageTest.SharedFp4RequiresMultipleUnwrittenPreparedCandidates"},
      {"bf16_glu_inputs",
       "PlannerPatternCoverageTest.SharedFp4RequiresMultipleUnwrittenPreparedCandidates",
       "PlannerPatternCoverageTest.SharedFp4RequiresMultipleUnwrittenPreparedCandidates"},
      {"glu_bf16_out", "PlannerPatternTest.GluBf16OutFusesSplitGluAndBf16Convert",
       "PlannerPatternTest.GluBf16OutFusesSplitGluAndBf16Convert"},
      {"bf16_dense_glu", "PlannerPatternTest.Bf16DenseGluRecordsGateAndUpInBf16WhenQualified",
       "PlannerPatternTest.Bf16DenseGluRecordsGateAndUpInBf16WhenQualified"},
      {"glu_f16_out", "PlannerPatternTest.GluF16OutAndF16TrellisGluFuseDecodeTrellisMlp",
       "PlannerPatternTest.GluF16OutAndF16TrellisGluFuseDecodeTrellisMlp"},
      {"f16_trellis_glu", "PlannerPatternTest.GluF16OutAndF16TrellisGluFuseDecodeTrellisMlp",
       "PlannerPatternTest.GluF16OutAndF16TrellisGluFuseDecodeTrellisMlp"},
      {"bf16_fp8_rows",
       "PlannerPatternCoverageTest.SharedFp8RequiresMultipleUnwrittenPreparedCandidates",
       "PlannerPatternCoverageTest.SharedFp8RequiresMultipleUnwrittenPreparedCandidates"},
      {"block32_i16_product",
       "PlannerPatternCoverageTest.I16ProductRequiresOrdinaryQ8ShapeAndExplicitNumericalAuthority",
       "PlannerPatternCoverageTest.I16ProductRequiresOrdinaryQ8ShapeAndExplicitNumericalAuthority"},
      {"tf32_product",
       "PlannerPatternCoverageTest.Tf32ProductRequiresAnF32ProductAndExplicitNumericalAuthority",
       "PlannerPatternCoverageTest.Tf32ProductRequiresAnF32ProductAndExplicitNumericalAuthority"},
      {"bf16_vector_product",
       "PlannerPatternCoverageTest.Bf16VectorProductAndGluRequireAffineSplitAndExplicitAuthority",
       "PlannerPatternCoverageTest.Bf16VectorProductAndGluRequireAffineSplitAndExplicitAuthority"},
      {"bf16_vector_glu",
       "PlannerPatternCoverageTest.Bf16VectorProductAndGluRequireAffineSplitAndExplicitAuthority",
       "PlannerPatternCoverageTest.Bf16VectorProductAndGluRequireAffineSplitAndExplicitAuthority"},
      {"affine_sibling_products",
       "PlannerPatternCoverageTest.AffineSiblingProductsMergesTwoOrThreeSplitDecodeProjs",
       "PlannerPatternCoverageTest.AffineSiblingProductsMergesTwoOrThreeSplitDecodeProjs"},
      {"bf16_sibling_products",
       "PlannerPatternCoverageTest.Bf16SiblingProductsMergesTwoToSixDecodeProjs",
       "PlannerPatternCoverageTest.Bf16SiblingProductsMergesTwoToSixDecodeProjs"},
      {"mxfp8_sibling_products",
       "PlannerPatternCoverageTest.Mxfp8SiblingProductsMergesTwoToFiveDecodeProjs",
       "PlannerPatternCoverageTest.Mxfp8SiblingProductsMergesTwoToFiveDecodeProjs"},
      {"bf16_stacked_siblings",
       "PlannerPatternCoverageTest.Bf16StackedSiblingsStacksSmallPrefillProjs",
       "PlannerPatternCoverageTest.Bf16StackedSiblingsStacksSmallPrefillProjs"},
      {"trellis_sibling_products",
       "PlannerPatternCoverageTest.TrellisSiblingProductsMergesTwoOrThreeTrellisDecodeProjs",
       "PlannerPatternCoverageTest.TrellisSiblingProductsMergesTwoOrThreeTrellisDecodeProjs"},
      {"f16_attention_operands",
       "PlannerPatternCoverageTest.F16AttentionOperandsRequireAMasklessQualifiedFlashCandidate",
       "PlannerPatternCoverageTest.F16AttentionOperandsRequireAMasklessQualifiedFlashCandidate"},
      {"tf32_attention", "PlannerPatternCoverageTest.Tf32AttentionRequiresQualifiedCandidate",
       "PlannerPatternCoverageTest.Tf32AttentionRequiresQualifiedCandidate"},
      {"rounded_index_mask",
       "PlannerPatternCoverageTest.RoundedMaskRequiresTheScoresVisibilityDomain",
       "PlannerPatternCoverageTest.RoundedMaskRequiresTheScoresVisibilityDomain"},
      {"state_bank_attention",
       "PlannerPatternTest.StateBanksKeepAttentionParametersAndRefuseObservableCopies",
       "PlannerPatternTest.StateBanksKeepAttentionParametersAndRefuseObservableCopies"},
      {"rms_norm_rope_tail",
       "PlannerPatternTest.Dsv4QHeadChecksTailOwnershipSideReadersAndInterveningWrites",
       "PlannerPatternTest.Dsv4QHeadChecksTailOwnershipSideReadersAndInterveningWrites"},
      {"inverse_rope_grouped_mul_mat",
       "PlannerPatternCoverageTest.InverseGroupedProductCannotEraseObservableRotation",
       "PlannerPatternCoverageTest.InverseGroupedProductCannotEraseObservableRotation"},
      {"softmax_pool_compress",
       "PlannerPatternTest.Dsv4CompressorChecksTheEntireCanonicalAssemblyAndReadOrder",
       "PlannerPatternTest.Dsv4CompressorChecksTheEntireCanonicalAssemblyAndReadOrder"},
      {"sinkhorn_hc_pre", "PlannerPatternTest.Dsv4HcPreChecksTheFullCarryAndPrimitiveArithmetic",
       "PlannerPatternTest.Dsv4HcPreChecksTheFullCarryAndPrimitiveArithmetic"},
      {"sinkhorn_hc_corridor",
       "PlannerPatternTest.SinkhornHcCorridorFusesPostAndMixAcrossDecodeAndPrefill",
       "PlannerPatternTest.SinkhornHcCorridorFusesPostAndMixAcrossDecodeAndPrefill"},
      {"sinkhorn_hc_init_corridor",
       "PlannerPatternTest.SinkhornHcInitCorridorFusesInitAcrossPrefillAndRefusesEscaped",
       "PlannerPatternTest.SinkhornHcInitCorridorFusesInitAcrossPrefillAndRefusesEscaped"},
      {"hc_post_flat_norm",
       "PlannerPatternTest.Dsv4HcPostPreservesBothOutputsAcrossComponentBoundaries",
       "PlannerPatternTest.Dsv4HcPostPreservesBothOutputsAcrossComponentBoundaries"},
      {"hc_prep", "PlannerPatternTest.HyperConnectionPrepRejectsLowRankScaleBias",
       "PlannerPatternTest.HyperConnectionPrepRejectsLowRankScaleBias"},
      {"hc_bf16_residual",
       "PlannerPatternCoverageTest."
       "HcBf16ResidualQualifiesClosedHcChainsAndRefusesExposedOrIncompatible",
       "PlannerPatternCoverageTest."
       "HcBf16ResidualQualifiesClosedHcChainsAndRefusesExposedOrIncompatible"},
      {"hc_mix", "PlannerPatternTest.HyperConnectionMixChecksItsStreamViewsAndFinalScale",
       "PlannerPatternTest.HyperConnectionMixChecksItsStreamViewsAndFinalScale"},
      {"hc_combine", "PlannerPatternTest.HyperConnectionCombineRejectsUnrepresentedScaleParameters",
       "PlannerPatternTest.HyperConnectionCombineRejectsUnrepresentedScaleParameters"},
      {"gdn_conv", "PlannerPatternTest.GdnHistoryChecksStandaloneCommitTail",
       "PlannerPatternTest.GdnHistoryChecksStandaloneCommitTail"},
      {"gdn_gates", "PlannerPatternCoverageTest.GdnGatesRequireVerifyAndSoftplus",
       "PlannerPatternCoverageTest.GdnGatesRequireVerifyAndSoftplus"},
      {"gdn_gate_products", "PlannerPatternCoverageTest.GdnGateProductsTakeBothProductsOfOneInput",
       "PlannerPatternCoverageTest.GdnGateProductsTakeBothProductsOfOneInput"},
      {"gdn_step", "PlannerPatternCoverageTest.GdnStepCannotDiscardAnObservedNextState",
       "PlannerPatternCoverageTest.GdnStepCannotDiscardAnObservedNextState"},
      {"gdn_chunk", "PlannerPatternCoverageTest.GdnChunkFoldsAPrefillConvolutionIntoTheRecurrence",
       "PlannerPatternCoverageTest.GdnChunkFoldsAPrefillConvolutionIntoTheRecurrence"},
      {"gdn_chunk_gate",
       "PlannerPatternCoverageTest.GdnChunkGateFoldsTheGatedNormIntoTheRecurrence",
       "PlannerPatternCoverageTest.GdnChunkGateFoldsTheGatedNormIntoTheRecurrence"},
      {"gdn_chunk_bf16_out",
       "PlannerPatternCoverageTest.GdnChunkBf16OutFusesGatedOutputIntoBf16MatMul",
       "PlannerPatternCoverageTest.GdnChunkBf16OutFusesGatedOutputIntoBf16MatMul"},
      {"gdn_chunk_bf16_out_fp8",
       "PlannerPatternCoverageTest.GdnChunkBf16OutFp8FusesGatedOutputIntoFp8MatMulAndAdd",
       "PlannerPatternCoverageTest.GdnChunkBf16OutFp8FusesGatedOutputIntoFp8MatMulAndAdd"},
      {"ssm_gate_norm_bf16_out",
       "PlannerPatternCoverageTest.SsmGateNormBf16OutFusesOutputIntoBf16MatMul",
       "PlannerPatternCoverageTest.SsmGateNormBf16OutFusesOutputIntoBf16MatMul"},
      {"gdn_owners",
       "PlannerPatternCoverageTest.GdnOwnersJoinOnlyClosedDecodeChainsOfDistinctOwners",
       "PlannerPatternCoverageTest.GdnOwnersJoinOnlyClosedDecodeChainsOfDistinctOwners"},
      {"gdn_norm_gate", "PlannerPatternCoverageTest.GdnNormGatePreservesGateFunctionAndNormReaders",
       "PlannerPatternCoverageTest.GdnNormGatePreservesGateFunctionAndNormReaders"},
      {"norm_gate_f16_out", "PlannerPatternTest.NormGateF16OutEliminatesReshapeConvertChain",
       "PlannerPatternTest.NormGateF16OutEliminatesReshapeConvertChain"},
      {"kda_decay_gate", "PlannerPatternTest.KdaDecayGateFusesAddMulSigmoidWithBroadcastAndScales",
       "PlannerPatternTest.KdaDecayGateFusesAddMulSigmoidWithBroadcastAndScales"},
      {"interleaved_norm_rope",
       "PlannerPatternCoverageTest.InterleavedNormRopeCannotElideAnObservedNorm",
       "PlannerPatternCoverageTest.InterleavedNormRopeCannotElideAnObservedNorm"},
      {"mean_pool_norm_rope_store",
       "PlannerPatternTest.QsaPoolingDoesNotDropRotationFrequencyFactors",
       "PlannerPatternTest.QsaPoolingDoesNotDropRotationFrequencyFactors"},
      {"block_sparse_attention", "PlannerPatternTest.QsaSelectionChecksItsFixedWeightsMasksAndBias",
       "PlannerPatternTest.QsaSelectionChecksItsFixedWeightsMasksAndBias"},
      {"prepared_head_gate",
       "PlannerPatternTest.QsaGateQualifiesItsDownstreamProductRatherThanItsMulAnchor",
       "PlannerPatternTest.QsaGateQualifiesItsDownstreamProductRatherThanItsMulAnchor"},
      {"moe_router", "PlannerPatternCoverageTest.MoeRouterPreservesGateComponentAndReaders",
       "PlannerPatternCoverageTest.MoeRouterPreservesGateComponentAndReaders"},
      {"moe_experts", "PlannerPatternCoverageTest.MoeGluAndExpertsRequireTheirOwnRoutingScales",
       "PlannerPatternCoverageTest.MoeGluAndExpertsRequireTheirOwnRoutingScales"},
      {"routed_experts", "PlannerPatternCoverageTest.RoutedExpertsTakeOnlyTheUnbiasedSeparateForm",
       "PlannerPatternCoverageTest.RoutedExpertsTakeOnlyTheUnbiasedSeparateForm"},
      {"moe_glu", "PlannerPatternCoverageTest.MoeGluAndExpertsRequireTheirOwnRoutingScales",
       "PlannerPatternCoverageTest.MoeGluAndExpertsRequireTheirOwnRoutingScales"},
      {"moe_combine", "PlannerPatternCoverageTest.MoeCombinePreservesReductionReadersAndAddOrder",
       "PlannerPatternCoverageTest.MoeCombinePreservesReductionReadersAndAddOrder"},
      {"vecq_glu",
       "PlannerPatternTest.QuantizedGluAuthenticatesBothProductsAndPreparedCompoundOperands",
       "PlannerPatternTest.QuantizedGluAuthenticatesBothProductsAndPreparedCompoundOperands"},
      {"grouped_glu", "PlannerPatternCoverageTest.GroupedGluTakesOnlyBothRoutedProductsOfOneInput",
       "PlannerPatternCoverageTest.GroupedGluTakesOnlyBothRoutedProductsOfOneInput"},
      {"mul_mat_id_glu",
       "PlannerPatternCoverageTest.MulMatIdGluAndAddFuseRoutedExpertsWithOptionalBiases",
       "PlannerPatternCoverageTest.MulMatIdGluAndAddFuseRoutedExpertsWithOptionalBiases"},
      {"mul_mat_id_add",
       "PlannerPatternCoverageTest.MulMatIdGluAndAddFuseRoutedExpertsWithOptionalBiases",
       "PlannerPatternCoverageTest.MulMatIdGluAndAddFuseRoutedExpertsWithOptionalBiases"},
      {"mxfp8_inputs", "PlannerPatternCoverageTest.Mxfp8InputsRequireEncodedWeightsAndPreparation",
       "PlannerPatternCoverageTest.Mxfp8InputsRequireEncodedWeightsAndPreparation"},
      {"selected_mxfp8_inputs",
       "PlannerPatternCoverageTest.SelectedMxfp8InputsRequireAuthorityAndDeclaredFp8Inputs",
       "PlannerPatternCoverageTest.SelectedMxfp8InputsRequireAuthorityAndDeclaredFp8Inputs"},
      {"trellis_mxfp8_inputs", "PlannerTest.Exl3DenseMxfp8GatedOnArithmeticRowsAndCapabilities",
       "PlannerTest.Exl3DenseMxfp8GatedOnArithmeticRowsAndCapabilities"},
      {"trellis_mxfp8_sibling_products",
       "PlannerTest.Exl3DenseMxfp8SiblingProductsDeduplicateSharedInput",
       "PlannerTest.Exl3DenseMxfp8SiblingProductsDeduplicateSharedInput"},
      {"trellis_mxfp8_glu_product",
       "PlannerTest.Exl3DenseMxfp8GluProductFusesPrivateGluAndRequiresMxfp8Seal",
       "PlannerTest.Exl3DenseMxfp8GluProductFusesPrivateGluAndRequiresMxfp8Seal"},
      {"hc_fold_inputs", "PlannerPatternCoverageTest.FoldReadersReuseOnlyTheMatchingEncoding",
       "PlannerPatternCoverageTest.FoldReadersReuseOnlyTheMatchingEncoding"},
      {"qk_attention", "PlannerPatternCoverageTest.QkAttentionKeepsMaskSemanticsAndProductReaders",
       "PlannerPatternCoverageTest.QkAttentionKeepsMaskSemanticsAndProductReaders"},
      {"split_gated_residual_modulate",
       "PlannerPatternTest.SplitResidualJoinsTheModulationOfItsSum",
       "PlannerPatternTest.SplitResidualJoinsTheModulationOfItsSum"},
      {"bf16_branch", "PlannerPatternTest.Bf16BranchRecordsTheResidualsBranchInBf16",
       "PlannerPatternTest.Bf16BranchRecordsTheResidualsBranchInBf16"},
      {"bf16_inputs",
       "PlannerPatternTest.DefaultPreparationRequiresIncumbentFactsAndConstrainsFinalCompetitors",
       "PlannerPatternTest.DefaultPreparationRequiresIncumbentFactsAndConstrainsFinalCompetitors"},
      {"bf16_rows", "PlannerPatternCoverageTest.Bf16RowsRequireOnlyPermittedConsumers",
       "PlannerPatternCoverageTest.Bf16RowsRequireOnlyPermittedConsumers"},
      {"grouped_down_combine",
       "PlannerPatternCoverageTest.GroupedDownCombineFusesRoutedDownAndRefusesIncompatible",
       "PlannerPatternCoverageTest.GroupedDownCombineFusesRoutedDownAndRefusesIncompatible"},
      {"bf16_moe_down",
       "PlannerPatternCoverageTest.Bf16MoeDownRequiresQualifiedAuthorityAndCombineOnly",
       "PlannerPatternCoverageTest.Bf16MoeDownRequiresQualifiedAuthorityAndCombineOnly"},
      {"bf16_moe_act_out",
       "PlannerPatternCoverageTest.Bf16MoeActOutFusesGluIntoBf16DownAndRefusesObserved",
       "PlannerPatternCoverageTest.Bf16MoeActOutFusesGluIntoBf16DownAndRefusesObserved"},
      {"grouped_vecq", "PlannerPatternTest.GroupedVecQRequiresTheActualProductQualification",
       "PlannerPatternTest.GroupedVecQRequiresTheActualProductQualification"},
      {"vecq_inputs",
       "PlannerPatternTest.MqaOutAGroupedAndDenseVecQQualifyAtOneRowAndRefuseMultiRow",
       "PlannerPatternTest.MqaOutAGroupedAndDenseVecQQualifyAtOneRowAndRefuseMultiRow"},
      {"spatial_channel_norm", "PlannerPatternTest.SpatialChannelNormTakesTheWholeLayoutRoundTrip",
       "PlannerPatternTest.SpatialChannelNormTakesTheWholeLayoutRoundTrip"},
      {"rms_norm_mul_rope", "PlannerPatternTest.TheLongerChainComesFirst",
       "PlannerPatternTest.TheLongerChainComesFirst"},
      {"rms_norm_mul_rope_sections",
       "PlannerPatternTest.RotatedSectionsTakeTheWeightWideningAndPositionCopies",
       "PlannerPatternTest.RotatedSectionsTakeTheWeightWideningAndPositionCopies"},
      {"rms_norm_mul_add", "PlannerPatternTest.NormThenResidualAdd",
       "PlannerPatternTest.NormThenResidualAdd"},
      {"split_modulate", "PlannerPatternTest.SplitModulationAndGatedResidualFuseTheirConditioning",
       "PlannerPatternTest.SplitModulationAndGatedResidualFuseTheirConditioning"},
      {"split_gated_residual",
       "PlannerPatternCoverageTest.SplitGatedResidualRequiresTanhAndPrivateIntermediates",
       "PlannerPatternCoverageTest.SplitGatedResidualRequiresTanhAndPrivateIntermediates"},
      {"bf16_glu", "PlannerPatternTest.Bf16GluRecordsTheMlpInBf16",
       "PlannerPatternTest.Bf16GluRecordsTheMlpInBf16"},
      {"float_mul_mat_glu",
       "PlannerPatternCoverageTest.PairedAndFloatingGluPreserveSharedInputAndVisibleProducts",
       "PlannerPatternCoverageTest.PairedAndFloatingGluPreserveSharedInputAndVisibleProducts"},
      {"float_mul_mat_add",
       "PlannerPatternCoverageTest.FloatProductAddPreservesExplicitArithmeticAndShape",
       "PlannerPatternCoverageTest.FloatProductAddPreservesExplicitArithmeticAndShape"},
      {"mul_mat_glu", "PlannerPatternTest.GateAndUpProductsJoinTheirGlu",
       "PlannerPatternTest.GateAndUpProductsJoinTheirGlu"},
      {"glu_product", "PlannerPatternCoverageTest.GluProductTakesItsPrivateGluAndResidual",
       "PlannerPatternCoverageTest.GluProductTakesItsPrivateGluAndResidual"},
      {"product_add", "PlannerPatternCoverageTest.ProductAddTakesASoleSameShapeResidual",
       "PlannerPatternCoverageTest.ProductAddTakesASoleSameShapeResidual"},
      {"product_bias", "PlannerPatternCoverageTest.ProductBiasFusesBroadcastBiasAtMultiRow",
       "PlannerPatternCoverageTest.ProductBiasFusesBroadcastBiasAtMultiRow"},
      {"prepared_product_add",
       "PlannerPatternCoverageTest.PreparedProductAddFusesPreparedMxfp8ProductWithSoleResidual",
       "PlannerPatternCoverageTest.PreparedProductAddFusesPreparedMxfp8ProductWithSoleResidual"},
      {"rope_store", "PlannerPatternTest.ARotationStoredWhole",
       "PlannerPatternTest.ARotationStoredWhole"},
      {"rms_norm_mul", "PlannerPatternTest.NormAndItsWeightFuse",
       "PlannerPatternTest.NothingFusesAnIntermediateReadElsewhere"},
      {"owner_attention",
       "PlannerPatternCoverageTest.OwnerAttentionRequiresCompatibleOwnersAndPrivateQueries",
       "PlannerPatternCoverageTest.OwnerAttentionRequiresCompatibleOwnersAndPrivateQueries"},
      {"trellis_products",
       "PlannerPatternCoverageTest.TrellisProductsRequireContiguousInputAndAvailableConversion",
       "PlannerPatternCoverageTest.TrellisProductsRequireContiguousInputAndAvailableConversion"},
      {"paired_glu_products",
       "PlannerPatternCoverageTest.PairedAndFloatingGluPreserveSharedInputAndVisibleProducts",
       "PlannerPatternCoverageTest.PairedAndFloatingGluPreserveSharedInputAndVisibleProducts"},
      {"prepared_inputs", "PlannerPatternTest.ProductsOfOneInputShareItsPreparation",
       "PlannerPatternTest.ProductsOfOneInputShareItsPreparation"},
      {"grouped_stores", "PlannerBatchTest.ConsecutiveStoresRunAsOne",
       "PlannerBatchTest.ConsecutiveStoresRunAsOne"},
      {"ssm_gate_norm", "PlannerPatternCoverageTest.SsmGateNormPreservesSiluGateAndNormReaders",
       "PlannerPatternCoverageTest.SsmGateNormPreservesSiluGateAndNormReaders"},
      {"ssm_chunk", "PlannerPatternCoverageTest.SsmChunkFoldsMamba2PrefillAndRefusesObservedConv",
       "PlannerPatternCoverageTest.SsmChunkFoldsMamba2PrefillAndRefusesObservedConv"},
      {"ssm_owners", "PlannerPatternCoverageTest.SsmOwnersJoinClosedMamba2DecodeChains",
       "PlannerPatternCoverageTest.SsmOwnersJoinClosedMamba2DecodeChains"},
      {"ssm_scan_state",
       "PlannerPatternCoverageTest.SsmScanStateFoldsPackedStateAndRefusesObserved",
       "PlannerPatternCoverageTest.SsmScanStateFoldsPackedStateAndRefusesObserved"},
      {"ssm_dt", "PlannerPatternCoverageTest.SsmDtFusesBiasSoftplusClampAndRefusesObserved",
       "PlannerPatternCoverageTest.SsmDtFusesBiasSoftplusClampAndRefusesObserved"},
      {"ssm_scan_mul_a",
       "PlannerPatternCoverageTest.SsmScanMulAFoldsGateMulAndComposesWithPackedState",
       "PlannerPatternCoverageTest.SsmScanMulAFoldsGateMulAndComposesWithPackedState"},
      {"matmul_relu2",
       "PlannerPatternCoverageTest."
       "MatMulRelu2FusesProductAndSquaredReluAndRefusesObservedOrNonDefault",
       "PlannerPatternCoverageTest."
       "MatMulRelu2FusesProductAndSquaredReluAndRefusesObservedOrNonDefault"},
      {"clamped_relu2",
       "PlannerPatternCoverageTest.ClampedRelu2FusesTanhClampBf16Relu2AndRefusesMismatchedScale",
       "PlannerPatternCoverageTest.ClampedRelu2FusesTanhClampBf16Relu2AndRefusesMismatchedScale"},
      {"relu2", "PlannerPatternCoverageTest.Relu2FusesUnaryReluAndSelfMulAndRefusesObservedRelu",
       "PlannerPatternCoverageTest.Relu2FusesUnaryReluAndSelfMulAndRefusesObservedRelu"},
      {"cancel_transpose",
       "PlannerPatternCoverageTest.CancelTransposeCancelsRoundTripAndRefusesMismatchedPermute",
       "PlannerPatternCoverageTest.CancelTransposeCancelsRoundTripAndRefusesMismatchedPermute"},
      {"cancel_qkv_concat",
       "PlannerPatternTest.CancelQkvConcatRewritesSpatialAttentionAndRefusesExtraReader",
       "PlannerPatternTest.CancelQkvConcatRewritesSpatialAttentionAndRefusesExtraReader"},
      {"f16_attention_intermediates",
       "PlannerPatternCoverageTest."
       "F16AttentionIntermediatesRequiresMultiRowQualifiedFlashCandidate",
       "PlannerPatternCoverageTest."
       "F16AttentionIntermediatesRequiresMultiRowQualifiedFlashCandidate"},
      {"gelu_tanh_approx", "PlannerPatternTest.GeluTanhApproxRequiresNumericalGrant",
       "PlannerPatternTest.GeluTanhApproxRequiresNumericalGrant"},
      {"ple_mix", "PlannerPatternTest.PleMixFusionMatchesSingleAndMultiOwner",
       "PlannerPatternTest.PleMixFusionMatchesSingleAndMultiOwner"},
      {"owner_biased_attention", "PlannerTest.OwnerBiasedAttentionMatchesTwoAndFourOwners",
       "PlannerTest.OwnerBiasedAttentionMatchesTwoAndFourOwners"},
      {"dual_gate_proj_tanh_mix",
       "PlannerPatternTest.Track2CCDualGateProjTanhMixAndShortConvAddFusions",
       "PlannerPatternTest.Track2CCDualGateProjTanhMixAndShortConvAddFusions"},
      {"short_conv_add", "PlannerPatternTest.Track2CCDualGateProjTanhMixAndShortConvAddFusions",
       "PlannerPatternTest.Track2CCDualGateProjTanhMixAndShortConvAddFusions"},
      {"hc_up_fold", "PlannerPatternTest.HcUpFoldFusesInRound2",
       "PlannerPatternTest.HcUpFoldFusesInRound2"},
  };
  // M4: each registered rewrite's positive control also runs the mutation
  // harness (CheckMutationsRefuse, through CheckRegisteredRewrite or
  // CheckMatcherRewrites) in the test named here, or the pattern is exempt
  // for the reason given.
  struct Mutated {
    std::string_view pattern;
    std::string_view test;
  };
  constexpr Mutated mutated[] = {
      {"block_sparse_attention",
       "PlannerPatternTest.QsaSelectionChecksItsFixedWeightsMasksAndBias"},
      {"cancel_transpose",
       "PlannerPatternCoverageTest.CancelTransposeCancelsRoundTripAndRefusesMismatchedPermute"},
      {"cancel_qkv_concat",
       "PlannerPatternTest.CancelQkvConcatRewritesSpatialAttentionAndRefusesExtraReader"},
      {"f16_attention_intermediates",
       "PlannerPatternCoverageTest."
       "F16AttentionIntermediatesRequiresMultiRowQualifiedFlashCandidate"},
      {"gelu_tanh_approx", "PlannerPatternTest.GeluTanhApproxRequiresNumericalGrant"},
      {"float_mul_mat_add",
       "PlannerPatternCoverageTest.FloatProductAddPreservesExplicitArithmeticAndShape"},
      {"float_mul_mat_glu",
       "PlannerPatternCoverageTest.PairedAndFloatingGluPreserveSharedInputAndVisibleProducts"},
      {"glu_product", "PlannerPatternCoverageTest.GluProductTakesItsPrivateGluAndResidual"},
      {"product_add", "PlannerPatternCoverageTest.ProductAddTakesASoleSameShapeResidual"},
      {"product_bias", "PlannerPatternCoverageTest.ProductBiasFusesBroadcastBiasAtMultiRow"},
      {"prepared_product_add",
       "PlannerPatternCoverageTest.PreparedProductAddFusesPreparedMxfp8ProductWithSoleResidual"},
      {"gdn_conv", "PlannerPatternTest.GdnHistoryChecksStandaloneCommitTail"},
      {"gdn_gates", "PlannerPatternCoverageTest.GdnGatesRequireVerifyAndSoftplus"},
      {"gdn_gate_products", "PlannerPatternCoverageTest.GdnGateProductsTakeBothProductsOfOneInput"},
      {"gdn_norm_gate",
       "PlannerPatternCoverageTest.GdnNormGatePreservesGateFunctionAndNormReaders"},
      {"norm_gate_f16_out", "PlannerPatternTest.NormGateF16OutEliminatesReshapeConvertChain"},
      {"kda_decay_gate", "PlannerPatternTest.KdaDecayGateFusesAddMulSigmoidWithBroadcastAndScales"},
      {"gdn_step", "PlannerPatternCoverageTest.GdnStepCannotDiscardAnObservedNextState"},
      {"gdn_chunk", "PlannerPatternCoverageTest.GdnChunkFoldsAPrefillConvolutionIntoTheRecurrence"},
      {"gdn_chunk_gate",
       "PlannerPatternCoverageTest.GdnChunkGateFoldsTheGatedNormIntoTheRecurrence"},
      {"gdn_owners",
       "PlannerPatternCoverageTest.GdnOwnersJoinOnlyClosedDecodeChainsOfDistinctOwners"},
      {"grouped_vecq", "PlannerPatternTest.GroupedVecQRequiresTheActualProductQualification"},
      {"hc_combine",
       "PlannerPatternTest.HyperConnectionCombineRejectsUnrepresentedScaleParameters"},
      {"hc_mix", "PlannerPatternTest.HyperConnectionMixChecksItsStreamViewsAndFinalScale"},
      {"hc_post_flat_norm",
       "PlannerPatternTest.Dsv4HcPostPreservesBothOutputsAcrossComponentBoundaries"},
      {"hc_prep", "PlannerPatternTest.HyperConnectionPrepRejectsLowRankScaleBias"},
      {"interleaved_norm_rope",
       "PlannerPatternCoverageTest.InterleavedNormRopeCannotElideAnObservedNorm"},
      {"inverse_rope_grouped_mul_mat",
       "PlannerPatternCoverageTest.InverseGroupedProductCannotEraseObservableRotation"},
      {"mean_pool_norm_rope_store",
       "PlannerPatternTest.QsaPoolingDoesNotDropRotationFrequencyFactors"},
      {"moe_combine", "PlannerPatternCoverageTest.MoeCombinePreservesReductionReadersAndAddOrder"},
      {"moe_experts", "PlannerPatternCoverageTest.MoeGluAndExpertsRequireTheirOwnRoutingScales"},
      {"moe_glu", "PlannerPatternCoverageTest.MoeGluAndExpertsRequireTheirOwnRoutingScales"},
      {"moe_router", "PlannerPatternCoverageTest.MoeRouterPreservesGateComponentAndReaders"},
      {"mul_mat_glu", "PlannerPatternTest.GateAndUpProductsJoinTheirGlu"},
      {"owner_attention",
       "PlannerPatternCoverageTest.OwnerAttentionRequiresCompatibleOwnersAndPrivateQueries"},
      {"paired_glu_products",
       "PlannerPatternCoverageTest.PairedAndFloatingGluPreserveSharedInputAndVisibleProducts"},
      {"prepared_inputs", "PlannerPatternTest.ProductsOfOneInputShareItsPreparation"},
      {"qk_attention", "PlannerPatternCoverageTest.QkAttentionKeepsMaskSemanticsAndProductReaders"},
      {"rms_norm_mul", "PlannerPatternTest.NormAndItsWeightFuse"},
      {"rms_norm_mul_add", "PlannerPatternTest.NormThenResidualAdd"},
      {"rms_norm_mul_rope", "PlannerPatternTest.TheLongerChainComesFirst"},
      {"rms_norm_mul_rope_sections",
       "PlannerPatternTest.RotatedSectionsTakeTheWeightWideningAndPositionCopies"},
      {"rope_store", "PlannerPatternTest.ARotationStoredWhole"},
      {"rounded_index_mask",
       "PlannerPatternCoverageTest.RoundedMaskRequiresTheScoresVisibilityDomain"},
      {"routed_experts", "PlannerPatternCoverageTest.RoutedExpertsTakeOnlyTheUnbiasedSeparateForm"},
      {"sinkhorn_hc_pre", "PlannerPatternTest.Dsv4HcPreChecksTheFullCarryAndPrimitiveArithmetic"},
      {"sinkhorn_hc_corridor",
       "PlannerPatternTest.SinkhornHcCorridorFusesPostAndMixAcrossDecodeAndPrefill"},
      {"sinkhorn_hc_init_corridor",
       "PlannerPatternTest.SinkhornHcInitCorridorFusesInitAcrossPrefillAndRefusesEscaped"},
      {"softmax_pool_compress",
       "PlannerPatternTest.Dsv4CompressorChecksTheEntireCanonicalAssemblyAndReadOrder"},
      {"spatial_channel_norm", "PlannerPatternTest.SpatialChannelNormTakesTheWholeLayoutRoundTrip"},
      {"split_gated_residual",
       "PlannerPatternCoverageTest.SplitGatedResidualRequiresTanhAndPrivateIntermediates"},
      {"split_modulate", "PlannerPatternTest.SplitModulationAndGatedResidualFuseTheirConditioning"},
      {"ssm_gate_norm", "PlannerPatternCoverageTest.SsmGateNormPreservesSiluGateAndNormReaders"},
      {"ssm_chunk", "PlannerPatternCoverageTest.SsmChunkFoldsMamba2PrefillAndRefusesObservedConv"},
      {"ssm_owners", "PlannerPatternCoverageTest.SsmOwnersJoinClosedMamba2DecodeChains"},
      {"ssm_scan_state",
       "PlannerPatternCoverageTest.SsmScanStateFoldsPackedStateAndRefusesObserved"},
      {"ssm_dt", "PlannerPatternCoverageTest.SsmDtFusesBiasSoftplusClampAndRefusesObserved"},
      {"ssm_scan_mul_a",
       "PlannerPatternCoverageTest.SsmScanMulAFoldsGateMulAndComposesWithPackedState"},
      {"matmul_relu2",
       "PlannerPatternCoverageTest."
       "MatMulRelu2FusesProductAndSquaredReluAndRefusesObservedOrNonDefault"},
      {"clamped_relu2",
       "PlannerPatternCoverageTest.ClampedRelu2FusesTanhClampBf16Relu2AndRefusesMismatchedScale"},
      {"relu2", "PlannerPatternCoverageTest.Relu2FusesUnaryReluAndSelfMulAndRefusesObservedRelu"},
      {"ple_mix", "PlannerPatternTest.PleMixFusionMatchesSingleAndMultiOwner"},
      {"owner_biased_attention", "PlannerTest.OwnerBiasedAttentionMatchesTwoAndFourOwners"},
      {"dual_gate_proj_tanh_mix",
       "PlannerPatternTest.Track2CCDualGateProjTanhMixAndShortConvAddFusions"},
      {"short_conv_add", "PlannerPatternTest.Track2CCDualGateProjTanhMixAndShortConvAddFusions"},
      {"hc_up_fold", "PlannerPatternTest.HcUpFoldFusesInRound2"},
      {"grouped_down_combine",
       "PlannerPatternCoverageTest.GroupedDownCombineFusesRoutedDownAndRefusesIncompatible"},
  };
  std::vector<std::string> tests;
  const auto* unit = ::testing::UnitTest::GetInstance();
  for (int s = 0; s != unit->total_test_suite_count(); ++s) {
    const auto* suite = unit->GetTestSuite(s);
    for (int t = 0; t != suite->total_test_count(); ++t)
      tests.push_back(std::string(suite->name()) + "." + suite->GetTestInfo(t)->name());
  }
  std::vector<std::string_view> covered, registered;
  for (const auto& item : coverage) {
    SCOPED_TRACE(item.pattern);
    EXPECT_TRUE(std::ranges::contains(tests, item.positive));
    EXPECT_TRUE(std::ranges::contains(tests, item.refusal));
    covered.push_back(item.pattern);
  }
  for (const auto& pattern : llmp::planner::Patterns())
    if (pattern.kind == PatternKind::kRewrite || pattern.kind == PatternKind::kBatch)
      registered.push_back(pattern.name);
  std::ranges::sort(covered);
  std::ranges::sort(registered);
  EXPECT_EQ(covered, registered);
  // Every registered pattern is mutation-harnessed or exempt, never both.
  std::vector<std::string_view> mutation_covered;
  for (const auto& item : mutated) {
    SCOPED_TRACE(item.pattern);
    EXPECT_TRUE(std::ranges::contains(tests, item.test));
    mutation_covered.push_back(item.pattern);
  }
  for (const auto& item : kMutationExempt) {
    SCOPED_TRACE(item.pattern);
    EXPECT_FALSE(item.reason.empty());
    EXPECT_FALSE(std::ranges::contains(mutation_covered, item.pattern));
    mutation_covered.push_back(item.pattern);
  }
  std::ranges::sort(mutation_covered);
  EXPECT_EQ(mutation_covered, registered);
}

TEST(PlannerPatternCoverageTest, CancelTransposeCancelsRoundTripAndRefusesMismatchedPermute) {
  std::vector<ex::Implementation> impls = {
      Fake("cont", {.op = ir::Primitive(Op::kCont)}),
      Fake("permute", {.op = ir::Primitive(Op::kPermute)}),
      Fake("reshape", {.op = ir::Primitive(Op::kReshape)}),
      Fake("unary", {.op = ir::Primitive(Op::kUnary)}),
      Fake("add", {.op = ir::Primitive(Op::kAdd)}),
  };
  auto reg = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());

  // Positive control: FromChannelRows -> Unary(GELU) -> ChannelRows cancels both transposes.
  {
    ir::Builder b;
    const auto y = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 16})), "y");
    const auto z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 16, 1, 1})), "z");
    const auto r0 = b.Reshape(y, ir::ShapeOf({64, 16, 1, 1}));
    const auto c1 = b.Cont(b.Permute(r0, {2, 0, 1, 3}));
    const auto u = b.Unary(c1, ir::UnaryFn::kGeluErf);
    const auto c2 = b.Cont(b.Permute(u, {1, 2, 0, 3}));
    const auto out = b.Add(c2, z);
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value());
    auto plan = Plan(std::move(*graph), *reg, {}, {});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    const auto cont_count = std::ranges::count_if(
        plan->graph.nodes(), [](const ir::Node& n) { return n.key == ir::Primitive(Op::kCont); });
    EXPECT_EQ(cont_count, 0);
  }

  // Refusal control: mismatched permute axes must not cancel.
  {
    ir::Builder b;
    const auto y = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({16, 64, 1, 1})), "y");
    const auto z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 1, 16, 1})), "z");
    const auto c1 = b.Cont(b.Permute(y, {1, 2, 0, 3}));
    const auto c2 = b.Cont(b.Permute(c1, {1, 2, 0, 3}));
    const auto out = b.Add(c2, z);
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value());
    auto plan = Plan(std::move(*graph), *reg, {}, {});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    const auto cont_count = std::ranges::count_if(
        plan->graph.nodes(), [](const ir::Node& n) { return n.key == ir::Primitive(Op::kCont); });
    EXPECT_EQ(cont_count, 2);
  }

  // Refusal control: multi-consumer Unary must not be duplicated by cancel_transpose.
  {
    ir::Builder b;
    const auto y = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 16})), "y");
    const auto z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 16, 1, 1})), "z");
    const auto r0 = b.Reshape(y, ir::ShapeOf({64, 16, 1, 1}));
    const auto c1 = b.Cont(b.Permute(r0, {2, 0, 1, 3}));
    const auto u = b.Unary(c1, ir::UnaryFn::kGeluErf);
    const auto c2 = b.Cont(b.Permute(u, {1, 2, 0, 3}));
    const auto out1 = b.Add(c2, z);
    const auto out2 = b.Add(u, u);
    b.Output(out1);
    b.Output(out2);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value());
    auto plan = Plan(std::move(*graph), *reg, {}, {});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    const auto cont_count = std::ranges::count_if(
        plan->graph.nodes(), [](const ir::Node& n) { return n.key == ir::Primitive(Op::kCont); });
    EXPECT_EQ(cont_count, 2);
  }

  // Refusal control: intervening in-place kCacheStore on y's root must prevent cancellation.
  {
    std::vector<ex::Implementation> store_impls = {
        Fake("cont", {.op = ir::Primitive(Op::kCont)}),
        Fake("permute", {.op = ir::Primitive(Op::kPermute)}),
        Fake("reshape", {.op = ir::Primitive(Op::kReshape)}),
        Fake("add", {.op = ir::Primitive(Op::kAdd)}),
        Fake("store", {.op = ir::Primitive(Op::kCacheStore)}),
    };
    auto store_reg = ex::Registry::Create(std::move(store_impls));
    ASSERT_TRUE(store_reg.has_value());
    ir::Builder b;
    const auto y = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 16})), "y");
    const auto src = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 1})), "src");
    const auto idx = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})), "idx");
    const auto z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 16, 1, 1})), "z");
    const auto r0 = b.Reshape(y, ir::ShapeOf({64, 16, 1, 1}));
    const auto c1 = b.Cont(b.Permute(r0, {2, 0, 1, 3}));
    const auto mutated_y = b.CacheStore(y, src, idx);
    const auto c2 = b.Cont(b.Permute(c1, {1, 2, 0, 3}));
    const auto out1 = b.Add(c2, z);
    b.Output(out1);
    b.Output(mutated_y);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value());
    auto plan = Plan(std::move(*graph), *store_reg, {}, {});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    const auto cont_count = std::ranges::count_if(
        plan->graph.nodes(), [](const ir::Node& n) { return n.key == ir::Primitive(Op::kCont); });
    EXPECT_EQ(cont_count, 2);
  }
}

TEST(PlannerPatternCoverageTest, MulMatIdGluAndAddFuseRoutedExpertsWithOptionalBiases) {
  auto f32_mmid = [](const ex::CapabilityQuery& q) {
    return q.operands.size() > 1 && q.operands[1].encoding == Encoding::kF32;
  };
  auto mmvq_rows = [](const ex::CapabilityQuery& q) { return q.rows >= 1 && q.rows <= 8; };
  std::vector<ex::Implementation> impls = {
      Fake("mmvq.id", {.op = ir::Primitive(Op::kMatMulId), .accepts = f32_mmid}),
      Fake("add.id", {.op = ir::Fused(FusedKind::kAddId)}),
      Fake("glu", {.op = ir::Primitive(Op::kGlu)}),
      Fake("reshape", {.op = ir::Primitive(Op::kReshape)}),
      Fake("mmvq.id.glu", {.op = ir::Fused(FusedKind::kMatMulIdGlu), .accepts = mmvq_rows}),
      Fake("mmvq.id.add", {.op = ir::Fused(FusedKind::kMatMulIdAdd), .accepts = mmvq_rows}),
  };
  auto reg = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());
  const DeviceFacts gb10{.device_class = "sm_121", .arch = 121};
  const auto build_moe = [](std::uint64_t rows, ir::GluParams glu, bool with_bias,
                            bool extra_reader = false) {
    ir::Builder b;
    constexpr std::uint64_t kK = 256, kN = 256, kE = 8, kU = 2;
    const format::TensorFormat w_fmt{.encoding = Encoding::kMxfp4,
                                     .layout = Layout::kGgmlBlocks,
                                     .shape = ir::ShapeOf({kK, kN, kE})};
    const format::TensorFormat d_fmt{.encoding = Encoding::kMxfp4,
                                     .layout = Layout::kGgmlBlocks,
                                     .shape = ir::ShapeOf({kN, kK, kE})};
    const auto gate_w = b.Weight(w_fmt, {.role = 0, .layer = 0});
    const auto up_w = b.Weight(w_fmt, {.role = 1, .layer = 0});
    const auto down_w = b.Weight(d_fmt, {.role = 2, .layer = 0});
    const auto gb = with_bias ? b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kN, kE})),
                                         {.role = 3, .layer = 0})
                              : TensorId{};
    const auto ub = with_bias ? b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kN, kE})),
                                         {.role = 4, .layer = 0})
                              : TensorId{};
    const auto db = with_bias ? b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kK, kE})),
                                         {.role = 5, .layer = 0})
                              : TensorId{};
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kK, rows})), "x");
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kU, rows})), "ids");
    const auto xr = b.Reshape(x, ir::ShapeOf({kK, 1, rows}));
    auto g = b.MatMulId(gate_w, xr, ids);
    auto u = b.MatMulId(up_w, xr, ids);
    if (with_bias) {
      const auto gbf = b.Reshape(gb, ir::ShapeOf({kN, kE}));
      const auto ubf = b.Reshape(ub, ir::ShapeOf({kN, kE}));
      const std::array<ir::TensorId, 3> gs{g, gbf, ids};
      const std::array<ir::TensorId, 3> us{u, ubf, ids};
      g = b.Fused(FusedKind::kAddId, gs)[0];
      u = b.Fused(FusedKind::kAddId, us)[0];
    }
    const auto act = b.Glu(g, u, glu);
    auto out = b.MatMulId(down_w, act, ids);
    if (with_bias) {
      const auto dbf = b.Reshape(db, ir::ShapeOf({kK, kE}));
      const std::array<ir::TensorId, 3> ds{out, dbf, ids};
      out = b.Fused(FusedKind::kAddId, ds)[0];
    }
    b.Output(out);
    if (extra_reader) b.Output(g);
    return std::move(b).Finish();
  };

  Policy no_grouped;
  no_grouped.disabled.emplace_back("grouped_glu");

  // Positive: biased SwiGLU-OAI at 1, 2, 4, 8 rows fuses into 2 MMVQ MoE launches.
  for (const std::uint64_t rows : {1ULL, 2ULL, 4ULL, 8ULL}) {
    auto g = build_moe(rows, {.kind = ir::GluKind::kSwiGluOai, .limit = 7.0F}, true);
    ASSERT_TRUE(g) << g.error().detail;
    auto plan = Plan(g->Clone(), *reg, gb10, no_grouped);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_EQ(std::ranges::count(plan->applied, "mul_mat_id_glu", &Applied::pattern), 1)
        << "rows=" << rows;
    EXPECT_EQ(std::ranges::count(plan->applied, "mul_mat_id_add", &Applied::pattern), 1)
        << "rows=" << rows;
  }
  // Positive: unbiased SwiGLU / GeGLU / SwiGLU-clamp fuse gate+up+GLU via mul_mat_id_glu.
  for (const ir::GluParams glu :
       {ir::GluParams{.kind = ir::GluKind::kSwiGlu}, ir::GluParams{.kind = ir::GluKind::kGeGluTanh},
        ir::GluParams{.kind = ir::GluKind::kSwiGluClamp, .limit = 7.0F}}) {
    auto g = build_moe(4, glu, false);
    ASSERT_TRUE(g) << g.error().detail;
    auto plan = Plan(g->Clone(), *reg, gb10, no_grouped);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_EQ(std::ranges::count(plan->applied, "mul_mat_id_glu", &Applied::pattern), 1);
    EXPECT_EQ(std::ranges::count(plan->applied, "mul_mat_id_add", &Applied::pattern), 0);
  }
  // Refusal: extra reader on gate output prevents mul_mat_id_glu; rows > 8 refuses MMVQ fusion.
  {
    auto g = build_moe(4, {.kind = ir::GluKind::kSwiGluOai, .limit = 7.0F}, true, true);
    ASSERT_TRUE(g) << g.error().detail;
    auto plan = Plan(g->Clone(), *reg, gb10, no_grouped);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_EQ(std::ranges::count(plan->applied, "mul_mat_id_glu", &Applied::pattern), 0);
  }
  {
    auto g = build_moe(12, {.kind = ir::GluKind::kSwiGluOai, .limit = 7.0F}, true);
    ASSERT_TRUE(g) << g.error().detail;
    auto plan = Plan(g->Clone(), *reg, gb10, no_grouped);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_EQ(std::ranges::count(plan->applied, "mul_mat_id_glu", &Applied::pattern), 0);
    EXPECT_EQ(std::ranges::count(plan->applied, "mul_mat_id_add", &Applied::pattern), 0);
  }
}

TEST(PlannerPatternTest, CancelQkvConcatRewritesSpatialAttentionAndRefusesExtraReader) {
  std::vector<ex::Implementation> impls = {
      Fake("cont", {.op = ir::Primitive(Op::kCont)}),
      Fake("permute", {.op = ir::Primitive(Op::kPermute)}),
      Fake("reshape", {.op = ir::Primitive(Op::kReshape)}),
      Fake("concat", {.op = ir::Primitive(Op::kConcat)}),
      Fake("view", {.op = ir::Primitive(Op::kView)}),
      Fake("attention", {.op = ir::Primitive(Op::kAttention)}),
  };
  auto reg = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());
  const DeviceFacts gb10{.device_class = "sm_121", .arch = 121};
  constexpr std::uint64_t kDim = 64, kHeads = 4, kPixels = 32, kCh = kDim * kHeads;

  auto build = [&](bool bad_offset) {
    ir::Builder b;
    b.SetComponent(0);
    const auto q_r = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kCh, kPixels})), "q");
    const auto k_r = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kCh, kPixels})), "k");
    const auto v_r = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kCh, kPixels})), "v");
    const auto from_rows = [&](TensorId x) {
      return b.Cont(b.Permute(b.Reshape(x, ir::ShapeOf({kCh, kPixels, 1, 1})), {2, 0, 1, 3}));
    };
    const auto q_sp = from_rows(q_r);
    const auto k_sp = from_rows(k_r);
    const auto v_sp = from_rows(v_r);
    const auto qkv = b.Concat(b.Concat(q_sp, k_sp, 2), v_sp, 2);
    const auto src = b.Reshape(qkv, ir::ShapeOf({kPixels, 3 * kCh}));
    const std::array<std::uint64_t, 4> nb{4, kPixels * 4, kPixels * kDim * 4,
                                          kPixels * 3 * kCh * 4};
    const auto qv = b.View(src, ir::ShapeOf({kPixels, kDim, kHeads}), nb, 0);
    const auto kv =
        b.View(src, ir::ShapeOf({kPixels, kDim, kHeads}), nb, bad_offset ? 0 : kPixels * kCh * 4);
    const auto vv = b.View(src, ir::ShapeOf({kPixels, kDim, kHeads}), nb, kPixels * 2 * kCh * 4);
    const auto q = b.Cont(b.Transpose(qv));
    const auto k = b.Cont(b.Transpose(kv));
    const auto v = b.Transpose(vv);
    const auto out = b.Attention(q, k, v, TensorId{}, TensorId{},
                                 {.scale = 0.125F, .accumulate = ir::Accumulate::kF32});
    b.Output(out);
    return std::move(b).Finish();
  };

  auto g_ok = build(false);
  ASSERT_TRUE(g_ok) << g_ok.error().detail;
  auto plan_ok = Plan(g_ok->Clone(), *reg, gb10, Policy{});
  ASSERT_TRUE(plan_ok) << plan_ok.error().detail;
  EXPECT_EQ(std::ranges::count(plan_ok->applied, "cancel_qkv_concat", &Applied::pattern), 1);

  auto g_refuse = build(true);
  ASSERT_TRUE(g_refuse) << g_refuse.error().detail;
  auto plan_refuse = Plan(g_refuse->Clone(), *reg, gb10, Policy{});
  ASSERT_TRUE(plan_refuse) << plan_refuse.error().detail;
  EXPECT_EQ(std::ranges::count(plan_refuse->applied, "cancel_qkv_concat", &Applied::pattern), 0);

  // Also test RopeEmit output shape: Reshape(Reshape(Cont(Permute(x [D, H, pixels, 1],
  // {1,2,0,3}))))
  {
    ir::Builder b;
    b.SetComponent(0);
    const auto q_rope =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kDim, kHeads, kPixels, 1})), "qr");
    const auto k_rope =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kDim, kHeads, kPixels, 1})), "kr");
    const auto v_r = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kCh, kPixels})), "v");
    const auto from_rope = [&](TensorId x) {
      const auto planes =
          b.Reshape(b.Cont(b.Permute(x, {1, 2, 0, 3})), ir::ShapeOf({kPixels, kCh}));
      return b.Reshape(planes, ir::ShapeOf({4, 8, kCh, 1}));
    };
    const auto v_sp = b.Cont(b.Permute(b.Reshape(v_r, ir::ShapeOf({kCh, 4, 8, 1})), {2, 0, 1, 3}));
    const auto qkv = b.Concat(b.Concat(from_rope(q_rope), from_rope(k_rope), 2), v_sp, 2);
    const auto src = b.Reshape(qkv, ir::ShapeOf({kPixels, 3 * kCh, 1}));
    const std::array<std::uint64_t, 4> nb{4, kPixels * 4, kPixels * kDim * 4,
                                          kPixels * 3 * kCh * 4};
    const auto q = b.Cont(b.Transpose(b.View(src, ir::ShapeOf({kPixels, kDim, kHeads, 1}), nb, 0)));
    const auto k = b.Cont(
        b.Transpose(b.View(src, ir::ShapeOf({kPixels, kDim, kHeads, 1}), nb, kPixels * kCh * 4)));
    const auto v = b.Transpose(
        b.View(src, ir::ShapeOf({kPixels, kDim, kHeads, 1}), nb, kPixels * 2 * kCh * 4));
    b.Output(b.Attention(q, k, v, TensorId{}, TensorId{},
                         {.scale = 0.125F, .accumulate = ir::Accumulate::kF32}));
    auto g_rope = std::move(b).Finish();
    ASSERT_TRUE(g_rope) << g_rope.error().detail;
    auto plan_rope = Plan(g_rope->Clone(), *reg, gb10, Policy{});
    ASSERT_TRUE(plan_rope) << plan_rope.error().detail;
    EXPECT_EQ(std::ranges::count(plan_rope->applied, "cancel_qkv_concat", &Applied::pattern), 1);
  }
}

TEST(PlannerPatternTest, GeluTanhApproxRequiresNumericalGrant) {
  std::vector<ex::Implementation> impls = {
      Fake("unary", {.op = ir::Primitive(Op::kUnary)}),
  };
  auto reg = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value());
  const DeviceFacts gb10{.device_class = "sm_121", .arch = 121};
  ir::Builder b;
  b.SetComponent(0);
  const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 16})), "x");
  b.Output(b.Unary(x, ir::UnaryFn::kGeluErf));
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g) << g.error().detail;

  // Without grant: stays exact kGeluErf.
  auto plan_no = Plan(g->Clone(), *reg, gb10, Policy{});
  ASSERT_TRUE(plan_no) << plan_no.error().detail;
  EXPECT_EQ(std::ranges::count(plan_no->applied, "gelu_tanh_approx", &Applied::pattern), 0);

  // With D-126 grant: rewrites to kGeluTanh.
  const auto plan_yes =
      NumericalPlanOf(std::move(*g), *reg, Policy{}, {NumericalChange::kGeluTanhApprox});
  EXPECT_EQ(std::ranges::count(plan_yes.applied, "gelu_tanh_approx", &Applied::pattern), 1);
}

TEST(PlannerPatternCoverageTest, Bf16VectorProductAndGluRequireAffineSplitAndExplicitAuthority) {
  auto prod_cap = Any(ir::Primitive(Op::kMatMul));
  prod_cap.product_arithmetic = +[](const ex::CapabilityQuery& q) {
    if (q.params.size() >= sizeof(ir::ProductParams)) {
      ir::ProductParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.arithmetic == ir::ProductArithmetic::kBf16F32) return ir::ProductArithmetic::kBf16F32;
    }
    return ir::ProductArithmetic::kImplementation;
  };
  auto glu_cap = Any(ir::Fused(FusedKind::kMatMulGlu));
  glu_cap.product_arithmetic = +[](const ex::CapabilityQuery& q) {
    if (q.params.size() >= sizeof(ir::GluParams)) {
      ir::GluParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.arithmetic == ir::ProductArithmetic::kBf16F32) return ir::ProductArithmetic::kBf16F32;
    }
    return ir::ProductArithmetic::kImplementation;
  };
  std::vector implementations{
      Fake("t.product", prod_cap),
      Fake("t.glu", Any(ir::Primitive(Op::kGlu))),
      Fake("t.mmglu", glu_cap),
  };
  const auto registry = Registry(std::move(implementations));
  const auto affine_desc = [](bool f16_act, bool zero_point, std::uint8_t bits) {
    format::TensorFormat f{};
    f.encoding = Encoding::kAffine;
    f.layout = Layout::kSplit;
    f.params.bits = bits;
    f.params.group = 64;
    f.params.scale = format::AffineScale::kBF16;
    f.params.f16_activations = f16_act;
    f.params.zero_point = zero_point;
    f.shape = ir::ShapeOf({128, 128});
    return f;
  };
  const auto make_plain = [&](std::uint64_t rows, bool f16_act = false, bool zp = false,
                              std::uint8_t bits = 4) {
    ir::Builder b;
    b.SetOwner(0);
    const auto w = b.Weight(affine_desc(f16_act, zp, bits), W(0));
    const auto x = b.Input(F32({128, rows}));
    b.Output(b.MatMul(w, x));
    return Finish(b);
  };
  const auto make_glu = [&](std::uint64_t rows, bool f16_act = false, bool zp = false) {
    ir::Builder b;
    b.SetOwner(0);
    const auto wg = b.Weight(affine_desc(f16_act, zp, 4), W(0));
    const auto wu = b.Weight(affine_desc(f16_act, zp, 4), W(1));
    const auto x = b.Input(F32({128, rows}));
    b.Output(b.Fused(FusedKind::kMatMulGlu, std::array{wg, wu, x},
                     ir::GluParams{.kind = ir::GluKind::kSwiGlu})[0]);
    return Finish(b);
  };
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kBf16VectorProductInput};

  // Positive + no-authority refusal for plain product.
  {
    const auto g = make_plain(4);
    const auto planned = PlanOf(g.Clone(), registry, candidate);
    ASSERT_EQ(planned.applied.size(), 1U);
    EXPECT_EQ(planned.applied[0].pattern, "bf16_vector_product");
    EXPECT_TRUE(planned.applied[0].numerical_candidate);
    const auto defaults = PlanOf(g.Clone(), registry);
    EXPECT_TRUE(defaults.applied.empty());
  }
  // Positive + no-authority refusal for fused MatMulGlu.
  {
    const auto g = make_glu(4);
    const auto planned = PlanOf(g.Clone(), registry, candidate);
    ASSERT_EQ(planned.applied.size(), 1U);
    EXPECT_EQ(planned.applied[0].pattern, "bf16_vector_glu");
    EXPECT_TRUE(planned.applied[0].numerical_candidate);
    const auto defaults = PlanOf(g.Clone(), registry);
    EXPECT_TRUE(defaults.applied.empty());
  }
  // Refusals: row_invariant verify plans, f16_activations, zero_point, 8-bit, rows > 16.
  const auto pat_prod = FindPattern("bf16_vector_product");
  const auto pat_glu = FindPattern("bf16_vector_glu");
  ASSERT_NE(pat_prod, nullptr);
  ASSERT_NE(pat_glu, nullptr);
  const SelectionView view(registry, kDevice, candidate, false, false);
  const SelectionView verify_view(registry, kDevice, candidate, true, false);
  for (const auto& bad : std::array{make_plain(4, true, false, 4), make_plain(4, false, true, 4),
                                    make_plain(4, false, false, 8), make_plain(32)}) {
    const MatchContext ctx(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i)
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pat_prod->match(ctx, ir::NodeId{i}));
  }
  {
    const auto g = make_plain(4);
    const MatchContext ctx(g, verify_view);
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i)
      if (g.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pat_prod->match(ctx, ir::NodeId{i}));
  }
  for (const auto& bad :
       std::array{make_glu(4, true, false), make_glu(4, false, true), make_glu(32)}) {
    const MatchContext ctx(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i)
      if (bad.node(ir::NodeId{i}).key == ir::Fused(FusedKind::kMatMulGlu))
        EXPECT_FALSE(pat_glu->match(ctx, ir::NodeId{i}));
  }
  {
    const auto g = make_glu(4);
    const MatchContext ctx(g, verify_view);
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i)
      if (g.node(ir::NodeId{i}).key == ir::Fused(FusedKind::kMatMulGlu))
        EXPECT_FALSE(pat_glu->match(ctx, ir::NodeId{i}));
  }
}

TEST(PlannerPatternCoverageTest, Bf16VectorProductUsesAuthenticatedGrantOnQwen4ExpComponents) {
  auto prod_cap = Any(ir::Primitive(Op::kMatMul));
  prod_cap.accepts = [](const ex::CapabilityQuery& q) {
    if (q.params.size() >= sizeof(ir::ProductParams)) {
      ir::ProductParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.arithmetic == ir::ProductArithmetic::kBf16F32) return !q.row_invariant && q.rows <= 16;
    }
    return true;
  };
  prod_cap.product_arithmetic = +[](const ex::CapabilityQuery& q) {
    if (q.params.size() >= sizeof(ir::ProductParams)) {
      ir::ProductParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.arithmetic == ir::ProductArithmetic::kBf16F32) return ir::ProductArithmetic::kBf16F32;
    }
    return ir::ProductArithmetic::kImplementation;
  };
  auto glu_cap = Any(ir::Fused(FusedKind::kMatMulGlu));
  glu_cap.accepts = [](const ex::CapabilityQuery& q) {
    if (q.params.size() >= sizeof(ir::GluParams)) {
      ir::GluParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.arithmetic == ir::ProductArithmetic::kBf16F32) return !q.row_invariant && q.rows <= 16;
    }
    return true;
  };
  glu_cap.product_arithmetic = +[](const ex::CapabilityQuery& q) {
    if (q.params.size() >= sizeof(ir::GluParams)) {
      ir::GluParams p{};
      std::memcpy(&p, q.params.data(), sizeof(p));
      if (p.arithmetic == ir::ProductArithmetic::kBf16F32) return ir::ProductArithmetic::kBf16F32;
    }
    return ir::ProductArithmetic::kImplementation;
  };
  const auto registry = Registry({Fake("t.product", prod_cap), Fake("t.mmglu", glu_cap)});
  format::TensorFormat affine{};
  affine.encoding = Encoding::kAffine;
  affine.layout = Layout::kSplit;
  affine.params.bits = 4;
  affine.params.group = 64;
  affine.params.scale = format::AffineScale::kBF16;
  affine.shape = ir::ShapeOf({128, 128});

  // Model a decode step containing a plain projection (e.g. GDN/QSA/HC/PLE/router)
  // on component 3 and a fused shared-expert SwiGLU on component 5.
  ir::Builder b;
  b.SetOwner(0);
  const auto x = b.Input(F32({128, 4}));
  b.SetComponent(3);
  const auto w_plain = b.Weight(affine, ir::WeightRef{.stage = 0, .component = 3, .role = 0});
  const auto y_plain = b.MatMul(w_plain, x);
  b.SetComponent(5);
  const auto w_gate = b.Weight(affine, ir::WeightRef{.stage = 0, .component = 5, .role = 0});
  const auto w_up = b.Weight(affine, ir::WeightRef{.stage = 0, .component = 5, .role = 1});
  const auto y_glu = b.Fused(FusedKind::kMatMulGlu, std::array{w_gate, w_up, x},
                             ir::GluParams{.kind = ir::GluKind::kSwiGlu})[0];
  b.Output(y_plain);
  b.Output(y_glu);
  const ir::Graph g = Finish(b);

  // Without a D-126 grant, both stay on conservative kImplementation (kParts=2).
  {
    const auto planned = PlanOf(g.Clone(), registry);
    EXPECT_TRUE(planned.applied.empty());
  }

  // With authenticated NumericalQualifications grants, both rewrite to kBf16F32 (kParts=1).
  constexpr std::array<std::uint8_t, 32> kSource{1};
  constexpr std::array<std::uint8_t, 32> kSemantic{2};
  constexpr std::array<std::uint8_t, 32> kEvidence{3};
  const auto make_grant = [&](std::uint16_t component, std::uint16_t role) {
    return NumericalQualification{.change = NumericalChange::kBf16VectorProductInput,
                                  .evidence = kEvidence,
                                  .source = kSource,
                                  .semantic = kSemantic,
                                  .stage = 0,
                                  .component = component,
                                  .anchor = ir::Primitive(Op::kMatMul),
                                  .arch = kDevice.arch,
                                  .min_rows = 1,
                                  .max_rows = 16,
                                  .max_k = 128,
                                  .max_n = 128,
                                  .exact_shape = false,
                                  .weight_role = role};
  };
  Policy granted;
  granted.active_stage = 0;
  granted.numerical =
      NumericalQualifications::Bind(
          std::array{make_grant(3, 0), make_grant(5, 0), make_grant(5, 1)}, kSource, kSemantic)
          .value();
  {
    const auto planned = PlanOf(g.Clone(), registry, granted);
    ASSERT_EQ(planned.applied.size(), 2U);
    EXPECT_EQ(planned.applied[0].pattern, "bf16_vector_product");
    EXPECT_FALSE(planned.applied[0].numerical_candidate);
    EXPECT_EQ(planned.applied[1].pattern, "bf16_vector_glu");
    EXPECT_FALSE(planned.applied[1].numerical_candidate);
    bool saw_plain = false;
    bool saw_glu = false;
    for (const auto& node : planned.graph.nodes()) {
      if (node.key == ir::Primitive(Op::kMatMul)) {
        EXPECT_EQ(node.Params<ir::ProductParams>().arithmetic, ir::ProductArithmetic::kBf16F32);
        saw_plain = true;
      } else if (node.key == ir::Fused(FusedKind::kMatMulGlu)) {
        EXPECT_EQ(node.Params<ir::GluParams>().arithmetic, ir::ProductArithmetic::kBf16F32);
        saw_glu = true;
      }
    }
    EXPECT_TRUE(saw_plain);
    EXPECT_TRUE(saw_glu);
  }

  // Row-invariant verify plans still refuse even with authenticated grants.
  {
    const SelectionView verify_view(registry, kDevice, granted, true, false);
    const MatchContext ctx(g, verify_view);
    const auto* pat_prod = FindPattern("bf16_vector_product");
    const auto* pat_glu = FindPattern("bf16_vector_glu");
    ASSERT_NE(pat_prod, nullptr);
    ASSERT_NE(pat_glu, nullptr);
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i) {
      if (g.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pat_prod->match(ctx, ir::NodeId{i}));
      if (g.node(ir::NodeId{i}).key == ir::Fused(FusedKind::kMatMulGlu))
        EXPECT_FALSE(pat_glu->match(ctx, ir::NodeId{i}));
    }
  }
}

TEST(PlannerPatternCoverageTest, AffineSiblingProductsMergesTwoOrThreeSplitDecodeProjs) {
  std::vector implementations{
      Fake("t.product", Any(ir::Primitive(Op::kMatMul))),
      Fake("t.multi", Any(ir::Fused(FusedKind::kPreparedProducts))),
  };
  const auto registry = Registry(std::move(implementations));
  const auto affine_desc = [](std::uint64_t k, std::uint64_t n, std::uint8_t bits = 4,
                              Layout layout = Layout::kSplit) {
    format::TensorFormat f{};
    f.encoding = Encoding::kAffine;
    f.layout = layout;
    f.params.bits = bits;
    f.params.group = 128;
    f.params.zero_point = true;
    f.params.scale = format::AffineScale::kF16;
    f.shape = ir::ShapeOf({k, n});
    return f;
  };
  const auto make_qkv = [&](std::uint64_t rows, std::uint8_t bits = 4,
                            ir::ProductParams params = {}, std::uint64_t k = 512,
                            Layout layout = Layout::kSplit) {
    ir::Builder b;
    b.SetOwner(0);
    const auto wq = b.Weight(affine_desc(k, 256, bits, layout), W(0));
    const auto wk = b.Weight(affine_desc(k, 64, bits, layout), W(1));
    const auto wv = b.Weight(affine_desc(k, 64, bits, layout), W(2));
    const auto x = b.Input(F32({k, rows}));
    b.Output(b.MatMul(wq, x, params));
    b.Output(b.MatMul(wk, x, params));
    b.Output(b.MatMul(wv, x, params));
    return Finish(b);
  };
  {
    const auto g = make_qkv(1);
    const auto planned = PlanOf(g.Clone(), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "affine_sibling_products", &Applied::pattern), 1);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }
  {
    // Act-order kPermutedSplit siblings merge the same way as kSplit.
    const auto g = make_qkv(1, 4, {}, 512, Layout::kPermutedSplit);
    const auto planned = PlanOf(g.Clone(), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "affine_sibling_products", &Applied::pattern), 1);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }
  {
    const ir::ProductParams bf16_f32{.accumulate = ir::Accumulate::kF32,
                                     .arithmetic = ir::ProductArithmetic::kBf16F32};
    const auto g = make_qkv(2, 4, bf16_f32);
    const auto planned = PlanOf(g.Clone(), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "affine_sibling_products", &Applied::pattern), 1);
    ASSERT_TRUE(ir::Verify(planned.graph).has_value());
    bool saw_fused = false;
    for (const auto& n : planned.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kPreparedProducts)) {
        saw_fused = true;
        const auto p = n.Params<ir::ProductParams>();
        EXPECT_EQ(p.arithmetic, ir::ProductArithmetic::kBf16F32);
        EXPECT_EQ(p.accumulate, ir::Accumulate::kF32);
      }
    }
    EXPECT_TRUE(saw_fused);
    const auto expanded = ir::Expand(planned.graph, false);
    ASSERT_TRUE(expanded.has_value());
    int matmuls = 0;
    for (const auto& n : expanded->nodes()) {
      if (n.key == ir::Primitive(Op::kMatMul)) {
        ++matmuls;
        const auto p = n.Params<ir::ProductParams>();
        EXPECT_EQ(p.arithmetic, ir::ProductArithmetic::kBf16F32);
        EXPECT_EQ(p.accumulate, ir::Accumulate::kF32);
      }
    }
    EXPECT_EQ(matmuls, 3);
  }
  {
    // 4-way group=64 BF16 bias-mode (MLX GDN qkv/gate/beta/alpha) merges into 1 kPreparedProducts.
    const auto mlx64_desc = [](std::uint64_t k, std::uint64_t n) {
      format::TensorFormat f{};
      f.encoding = Encoding::kAffine;
      f.layout = Layout::kSplit;
      f.params.bits = 4;
      f.params.group = 64;
      f.params.zero_point = false;
      f.params.scale = format::AffineScale::kBF16;
      f.shape = ir::ShapeOf({k, n});
      return f;
    };
    const ir::ProductParams bf16_f32{.accumulate = ir::Accumulate::kF32,
                                     .arithmetic = ir::ProductArithmetic::kBf16F32};
    ir::Builder b;
    b.SetOwner(0);
    const auto w0 = b.Weight(mlx64_desc(512, 1024), W(0));
    const auto w1 = b.Weight(mlx64_desc(512, 512), W(1));
    const auto w2 = b.Weight(mlx64_desc(512, 48), W(2));
    const auto w3 = b.Weight(mlx64_desc(512, 32), W(3));
    const auto x = b.Input(F32({512, 1}));
    b.Output(b.MatMul(w0, x, bf16_f32));
    b.Output(b.MatMul(w1, x, bf16_f32));
    b.Output(b.MatMul(w2, x, bf16_f32));
    b.Output(b.MatMul(w3, x, bf16_f32));
    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "affine_sibling_products", &Applied::pattern), 1);
    ASSERT_TRUE(ir::Verify(planned.graph).has_value());
    const auto expanded = ir::Expand(planned.graph, false);
    ASSERT_TRUE(expanded.has_value());
    int matmuls = 0;
    for (const auto& n : expanded->nodes()) {
      if (n.key == ir::Primitive(Op::kMatMul)) ++matmuls;
    }
    EXPECT_EQ(matmuls, 4);
  }
  {
    // Group=32 BF16 bias-mode (MLX Qwen3.8-flash-next) merges into 1 kPreparedProducts.
    const auto mlx32_desc = [](std::uint64_t k, std::uint64_t n) {
      format::TensorFormat f{};
      f.encoding = Encoding::kAffine;
      f.layout = Layout::kSplit;
      f.params.bits = 4;
      f.params.group = 32;
      f.params.zero_point = false;
      f.params.scale = format::AffineScale::kBF16;
      f.shape = ir::ShapeOf({k, n});
      return f;
    };
    const ir::ProductParams bf16_f32{.accumulate = ir::Accumulate::kF32,
                                     .arithmetic = ir::ProductArithmetic::kBf16F32};
    ir::Builder b;
    b.SetOwner(0);
    const auto w0 = b.Weight(mlx32_desc(512, 1024), W(0));
    const auto w1 = b.Weight(mlx32_desc(512, 512), W(1));
    const auto w2 = b.Weight(mlx32_desc(512, 48), W(2));
    const auto x = b.Input(F32({512, 4}));
    b.Output(b.MatMul(w0, x, bf16_f32));
    b.Output(b.MatMul(w1, x, bf16_f32));
    b.Output(b.MatMul(w2, x, bf16_f32));
    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "affine_sibling_products", &Applied::pattern), 1);
    ASSERT_TRUE(ir::Verify(planned.graph).has_value());
    const auto expanded = ir::Expand(planned.graph, false);
    ASSERT_TRUE(expanded.has_value());
    int matmuls = 0;
    for (const auto& n : expanded->nodes()) {
      if (n.key == ir::Primitive(Op::kMatMul)) ++matmuls;
    }
    EXPECT_EQ(matmuls, 3);
  }
  const auto pat = FindPattern("affine_sibling_products");
  ASSERT_NE(pat, nullptr);
  const Policy default_policy{};
  const SelectionView view(registry, kDevice, default_policy, false, false);
  const SelectionView verify_view(registry, kDevice, default_policy, true, false);
  // Refusals: row_invariant verify plans, rows > 4, 8-bit weights, K not multiple of 512.
  for (const auto& bad : std::array{make_qkv(8), make_qkv(1, 8), make_qkv(1, 4, {}, 256)}) {
    const MatchContext ctx(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i)
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pat->match(ctx, ir::NodeId{i}));
  }
  {
    const auto g = make_qkv(1);
    const MatchContext ctx(g, verify_view);
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i)
      if (g.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pat->match(ctx, ir::NodeId{i}));
  }
}

TEST(PlannerPatternCoverageTest, TrellisSiblingProductsMergesTwoOrThreeTrellisDecodeProjs) {
  std::vector implementations{
      Fake("t.product", Any(ir::Primitive(Op::kMatMul))),
      Fake("t.multi", Any(ir::Fused(FusedKind::kPreparedProducts))),
      Fake("t.add", Any(ir::Primitive(Op::kAdd))),
  };
  const auto registry = Registry(std::move(implementations));
  const auto trellis_desc = [](std::uint64_t k, std::uint64_t n, std::uint8_t bits = 3) {
    format::TensorFormat f{};
    f.encoding = Encoding::kExl3Trellis;
    f.layout = Layout::kExl3Tiles;
    f.params.k_bits = bits;
    f.params.codebook = format::Codebook::k3Inst;
    f.shape = ir::ShapeOf({k, n});
    return f;
  };
  const auto make_qkv = [&](std::uint64_t rows, std::uint8_t bits = 3, std::uint64_t k = 512,
                            Encoding x_enc = Encoding::kF16) {
    ir::Builder b;
    b.SetOwner(0);
    const auto wq = b.Weight(trellis_desc(k, 1024, bits), W(0));
    const auto wk = b.Weight(trellis_desc(k, 256, bits), W(1));
    const auto wv = b.Weight(trellis_desc(k, 256, bits), W(2));
    const auto x = b.Input(ir::Dense(x_enc, ir::ShapeOf({k, rows})));
    b.Output(b.MatMul(wq, x));
    b.Output(b.MatMul(wk, x));
    b.Output(b.MatMul(wv, x));
    return Finish(b);
  };
  {
    const auto g = make_qkv(4);
    const auto planned = PlanOf(g.Clone(), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "trellis_sibling_products", &Applied::pattern),
              1);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }
  {
    // Consecutive Q/K/V MatMuls followed by bias adds (attention.dense with
    // qkv_bias=true) must still fuse via trellis_sibling_products.
    ir::Builder b;
    b.SetOwner(0);
    const auto wq = b.Weight(trellis_desc(512, 1024, 3), W(0));
    const auto wk = b.Weight(trellis_desc(512, 256, 3), W(1));
    const auto wv = b.Weight(trellis_desc(512, 256, 3), W(2));
    const auto bq = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({1024})), W(3));
    const auto bk = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({256})), W(4));
    const auto bv = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({256})), W(5));
    const auto x = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({512, 4})));
    const auto q = b.MatMul(wq, x);
    const auto k = b.MatMul(wk, x);
    const auto v = b.MatMul(wv, x);
    b.Output(b.Add(q, bq));
    b.Output(b.Add(k, bk));
    b.Output(b.Add(v, bv));
    const auto planned = PlanOf(Finish(b), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "trellis_sibling_products", &Applied::pattern),
              1);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }
  const auto pat = FindPattern("trellis_sibling_products");
  ASSERT_NE(pat, nullptr);
  const Policy default_policy{};
  const SelectionView view(registry, kDevice, default_policy, false, false);
  // Refusals: rows > 16, F32 input instead of F16, K not multiple of 128.
  for (const auto& bad :
       std::array{make_qkv(32), make_qkv(4, 3, 512, Encoding::kF32), make_qkv(4, 3, 192)}) {
    const MatchContext ctx(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i)
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul))
        EXPECT_FALSE(pat->match(ctx, ir::NodeId{i}));
  }
}

TEST(PlannerPatternCoverageTest, Bf16SiblingProductsMergesTwoToSixDecodeProjs) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.bf16_mm", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("t.bf16_sib", Any(ir::Fused(FusedKind::kBf16SiblingProducts))));
  const auto registry = Registry(std::move(implementations));

  const auto make_siblings = [](std::span<const std::uint64_t> ns, std::uint64_t rows,
                                std::uint64_t k = 2304, Encoding w_enc = Encoding::kBF16,
                                Encoding x_enc = Encoding::kF32) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(x_enc, ir::ShapeOf({k, rows})));
    std::vector<ir::TensorId> ys;
    for (std::size_t i = 0; i < ns.size(); ++i) {
      const auto wi =
          b.Weight(ir::Dense(w_enc, ir::ShapeOf({k, ns[i]})), W(static_cast<std::uint16_t>(i)));
      ys.push_back(b.MatMul(wi, x));
    }
    for (const auto y : ys) b.Output(y);
    return Finish(b);
  };

  // M = 2, 4, 6 siblings (including Inkling-2-Mini's 6 sliding projections with n=18) fuse into 1.
  for (const std::vector<std::uint64_t>& ns :
       {std::vector<std::uint64_t>{2304, 1152}, std::vector<std::uint64_t>{2304, 256, 256, 2304},
        std::vector<std::uint64_t>{2304, 256, 256, 1152, 18, 2304}}) {
    for (const std::uint64_t rows : {1ULL, 4ULL}) {
      const auto planned = PlanOf(make_siblings(ns, rows), registry);
      ASSERT_EQ(std::ranges::count(planned.applied, "bf16_sibling_products", &Applied::pattern), 1);
      std::size_t fused_count = 0;
      for (const auto& n : planned.graph.nodes()) {
        if (n.key == ir::Fused(FusedKind::kBf16SiblingProducts)) {
          EXPECT_EQ(n.nout, ns.size());
          EXPECT_EQ(n.nsrc, ns.size() + 1);
          ++fused_count;
        }
      }
      EXPECT_EQ(fused_count, 1U);
      EXPECT_TRUE(ir::Verify(planned.graph).has_value());
    }
  }

  // Intervening consumer of sibling 0 splits the group cleanly without breaking order.
  {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2304, 2})));
    const auto w0 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 512})), W(0));
    const auto w1 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 512})), W(1));
    const auto w2 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 512})), W(2));
    const auto y0 = b.MatMul(w0, x);
    const auto y1 = b.MatMul(w1, x);
    const auto s0 = b.Scale(y0, 0.5f);  // consumes y0 before y2
    const auto y2 = b.MatMul(w2, x);
    b.Output(s0);
    b.Output(y1);
    b.Output(y2);
    const auto planned = PlanOf(Finish(b), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "bf16_sibling_products", &Applied::pattern), 1);
    for (const auto& n : planned.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kBf16SiblingProducts)) {
        EXPECT_EQ(n.nout, 2U);
      }
    }
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }

  // Refusals: rows > 8, F32 weights, K < 256, K not multiple of 16, row_invariant=true.
  const auto pat = FindPattern("bf16_sibling_products");
  ASSERT_NE(pat, nullptr);
  const std::array<std::uint64_t, 2> pair{512, 256};
  const Policy default_policy{};
  const SelectionView view(registry, kDevice, default_policy, false, false);
  {
    const auto planned8 = PlanOf(make_siblings(pair, 8), registry);
    EXPECT_EQ(std::ranges::count(planned8.applied, "bf16_sibling_products", &Applied::pattern), 1);
  }
  for (const auto& bad :
       std::array{make_siblings(pair, 9), make_siblings(pair, 2, 2304, Encoding::kF32),
                  make_siblings(pair, 2, 128), make_siblings(pair, 2, 264)}) {
    const MatchContext ctx(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i) {
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul)) {
        EXPECT_FALSE(pat->match(ctx, ir::NodeId{i}));
      }
    }
  }
  const SelectionView ri_view(registry, kDevice, default_policy, true, false);
  const auto ok_graph = make_siblings(pair, 2);
  const MatchContext ri_ctx(ok_graph, ri_view);
  for (std::uint32_t i = 0; i < ok_graph.nodes().size(); ++i) {
    if (ok_graph.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul)) {
      EXPECT_FALSE(pat->match(ri_ctx, ir::NodeId{i}));
    }
  }
}

TEST(PlannerPatternCoverageTest, Mxfp8SiblingProductsMergesTwoToFiveDecodeProjs) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.mxfp8_mm", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("t.mxfp8_sib", Any(ir::Fused(FusedKind::kMxfp8SiblingProducts))));
  const auto registry = Registry(std::move(implementations));

  const auto make_siblings = [](std::span<const std::uint64_t> ns, std::uint64_t rows,
                                std::uint64_t k = 2048,
                                format::Layout w_layout = format::Layout::kSplit) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({k, rows})));
    std::vector<ir::TensorId> ys;
    for (std::size_t i = 0; i < ns.size(); ++i) {
      format::TensorFormat wf{};
      wf.encoding = Encoding::kMxfp8;
      wf.layout = w_layout;
      wf.shape = ir::ShapeOf({k, ns[i]});
      const auto wi = b.Weight(wf, W(static_cast<std::uint16_t>(i)));
      ys.push_back(b.MatMul(wi, x));
    }
    for (const auto y : ys) b.Output(y);
    return Finish(b);
  };

  for (const auto layout : {format::Layout::kSplit, format::Layout::kScaleAtoms}) {
    for (const std::vector<std::uint64_t>& ns :
         {std::vector<std::uint64_t>{6144, 4096}, std::vector<std::uint64_t>{4096, 1024, 1024},
          std::vector<std::uint64_t>{512, 512, 256, 256, 128}}) {
      for (const std::uint64_t rows : {1ULL, 4ULL, 8ULL, 12ULL, 16ULL}) {
        const auto planned = PlanOf(make_siblings(ns, rows, 2048, layout), registry);
        ASSERT_EQ(std::ranges::count(planned.applied, "mxfp8_sibling_products", &Applied::pattern),
                  1);
        std::size_t fused_count = 0;
        for (const auto& n : planned.graph.nodes()) {
          if (n.key == ir::Fused(FusedKind::kMxfp8SiblingProducts)) {
            EXPECT_EQ(n.nout, ns.size());
            EXPECT_EQ(n.nsrc, ns.size() + 1);
            ++fused_count;
          }
        }
        EXPECT_EQ(fused_count, 1U);
        EXPECT_TRUE(ir::Verify(planned.graph).has_value());
      }
    }
  }

  // Refusals: rows > 16, non-MXFP8 weights, and row_invariant.
  const auto pat = FindPattern("mxfp8_sibling_products");
  ASSERT_NE(pat, nullptr);
  const std::array<std::uint64_t, 2> pair{512, 256};
  const Policy default_policy{};
  const SelectionView view(registry, kDevice, default_policy, false, false);
  const auto make_bf16_pair = [&]() {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2048, 2})));
    const auto w0 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2048, 512})), W(0));
    const auto w1 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2048, 256})), W(1));
    b.Output(b.MatMul(w0, x));
    b.Output(b.MatMul(w1, x));
    return Finish(b);
  };
  for (const auto& bad : std::array{make_siblings(pair, 17), make_bf16_pair()}) {
    const MatchContext ctx(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i) {
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul)) {
        EXPECT_FALSE(pat->match(ctx, ir::NodeId{i}));
      }
    }
  }
  const SelectionView ri_view(registry, kDevice, default_policy, true, false);
  const auto ok_graph = make_siblings(pair, 4);
  const MatchContext ri_ctx(ok_graph, ri_view);
  for (std::uint32_t i = 0; i < ok_graph.nodes().size(); ++i) {
    if (ok_graph.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul)) {
      EXPECT_FALSE(pat->match(ri_ctx, ir::NodeId{i}));
    }
  }
}

TEST(PlannerPatternCoverageTest, Bf16StackedSiblingsStacksSmallPrefillProjs) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.bf16_mm", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  implementations.push_back(Fake("t.cont", Any(ir::Primitive(Op::kCont))));
  const auto registry = Registry(std::move(implementations));

  const auto make_pair = [](std::uint64_t n0, std::uint64_t n1, std::uint64_t rows,
                            std::uint64_t k = 5120, Encoding enc = Encoding::kBF16) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(enc, ir::ShapeOf({k, rows})));
    const auto w0 = b.Weight(ir::Dense(enc, ir::ShapeOf({k, n0})), W(0));
    const auto w1 = b.Weight(ir::Dense(enc, ir::ShapeOf({k, n1})), W(1));
    const auto y0 = b.MatMul(w0, x);
    const auto y1 = b.MatMul(w1, x);
    b.Output(y0);
    b.Output(y1);
    return Finish(b);
  };

  // GDN alpha/beta prefill shape (K=5120, N0=48, N1=48, rows=512 and 4096) stacks into 1 MatMul.
  for (const std::uint64_t rows : {512ULL, 4096ULL}) {
    const auto planned = PlanOf(make_pair(48, 48, rows), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "bf16_stacked_siblings", &Applied::pattern), 1);
    std::size_t matmuls = 0;
    std::size_t concats = 0;
    for (const auto& n : planned.graph.nodes()) {
      if (n.key == ir::Primitive(Op::kMatMul)) {
        EXPECT_EQ(planned.graph.tensor(n.out[0]).ne(0), 96U);
        EXPECT_EQ(planned.graph.tensor(n.out[0]).ne(1), rows);
        ++matmuls;
      } else if (n.key == ir::Primitive(Op::kConcat)) {
        ++concats;
      }
    }
    EXPECT_EQ(matmuls, 1U);
    EXPECT_EQ(concats, 1U);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }

  // Refusals: rows < 256, below bandwidth crossover (rows=256 with N=128+128), N0+N1 > 256,
  // F32 operands, and row_invariant=true.
  const auto pat = FindPattern("bf16_stacked_siblings");
  ASSERT_NE(pat, nullptr);
  const Policy default_policy{};
  const SelectionView view(registry, kDevice, default_policy, false, false);
  for (const auto& bad :
       std::array{make_pair(48, 48, 64), make_pair(128, 128, 256), make_pair(160, 160, 4096),
                  make_pair(48, 48, 4096, 5120, Encoding::kF32)}) {
    const MatchContext ctx(bad, view);
    for (std::uint32_t i = 0; i < bad.nodes().size(); ++i) {
      if (bad.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul)) {
        EXPECT_FALSE(pat->match(ctx, ir::NodeId{i}));
      }
    }
  }
  const SelectionView ri_view(registry, kDevice, default_policy, true, false);
  const auto ok_graph = make_pair(48, 48, 4096);
  const MatchContext ri_ctx(ok_graph, ri_view);
  for (std::uint32_t i = 0; i < ok_graph.nodes().size(); ++i) {
    if (ok_graph.node(ir::NodeId{i}).key == ir::Primitive(Op::kMatMul)) {
      EXPECT_FALSE(pat->match(ri_ctx, ir::NodeId{i}));
    }
  }
}

TEST(PlannerPatternTest, HyperConnectionPrepAndFoldInputsFireOnAffineRank16) {
  auto implementations = Everything();
  for (const FusedKind kind : {FusedKind::kHcPrep, FusedKind::kScaledUnary, FusedKind::kHcFold}) {
    implementations.push_back(
        Fake("t.hc_" + std::to_string(static_cast<int>(kind)), Any(ir::Fused(kind))));
  }
  auto mm_cap = Any(ir::Primitive(Op::kMatMul));
  mm_cap.product_arithmetic = [](const execution::CapabilityQuery&) {
    return ir::ProductArithmetic::kBf16F32;
  };
  implementations.push_back(Fake("t.bf16_mm", mm_cap));
  auto glu_cap = Any(ir::Fused(FusedKind::kMatMulGlu));
  glu_cap.product_arithmetic = [](const execution::CapabilityQuery&) {
    return ir::ProductArithmetic::kBf16F32;
  };
  implementations.push_back(Fake("t.bf16_glu", glu_cap));
  const auto registry = Registry(std::move(implementations));

  constexpr std::uint64_t width = 256;
  constexpr std::uint64_t hc = 4;
  constexpr std::uint64_t hw = width * hc;
  constexpr std::uint64_t rank = 16;
  constexpr std::uint64_t rows = 64;
  const auto affine_desc = [](std::uint64_t k, std::uint64_t n) {
    return format::TensorFormat{
        .encoding = Encoding::kAffine,
        .params = {.bits = 4, .group = 64, .scale = format::AffineScale::kBF16},
        .layout = format::Layout::kSplit,
        .shape = ir::ShapeOf({k, n})};
  };
  ir::Builder b;
  const TensorId x = b.Input(F32({width, hc, rows}));
  const TensorId norm = b.Weight(F32({hw}), W(0));
  const TensorId w_down = b.Weight(affine_desc(hw, rank), W(1));
  const TensorId w_up = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({rank, hw})), W(2));
  const TensorId w_inject = b.Weight(affine_desc(hw, hc), W(3));
  const TensorId w_q = b.Weight(affine_desc(width, width), W(4));
  const TensorId w_gate = b.Weight(affine_desc(width, width), W(5));
  const TensorId w_up_ffn = b.Weight(affine_desc(width, width), W(6));

  const TensorId rms = b.RmsNorm(x, 1e-6F);
  const TensorId xn = b.Mul(b.Reshape(rms, ir::ShapeOf({hw, rows})), norm);
  const TensorId inject_out = b.MatMul(w_inject, xn);
  const TensorId low = b.Unary(b.Scale(b.MatMul(w_down, xn), 0.25F), ir::UnaryFn::kSilu);
  const TensorId gated = b.Reshape(b.Mul(xn, b.Unary(b.MatMul(w_up, low), ir::UnaryFn::kSigmoid)),
                                   ir::ShapeOf({width, hc, rows}));
  const std::uint64_t row_bytes = 4 * hw;
  const TensorId s0 = b.Cont(b.View(gated, ir::ShapeOf({width, rows}),
                                    {4, row_bytes, row_bytes * rows, row_bytes * rows}, 0));
  TensorId sum = s0;
  for (std::uint64_t h = 1; h < hc; ++h) {
    const TensorId sh = b.View(gated, ir::ShapeOf({width, rows}),
                               {4, row_bytes, row_bytes * rows, row_bytes * rows}, 4 * width * h);
    sum = b.Add(sum, sh);
  }
  const TensorId mixed = b.Scale(sum, 0.25F);
  const TensorId q_out = b.MatMul(w_q, mixed);
  const TensorId ffn_out = b.Fused(FusedKind::kMatMulGlu, std::array{w_gate, w_up_ffn, mixed},
                                   ir::GluParams{.kind = ir::GluKind::kSwiGlu})[0];
  b.Output(b.Scale(inject_out, 0.25F));
  b.Output(b.Add(q_out, ffn_out));

  const auto g = Finish(b);
  const auto policy =
      FixtureNumericalPolicy(g, {}, std::array{NumericalChange::kBf16HyperConnectionIntermediates});
  const auto planned = PlanOf(g.Clone(), registry, policy);
  ASSERT_EQ(std::ranges::count(planned.applied, "hc_prep", &Applied::pattern), 1);
  ASSERT_GE(std::ranges::count(planned.applied, "hc_fold_inputs", &Applied::pattern), 2);
  EXPECT_TRUE(ir::Verify(planned.graph).has_value());

  bool saw_prepared_fold = false;
  bool saw_rounded_fold = false;
  bool q_reads_bf16 = false;
  bool glu_reads_bf16 = false;
  for (const ir::Node& n : planned.graph.nodes()) {
    if (n.key == ir::Fused(FusedKind::kHcFold)) {
      saw_prepared_fold = n.Params<ir::HcFoldParams>().prepared;
      saw_rounded_fold = n.Params<ir::HcFoldParams>().rounded;
    } else if (n.key == ir::Primitive(Op::kMatMul) &&
               planned.graph.tensor(n.src[0]).ne(0) == width &&
               planned.graph.tensor(n.src[0]).ne(1) == width) {
      q_reads_bf16 = planned.graph.tensor(n.src[1]).format.encoding == Encoding::kBF16;
    } else if (n.key == ir::Fused(FusedKind::kMatMulGlu)) {
      glu_reads_bf16 = planned.graph.tensor(n.src[2]).format.encoding == Encoding::kBF16;
    }
  }
  EXPECT_FALSE(saw_prepared_fold);
  EXPECT_TRUE(saw_rounded_fold);
  EXPECT_TRUE(q_reads_bf16);
  EXPECT_TRUE(glu_reads_bf16);
}

TEST(PlannerPatternTest, PleMixFusionMatchesSingleAndMultiOwner) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.ple_mix", Any(ir::Fused(FusedKind::kPleMix))));
  implementations.push_back(Fake("t.concat", Any(ir::Primitive(Op::kConcat))));
  const auto registry = Registry(std::move(implementations));

  for (std::size_t owners : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{5}}) {
    SCOPED_TRACE(owners);
    constexpr std::uint64_t width = 64;
    constexpr std::uint64_t hc = 4;
    constexpr std::uint64_t hw = width * hc;
    constexpr std::uint64_t conv = 4;
    constexpr std::uint64_t dil = 1;
    constexpr std::uint64_t hist = (conv - 1) * dil;
    const std::uint64_t n = 4;
    const std::uint64_t rows = n * owners;
    ir::Builder b;
    const TensorId residual = b.Input(F32({width, hc, rows}));
    const TensorId key_raw = b.Input(F32({hw, rows}));
    const TensorId value = b.Input(F32({width, rows}));
    const TensorId norm_key = b.Weight(F32({hw}), W(0));
    const TensorId norm_query = b.Weight(F32({hw}), W(1));
    const TensorId norm_conv = b.Weight(F32({hw}), W(2));
    const TensorId conv_w = b.Weight(F32({conv, hw}), W(3));
    const TensorId idx = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
    std::vector<TensorId> h_states;
    std::vector<TensorId> h_views;
    for (std::size_t o = 0; o < owners; ++o) {
      const TensorId hs = b.State(F32({hist * hw, 1}), {.tensor = static_cast<std::uint16_t>(o)});
      h_states.push_back(hs);
      h_views.push_back(b.Reshape(hs, ir::ShapeOf({hist, hw, 1})));
    }
    const auto grouped = [&](TensorId x, TensorId w) {
      TensorId t = b.RmsNorm(b.Reshape(x, ir::ShapeOf({width, hc, rows})), 1e-6F);
      t = b.Reshape(t, ir::ShapeOf({hw, rows}));
      t = b.Mul(t, w);
      return b.Reshape(t, ir::ShapeOf({width, hc, rows}));
    };
    const TensorId v3 =
        b.Repeat(b.Reshape(value, ir::ShapeOf({width, 1, rows})), ir::ShapeOf({width, hc, rows}));
    const TensorId key = grouped(key_raw, norm_key);
    const TensorId query = grouped(residual, norm_query);
    const TensorId s =
        b.Scale(b.SumRows(b.Mul(key, query)), 1.0F / std::sqrt(static_cast<float>(width)));
    const TensorId sign = b.Unary(s, ir::UnaryFn::kSgn);
    const TensorId mag = b.Unary(
        b.Clamp(b.Unary(s, ir::UnaryFn::kAbs), 1e-6F, std::numeric_limits<float>::infinity()),
        ir::UnaryFn::kSqrt);
    const TensorId gate = b.Unary(b.Mul(sign, mag), ir::UnaryFn::kSigmoid);
    const TensorId gated = b.Mul(v3, gate);
    TensorId normalized = grouped(b.Reshape(gated, ir::ShapeOf({hw, rows})), norm_conv);
    normalized = b.Reshape(normalized, ir::ShapeOf({hw, rows}));
    const TensorId x = b.Reshape(normalized, ir::ShapeOf({hw, rows, 1}));
    const ir::TensorDesc xt = b.tensor(x);
    const ir::TensorDesc cwd = b.tensor(conv_w);
    TensorId joined{};
    for (std::size_t o = 0; o < owners; ++o) {
      const TensorId mine =
          owners == 1 ? x
                      : b.View(x, ir::ShapeOf({hw, n, 1}),
                               {xt.nb[0], xt.nb[1], xt.nb[1] * n, xt.nb[1] * n}, o * n * xt.nb[1]);
      const TensorId padded = b.Concat(h_views[o], b.Cont(b.Transpose(mine)), 0);
      const ir::TensorDesc pt = b.tensor(padded);
      const TensorId tail =
          b.View(padded, ir::ShapeOf({hist, hw, 1}), {pt.nb[0], pt.nb[1], pt.nb[2], pt.nb[2]},
                 (pt.ne(0) - hist) * pt.nb[0]);
      b.CacheStore(h_states[o], b.Reshape(b.Cont(tail), ir::ShapeOf({hist * hw, 1})), idx);
      TensorId sum{};
      for (std::uint64_t k = 0; k < conv; ++k) {
        const std::uint64_t start = hist - ((conv - 1 - k) * dil);
        const TensorId shifted =
            b.Cont(b.Transpose(b.View(padded, ir::ShapeOf({n, hw, 1}),
                                      {pt.nb[0], pt.nb[1], pt.nb[2], pt.nb[2]}, start * pt.nb[0])));
        const TensorId wk = b.Reshape(
            b.Cont(b.View(conv_w, ir::ShapeOf({1, hw}),
                          {cwd.nb[0], cwd.nb[1], cwd.nb[1] * hw, cwd.nb[1] * hw}, k * cwd.nb[0])),
            ir::ShapeOf({hw}));
        const TensorId term = b.Mul(shifted, wk);
        sum = sum.valid() ? b.Add(sum, term) : term;
      }
      joined = joined.valid() ? b.Concat(joined, sum, 1) : sum;
    }
    const TensorId conv_out =
        b.Reshape(b.Cont(b.Unary(joined, ir::UnaryFn::kSilu)), ir::ShapeOf({width, hc, rows}));
    b.Output(b.Add(residual, b.Add(gated, conv_out)));

    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "ple_mix", &Applied::pattern), 1);
    const std::size_t expected_nodes = (owners + ir::kPleOwnersMax - 1) / ir::kPleOwnersMax;
    const std::size_t ple_nodes = static_cast<std::size_t>(
        std::ranges::count(planned.graph.nodes(), ir::Fused(FusedKind::kPleMix), &ir::Node::key));
    EXPECT_EQ(ple_nodes, expected_nodes);
    std::size_t total_written_histories = 0;
    for (const ir::Node& node : planned.graph.nodes()) {
      if (node.key != ir::Fused(FusedKind::kPleMix)) continue;
      std::vector<std::size_t> written;
      ir::ForEachWrittenSource(node, [&](std::size_t s) { written.push_back(s); });
      const std::size_t chunk_owners = node.nsrc - 8;
      ASSERT_EQ(written.size(), chunk_owners);
      for (std::size_t o = 0; o < chunk_owners; ++o) {
        EXPECT_EQ(written[o], 8 + o);
      }
      total_written_histories += written.size();
    }
    EXPECT_EQ(total_written_histories, owners);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
    if (owners <= ir::kPleOwnersMax) CheckMatcherRewrites("ple_mix", g, registry);
  }
  // Refusal control: an observed intermediate (e.g. verify-mode Save of x) must refuse ple_mix.
  {
    ir::Builder b;
    const TensorId res = b.Input(F32({64, 4, 2}));
    const TensorId key_raw = b.Input(F32({256, 2}));
    const TensorId value = b.Input(F32({64, 2}));
    b.Output(b.Add(
        res, b.Add(b.Repeat(b.Reshape(value, ir::ShapeOf({64, 1, 2})), ir::ShapeOf({64, 4, 2})),
                   b.Reshape(key_raw, ir::ShapeOf({64, 4, 2})))));
    const auto bad = Finish(b);
    CheckRegisteredRewrite("ple_mix", bad, registry, false);
  }
}

TEST(PlannerTest, OwnerBiasedAttentionMatchesTwoAndFourOwners) {
  const auto registry = Registry({
      Fake("test.biased", Any(ir::Fused(FusedKind::kBiasedAttention))),
      Fake("test.owner_biased", Any(ir::Fused(FusedKind::kOwnerBiasedAttention))),
  });
  for (const std::uint64_t owners : {std::uint64_t{2}, std::uint64_t{4}}) {
    constexpr std::uint64_t kDim = 128;
    constexpr std::uint64_t kHeads = 16;
    constexpr std::uint64_t kKvHeads = 4;
    constexpr std::uint64_t kSegRows = 1;
    constexpr std::uint64_t kRelDim = 16;
    constexpr std::uint64_t kRelExtent = 64;
    const std::uint64_t total_rows = owners * kSegRows;
    const std::array<std::uint64_t, 4> cells = {256, 2048, 512, 1536};

    ir::Builder b;
    const TensorId q = b.Input(F32({kDim, kHeads, total_rows}));
    const TensorId rel_states = b.Input(F32({kRelDim, kHeads, total_rows}));
    const TensorId q_pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({total_rows})));
    const TensorId row_sinks = b.Input(F32({kHeads, total_rows}));
    const TensorId rel_proj = b.Input(F32({kRelDim, kRelExtent}));

    const ir::TensorDesc qd = b.tensor(q);
    const ir::TensorDesc rd = b.tensor(rel_states);
    const ir::TensorDesc qpd = b.tensor(q_pos);
    const ir::TensorDesc sd = b.tensor(row_sinks);
    TensorId joined{};
    for (std::uint64_t o = 0; o < owners; ++o) {
      const std::uint64_t c = cells[o];
      const TensorId k_o = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kDim, c, kKvHeads})));
      const TensorId v_o = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kDim, c, kKvHeads})));
      const TensorId m_o = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({c, kSegRows})));
      const TensorId cp_o = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({c})));

      const TensorId q_view =
          b.View(q, ir::ShapeOf({kDim, kHeads, kSegRows}),
                 {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * kSegRows}, o * kSegRows * qd.nb[2]);
      const TensorId q_o = b.Permute(q_view, {0, 2, 1, 3});
      const TensorId rel_o =
          b.View(rel_states, ir::ShapeOf({kRelDim, kHeads, kSegRows}),
                 {rd.nb[0], rd.nb[1], rd.nb[2], rd.nb[2] * kSegRows}, o * kSegRows * rd.nb[2]);
      const TensorId qp_o =
          b.View(q_pos, ir::ShapeOf({kSegRows}),
                 {qpd.nb[0], qpd.nb[0] * kSegRows, qpd.nb[0] * kSegRows, qpd.nb[0] * kSegRows},
                 o * kSegRows * qpd.nb[0]);
      const TensorId rs_o = b.View(row_sinks, ir::ShapeOf({kHeads, kSegRows}),
                                   {sd.nb[0], sd.nb[1], sd.nb[1] * kSegRows, sd.nb[1] * kSegRows},
                                   o * kSegRows * sd.nb[1]);
      const std::array<TensorId, 9> srcs{q_o, k_o, v_o, m_o, rel_o, qp_o, cp_o, rs_o, rel_proj};
      const TensorId att =
          b.Fused(FusedKind::kBiasedAttention, srcs, ir::BiasedAttnParams{.scale = 0.08838835F})[0];
      const TensorId flat = b.Reshape(att, ir::ShapeOf({kDim * kHeads, kSegRows}));
      joined = joined.valid() ? b.Concat(joined, flat, 1) : flat;
    }
    b.Output(joined);

    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "owner_biased_attention", &Applied::pattern), 1)
        << "owners=" << owners;
    EXPECT_EQ(std::ranges::count(planned.graph.nodes(), ir::Fused(FusedKind::kOwnerBiasedAttention),
                                 &ir::Node::key),
              1);
    EXPECT_EQ(std::ranges::count(planned.graph.nodes(), ir::Fused(FusedKind::kBiasedAttention),
                                 &ir::Node::key),
              0);
    EXPECT_EQ(std::ranges::count(planned.graph.nodes(), ir::Primitive(Op::kConcat), &ir::Node::key),
              0);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
    CheckMatcherRewrites("owner_biased_attention", g, registry);
  }
  // Refusal control: mismatched scale across owners refuses owner_biased_attention.
  {
    constexpr std::uint64_t kDim = 128;
    constexpr std::uint64_t kHeads = 16;
    constexpr std::uint64_t kKvHeads = 4;
    constexpr std::uint64_t kSegRows = 1;
    ir::Builder b;
    const TensorId q = b.Input(F32({kDim, kHeads, 2}));
    const TensorId row_sinks = b.Input(F32({kHeads, 2}));
    const ir::TensorDesc qd = b.tensor(q);
    const ir::TensorDesc sd = b.tensor(row_sinks);
    TensorId joined{};
    for (std::uint64_t o = 0; o < 2; ++o) {
      const TensorId k_o = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kDim, 256, kKvHeads})));
      const TensorId v_o = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kDim, 256, kKvHeads})));
      const TensorId m_o = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({256, kSegRows})));
      const TensorId q_view =
          b.View(q, ir::ShapeOf({kDim, kHeads, kSegRows}),
                 {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * kSegRows}, o * kSegRows * qd.nb[2]);
      const TensorId q_o = b.Permute(q_view, {0, 2, 1, 3});
      const TensorId rs_o = b.View(row_sinks, ir::ShapeOf({kHeads, kSegRows}),
                                   {sd.nb[0], sd.nb[1], sd.nb[1] * kSegRows, sd.nb[1] * kSegRows},
                                   o * kSegRows * sd.nb[1]);
      const std::array<TensorId, 8> srcs{q_o,        k_o,        v_o,        m_o,
                                         TensorId{}, TensorId{}, TensorId{}, rs_o};
      const TensorId att = b.Fused(FusedKind::kBiasedAttention, srcs,
                                   ir::BiasedAttnParams{.scale = o == 0 ? 0.08838835F : 0.125F})[0];
      const TensorId flat = b.Reshape(att, ir::ShapeOf({kDim * kHeads, kSegRows}));
      joined = joined.valid() ? b.Concat(joined, flat, 1) : flat;
    }
    b.Output(joined);
    const auto bad = Finish(b);
    CheckRegisteredRewrite("owner_biased_attention", bad, registry, false);
  }
}

TEST(PlannerPatternTest, Track2CCDualGateProjTanhMixAndShortConvAddFusions) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.matmul_any", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("t.tanh_gate_mix", Any(ir::Fused(FusedKind::kTanhGateMix))));
  ex::Capability dual_cap = Any(ir::Fused(FusedKind::kDualGateProjTanhMix));
  dual_cap.accepts = [](const ex::CapabilityQuery& q) {
    const auto it = std::ranges::find(q.operands, 0, &ex::OperandFormat::operand);
    return it != q.operands.end() && it->ne[1] >= 1 && it->ne[1] <= 4;
  };
  implementations.push_back(Fake("t.dual_gate_proj_tanh_mix", dual_cap));
  implementations.push_back(Fake("t.short_conv", Any(ir::Fused(FusedKind::kShortConv))));
  const auto registry = Registry(std::move(implementations));

  // Fix 3: DualGateProjTanhMix fuses forget @ down + gain @ down + TanhGateMix at rows=1..4
  // for both BF16 and F32 weights, and leaves rows=8 unfused for cuBLAS prefill.
  for (const Encoding w_enc : {Encoding::kBF16, Encoding::kF32}) {
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{8}}) {
      ir::Builder b;
      const auto x = b.Input(F32({2304, rows}));
      const auto m = b.Input(F32({2304, rows}));
      const auto down = b.Input(F32({64, rows}));
      const auto forget_w =
          b.Weight(format::TensorFormat{.encoding = w_enc, .shape = ir::ShapeOf({64, 2304})},
                   ir::WeightRef{.role = 1});
      const auto gain_w =
          b.Weight(format::TensorFormat{.encoding = w_enc, .shape = ir::ShapeOf({64, 2304})},
                   ir::WeightRef{.role = 2});
      const auto f_raw = b.MatMul(forget_w, down);
      const auto g_raw = b.MatMul(gain_w, down);
      const auto out = b.Fused(FusedKind::kTanhGateMix, std::array{x, m, f_raw, g_raw})[0];
      b.Output(out);
      const auto g = Finish(b);
      const auto planned = PlanOf(g.Clone(), registry);
      const auto fused_count =
          std::ranges::count(planned.applied, "dual_gate_proj_tanh_mix", &Applied::pattern);
      if (rows <= 4) {
        EXPECT_EQ(fused_count, 1) << "expected fusion for rows=" << rows;
        EXPECT_EQ(std::ranges::count(planned.graph.nodes(),
                                     ir::Fused(FusedKind::kDualGateProjTanhMix), &ir::Node::key),
                  1);
        if (w_enc == Encoding::kBF16 && rows == 1)
          CheckRegisteredRewrite("dual_gate_proj_tanh_mix", g, registry, true);
      } else {
        EXPECT_EQ(fused_count, 0) << "expected no fusion for prefill rows=" << rows;
        if (w_enc == Encoding::kBF16)
          CheckRegisteredRewrite("dual_gate_proj_tanh_mix", g, registry, false);
      }
      EXPECT_TRUE(ir::Verify(planned.graph).has_value());
    }
  }

  // Fix 4: ShortConvAddMatch fuses kShortConv -> kAdd for both contiguous carry and
  // Slot(residual, slot) = Reshape(Cont(View(residual, [W, 1, R]))).
  for (const bool strided_slot : {false, true}) {
    ir::Builder b;
    constexpr std::uint64_t kW = 64;
    constexpr std::uint64_t kR = 4;
    const auto x = b.Input(F32({kW, kR}));
    const auto taps = b.Weight(F32({4, kW}), ir::WeightRef{.role = 1});
    const auto idx =
        b.Input(format::TensorFormat{.encoding = Encoding::kI32, .shape = ir::ShapeOf({1})});
    const auto h0 = b.State(F32({3 * kW, 1}), ir::StateRef{.tensor = 0});
    const auto conv = b.Fused(
        FusedKind::kShortConv, std::array{x, taps, idx, ir::TensorId{}, ir::TensorId{}, h0},
        ir::ShortConvParams{.scale = 0.5f, .dynamic_heads = 0, .owners = 1, .residual = 1})[0];
    ir::TensorId addend{};
    if (!strided_slot) {
      addend = b.Input(F32({kW, kR}));
    } else {
      const auto residual = b.Input(F32({kW, 4, kR}));
      const auto rd = b.tensor(residual);
      const auto v = b.View(residual, ir::ShapeOf({kW, 1, kR}),
                            {rd.nb[0], rd.nb[1], rd.nb[2], rd.nb[2] * kR}, 2 * rd.nb[1]);
      addend = b.Reshape(b.Cont(v), ir::ShapeOf({kW, kR}));
    }
    b.Output(b.Add(addend, conv));
    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    EXPECT_EQ(std::ranges::count(planned.applied, "short_conv_add", &Applied::pattern), 1)
        << "strided_slot=" << strided_slot;
    EXPECT_EQ(std::ranges::count(planned.graph.nodes(), ir::Primitive(Op::kAdd), &ir::Node::key),
              0);
    EXPECT_EQ(std::ranges::count(planned.graph.nodes(), ir::Primitive(Op::kCont), &ir::Node::key),
              0);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
    CheckRegisteredRewrite("short_conv_add", g, registry, true);
  }
  // Refusal control for short_conv_add: observed conv output prevents folding Add into ShortConv.
  {
    ir::Builder b;
    constexpr std::uint64_t kW = 64;
    constexpr std::uint64_t kR = 4;
    const auto x = b.Input(F32({kW, kR}));
    const auto taps = b.Weight(F32({4, kW}), ir::WeightRef{.role = 1});
    const auto idx =
        b.Input(format::TensorFormat{.encoding = Encoding::kI32, .shape = ir::ShapeOf({1})});
    const auto h0 = b.State(F32({3 * kW, 1}), ir::StateRef{.tensor = 0});
    const auto conv = b.Fused(
        FusedKind::kShortConv, std::array{x, taps, idx, ir::TensorId{}, ir::TensorId{}, h0},
        ir::ShortConvParams{.scale = 0.5f, .dynamic_heads = 0, .owners = 1, .residual = 1})[0];
    const auto addend = b.Input(F32({kW, kR}));
    b.Output(b.Add(addend, conv));
    b.Output(conv);
    CheckRegisteredRewrite("short_conv_add", Finish(b), registry, false);
  }
}

TEST(PlannerPatternTest, HcUpFoldFusesInRound2) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.matmul", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("t.hc_fold", Any(ir::Fused(FusedKind::kHcFold))));
  implementations.push_back(Fake("t.hc_up_fold", Any(ir::Fused(FusedKind::kMatMulHcFold))));
  implementations.push_back(Fake("t.convert", Any(ir::Primitive(Op::kConvert))));
  const auto registry = Registry(std::move(implementations));

  const auto bf16 = [](std::initializer_list<std::uint64_t> ne) {
    return ir::Dense(Encoding::kBF16, ir::ShapeOf(ne));
  };
  constexpr std::uint64_t kK = 320;
  constexpr std::uint64_t kW = 256;
  constexpr std::uint64_t kHw = kW * 4;
  constexpr std::uint64_t kRows = 128;

  // 1) Rounded-only live output (typical prefill after hc_fold_inputs rewires readers):
  //    fuses kMatMul + kHcFold into single-output kMatMulHcFold(rounded=true).
  {
    ir::Builder b;
    const auto w_up = b.Weight(bf16({kK, kHw}), ir::WeightRef{.role = 1});
    const auto lob = b.Input(bf16({kK, kRows}));
    const auto xn = b.Input(bf16({kHw, kRows}));
    ir::TensorDesc gate_req;
    gate_req.format.encoding = Encoding::kBF16;
    gate_req.format.layout = format::Layout::kDense;
    const auto gate = b.Emit(ir::Primitive(Op::kMatMul), ir::ToBytes(ir::ProductParams{}),
                             std::array{w_up, lob}, std::span(&gate_req, 1))[0];
    const auto folded = b.Fused(FusedKind::kHcFold, std::array{xn, gate},
                                ir::HcFoldParams{.streams = 4, .prepared = false, .rounded = true});
    b.Output(folded[1]);  // only rounded BF16 output is live
    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_up_fold", &Applied::pattern), 1);
    EXPECT_EQ(std::ranges::count(planned.graph.nodes(), ir::Fused(FusedKind::kMatMulHcFold),
                                 &ir::Node::key),
              1);
    EXPECT_EQ(
        std::ranges::count(planned.graph.nodes(), ir::Fused(FusedKind::kHcFold), &ir::Node::key),
        0);
    EXPECT_EQ(std::ranges::count(planned.graph.nodes(), ir::Primitive(Op::kMatMul), &ir::Node::key),
              0);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
    CheckRegisteredRewrite("hc_up_fold", g, registry, true);
  }

  // 2) Both F32 mixed and BF16 rounded live: fuses into kMatMulHcFold(F32) + kConvert(BF16).
  {
    ir::Builder b;
    const auto w_up = b.Weight(bf16({kK, kHw}), ir::WeightRef{.role = 1});
    const auto lob = b.Input(bf16({kK, kRows}));
    const auto xn = b.Input(bf16({kHw, kRows}));
    ir::TensorDesc gate_req;
    gate_req.format.encoding = Encoding::kBF16;
    gate_req.format.layout = format::Layout::kDense;
    const auto gate = b.Emit(ir::Primitive(Op::kMatMul), ir::ToBytes(ir::ProductParams{}),
                             std::array{w_up, lob}, std::span(&gate_req, 1))[0];
    const auto folded = b.Fused(FusedKind::kHcFold, std::array{xn, gate},
                                ir::HcFoldParams{.streams = 4, .prepared = false, .rounded = true});
    b.Output(folded[0]);
    b.Output(folded[1]);
    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_up_fold", &Applied::pattern), 1);
    EXPECT_EQ(std::ranges::count(planned.graph.nodes(), ir::Fused(FusedKind::kMatMulHcFold),
                                 &ir::Node::key),
              1);
    EXPECT_EQ(
        std::ranges::count(planned.graph.nodes(), ir::Primitive(Op::kConvert), &ir::Node::key), 1);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }

  // 3) Decode/verify rows (1, 8) also fuse when an implementation accepts them.
  for (const std::uint64_t r : {std::uint64_t{1}, std::uint64_t{8}}) {
    ir::Builder b;
    const auto w_up = b.Weight(bf16({kK, kHw}), ir::WeightRef{.role = 1});
    const auto lob = b.Input(bf16({kK, r}));
    const auto xn = b.Input(bf16({kHw, r}));
    ir::TensorDesc gate_req;
    gate_req.format.encoding = Encoding::kBF16;
    gate_req.format.layout = format::Layout::kDense;
    const auto gate = b.Emit(ir::Primitive(Op::kMatMul), ir::ToBytes(ir::ProductParams{}),
                             std::array{w_up, lob}, std::span(&gate_req, 1))[0];
    const auto folded = b.Fused(FusedKind::kHcFold, std::array{xn, gate},
                                ir::HcFoldParams{.streams = 4, .prepared = false, .rounded = true});
    b.Output(folded[1]);
    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_up_fold", &Applied::pattern), 1)
        << "rows=" << r;
    CheckRegisteredRewrite("hc_up_fold", g, registry, true);
  }

  // 4) Refusal control: live gate reader must not fuse.
  {
    ir::Builder b;
    const auto w_up = b.Weight(bf16({kK, kHw}), ir::WeightRef{.role = 1});
    const auto lob = b.Input(bf16({kK, kRows}));
    const auto xn = b.Input(bf16({kHw, kRows}));
    ir::TensorDesc gate_req;
    gate_req.format.encoding = Encoding::kBF16;
    gate_req.format.layout = format::Layout::kDense;
    const auto gate = b.Emit(ir::Primitive(Op::kMatMul), ir::ToBytes(ir::ProductParams{}),
                             std::array{w_up, lob}, std::span(&gate_req, 1))[0];
    const auto folded = b.Fused(FusedKind::kHcFold, std::array{xn, gate},
                                ir::HcFoldParams{.streams = 4, .prepared = false, .rounded = true});
    b.Output(folded[1]);
    b.Output(gate);  // second reader on gate
    const auto g = Finish(b);
    const auto planned = PlanOf(g.Clone(), registry);
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_up_fold", &Applied::pattern), 0);
    CheckRegisteredRewrite("hc_up_fold", g, registry, false);
  }
}

TEST(PlannerPatternCoverageTest,
     HcBf16ResidualQualifiesClosedHcChainsAndRefusesExposedOrIncompatible) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.hc_prep", Any(ir::Fused(FusedKind::kHcPrep))));
  implementations.push_back(Fake("t.hc_combine", Any(ir::Fused(FusedKind::kHcCombine))));
  implementations.push_back(Fake("t.unary", Any(ir::Primitive(Op::kUnary))));
  const auto registry = Registry(std::move(implementations));

  const auto build_prep_chain = [](std::uint64_t width, std::uint32_t hc, bool expose_streams,
                                   bool add_non_hc_reader, bool combine_consumer) {
    constexpr std::uint64_t kRows = 8;
    ir::Builder b;
    const auto x0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, hc, kRows})));
    const auto norm = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width * hc})));
    const auto inject = b.Input(ir::Dense(Encoding::kBF16, ir::ShapeOf({width * hc, hc})));
    const auto out0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, kRows})));
    const auto out1 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({width, kRows})));
    const auto log0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({hc, kRows})));
    const std::array enc3{Encoding::kBF16, Encoding::kF32, Encoding::kF32};
    const ir::HcNormPostParams hp{.eps = 1e-6F, .streams = hc};
    const auto p0 = b.Fused(FusedKind::kHcPrep, std::array{x0, norm, inject, out0, log0}, hp, enc3);
    if (combine_consumer) {
      const auto combined = b.Fused(FusedKind::kHcCombine, std::array{p0[2], out1, p0[1]},
                                    ir::HcParams{.streams = hc});
      b.Output(combined[0]);
    } else {
      const auto p1 =
          b.Fused(FusedKind::kHcPrep, std::array{p0[2], norm, inject, out1, p0[1]}, hp, enc3);
      b.Output(p1[0]);
      b.Output(p1[1]);
      b.Output(p1[2]);
    }
    if (expose_streams) b.Output(p0[2]);
    if (add_non_hc_reader) b.Output(b.Unary(p0[2], ir::UnaryFn::kSilu));
    return Finish(b);
  };

  // Positive controls: closed kHcPrep -> kHcPrep and kHcPrep -> kHcCombine chains qualify
  // when NumericalChange::kBf16ResidualCarry is granted.
  for (const bool combine_consumer : {false, true}) {
    auto g = build_prep_chain(/*width=*/64, /*hc=*/4, /*expose_streams=*/false,
                              /*add_non_hc_reader=*/false, combine_consumer);
    const auto planned =
        NumericalPlanOf(std::move(g), registry, {}, {NumericalChange::kBf16ResidualCarry});
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 1)
        << "combine_consumer=" << combine_consumer;
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }

  // Refusal 1: without NumericalChange::kBf16ResidualCarry granted, the pattern does not apply.
  {
    auto g = build_prep_chain(64, 4, false, false, false);
    const auto planned = PlanOf(std::move(g), registry);
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 0);
  }

  // Refusal 2: streams exposed as graph output (kept).
  {
    auto g = build_prep_chain(64, 4, /*expose_streams=*/true, false, false);
    const auto planned =
        NumericalPlanOf(std::move(g), registry, {}, {NumericalChange::kBf16ResidualCarry});
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 0);
  }

  // Refusal 3: non-HC consumer reads the streams tensor.
  {
    auto g = build_prep_chain(64, 4, false, /*add_non_hc_reader=*/true, false);
    const auto planned =
        NumericalPlanOf(std::move(g), registry, {}, {NumericalChange::kBf16ResidualCarry});
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 0);
  }

  // Refusal 4: unsupported geometry (hc != 4 or width not divisible by 4).
  for (const auto [width, hc] : {std::pair<std::uint64_t, std::uint32_t>{64, 2}, {66, 4}}) {
    auto g = build_prep_chain(width, hc, false, false, false);
    const auto planned =
        NumericalPlanOf(std::move(g), registry, {}, {NumericalChange::kBf16ResidualCarry});
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 0)
        << "width=" << width << " hc=" << hc;
  }
}

TEST(PlannerPatternCoverageTest, HcBf16ResidualQualifiesInternalSinkhornCorridorAndLeavesFinalF32) {
  auto implementations = Everything();
  implementations.push_back(
      Fake("t.sinkhorn_post_pre", Any(ir::Fused(FusedKind::kSinkhornHcPostPre))));
  implementations.push_back(Fake("t.unary", Any(ir::Primitive(Op::kUnary))));
  const auto registry = Registry(std::move(implementations));

  const auto build_sinkhorn_chain = [](bool expose_mid_h, bool add_non_sinkhorn_reader) {
    constexpr std::uint64_t kW = 64;
    constexpr std::uint32_t kHc = 4;
    constexpr std::uint64_t kRows = 8;
    constexpr std::uint64_t kMixes = (2ULL + kHc) * kHc;
    constexpr ir::SinkhornPreParams kParams{
        .streams = kHc, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 10};
    ir::Builder b;
    const auto y0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto y1 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto y2 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto x0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, kRows})));
    const auto post0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kRows})));
    const auto comb0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, kRows})));
    const auto fn = b.Input(ir::Dense(Encoding::kBF16, ir::ShapeOf({kW * kHc, kMixes})));
    const auto scale = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({3})));
    const auto base = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kMixes})));
    const auto norm = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})));

    const auto c0 = b.Fused(FusedKind::kSinkhornHcPostPre,
                            std::array{y0, x0, post0, comb0, fn, scale, base, norm}, kParams);
    const auto c1 = b.Fused(FusedKind::kSinkhornHcPostPre,
                            std::array{y1, c0[0], c0[2], c0[3], fn, scale, base, norm}, kParams);
    const auto c2 = b.Fused(FusedKind::kSinkhornHcPostPre,
                            std::array{y2, c1[0], c1[2], c1[3], fn, scale, base, norm}, kParams);
    b.Output(c2[0]);
    b.Output(c2[1]);
    b.Output(c2[2]);
    b.Output(c2[3]);
    if (expose_mid_h) b.Output(c0[0]);
    if (add_non_sinkhorn_reader) b.Output(b.Unary(c1[0], ir::UnaryFn::kSilu));
    return Finish(b);
  };

  // Positive control: internal Sinkhorn corridor links (c0->c1 and c1->c2) qualify under
  // NumericalChange::kBf16ResidualCarry; final block c2 (whose h_out is external) stays F32.
  {
    auto g = build_sinkhorn_chain(/*expose_mid_h=*/false, /*add_non_sinkhorn_reader=*/false);
    const auto planned =
        NumericalPlanOf(std::move(g), registry, {}, {NumericalChange::kBf16ResidualCarry});
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 2);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }

  // Negative 1: without NumericalChange::kBf16ResidualCarry granted, stays F32.
  {
    auto g = build_sinkhorn_chain(false, false);
    const auto planned = PlanOf(std::move(g), registry);
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 0);
  }

  // Negative 2: exposing c0's h_out disqualifies c0 while leaving c1 eligible.
  {
    auto g = build_sinkhorn_chain(/*expose_mid_h=*/true, false);
    const auto planned =
        NumericalPlanOf(std::move(g), registry, {}, {NumericalChange::kBf16ResidualCarry});
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 1);
  }

  // Negative 3: a non-Sinkhorn reader on c1's h_out disqualifies c1 while leaving c0 eligible.
  {
    auto g = build_sinkhorn_chain(false, /*add_non_sinkhorn_reader=*/true);
    const auto planned =
        NumericalPlanOf(std::move(g), registry, {}, {NumericalChange::kBf16ResidualCarry});
    EXPECT_EQ(std::ranges::count(planned.applied, "hc_bf16_residual", &Applied::pattern), 1);
  }
}

TEST(PlannerTest, BlockMixDualRmsNormConcatExtendsLivenessForFusion) {
  auto impls = Everything();
  impls.push_back(Fake("t.convert", Any(ir::Primitive(Op::kConvert))));
  impls.push_back(Fake("t.block_mix", Any(ir::Fused(FusedKind::kBlockMix))));
  impls.push_back(Fake("t.dual_rms_norm_concat", Any(ir::Fused(FusedKind::kDualRmsNormConcat))));
  auto registry = Registry(std::move(impls));
  const auto find_offset = [](const Placement& p, ir::TensorId id) -> std::optional<std::uint64_t> {
    for (const auto& [tid, off] : p.offsets) {
      if (tid == id) return off;
    }
    return std::nullopt;
  };
  // Positive control: BlockMix -> Reshape -> DualRmsNormConcat -> Convert(BF16) keeps
  // BlockMix's output and sources disjoint from Convert's output buffer.
  {
    ir::Builder b(64);
    const auto entries = b.Input(F32({64, 2, 8}));
    const auto query = b.Input(F32({64, 1}));
    const auto x = b.Input(F32({64, 8}));
    const auto mix = b.Fused(FusedKind::kBlockMix, std::array{entries, query},
                             ir::BlockMixParams{.eps = 1e-6f})[0];
    const auto msg = b.Reshape(mix, ir::ShapeOf({64, 8}));
    const auto dual =
        b.Fused(FusedKind::kDualRmsNormConcat, std::array{x, msg}, ir::NormParams{.eps = 1e-6f})[0];
    const auto bf16 = b.Convert(dual, Encoding::kBF16);
    b.Output(bf16);
    b.Output(msg);
    const auto planned = PlanOf(Finish(b), registry);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
    const auto mix_off = find_offset(planned.placement, mix);
    const auto bf16_off = find_offset(planned.placement, bf16);
    ASSERT_TRUE(mix_off.has_value());
    ASSERT_TRUE(bf16_off.has_value());
    const std::uint64_t mix_bytes = 64ULL * 8ULL * 4ULL;
    const std::uint64_t bf16_bytes = 128ULL * 8ULL * 2ULL;
    EXPECT_TRUE(*mix_off + mix_bytes <= *bf16_off || *bf16_off + bf16_bytes <= *mix_off);
  }
  // Refusal control: independent DualRmsNormConcat not reading BlockMix's output
  // does not corrupt placement or fail verification.
  {
    ir::Builder b(64);
    const auto entries = b.Input(F32({64, 2, 8}));
    const auto query = b.Input(F32({64, 1}));
    const auto x = b.Input(F32({64, 8}));
    const auto y = b.Input(F32({64, 8}));
    const auto mix = b.Fused(FusedKind::kBlockMix, std::array{entries, query},
                             ir::BlockMixParams{.eps = 1e-6f})[0];
    const auto dual =
        b.Fused(FusedKind::kDualRmsNormConcat, std::array{x, y}, ir::NormParams{.eps = 1e-6f})[0];
    const auto bf16 = b.Convert(dual, Encoding::kBF16);
    b.Output(mix);
    b.Output(bf16);
    const auto planned = PlanOf(Finish(b), registry);
    EXPECT_TRUE(ir::Verify(planned.graph).has_value());
  }
}

TEST(PlannerTest, Exl3DenseMxfp8GatedOnArithmeticRowsAndCapabilities) {
  static constexpr std::array kTrellisOnly = {Encoding::kExl3Trellis};
  static constexpr std::array kTilesOnly = {format::Layout::kExl3Tiles};
  static constexpr std::array kDenseOnly = {format::Layout::kDense};
  static constexpr std::array kF16OrF32 = {Encoding::kF16, Encoding::kF32};
  static constexpr std::array<ex::OperandRule, 3> kExl3Rules = {{
      {.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 1, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand, .encodings = kF16OrF32, .layouts = kDenseOnly},
  }};
  auto impls = Everything();
  impls.push_back(
      Fake("exl3.dense.f16",
           ex::Capability{
               .op = ir::Primitive(Op::kMatMul),
               .operands = kExl3Rules,
               .device = {.needs = ex::kF16Mma},
               .shape = {.min_rows = 1, .max_rows = 65536, .k_multiple = 128, .n_multiple = 128},
               .rung = ex::Rung::kOnChipDecode,
               .priority = 3}));
  impls.push_back(
      Fake("exl3.dense.mxfp8",
           ex::Capability{
               .op = ir::Primitive(Op::kMatMul),
               .operands = kExl3Rules,
               .device = {.needs = ex::kHwFp8 | ex::kBlockScaledMma},
               .shape = {.min_rows = 128, .max_rows = 65536, .k_multiple = 128, .n_multiple = 128},
               .rung = ex::Rung::kOnChipDecode,
               .priority = 6,
               .accepts =
                   +[](const ex::CapabilityQuery& q) {
                     if (q.params.size() < sizeof(ir::ProductParams)) return false;
                     ir::ProductParams p{};
                     std::memcpy(&p, q.params.data(), sizeof(p));
                     return p.arithmetic == ir::ProductArithmetic::kMxfp8F32;
                   },
               .product_arithmetic =
                   +[](const ex::CapabilityQuery&) { return ir::ProductArithmetic::kMxfp8F32; }}));
  const ex::Registry registry = Registry(std::move(impls));

  const auto build_graph = [](std::uint64_t rows) {
    ir::Builder b;
    format::TensorFormat w_fmt{.encoding = Encoding::kExl3Trellis,
                               .layout = format::Layout::kExl3Tiles,
                               .shape = ir::ShapeOf({256, 256})};
    w_fmt.params.k_bits = 4;
    w_fmt.params.codebook = format::Codebook::kMul1;
    const auto w = b.Weight(w_fmt, ir::WeightRef{.component = 1, .role = 0});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
    const auto y = b.MatMul(w, x);
    b.Output(y);
    return Finish(b);
  };
  const auto selected_matmul = [&](const StepPlan& plan) -> std::string {
    for (const auto& step : plan.steps) {
      if (!step.nodes.empty() &&
          plan.graph.node(step.nodes.front()).key == ir::Primitive(Op::kMatMul)) {
        return registry.at(step.implementation).name;
      }
    }
    return {};
  };

  const DeviceFacts gb10{.device_class = "sm_121", .arch = 121};
  const DeviceFacts sm86{.device_class = "sm_86", .arch = 86};
  Policy with_mxfp8;
  with_mxfp8.numerical_candidates.push_back(NumericalChange::kMxfp8ProductInput);

  // 1. GB10 (kBlockScaledMma | kHwFp8), m = 128, candidate_numerics -> selects MXFP8.
  {
    const auto planned = Plan(build_graph(128), registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(selected_matmul(*planned), "exl3.dense.mxfp8");
    EXPECT_EQ(std::ranges::count(planned->applied, "trellis_mxfp8_inputs", &Applied::pattern), 1);
  }
  // 2. GB10, m = 64 (< 128), candidate_numerics -> falls back to F16.
  {
    const auto planned = Plan(build_graph(64), registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(selected_matmul(*planned), "exl3.dense.f16");
    EXPECT_EQ(std::ranges::count(planned->applied, "trellis_mxfp8_inputs", &Applied::pattern), 0);
  }
  // 3. GB10, m = 128, default policy (no D-126 grant / candidate) -> falls back to F16.
  {
    const auto planned = Plan(build_graph(128), registry, gb10, Policy{});
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(selected_matmul(*planned), "exl3.dense.f16");
    EXPECT_EQ(std::ranges::count(planned->applied, "trellis_mxfp8_inputs", &Applied::pattern), 0);
  }
  // 4. sm_86 (!kBlockScaledMma), m = 128, candidate_numerics -> falls back to F16.
  {
    const auto planned = Plan(build_graph(128), registry, sm86, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(selected_matmul(*planned), "exl3.dense.f16");
    EXPECT_EQ(std::ranges::count(planned->applied, "trellis_mxfp8_inputs", &Applied::pattern), 0);
  }
}

TEST(PlannerTest, Exl3DenseMxfp8SiblingProductsDeduplicateSharedInput) {
  static constexpr std::array kTrellisOnly = {Encoding::kExl3Trellis};
  static constexpr std::array kTilesOnly = {format::Layout::kExl3Tiles};
  static constexpr std::array kDenseOnly = {format::Layout::kDense};
  static constexpr std::array kF16OrF32 = {Encoding::kF16, Encoding::kF32};
  static constexpr std::array<ex::OperandRule, 3> kLinearRules = {{
      {.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 1, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand, .encodings = kF16OrF32, .layouts = kDenseOnly},
  }};
  static constexpr std::array<ex::OperandRule, 7> kSibling3Rules = {{
      {.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 1, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 2, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 3, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand + 1, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand + 2, .encodings = kF16OrF32, .layouts = kDenseOnly},
  }};
  const auto accepts_mxfp8 = +[](const ex::CapabilityQuery& q) {
    if (q.params.size() < sizeof(ir::ProductParams)) return false;
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    return p.arithmetic == ir::ProductArithmetic::kMxfp8F32;
  };
  auto impls = Everything();
  impls.push_back(
      Fake("exl3.dense.f16",
           ex::Capability{.op = ir::Primitive(Op::kMatMul),
                          .operands = kLinearRules,
                          .device = {.needs = ex::kF16Mma},
                          .shape = {.min_rows = 1, .k_multiple = 128, .n_multiple = 128},
                          .rung = ex::Rung::kOnChipDecode,
                          .priority = 4}));
  impls.push_back(
      Fake("exl3.dense.mxfp8",
           ex::Capability{.op = ir::Primitive(Op::kMatMul),
                          .operands = kLinearRules,
                          .device = {.needs = ex::kHwFp8 | ex::kBlockScaledMma},
                          .shape = {.min_rows = 128, .k_multiple = 128, .n_multiple = 128},
                          .rung = ex::Rung::kOnChipDecode,
                          .priority = 6,
                          .accepts = accepts_mxfp8,
                          .product_arithmetic = +[](const ex::CapabilityQuery&) {
                            return ir::ProductArithmetic::kMxfp8F32;
                          }}));
  impls.push_back(
      Fake("exl3.device.sibling3_linear.mxfp8",
           ex::Capability{.op = ir::Fused(FusedKind::kPreparedProducts),
                          .operands = kSibling3Rules,
                          .device = {.needs = ex::kHwFp8 | ex::kBlockScaledMma},
                          .shape = {.min_rows = 128, .k_multiple = 128, .n_multiple = 128},
                          .rung = ex::Rung::kOnChipDecode,
                          .priority = 6,
                          .accepts = accepts_mxfp8,
                          .product_arithmetic = +[](const ex::CapabilityQuery&) {
                            return ir::ProductArithmetic::kMxfp8F32;
                          }}));
  const ex::Registry registry = Registry(std::move(impls));

  const auto build_siblings = [](std::uint64_t rows, bool shared_input) {
    ir::Builder b;
    const auto make_w = [&](std::uint64_t n, std::uint16_t role) {
      format::TensorFormat wf{.encoding = Encoding::kExl3Trellis,
                              .layout = format::Layout::kExl3Tiles,
                              .shape = ir::ShapeOf({256, n})};
      wf.params.k_bits = 4;
      wf.params.codebook = format::Codebook::kMul1;
      return b.Weight(wf, ir::WeightRef{.component = 1, .role = role});
    };
    const auto x0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
    const auto x1 =
        shared_input ? x0 : b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
    const auto x2 =
        shared_input ? x0 : b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
    const auto y0 = b.MatMul(make_w(256, 0), x0);
    const auto y1 = b.MatMul(make_w(512, 1), x1);
    const auto y2 = b.MatMul(make_w(384, 2), x2);
    b.Output(y0);
    b.Output(y1);
    b.Output(y2);
    return Finish(b);
  };

  const DeviceFacts gb10{.device_class = "sm_121", .arch = 121};
  Policy with_mxfp8;
  with_mxfp8.numerical_candidates.push_back(NumericalChange::kMxfp8ProductInput);

  // Positive: 3 siblings sharing x at m = 128 fuse into one kPreparedProducts step.
  {
    const auto planned =
        Plan(build_siblings(128, /*shared_input=*/true), registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(
        std::ranges::count(planned->applied, "trellis_mxfp8_sibling_products", &Applied::pattern),
        1);
    int sibling_steps = 0;
    for (const auto& step : planned->steps) {
      if (!step.nodes.empty() &&
          planned->graph.node(step.nodes.front()).key == ir::Fused(FusedKind::kPreparedProducts)) {
        EXPECT_EQ(registry.at(step.implementation).name, "exl3.device.sibling3_linear.mxfp8");
        ++sibling_steps;
      }
    }
    EXPECT_EQ(sibling_steps, 1);
  }
  // Negative 1: distinct inputs do not fuse.
  {
    const auto planned =
        Plan(build_siblings(128, /*shared_input=*/false), registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(
        std::ranges::count(planned->applied, "trellis_mxfp8_sibling_products", &Applied::pattern),
        0);
  }
  // Negative 2: m = 64 (< 128) does not fuse.
  {
    const auto planned =
        Plan(build_siblings(64, /*shared_input=*/true), registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(
        std::ranges::count(planned->applied, "trellis_mxfp8_sibling_products", &Applied::pattern),
        0);
  }
  // Negative 3: without D-126 kMxfp8ProductInput, does not fuse.
  {
    const auto planned = Plan(build_siblings(128, /*shared_input=*/true), registry, gb10, Policy{});
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(
        std::ranges::count(planned->applied, "trellis_mxfp8_sibling_products", &Applied::pattern),
        0);
  }
}

TEST(PlannerTest, Exl3DenseMxfp8GluProductFusesPrivateGluAndRequiresMxfp8Seal) {
  static constexpr std::array kTrellisOnly = {Encoding::kExl3Trellis};
  static constexpr std::array kTilesOnly = {format::Layout::kExl3Tiles};
  static constexpr std::array kDenseOnly = {format::Layout::kDense};
  static constexpr std::array kF16OrF32 = {Encoding::kF16, Encoding::kF32};
  static constexpr std::array<ex::OperandRule, 3> kLinearRules = {{
      {.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 1, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand, .encodings = kF16OrF32, .layouts = kDenseOnly},
  }};
  static constexpr std::array<ex::OperandRule, 3> kGluRules = {{
      {.operand = 0, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = 1, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand, .encodings = kF16OrF32, .layouts = kDenseOnly},
  }};
  static constexpr std::array<ex::OperandRule, 4> kGluLinearRules = {{
      {.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 1, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = 2, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand, .encodings = kF16OrF32, .layouts = kDenseOnly},
  }};
  const auto accepts_mxfp8 = +[](const ex::CapabilityQuery& q) {
    if (q.params.size() < sizeof(ir::ProductParams)) return false;
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    return p.arithmetic == ir::ProductArithmetic::kMxfp8F32;
  };
  const auto accepts_default = +[](const ex::CapabilityQuery& q) {
    if (q.params.size() < sizeof(ir::ProductParams)) return false;
    ir::ProductParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    return p.arithmetic == ir::ProductArithmetic::kImplementation;
  };
  const auto accepts_glu_mxfp8 = +[](const ex::CapabilityQuery& q) {
    if (q.op != ir::Fused(FusedKind::kGluMatMul) || q.params.size() < sizeof(ir::GluParams)) {
      return false;
    }
    ir::GluParams p{};
    std::memcpy(&p, q.params.data(), sizeof(p));
    return !p.swapped && p.arithmetic == ir::ProductArithmetic::kImplementation &&
           (p.kind == ir::GluKind::kSwiGluClamp || p.kind == ir::GluKind::kSwiGlu);
  };
  auto impls = Everything();
  impls.push_back(
      Fake("ggml.swiglu_clamp",
           ex::Capability{.op = ir::Primitive(Op::kGlu), .operands = kGluRules, .priority = 1}));
  impls.push_back(
      Fake("exl3.device.linear.reconstruct_fused", ex::Capability{.op = ir::Primitive(Op::kMatMul),
                                                                  .operands = kLinearRules,
                                                                  .rung = ex::Rung::kOnChipDecode,
                                                                  .priority = 2,
                                                                  .accepts = accepts_default}));
  impls.push_back(
      Fake("exl3.device.linear.mxfp8",
           ex::Capability{.op = ir::Primitive(Op::kMatMul),
                          .operands = kLinearRules,
                          .device = {.needs = ex::kHwFp8 | ex::kBlockScaledMma},
                          .shape = {.min_rows = 128, .k_multiple = 128, .n_multiple = 128},
                          .rung = ex::Rung::kOnChipDecode,
                          .priority = 6,
                          .accepts = accepts_mxfp8,
                          .product_arithmetic = +[](const ex::CapabilityQuery&) {
                            return ir::ProductArithmetic::kMxfp8F32;
                          }}));
  impls.push_back(
      Fake("exl3.device.glu_linear.mxfp8",
           ex::Capability{.op = ir::Fused(FusedKind::kGluMatMul),
                          .operands = kGluLinearRules,
                          .device = {.needs = ex::kHwFp8 | ex::kBlockScaledMma},
                          .shape = {.min_rows = 128, .k_multiple = 128, .n_multiple = 128},
                          .rung = ex::Rung::kOnChipDecode,
                          .priority = 6,
                          .accepts = accepts_glu_mxfp8,
                          .product_arithmetic = +[](const ex::CapabilityQuery&) {
                            return ir::ProductArithmetic::kMxfp8F32;
                          }}));
  const ex::Registry registry = Registry(std::move(impls));

  const auto build_glu_down = [](std::uint64_t rows, bool keep_glu) {
    ir::Builder b;
    format::TensorFormat wf{.encoding = Encoding::kExl3Trellis,
                            .layout = format::Layout::kExl3Tiles,
                            .shape = ir::ShapeOf({256, 512})};
    wf.params.k_bits = 4;
    wf.params.codebook = format::Codebook::kMul1;
    const auto w_down = b.Weight(wf, ir::WeightRef{.component = 1, .role = 0});
    const auto gate = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
    const auto up = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
    const auto glu = b.Glu(gate, up, {.kind = ir::GluKind::kSwiGluClamp, .limit = 7.0F});
    const auto y = b.MatMul(w_down, glu);
    if (keep_glu) b.Output(glu);
    b.Output(y);
    return Finish(b);
  };

  const DeviceFacts gb10{.device_class = "sm_121", .arch = 121};
  Policy with_mxfp8;
  with_mxfp8.numerical_candidates.push_back(NumericalChange::kMxfp8ProductInput);

  // Positive: private SwiGluClamp -> EXL3 MXFP8 MatMul at m = 128 fuses into kGluMatMul.
  {
    const auto planned = Plan(build_glu_down(128, /*keep_glu=*/false), registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(std::ranges::count(planned->applied, "trellis_mxfp8_glu_product", &Applied::pattern),
              1);
    int glu_mm_steps = 0;
    for (const auto& step : planned->steps) {
      if (!step.nodes.empty() &&
          planned->graph.node(step.nodes.front()).key == ir::Fused(FusedKind::kGluMatMul)) {
        EXPECT_EQ(registry.at(step.implementation).name, "exl3.device.glu_linear.mxfp8");
        ++glu_mm_steps;
      }
    }
    EXPECT_EQ(glu_mm_steps, 1);
  }
  // Negative 1: escaping GLU output does not fuse.
  {
    const auto planned = Plan(build_glu_down(128, /*keep_glu=*/true), registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(std::ranges::count(planned->applied, "trellis_mxfp8_glu_product", &Applied::pattern),
              0);
  }
  // Negative 2: m = 64 (< 128) does not fuse.
  {
    const auto planned = Plan(build_glu_down(64, /*keep_glu=*/false), registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(std::ranges::count(planned->applied, "trellis_mxfp8_glu_product", &Applied::pattern),
              0);
  }
  // Negative 3: without D-126 kMxfp8ProductInput, neither glu_product nor
  // trellis_mxfp8_glu_product may hijack the EXL3 MatMul.
  {
    const auto planned = Plan(build_glu_down(128, /*keep_glu=*/false), registry, gb10, Policy{});
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(std::ranges::count(planned->applied, "trellis_mxfp8_glu_product", &Applied::pattern),
              0);
    EXPECT_EQ(std::ranges::count(planned->applied, "glu_product", &Applied::pattern), 0);
  }
}

TEST(PlannerTest, Exl3RoutedExpertsFp8PrefillRequiresAllThreeLinearsAndHwFp8) {
  static constexpr std::array kTrellisOnly = {Encoding::kExl3Trellis};
  static constexpr std::array kTilesOnly = {format::Layout::kExl3Tiles};
  static constexpr std::array kDenseOnly = {format::Layout::kDense};
  static constexpr std::array kF16OrF32 = {Encoding::kF16, Encoding::kF32};
  static constexpr std::array kI32Only = {Encoding::kI32};
  static constexpr std::array kF32Only = {Encoding::kF32};
  static constexpr std::array<ex::OperandRule, 7> kRoutedRules = {{
      {.operand = 0, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 1, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 2, .encodings = kTrellisOnly, .layouts = kTilesOnly},
      {.operand = 3, .encodings = kF16OrF32, .layouts = kDenseOnly},
      {.operand = 4, .encodings = kI32Only, .layouts = kDenseOnly},
      {.operand = 5, .encodings = kF32Only, .layouts = kDenseOnly},
      {.operand = ex::kOutputOperand, .encodings = kF32Only, .layouts = kDenseOnly},
  }};
  auto impls = Everything();
  impls.push_back(
      Fake("exl3.moe.fused",
           ex::Capability{
               .op = ir::Fused(FusedKind::kRoutedExperts),
               .operands = kRoutedRules,
               .device = {.needs = ex::kF16Mma},
               .shape = {.min_rows = 9, .max_rows = 65536, .k_multiple = 1, .n_multiple = 128},
               .rung = ex::Rung::kOnChipDecode,
               .priority = 3,
               .accepts =
                   +[](const ex::CapabilityQuery& q) {
                     if (q.params.size() < sizeof(ir::MoeExpertsParams)) return false;
                     ir::MoeExpertsParams p{};
                     std::memcpy(&p, q.params.data(), sizeof(p));
                     if (p.glu.arithmetic == ir::ProductArithmetic::kMxfp8F32) {
                       return (q.features & ex::kHwFp8) != 0U && q.rows >= 128U;
                     }
                     return p.glu.arithmetic == ir::ProductArithmetic::kImplementation;
                   },
               .product_arithmetic =
                   +[](const ex::CapabilityQuery& q) {
                     if (q.params.size() >= sizeof(ir::MoeExpertsParams)) {
                       ir::MoeExpertsParams p{};
                       std::memcpy(&p, q.params.data(), sizeof(p));
                       if (p.glu.arithmetic == ir::ProductArithmetic::kMxfp8F32) {
                         return ir::ProductArithmetic::kMxfp8F32;
                       }
                     }
                     return ir::ProductArithmetic::kImplementation;
                   }}));
  // Fallback for unfused MatMulId (including kMxfp8F32 when partial fusion is refused).
  impls.push_back(Fake("exl3.moe.matmul_id.fallback",
                       ex::Capability{.op = ir::Primitive(Op::kMatMulId),
                                      .device = {.needs = ex::kF16Mma},
                                      .priority = 1,
                                      .product_arithmetic = +[](const ex::CapabilityQuery& q) {
                                        if (q.params.size() >= sizeof(ir::ProductParams)) {
                                          ir::ProductParams p{};
                                          std::memcpy(&p, q.params.data(), sizeof(p));
                                          return p.arithmetic;
                                        }
                                        return ir::ProductArithmetic::kImplementation;
                                      }}));
  const ex::Registry registry = Registry(std::move(impls));

  const auto build_moe = [](std::uint64_t rows, ir::ProductArithmetic g_arith,
                            ir::ProductArithmetic u_arith, ir::ProductArithmetic d_arith) {
    ir::Builder b;
    constexpr std::uint64_t kW = 128;
    constexpr std::uint64_t kF = 128;
    constexpr std::uint64_t kE = 4;
    constexpr std::uint64_t kU = 2;
    format::TensorFormat gu_fmt{.encoding = Encoding::kExl3Trellis,
                                .layout = format::Layout::kExl3Tiles,
                                .shape = ir::ShapeOf({kW, kF, kE})};
    gu_fmt.params.k_bits = 4;
    gu_fmt.params.codebook = format::Codebook::kMul1;
    format::TensorFormat d_fmt = gu_fmt;
    d_fmt.shape = ir::ShapeOf({kF, kW, kE});
    const auto wg =
        b.Weight(gu_fmt, ir::WeightRef{.component = 2, .role = 0, .expert_array = true});
    const auto wu =
        b.Weight(gu_fmt, ir::WeightRef{.component = 2, .role = 1, .expert_array = true});
    const auto wd = b.Weight(d_fmt, ir::WeightRef{.component = 2, .role = 2, .expert_array = true});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, rows})));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kU, rows})));
    const auto rw = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kU, rows})));
    const auto x3 = b.Reshape(x, ir::ShapeOf({kW, 1, rows}));
    const auto emit_id = [&](ir::TensorId w, ir::TensorId in, ir::ProductArithmetic arith) {
      ir::ProductParams p{};
      p.arithmetic = arith;
      return b.MatMulId(w, in, ids, p);
    };
    const auto g = emit_id(wg, x3, g_arith);
    const auto u = emit_id(wu, x3, u_arith);
    const auto act = b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGlu});
    const auto d = emit_id(wd, act, d_arith);
    const auto y = b.ExpertReduce(d, rw, ids, {});
    b.Output(y);
    return Finish(b);
  };
  const auto fused_arithmetic = [](const StepPlan& plan) -> std::optional<ir::ProductArithmetic> {
    for (const auto& node : plan.graph.nodes()) {
      if (node.key == ir::Fused(FusedKind::kRoutedExperts)) {
        return node.Params<ir::MoeExpertsParams>().glu.arithmetic;
      }
    }
    return std::nullopt;
  };

  const DeviceFacts gb10{.device_class = "sm_121", .arch = 121};
  const DeviceFacts sm86{.device_class = "sm_86", .arch = 86};
  Policy with_mxfp8;
  with_mxfp8.numerical_candidates.push_back(NumericalChange::kMxfp8ProductInput);

  // 1. All 3 selected linears carry kMxfp8F32 on GB10 (kHwFp8) at rows >= 128 -> fused kMxfp8F32.
  {
    const auto planned =
        Plan(build_moe(128, ir::ProductArithmetic::kMxfp8F32, ir::ProductArithmetic::kMxfp8F32,
                       ir::ProductArithmetic::kMxfp8F32),
             registry, gb10, Policy{});
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(fused_arithmetic(*planned), ir::ProductArithmetic::kMxfp8F32);
  }
  // 2. Partial kMxfp8F32 (down lacks kMxfp8F32) -> does NOT fuse to kRoutedExperts kMxfp8F32.
  {
    const auto planned =
        Plan(build_moe(128, ir::ProductArithmetic::kMxfp8F32, ir::ProductArithmetic::kMxfp8F32,
                       ir::ProductArithmetic::kImplementation),
             registry, gb10, Policy{});
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(fused_arithmetic(*planned), std::nullopt);
  }
  // 3. Component-style IR (kImplementation) + candidate_numerics on GB10 at rows = 128 ->
  // kMxfp8F32.
  {
    const auto planned = Plan(
        build_moe(128, ir::ProductArithmetic::kImplementation,
                  ir::ProductArithmetic::kImplementation, ir::ProductArithmetic::kImplementation),
        registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(fused_arithmetic(*planned), ir::ProductArithmetic::kMxfp8F32);
  }
  // 4. Component-style IR + candidate_numerics on GB10 at rows = 64 (< 128) -> F16 kImplementation.
  {
    const auto planned = Plan(
        build_moe(64, ir::ProductArithmetic::kImplementation,
                  ir::ProductArithmetic::kImplementation, ir::ProductArithmetic::kImplementation),
        registry, gb10, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(fused_arithmetic(*planned), ir::ProductArithmetic::kImplementation);
  }
  // 5. Component-style IR + candidate_numerics on sm_86 (!kHwFp8) at rows = 128 -> F16
  // kImplementation.
  {
    const auto planned = Plan(
        build_moe(128, ir::ProductArithmetic::kImplementation,
                  ir::ProductArithmetic::kImplementation, ir::ProductArithmetic::kImplementation),
        registry, sm86, with_mxfp8);
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(fused_arithmetic(*planned), ir::ProductArithmetic::kImplementation);
  }
  // 6. Component-style IR without candidate_numerics on GB10 at rows = 128 -> F16 kImplementation.
  {
    const auto planned = Plan(
        build_moe(128, ir::ProductArithmetic::kImplementation,
                  ir::ProductArithmetic::kImplementation, ir::ProductArithmetic::kImplementation),
        registry, gb10, Policy{});
    ASSERT_TRUE(planned) << planned.error().detail;
    EXPECT_EQ(fused_arithmetic(*planned), ir::ProductArithmetic::kImplementation);
  }
}

TEST(PlannerPlacementTest, InPlaceConcatAxis1AliasesInputsIntoOutput) {
  const auto offset_of = [](const Placement& p, ir::TensorId t) -> std::uint64_t {
    const auto it = std::ranges::find_if(p.offsets, [t](const auto& kv) { return kv.first == t; });
    EXPECT_NE(it, p.offsets.end());
    return it == p.offsets.end() ? ~std::uint64_t{0} : it->second;
  };
  const auto range_of = [&](const ir::Graph& g, const Placement& p,
                            ir::TensorId t) -> std::pair<std::uint64_t, std::uint64_t> {
    const std::uint64_t off = offset_of(p, t);
    const auto bytes = RootBytes(g.tensor(t));
    EXPECT_TRUE(bytes.has_value());
    return {off, off + (bytes ? *bytes : 0U)};
  };
  const auto disjoint = [](std::pair<std::uint64_t, std::uint64_t> a,
                           std::pair<std::uint64_t, std::uint64_t> b) {
    return a.second <= b.first || b.second <= a.first;
  };
  const auto make_steps = [](const ir::Graph& g) {
    std::vector<Selected> steps;
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i) {
      if (!LaunchesNothing(g.nodes()[i].key)) steps.push_back({.nodes = {ir::NodeId{i}}});
    }
    return steps;
  };
  const auto f16 = [](std::initializer_list<std::uint64_t> dims) {
    return ir::Dense(Encoding::kF16, ir::ShapeOf(dims));
  };

  // 1. Positive control: 2D contiguous Concat(a, b, axis=1) aliases a -> dst+0, b -> dst+bytes(a),
  // saving bytes(a) + bytes(b) of workspace.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({128, 4}));   // 1024 B
    const auto in_b = b.Input(f16({128, 12}));  // 3072 B
    const auto a = b.Scale(in_a, 2.0F);         // 1024 B
    const auto b_act = b.Scale(in_b, 3.0F);     // 3072 B
    const auto dst = b.Concat(a, b_act, 1);     // 4096 B
    b.Output(dst);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto steps = make_steps(g);

    const auto p = PlaceActivations(g, steps, {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    const std::uint64_t off_dst = offset_of(*p, dst);
    EXPECT_EQ(offset_of(*p, a), off_dst);
    EXPECT_EQ(offset_of(*p, b_act), off_dst + 1024U);
    EXPECT_EQ(p->extent, 1024U + 3072U + 4096U);
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, in_a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, in_b)));

    // Fast-path disjoint placement also preserves the in-place alias.
    const auto fast = PlaceActivations(g, steps, {}, staged, 256, {}, {}, {}, nullptr, 1U << 20);
    ASSERT_TRUE(fast) << fast.error();
    EXPECT_EQ(offset_of(*fast, a), offset_of(*fast, dst));
    EXPECT_EQ(offset_of(*fast, b_act), offset_of(*fast, dst) + 1024U);
    EXPECT_EQ(fast->extent, 1024U + 3072U + 4096U);
  }

  // 2. Chained Concat(Concat(a, b, 1), c, 1) -> transitive zero-copy placement.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({128, 2}));  // 512 B
    const auto in_b = b.Input(f16({128, 4}));  // 1024 B
    const auto in_c = b.Input(f16({128, 6}));  // 1536 B
    const auto a = b.Scale(in_a, 2.0F);
    const auto b_act = b.Scale(in_b, 3.0F);
    const auto c = b.Scale(in_c, 4.0F);
    const auto ab = b.Concat(a, b_act, 1);
    const auto abc = b.Concat(ab, c, 1);
    b.Output(abc);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b, in_c};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    const std::uint64_t off = offset_of(*p, abc);
    EXPECT_EQ(offset_of(*p, ab), off);
    EXPECT_EQ(offset_of(*p, a), off);
    EXPECT_EQ(offset_of(*p, b_act), off + 512U);
    EXPECT_EQ(offset_of(*p, c), off + 512U + 1024U);
  }

  // 3. Refusal: extra reader of `a` prevents aliasing.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({128, 4}));
    const auto in_b = b.Input(f16({128, 12}));
    const auto a = b.Scale(in_a, 2.0F);
    const auto b_act = b.Scale(in_b, 3.0F);
    const auto dst = b.Concat(a, b_act, 1);
    const auto extra = b.Scale(a, 5.0F);
    b.Output(dst);
    b.Output(extra);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, b_act)));
  }

  // 4. Refusal: bytes(a) not a multiple of alignment (128 B < 256 B alignment).
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({64, 1}));  // 128 B
    const auto in_b = b.Input(f16({64, 3}));  // 384 B
    const auto a = b.Scale(in_a, 2.0F);
    const auto b_act = b.Scale(in_b, 3.0F);
    const auto dst = b.Concat(a, b_act, 1);
    b.Output(dst);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, b_act)));
  }

  // 5. Refusal: axis != 1 (axis = 0) or ne[2] > 1.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({128, 4}));
    const auto in_b = b.Input(f16({128, 4}));
    const auto a = b.Scale(in_a, 2.0F);
    const auto b_act = b.Scale(in_b, 3.0F);
    const auto dst = b.Concat(a, b_act, 0);
    b.Output(dst);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, b_act)));
  }
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({128, 4, 2}));
    const auto in_b = b.Input(f16({128, 4, 2}));
    const auto a = b.Scale(in_a, 2.0F);
    const auto b_act = b.Scale(in_b, 3.0F);
    const auto dst = b.Concat(a, b_act, 1);
    b.Output(dst);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, b_act)));
  }

  // 6. Refusal: written(a) exceeds RootBytes(a).
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({128, 4}));
    const auto in_b = b.Input(f16({128, 12}));
    const auto a = b.Scale(in_a, 2.0F);
    const auto b_act = b.Scale(in_b, 3.0F);
    const auto dst = b.Concat(a, b_act, 1);
    b.Output(dst);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const RootBytesOf padded_a = [a](const ir::Graph&, ir::TensorId t) -> std::uint64_t {
      return t == a ? 1280U : 0U;
    };
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256, padded_a);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, b_act)));
  }
}

TEST(PlannerPlacementTest, CompactSinkhornCorridorHonorsSmallerWrittenSize) {
  const auto make_steps = [](const ir::Graph& g) {
    std::vector<Selected> steps;
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i) {
      if (!LaunchesNothing(g.nodes()[i].key)) steps.push_back({.nodes = {ir::NodeId{i}}});
    }
    return steps;
  };
  const auto f32 = [](std::initializer_list<std::uint64_t> dims) {
    return ir::Dense(Encoding::kF32, ir::ShapeOf(dims));
  };

  constexpr std::uint64_t kW = 128;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kT = 4;
  ir::Builder b;
  const auto y = b.Input(f32({kW, kT}));
  const auto x = b.Input(f32({kW, kHc, kT}));
  const auto post_in = b.Input(f32({kHc, kT}));
  const auto comb_in = b.Input(f32({kHc, kHc, kT}));
  const auto fn = b.Input(f32({kW * kHc, (2 + kHc) * kHc}));
  const auto scale = b.Input(f32({3}));
  const auto base = b.Input(f32({(2 + kHc) * kHc}));
  const auto norm = b.Input(f32({kW}));
  const ir::SinkhornPreParams params{
      .streams = kHc, .eps = 1e-6F, .hc_eps = 1e-6F, .iterations = 4};
  const auto outs = b.Emit(ir::Fused(FusedKind::kSinkhornHcPostPre), ir::ToBytes(params),
                           std::array{y, x, post_in, comb_in, fn, scale, base, norm});
  ASSERT_EQ(outs.n, 4U);
  const ir::TensorId h_out = outs[0];   // F32 [128, 4, 4] -> RootBytes = 8192 B
  const ir::TensorId normed = outs[1];  // mapped within h_out
  const ir::TensorId post = outs[2];    // mapped within h_out
  const ir::TensorId comb = outs[3];    // mapped within h_out
  // Normal op with the same logical F32 size (8192 B): smaller written() must NOT shrink it.
  const auto normal = b.Scale(x, 2.0F);
  b.Output(h_out);
  b.Output(normed);
  b.Output(normal);
  const auto g = Finish(b);
  const std::array staged{y, x, post_in, comb_in, fn, scale, base, norm};
  const auto steps = make_steps(g);

  const RootWithin within = [&](const ir::Graph&, ir::TensorId t) -> ir::TensorId {
    return (t == normed || t == post || t == comb) ? h_out : ir::TensorId{};
  };

  // Baseline: uncompacted F32 corridor blob (e.g. 10752 B > 8192 B).
  constexpr std::uint64_t kUncompacted = 10752U;
  constexpr std::uint64_t kCompacted = 6144U;  // BF16 h_out + normed/post/comb < RootBytes(h_out)
  const RootBytesOf uncompacted_written = [&](const ir::Graph&, ir::TensorId t) -> std::uint64_t {
    if (t == h_out) return kUncompacted;
    if (t == normal) return 4096U;  // smaller than RootBytes(normal), must be ignored
    return 0U;
  };
  const RootBytesOf compacted_written = [&](const ir::Graph&, ir::TensorId t) -> std::uint64_t {
    if (t == h_out) return kCompacted;
    if (t == normal) return 4096U;  // smaller than RootBytes(normal), must be ignored
    return 0U;
  };
  const RootBytesOf zero_written = [&](const ir::Graph&, ir::TensorId) -> std::uint64_t {
    return 0U;
  };

  const auto p_uncompacted =
      PlaceActivations(g, steps, {}, staged, 256, uncompacted_written, within);
  ASSERT_TRUE(p_uncompacted) << p_uncompacted.error();
  const auto p_compacted = PlaceActivations(g, steps, {}, staged, 256, compacted_written, within);
  ASSERT_TRUE(p_compacted) << p_compacted.error();
  const auto p_zero = PlaceActivations(g, steps, {}, staged, 256, zero_written, within);
  ASSERT_TRUE(p_zero) << p_zero.error();

  // Compacted blob drops peak extent by (10752 - 6144) = 4608 B vs uncompacted,
  // and by (8192 - 6144) = 2048 B vs RootBytes(h_out) (when written returns 0).
  EXPECT_EQ(p_uncompacted->extent - p_compacted->extent, kUncompacted - kCompacted);
  EXPECT_EQ(p_zero->extent - p_compacted->extent, 8192U - kCompacted);
}

TEST(PlannerPlacementTest, InPlaceConcatAxis1UnwrapsZeroOffsetReshapeViews) {
  const auto offset_of = [](const Placement& p, ir::TensorId t) -> std::uint64_t {
    const auto it = std::ranges::find_if(p.offsets, [t](const auto& kv) { return kv.first == t; });
    EXPECT_NE(it, p.offsets.end());
    return it == p.offsets.end() ? ~std::uint64_t{0} : it->second;
  };
  const auto range_of = [&](const ir::Graph& g, const Placement& p,
                            ir::TensorId t) -> std::pair<std::uint64_t, std::uint64_t> {
    const std::uint64_t off = offset_of(p, t);
    const auto bytes = RootBytes(g.tensor(t));
    EXPECT_TRUE(bytes.has_value());
    return {off, off + (bytes ? *bytes : 0U)};
  };
  const auto disjoint = [](std::pair<std::uint64_t, std::uint64_t> a,
                           std::pair<std::uint64_t, std::uint64_t> b) {
    return a.second <= b.first || b.second <= a.first;
  };
  const auto make_steps = [](const ir::Graph& g) {
    std::vector<Selected> steps;
    for (std::uint32_t i = 0; i < g.nodes().size(); ++i) {
      if (!LaunchesNothing(g.nodes()[i].key)) steps.push_back({.nodes = {ir::NodeId{i}}});
    }
    return steps;
  };
  const auto f16 = [](std::initializer_list<std::uint64_t> dims) {
    return ir::Dense(Encoding::kF16, ir::ShapeOf(dims));
  };

  // 1. Positive control: MLA JoinSegmentOutputs shape
  //    Reshape([512, 64, 2048] -> [32768, 2048]) + Reshape([512, 64, 6144] -> [32768, 6144])
  //    -> Concat(..., axis=1) -> [32768, 8192].
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({512, 64, 2048}));
    const auto in_b = b.Input(f16({512, 64, 6144}));
    const auto ra = b.Scale(in_a, 2.0F);
    const auto rb = b.Scale(in_b, 3.0F);
    const auto a = b.Reshape(ra, ir::ShapeOf({32768, 2048}));
    const auto bv = b.Reshape(rb, ir::ShapeOf({32768, 6144}));
    const auto dst = b.Concat(a, bv, 1);
    b.Output(dst);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    const std::uint64_t bytes_a = 512ULL * 64ULL * 2048ULL * 2ULL;
    const std::uint64_t bytes_b = 512ULL * 64ULL * 6144ULL * 2ULL;
    const std::uint64_t off_dst = offset_of(*p, dst);
    EXPECT_EQ(offset_of(*p, ra), off_dst);
    EXPECT_EQ(offset_of(*p, rb), off_dst + bytes_a);
    EXPECT_EQ(p->extent, bytes_a + bytes_b + (bytes_a + bytes_b));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, in_a)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, in_b)));
  }

  // 2. Negative control: non-zero view_offset prevents aliasing.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({128, 8}));
    const auto in_b = b.Input(f16({128, 4}));
    const auto ra = b.Scale(in_a, 2.0F);
    const auto rb = b.Scale(in_b, 3.0F);
    const auto& rtd = b.tensor(ra);
    const auto a = b.View(ra, ir::ShapeOf({128, 4}), rtd.nb, 4ULL * rtd.nb[1]);
    const auto dst = b.Concat(a, rb, 1);
    b.Output(dst);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, ra)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, rb)));
  }

  // 3. Negative control: zero-offset partial slice (*view_bytes < *root_bytes) prevents aliasing.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({128, 8}));
    const auto in_b = b.Input(f16({128, 4}));
    const auto ra = b.Scale(in_a, 2.0F);
    const auto rb = b.Scale(in_b, 3.0F);
    const auto& rtd = b.tensor(ra);
    const auto a = b.View(ra, ir::ShapeOf({128, 4}), rtd.nb, 0U);
    const auto dst = b.Concat(a, rb, 1);
    b.Output(dst);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, ra)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, rb)));
  }

  // 4. Negative control: second reader on the reshaped view prevents aliasing.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({64, 4, 2}));
    const auto in_b = b.Input(f16({64, 4, 6}));
    const auto ra = b.Scale(in_a, 2.0F);
    const auto rb = b.Scale(in_b, 3.0F);
    const auto a = b.Reshape(ra, ir::ShapeOf({256, 2}));
    const auto bv = b.Reshape(rb, ir::ShapeOf({256, 6}));
    const auto dst = b.Concat(a, bv, 1);
    const auto extra = b.Scale(a, 5.0F);
    b.Output(dst);
    b.Output(extra);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, ra)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, rb)));
  }

  // 5. Negative control: second reader on the underlying root prevents aliasing.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({64, 4, 2}));
    const auto in_b = b.Input(f16({64, 4, 6}));
    const auto ra = b.Scale(in_a, 2.0F);
    const auto rb = b.Scale(in_b, 3.0F);
    const auto a = b.Reshape(ra, ir::ShapeOf({256, 2}));
    const auto bv = b.Reshape(rb, ir::ShapeOf({256, 6}));
    const auto dst = b.Concat(a, bv, 1);
    const auto extra = b.Scale(ra, 5.0F);
    b.Output(dst);
    b.Output(extra);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, ra)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, rb)));
  }

  // 6. Negative control: escaping view prevents aliasing.
  {
    ir::Builder b;
    const auto in_a = b.Input(f16({64, 4, 2}));
    const auto in_b = b.Input(f16({64, 4, 6}));
    const auto ra = b.Scale(in_a, 2.0F);
    const auto rb = b.Scale(in_b, 3.0F);
    const auto a = b.Reshape(ra, ir::ShapeOf({256, 2}));
    const auto bv = b.Reshape(rb, ir::ShapeOf({256, 6}));
    const auto dst = b.Concat(a, bv, 1);
    b.Output(dst);
    b.Output(a);
    const auto g = Finish(b);
    const std::array staged{in_a, in_b};
    const auto p = PlaceActivations(g, make_steps(g), {}, staged, 256);
    ASSERT_TRUE(p) << p.error();
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, ra)));
    EXPECT_TRUE(disjoint(range_of(g, *p, dst), range_of(g, *p, rb)));
  }
}

TEST(PlannerPatternTest, F16TrellisGluRunsBeforeTrellisSiblingProducts) {
  std::vector<execution::Implementation> impls{
      Fake("t.mm", Any(ir::Primitive(Op::kMatMul))),
      Fake("t.glu", Any(ir::Primitive(Op::kGlu))),
      Fake("t.cvt", Any(ir::Primitive(Op::kConvert))),
      Fake("t.trellis_sibling", Any(ir::Fused(FusedKind::kPreparedProducts))),
  };
  const auto r = Registry(std::move(impls));

  ir::Builder b;
  format::TensorFormat w_fmt{.encoding = Encoding::kExl3Trellis,
                             .layout = format::Layout::kExl3Tiles,
                             .shape = ir::ShapeOf({128, 256})};
  w_fmt.params.k_bits = 4;
  w_fmt.params.codebook = format::Codebook::kMul1;
  const TensorId wg = b.Weight(w_fmt, W(0));
  const TensorId wu = b.Weight(w_fmt, W(1));
  const TensorId x = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({128, 1})));
  const TensorId g = b.MatMul(wg, x);
  const TensorId u = b.MatMul(wu, x);
  const TensorId glu = b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGlu});
  b.Output(b.Convert(glu, Encoding::kF16));
  Policy candidate;
  candidate.numerical_candidates = {NumericalChange::kF16ProductResult};
  // Isolate round-3 f16_trellis_glu vs round-4 trellis_sibling_products from round-1
  // trellis_products / paired_glu_products pairing.
  candidate.disabled = {"paired_glu_products", "trellis_products"};
  const StepPlan p = PlanOf(Finish(b), r, candidate);
  EXPECT_EQ(std::ranges::count(Patterns(p), "glu_f16_out"), 1);
  EXPECT_EQ(std::ranges::count(Patterns(p), "f16_trellis_glu"), 1);
  EXPECT_EQ(std::ranges::count(Patterns(p), "trellis_sibling_products"), 1);

  int fused_siblings = 0;
  for (const ir::Node& n : p.graph.nodes()) {
    if (n.key == ir::Fused(FusedKind::kPreparedProducts)) {
      ++fused_siblings;
      ASSERT_EQ(n.nout, 2U);
      EXPECT_EQ(p.graph.tensor(n.out[0]).format.encoding, Encoding::kF16);
      EXPECT_EQ(p.graph.tensor(n.out[1]).format.encoding, Encoding::kF16);
    }
    EXPECT_NE(n.key, ir::Primitive(Op::kMatMul));
  }
  EXPECT_EQ(fused_siblings, 1);
}

TEST(PlannerTest, RoutedExpertsFusesSingleConsumerAddInPlaceAndGuardsAliasing) {
  constexpr std::uint64_t kW = 128;
  constexpr std::uint64_t kF = 128;
  constexpr std::uint64_t kE = 4;
  constexpr std::uint64_t kU = 2;
  constexpr std::uint64_t kT = 64;

  const auto make_registry = [](bool accept_y_init) {
    ex::Capability routed_cap = Any(ir::Fused(FusedKind::kRoutedExperts));
    routed_cap.accepts =
        accept_y_init ? [](const ex::CapabilityQuery&) { return true; }
                      : [](const ex::CapabilityQuery& q) {
                          return std::ranges::none_of(q.operands, [](const ex::OperandFormat& o) {
                            return o.operand == 10U;
                          });
                        };
    return Registry({Fake("test.routed", routed_cap),
                     Fake("test.mm", Any(ir::Primitive(Op::kMatMul))),
                     Fake("test.add", Any(ir::Primitive(Op::kAdd)))});
  };

  const auto build_graph = [&](bool multi_consumer_shexp, bool escape_shexp) {
    ir::Builder b;
    const auto w_fmt = ir::Dense(Encoding::kF16, ir::ShapeOf({kW, kF, kE}));
    const auto d_fmt = ir::Dense(Encoding::kF16, ir::ShapeOf({kF, kW, kE}));
    const auto s_fmt = ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kW}));
    const auto wg = b.Weight(w_fmt, ir::WeightRef{.component = 0, .role = 0});
    const auto wu = b.Weight(w_fmt, ir::WeightRef{.component = 0, .role = 1});
    const auto wd = b.Weight(d_fmt, ir::WeightRef{.component = 0, .role = 2});
    const auto ws = b.Weight(s_fmt, ir::WeightRef{.component = 0, .role = 3});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kT})));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kU, kT})));
    const auto rw = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kU, kT})));
    const auto x3 = b.Reshape(x, ir::ShapeOf({kW, 1, kT}));
    const auto g = b.MatMulId(wg, x3, ids);
    const auto u = b.MatMulId(wu, x3, ids);
    const auto act = b.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGlu});
    const auto d = b.MatMulId(wd, act, ids);
    const auto routed = b.ExpertReduce(d, rw, ids, {});
    const auto shexp = b.MatMul(ws, x);
    const auto sum = b.Add(routed, shexp);
    if (multi_consumer_shexp) {
      b.Output(b.Add(sum, shexp));
    } else {
      b.Output(sum);
    }
    if (escape_shexp) b.Output(shexp);
    return Finish(b);
  };

  // 1. Single-consumer, non-escaping shexp + implementation accepts source 10:
  //    Add(routed, shexp) fuses into 11-source kRoutedExperts aliased onto shexp.
  {
    const auto reg = make_registry(true);
    const StepPlan p = PlanOf(build_graph(false, false), reg);
    int routed_nodes = 0;
    int add_nodes = 0;
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kRoutedExperts)) {
        ++routed_nodes;
        ASSERT_EQ(n.nsrc, 11U);
        ASSERT_TRUE(n.src[10].valid());
        const auto& out_desc = p.graph.tensor(n.out[0]);
        EXPECT_TRUE(out_desc.is_view());
        EXPECT_EQ(out_desc.view_of, p.graph.root(n.src[10]));
        EXPECT_EQ(out_desc.view_offset, 0U);
      } else if (n.key == ir::Primitive(Op::kAdd)) {
        ++add_nodes;
      }
    }
    EXPECT_EQ(routed_nodes, 1);
    EXPECT_EQ(add_nodes, 0);
  }

  // 2. Multi-consumer shexp: does NOT overwrite shexp in place; falls back to 6-source + Add.
  {
    const auto reg = make_registry(true);
    const StepPlan p = PlanOf(build_graph(true, false), reg);
    int routed_nodes = 0;
    int add_nodes = 0;
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kRoutedExperts)) {
        ++routed_nodes;
        EXPECT_EQ(n.nsrc, 6U);
        EXPECT_FALSE(p.graph.tensor(n.out[0]).is_view());
      } else if (n.key == ir::Primitive(Op::kAdd)) {
        ++add_nodes;
      }
    }
    EXPECT_EQ(routed_nodes, 1);
    EXPECT_EQ(add_nodes, 2);
  }

  // 3. Escaping shexp (graph output): does NOT overwrite shexp in place.
  {
    const auto reg = make_registry(true);
    const StepPlan p = PlanOf(build_graph(false, true), reg);
    int routed_nodes = 0;
    int add_nodes = 0;
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kRoutedExperts)) {
        ++routed_nodes;
        EXPECT_EQ(n.nsrc, 6U);
        EXPECT_FALSE(p.graph.tensor(n.out[0]).is_view());
      } else if (n.key == ir::Primitive(Op::kAdd)) {
        ++add_nodes;
      }
    }
    EXPECT_EQ(routed_nodes, 1);
    EXPECT_EQ(add_nodes, 1);
  }

  // 4. Implementation rejects source 10 (decode coop): falls back cleanly to 6-source + Add.
  {
    const auto reg = make_registry(false);
    const StepPlan p = PlanOf(build_graph(false, false), reg);
    int routed_nodes = 0;
    int add_nodes = 0;
    for (const ir::Node& n : p.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kRoutedExperts)) {
        ++routed_nodes;
        EXPECT_EQ(n.nsrc, 6U);
        EXPECT_FALSE(p.graph.tensor(n.out[0]).is_view());
      } else if (n.key == ir::Primitive(Op::kAdd)) {
        ++add_nodes;
      }
    }
    EXPECT_EQ(routed_nodes, 1);
    EXPECT_EQ(add_nodes, 1);
  }
}

TEST(PlannerPatternCoverageTest, Bf16SiblingProductsMixesAccumulateAndRespectsWritesAndConsumers) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.bf16_mm", Any(ir::Primitive(Op::kMatMul))));
  implementations.push_back(Fake("t.bf16_sib", Any(ir::Fused(FusedKind::kBf16SiblingProducts))));
  implementations.push_back(Fake("t.store", Any(ir::Primitive(Op::kCacheStore))));
  const auto registry = Registry(std::move(implementations));

  // 1. Mixed Accumulate::kDefault and Accumulate::kF32 fuse into one kBf16SiblingProducts
  //    whose ProductParams::accumulate is promoted to kF32.
  {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2304, 2})));
    const auto w0 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 16})), W(0));
    const auto w1 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 768})), W(1));
    const auto w2 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 2304})), W(2));
    b.Output(b.MatMul(w0, x, {.accumulate = ir::Accumulate::kDefault}));
    b.Output(b.MatMul(w1, x, {.accumulate = ir::Accumulate::kF32}));
    b.Output(b.MatMul(w2, x, {.accumulate = ir::Accumulate::kDefault}));
    auto g = Finish(b);
    CheckRegisteredRewrite("bf16_sibling_products", g, registry, true);
    const auto planned = PlanOf(std::move(g), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "bf16_sibling_products", &Applied::pattern), 1);
    std::size_t fused_count = 0;
    for (const auto& n : planned.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kBf16SiblingProducts)) {
        EXPECT_EQ(n.nout, 3U);
        EXPECT_EQ(n.Params<ir::ProductParams>().accumulate, ir::Accumulate::kF32);
        ++fused_count;
      }
    }
    EXPECT_EQ(fused_count, 1U);
  }

  // 2. Intervening consumer of sibling 0 splits the group cleanly while still promoting kF32.
  {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2304, 2})));
    const auto w0 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 512})), W(0));
    const auto w1 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 512})), W(1));
    const auto w2 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 512})), W(2));
    const auto y0 = b.MatMul(w0, x, {.accumulate = ir::Accumulate::kDefault});
    const auto y1 = b.MatMul(w1, x, {.accumulate = ir::Accumulate::kF32});
    const auto s0 = b.Scale(y0, 0.5F);
    const auto y2 = b.MatMul(w2, x, {.accumulate = ir::Accumulate::kDefault});
    b.Output(s0);
    b.Output(y1);
    b.Output(y2);
    const auto planned = PlanOf(Finish(b), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "bf16_sibling_products", &Applied::pattern), 1);
    std::size_t sib_nodes = 0;
    std::size_t mm_nodes = 0;
    for (const auto& n : planned.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kBf16SiblingProducts)) {
        EXPECT_EQ(n.nout, 2U);
        EXPECT_EQ(n.Params<ir::ProductParams>().accumulate, ir::Accumulate::kF32);
        ++sib_nodes;
      } else if (n.key == ir::Primitive(Op::kMatMul)) {
        ++mm_nodes;
      }
    }
    EXPECT_EQ(sib_nodes, 1U);
    EXPECT_EQ(mm_nodes, 1U);
  }

  // 3. Intervening CacheStore write to x's state root blocks fusing across the write,
  //    while siblings after the write still fuse cleanly.
  {
    ir::Builder b;
    const auto state = b.State(F32({2304, 2}), ir::StateRef{.tensor = 0});
    const auto x = b.Reshape(state, ir::ShapeOf({2304, 2}));
    const auto upd = b.Input(F32({2304, 1}));
    const auto idx = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
    const auto w0 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 256})), W(0));
    const auto w1 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 256})), W(1));
    const auto w2 = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 256})), W(2));
    const auto y0 = b.MatMul(w0, x, {.accumulate = ir::Accumulate::kDefault});
    b.CacheStore(state, upd, idx);
    const auto y1 = b.MatMul(w1, x, {.accumulate = ir::Accumulate::kDefault});
    const auto y2 = b.MatMul(w2, x, {.accumulate = ir::Accumulate::kF32});
    b.Output(y0);
    b.Output(y1);
    b.Output(y2);
    const auto planned = PlanOf(Finish(b), registry);
    ASSERT_EQ(std::ranges::count(planned.applied, "bf16_sibling_products", &Applied::pattern), 1);
    std::size_t sib_nodes = 0;
    std::size_t mm_nodes = 0;
    for (const auto& n : planned.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kBf16SiblingProducts)) {
        EXPECT_EQ(n.nout, 2U);
        EXPECT_EQ(n.Params<ir::ProductParams>().accumulate, ir::Accumulate::kF32);
        ++sib_nodes;
      } else if (n.key == ir::Primitive(Op::kMatMul)) {
        ++mm_nodes;
      }
    }
    EXPECT_EQ(sib_nodes, 1U);
    EXPECT_EQ(mm_nodes, 1U);
  }
}

TEST(PlannerPatternTest, GdnConvFusesGroupedHouseholderGdpAndRefusesInvalidHeadMultiples) {
  auto implementations = Everything();
  implementations.push_back(Fake("t.gdn_conv", Any(ir::Fused(FusedKind::kGdnConv))));
  implementations.push_back(Fake("t.gdn_history", Any(ir::Fused(FusedKind::kGdnHistory))));
  implementations.push_back(Fake("t.gdp_rec", Any(ir::Fused(FusedKind::kGdpRecurrenceF32))));
  const auto registry = Registry(std::move(implementations));
  const Policy policy{};
  const SelectionView selection(registry, kDevice, policy, false, false);

  auto make_gdp_conv = [](std::uint64_t hk0, std::uint64_t hk1, bool with_recurrence,
                          bool swap_qk_cat, bool mismatch_eps) {
    constexpr std::uint64_t kHead = 4;
    constexpr std::uint64_t kVHeads = 6;
    constexpr std::uint64_t kVDim = 4;
    constexpr std::uint64_t kVCh = kVHeads * 3 * kVDim;
    constexpr std::uint64_t kN = 2;
    constexpr std::uint64_t kTaps = 3;
    const std::uint64_t ch = ((hk0 + hk1) * kHead) + kVCh;

    ir::Builder b;
    const TensorId state = b.State(F32({kTaps * ch, 1}), ir::StateRef{.tensor = 0});
    const TensorId rows = b.Input(F32({ch, kN, 1}));
    const TensorId weights = b.Weight(F32({kTaps + 1, ch}), W(0));
    const TensorId input =
        b.Concat(b.Reshape(state, ir::ShapeOf({kTaps, ch, 1})), b.Cont(b.Transpose(rows)), 0);
    const TensorId tail =
        b.View(input, ir::ShapeOf({kTaps, ch, 1}),
               {4, (kTaps + kN) * 4, (kTaps + kN) * ch * 4, (kTaps + kN) * ch * 4}, kN * 4);
    const TensorId ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
    b.CacheStore(state, b.Reshape(b.Cont(tail), ir::ShapeOf({kTaps * ch, 1})), ids);

    const TensorId convolution = b.SsmConv(input, weights);
    const TensorId conv = b.Unary(convolution, ir::UnaryFn::kSilu);
    const TensorId q_view =
        b.View(conv, ir::ShapeOf({kHead, hk0, kN, 1}), {4, kHead * 4, ch * 4, ch * kN * 4}, 0);
    const TensorId k_view = b.View(conv, ir::ShapeOf({kHead, hk1, kN, 1}),
                                   {4, kHead * 4, ch * 4, ch * kN * 4}, kHead * hk0 * 4);
    const TensorId q_norm = b.Scale(b.RmsNorm(b.Cont(q_view), 1e-6F), 0.5F);
    const TensorId k_norm = b.Scale(b.RmsNorm(b.Cont(k_view), mismatch_eps ? 1e-3F : 1e-6F), 0.5F);
    const TensorId q_rows = b.Reshape(q_norm, ir::ShapeOf({kHead * hk0, kN}));
    const TensorId k_rows = b.Reshape(k_norm, ir::ShapeOf({kHead * hk1, kN}));
    const TensorId both = swap_qk_cat ? b.Concat(k_rows, q_rows, 0) : b.Concat(q_rows, k_rows, 0);
    const TensorId v_rows =
        b.Cont(b.View(conv, ir::ShapeOf({kVCh, kN}), {4, ch * 4, ch * kN * 4, ch * kN * 4},
                      (hk0 + hk1) * kHead * 4));
    const TensorId packed_conv = b.Concat(both, v_rows, 0);
    if (with_recurrence) {
      const TensorId rec_state =
          b.State(F32({kHead, kVDim, kVHeads, 1}), ir::StateRef{.tensor = 1});
      const TensorId gate = b.Input(F32({1, kVHeads, kN, 1}));
      const TensorId beta = b.Input(F32({1, kVHeads * 3, kN, 1}));
      const TensorId rec =
          b.Fused(FusedKind::kGdpRecurrenceF32, std::array{packed_conv, gate, beta, rec_state},
                  ir::GdpRecurrenceParams{.k_heads = static_cast<std::uint32_t>(hk0),
                                          .v_heads = static_cast<std::uint32_t>(kVHeads),
                                          .k_head_dim = static_cast<std::uint32_t>(kHead),
                                          .v_head_dim = static_cast<std::uint32_t>(kVDim),
                                          .householder = 3,
                                          .grouped = 1})[0];
      b.Output(rec);
    } else {
      b.Output(packed_conv);
    }
    return std::pair{Finish(b), convolution};
  };

  // Positive: grouped Householder GDP (hk0=2, hk1=6, hk1 % hk0 == 0) feeding kGdpRecurrenceF32.
  {
    auto [g, conv_tid] = make_gdp_conv(2, 6, true, false, false);
    const MatchContext c(g, selection, nullptr);
    EXPECT_TRUE(fusions::GdnConvMatch(c, g.producer(conv_tid)).has_value());
    CheckRegisteredRewrite("gdn_conv", g, registry, true);
    const auto planned = PlanOf(std::move(g), registry);
    EXPECT_EQ(std::ranges::count(planned.applied, "gdn_conv", &Applied::pattern), 1);
    bool saw_gdn_conv = false;
    for (const auto& n : planned.graph.nodes()) {
      if (n.key == ir::Fused(FusedKind::kGdnConv)) {
        saw_gdn_conv = true;
        EXPECT_EQ(n.Params<ir::GdnConvParams>().qk_channels, (2U + 6U) * 4U);
        EXPECT_EQ(n.Params<ir::GdnConvParams>().head, 4U);
      }
    }
    EXPECT_TRUE(saw_gdn_conv);
  }

  // Negative 1: hk1 % hk0 != 0 (hk0=2, hk1=5) is refused.
  {
    const auto [g, conv_tid] = make_gdp_conv(2, 5, false, false, false);
    const MatchContext c(g, selection, nullptr);
    EXPECT_FALSE(fusions::GdnConvMatch(c, g.producer(conv_tid)).has_value());
  }

  // Negative 2: swapped Concat(k_rows, q_rows) order is refused.
  {
    const auto [g, conv_tid] = make_gdp_conv(2, 6, false, true, false);
    const MatchContext c(g, selection, nullptr);
    EXPECT_FALSE(fusions::GdnConvMatch(c, g.producer(conv_tid)).has_value());
  }

  // Negative 3: mismatched RmsNorm eps between q and k slices is refused.
  {
    const auto [g, conv_tid] = make_gdp_conv(2, 6, false, false, true);
    const MatchContext c(g, selection, nullptr);
    EXPECT_FALSE(fusions::GdnConvMatch(c, g.producer(conv_tid)).has_value());
  }
}

}  // namespace
}  // namespace llmp::planner
