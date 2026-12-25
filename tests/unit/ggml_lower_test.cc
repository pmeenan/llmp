// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The GGML lowering (kernels/ggml/lower.h) of the Gemma 2 and Gemma 3
// components' steps, structurally, on the CPU (every profile builds the
// planner and the lowering). For every shape the engine measures at setup
// at the serving defaults (Gemma 2 at 8,192 with two owners; Gemma 3 at
// 4,096 with two and 8,448 with one), and Gemma 3's joined decode of 2 to
// 12 owners with every count of long owners, with device masks and with
// host masks, the step planned under the architecture mapping's policy
// lowers: the lowered graph's leaves each bind a weight resource, a
// layer's, owner's and tensor's cache or a step input; the plan's steps
// cover its nodes; its owners' outputs and staged inputs are the shape's;
// and the policy's patterns (the owner-root attention among them) apply.
// (These graphs were once compared node for node with the M3 graph
// builders, retired with their runners after the migration's gate.) The
// planner selects over the GGML module's own capabilities
// (capabilities.h), on a model of the GB10's product routing that is
// upstream's (MmvqRouted).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <print>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "components/state_encoding.h"
#include "components/step.h"
#include "engine/support.h"
#include "execution/registry.h"
#include "families/gemma.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/lower.h"
#include "kernels/common/selected_operation.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/measured_ranks.h"
#include "kernels/ggml/mxfp8_cutlass.h"
#include "kernels/ggml/norm_fused.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/sinkhorn_corridor.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "model/state_contract.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "planner/step_shape.h"
#include "spec/mapping.h"
#include "spec/mappings/gemma2.h"
#include "spec/mappings/gemma3.h"
#include "spec_fixtures.h"
#include "state_layouts.h"

namespace {

namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace md = llmp::model;
namespace fam = llmp::test_support::families;
namespace ex = llmp::execution;
namespace pl = llmp::planner;
namespace co = llmp::components;
namespace ir = llmp::ir;

constexpr std::uint64_t kExtent = 2ULL << 20U;
constexpr std::uint32_t kGb10 = 121;

// The GGML module's capabilities as a registry (placeholder identities: a
// CPU build has no kernels to bind).
ex::Registry PlanningRegistry(bool hc_post = true, bool grouped = true,
                              std::string_view missing = {}) {
  std::vector<ex::Implementation> v;
  for (auto d : kg::PlanningImplementations()) {
    if (!hc_post && d.name == kg::kHcPostName) continue;
    if (!grouped && d.name == "llmp.vecq.grouped") continue;
    if (d.name == missing) continue;
    v.push_back(std::move(d));
  }
  return std::move(ex::Registry::Create(std::move(v)).value());
}

const pl::DeviceFacts& Gb10() {
  static const pl::DeviceFacts facts{.device_class = "sm_121", .arch = kGb10};
  return facts;
}
// The GB10 as its measured rank rows name it (measured_ranks.h).
const pl::DeviceFacts& MeasuredGb10() {
  static const pl::DeviceFacts facts{.device_class = "sm_121",
                                     .arch = kGb10,
                                     .device_model = "NVIDIA GB10",
                                     .multiprocessors = 48};
  return facts;
}
// The module's capabilities with its measured ranks, as a live registry.
ex::Registry RankedRegistry() {
  return std::move(
      ex::Registry::Create(kg::PlanningImplementations(), kg::MeasuredRanks()).value());
}
// measured_ranks.h's bands for the encodings these tests use: GGML's MMVQ
// ahead of llmp.vecq for dense products, and llmp.vecq's fused GLU measured
// slower than its decomposition.
bool MmvqBand(llmp::format::Encoding e, std::uint64_t rows) {
  using llmp::format::Encoding;
  switch (e) {
    case Encoding::kQ6_K:
      return rows >= 2 && rows <= 8;
    case Encoding::kQ8_0:
      return rows >= 5 && rows <= 8;
    default:
      return false;
  }
}
// A GLU of 8,192 outputs or more (an FFN's) has its own, earlier rows.
bool SplitGluBand(llmp::format::Encoding e, std::uint64_t rows, std::uint64_t outputs = 64) {
  using llmp::format::Encoding;
  const bool wide = outputs >= 8192;
  switch (e) {
    case Encoding::kQ6_K:
      return rows >= (wide ? 3U : 4U) && rows <= 8;
    case Encoding::kQ8_0:
      return rows >= 5 && rows <= 8;
    case Encoding::kQ4_K:
      return !wide && rows >= 5 && rows <= 8;
    default:
      return false;
  }
}

// The RTX 3080 Ti's fusion rows (MeasuredFusionRanks): Q4_K and Q6_K keep
// fused VecQMmaKernel across 2..8 rows, while Q8_0 splits at 5..8 rows.
bool Sm86SplitGluBand(llmp::format::Encoding e, std::uint64_t rows) {
  return e == llmp::format::Encoding::kQ8_0 && rows >= 5 && rows <= 8;
}

std::optional<llmp::format::Encoding> EncodingOf(ggml_type type) {
  for (const auto& info : llmp::format::Encodings()) {
    if (info.ggml && info.ggml->type == static_cast<std::uint32_t>(type)) return info.id;
  }
  return std::nullopt;
}

// The device's own choices on the GB10, as both sides take them: upstream's
// product routing (MMVQ where ggml_cuda_should_use_mmvq takes it, MMQ
// otherwise; MulMatVecQGluFusible's one column), no cuBLAS product.
kg::DeviceChoices Device() {
  kg::DeviceChoices d;
  d.mul_mat = [](const ggml_tensor*) -> std::expected<kg::MulMatPath, kg::KernelFailure> {
    return kg::MulMatPath::kCublas;
  };
  d.quant = [](const ggml_tensor* n) -> std::expected<kg::QuantMulMatPath, kg::KernelFailure> {
    const auto e = EncodingOf(n->src[0]->type);
    return e && kg::MmvqRouted(*e, kGb10, static_cast<std::uint64_t>(n->src[1]->ne[1]))
               ? kg::QuantMulMatPath::kVector
               : kg::QuantMulMatPath::kTile;
  };
  d.quant_glu_fusible = [](const ggml_tensor*, const ggml_tensor* up, const ggml_tensor*) {
    const auto e = EncodingOf(up->src[0]->type);
    return up->ne[1] == 1 && e && kg::MmvqRouted(*e, kGb10, 1);
  };
  d.dense_mmvq_shape = [](ggml_type type, std::int64_t columns) {
    const auto e = EncodingOf(type);
    return columns >= 1 && columns <= 8 && e &&
           kg::MmvqRouted(*e, kGb10, static_cast<std::uint64_t>(columns));
  };
  return d;
}

// Each family: its mapping's policy, spec and source, and the cells its
// state holds (the K/V caches' global and ring cells, in closed form).
struct Cells {
  std::uint32_t global_cells = 0, local_cells = 0;
};
Cells CellsOf(std::uint32_t window, std::uint32_t context, std::uint32_t rows) {
  const auto pad = [](std::uint64_t v) {
    return static_cast<std::uint32_t>((v + 255) / 256 * 256);
  };
  return {pad(context), pad(std::min<std::uint64_t>(context, window + rows))};
}

struct Gemma2Family {
  static std::string_view Policy() {
    return llmp::spec::mappings::Gemma2Mapping().policies.front().text;
  }
  static const fam::Gemma2Profile& P() { return fam::Gemma2_2B(); }
  static auto Resources() { return llmp::test_support::gemma2::Resources(); }
  static Cells State(std::uint32_t context, std::uint32_t rows) {
    return CellsOf(P().window, context, rows);
  }
  static llmp::spec::ModelSpec Spec() {
    auto values = fam::Gemma2Values(P());
    return *llmp::spec::Synthesize(llmp::spec::mappings::Gemma2Mapping(),
                                   llmp::test_support::Gemma2Source(), *values);
  }
  static llmp::spec::Source Source() { return llmp::test_support::Gemma2Source(); }
  static std::vector<std::pair<std::uint32_t, std::uint32_t>> Contexts() { return {{8192, 2}}; }
  static std::vector<std::pair<std::uint32_t, std::uint32_t>> Cohorts() { return {}; }
};

struct Gemma3Family {
  static std::string_view Policy() {
    return llmp::spec::mappings::Gemma3Mapping().policies.front().text;
  }
  static const fam::Gemma3Profile& P() { return fam::Gemma3_4BQat(); }
  static auto Resources() { return llmp::test_support::gemma3::Resources(); }
  static Cells State(std::uint32_t context, std::uint32_t rows) {
    return CellsOf(P().window, context, rows);
  }
  static llmp::spec::ModelSpec Spec() {
    auto values = fam::Gemma3Values(P());
    return *llmp::spec::Synthesize(llmp::spec::mappings::Gemma3Mapping(),
                                   llmp::test_support::Gemma3Source(), *values);
  }
  static llmp::spec::Source Source() { return llmp::test_support::Gemma3Source(); }
  static std::vector<std::pair<std::uint32_t, std::uint32_t>> Contexts() {
    return {{4096, 2}, {8448, 1}};
  }
  // The joined decode beyond the serving envelope (the four-root
  // carriers): at 4,096 with twelve owners.
  static std::vector<std::pair<std::uint32_t, std::uint32_t>> Cohorts() { return {{4096, 12}}; }
};

// A step: per owner (slot, rows, past), and its outputs.
enum class Out : std::uint8_t { kHead, kAll, kGreedy, kStateOnly };
struct Case {
  std::vector<std::array<std::uint32_t, 3>> segments;
  Out out = Out::kHead;
  std::string Name() const {
    std::string s;
    for (const auto& [slot, rows, past] : segments)
      s += std::format("[{}:{}@{}]", slot, rows, past);
    return s + std::format(" out {}", static_cast<int>(out));
  }
};

// The shapes the engine measures at setup (with shared Q8's supplemental
// rows) with `slots` owners of 128 rows.
std::vector<Case> SetupCases(std::uint32_t context, std::uint32_t slots) {
  constexpr std::uint32_t kMaxRows = 128;
  std::vector<Case> out;
  const std::uint32_t wave_rows = kMaxRows * slots;
  const std::uint32_t head_rows = slots;
  for (const std::uint32_t budget : {wave_rows, head_rows}) {
    for (std::uint32_t count = 1; count <= slots; ++count) {
      for (const auto& rows :
           llmp::engine::support::ChunkMeasurementRows(kMaxRows, budget, count, true)) {
        const std::uint32_t most = *std::ranges::max_element(rows);
        for (const std::uint32_t past : {0U, context - most}) {
          for (const bool mixed : {false, true}) {
            if (mixed && (count != 2 || past != 0)) continue;
            Case c;
            for (std::uint32_t i = 0; i < count; ++i) {
              const std::uint32_t n = rows[i];
              c.segments.push_back({i, n, (past == 0 && (!mixed || i == 0)) ? 0U : context - n});
            }
            for (const Out o : {Out::kHead, Out::kAll, Out::kStateOnly, Out::kGreedy}) {
              if ((o == Out::kAll) != (budget == head_rows && budget != wave_rows)) continue;
              c.out = o;
              out.push_back(c);
            }
          }
        }
      }
    }
    if (head_rows == wave_rows) break;
  }
  return out;
}

// The joined one-row steps of 2 to `slots` owners measured at setup
// (every count of long owners, the last ones near the context's end),
// returning every owner's row, its token, or nothing.
std::vector<Case> CohortCases(std::uint32_t context, std::uint32_t slots) {
  std::vector<Case> out;
  for (std::uint32_t count = 2; count <= slots; ++count) {
    for (std::uint32_t long_count = 0; long_count < count; ++long_count) {
      Case c;
      for (std::uint32_t i = 0; i < count; ++i) {
        c.segments.push_back({i, 1, i < count - long_count ? 0U : context - 1});
      }
      for (const Out o : {Out::kHead, Out::kGreedy, Out::kStateOnly}) {
        c.out = o;
        out.push_back(c);
      }
    }
  }
  return out;
}

std::uint32_t ReadOf(const std::array<std::uint32_t, 3>& s, const Cells& state, bool local) {
  const std::uint32_t read = (s[1] + s[2] + 255) / 256 * 256;
  return std::min(read, local ? state.local_cells : state.global_cells);
}

pl::StepShape IrShape(const Case& c, const Cells& state) {
  pl::StepShape shape;
  for (const auto& s : c.segments) {
    shape.segments.push_back({.slot = static_cast<std::uint8_t>(s[0]),
                              .rows = s[1],
                              .past = s[2],
                              .read_cells = ReadOf(s, state, false),
                              .outputs = c.out == Out::kStateOnly ? 0U
                                         : c.out == Out::kAll     ? s[1]
                                                                  : 1U,
                              .want_head = c.out != Out::kStateOnly,
                              .greedy = c.out == Out::kGreedy});
  }
  return shape;
}

// ------------------------------------------------------------ the lowering

struct Ir {
  ex::Registry registry = PlanningRegistry();
  llmp::spec::ModelSpec spec;
  llmp::spec::Source source;
  std::optional<md::StateLayoutDerived> layout{};
};

struct Lowered {
  std::size_t owners = 0;  // owner_attention applied
  std::optional<co::StepGraph> step;
  std::optional<pl::StepPlan> plan;
  std::optional<kg::LoweredStep> lowered;
  std::map<const ggml_tensor*, std::string> leaves;
};

// The step's leaves by what they bind, as the builders' are named.
template <typename Resources>
std::map<std::uint32_t, std::string> StepLeaves(const co::StepGraph& step,
                                                const Resources& resources) {
  std::map<std::uint32_t, std::string> out;
  const auto where = [](const co::StepInput& in) {
    return std::format("{}.{}", in.segment, in.cells.ring ? "local" : "global");
  };
  std::map<std::uint32_t, const co::StepInput*> inputs;
  for (const co::StepInput& in : step.inputs) {
    inputs[in.tensor.v] = &in;
    switch (in.kind) {
      case co::InputKind::kTokens:
        out[in.tensor.v] = "tokens";
        break;
      case co::InputKind::kPositions:
        out[in.tensor.v] = "positions";
        break;
      case co::InputKind::kOutputRows:
        out[in.tensor.v] = "out_ids";
        break;
      case co::InputKind::kStoreCells:
        out[in.tensor.v] = "cells." + where(in);
        break;
      default:
        break;
    }
  }
  for (const co::StepState& st : step.state) {
    out[st.tensor.v] =
        std::format("{}.{}.{}", st.ref.tensor == 0 ? "k" : "v", st.ref.layer, st.ref.segment);
  }
  for (const co::StepWeight& w : step.weights) {
    const std::string& name = w.parts.front().first;
    const auto at = std::ranges::find_if(
        resources, [&](const auto& r) { return std::ranges::contains(r.roles, name); });
    out[w.tensor.v] = std::format("w.{}", static_cast<std::size_t>(at - resources.begin()));
  }
  for (const ir::Node& n : step.graph.nodes()) {
    if (n.key.op == ir::Op::kMaskBuild) {
      const auto held = inputs.find(n.src[1].v);
      if (held != inputs.end()) out[n.out[0].v] = "mask." + where(*held->second);
    }
  }
  return out;
}

template <typename F>
Lowered Lower(Ir& ir_, const Case& c, const Cells& state, bool device_masks,
              std::string_view policy_text) {
  Lowered out;
  const pl::StepShape shape = IrShape(c, state);
  auto step =
      co::BuildStep(ir_.spec, 0, shape, {.tensors = ir_.source.tensors, .state = &*ir_.layout});
  EXPECT_TRUE(step.has_value()) << step.error();
  if (!step) return out;
  std::vector<ir::TensorId> staged;
  for (const co::StepInput& in : step->inputs) {
    if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
  }
  const pl::Policy policy = pl::ParsePolicy(policy_text).value();
  auto plan = pl::Plan(
      step->graph.Clone(), ir_.registry, Gb10(), policy,
      {.capturable = true, .staged = staged, .written = &kg::WrittenBytes, .shape = &shape});
  EXPECT_TRUE(plan.has_value()) << (plan ? "" : plan.error().detail);
  if (!plan) return out;
  out.owners = static_cast<std::size_t>(
      std::ranges::count(plan->applied, "owner_attention", &pl::Applied::pattern));
  out.step.emplace(std::move(*step));
  out.plan.emplace(std::move(*plan));
  const kn::Addresses addresses{};  // a measurement: placeholder addresses
  const kn::LowerInput input{*out.plan, *out.step, shape, addresses, ir_.layout->context};
  auto lowered = kg::LowerStep(input, ir_.registry, Device(), {.device_masks = device_masks});
  EXPECT_TRUE(lowered.has_value()) << (lowered ? "" : lowered.error().detail);
  if (!lowered) return out;
  const auto names = StepLeaves(*out.step, F::Resources());
  for (const kg::LoweredLeaf& leaf : lowered->leaves) {
    const auto at = names.find(leaf.primitive.v);
    out.leaves[leaf.tensor] = at == names.end() ? "?" : at->second;
  }
  out.lowered.emplace(std::move(*lowered));
  return out;
}

// ------------------------------------------------------------ checks

// Every leaf binds something the step names (a weight resource, a cache, an
// input), every plan step's nodes are the graph's own, and the plan covers
// every node that launches something.
void ExpectWellFormed(const Lowered& w) {
  const auto& nodes = w.lowered->nodes;
  std::set<const ggml_tensor*> mine(nodes.begin(), nodes.end());
  EXPECT_EQ(mine.size(), nodes.size());
  for (const auto& [tensor, name] : w.leaves) {
    EXPECT_NE(name, "?") << ggml_get_name(tensor);
    EXPECT_FALSE(mine.contains(tensor)) << name;
  }
  std::set<const ggml_tensor*> planned;
  for (const kg::PlanStep& step : w.lowered->plan.steps) {
    EXPECT_FALSE(step.nodes.empty());
    for (const ggml_tensor* node : step.nodes) {
      EXPECT_TRUE(mine.contains(node));
      planned.insert(node);
    }
  }
  // Every node that launches something is some step's.
  for (const ggml_tensor* node : nodes) {
    if (!kg::LaunchesNothing(node)) EXPECT_TRUE(planned.contains(node)) << ggml_op_desc(node);
  }
}

// The inputs the step stages: a mask only in the host-mask build, of its
// rows and cells; every other one a named input.
void ExpectInputs(const Lowered& w, bool device_masks) {
  std::map<std::uint64_t, const ggml_tensor*> by_address;
  for (const auto& [t, name] : w.leaves) {
    by_address[static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(t->data))] = t;
  }
  for (const kn::InputSlot& slot : w.lowered->inputs) {
    const auto found = by_address.find(slot.device_address);
    ASSERT_NE(found, by_address.end());
    EXPECT_NE(w.leaves.at(found->second), "?");
    if (slot.kind == kn::InputKind::kMask) {
      EXPECT_FALSE(device_masks);
      EXPECT_EQ(slot.bytes, slot.read * slot.mask_rows * 2);
    }
  }
}

template <typename F>
void ExpectFamilyLowers() {
  std::size_t shapes = 0, nodes = 0, steps = 0, owner_forms = 0;
  std::uint64_t biggest = 0;
  std::vector<std::tuple<std::uint32_t, std::uint32_t, bool>> runs;
  for (const auto& [context, slots] : F::Contexts()) runs.emplace_back(context, slots, false);
  for (const auto& [context, slots] : F::Cohorts()) runs.emplace_back(context, slots, true);
  for (const auto& [context, slots, cohorts] : runs) {
    const Cells state = F::State(context, 128);
    Ir ir_{.spec = F::Spec(), .source = F::Source()};
    auto layout = co::StageLayoutUniform(ir_.spec, 0, context, 128, kExtent);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    ir_.layout.emplace(std::move(*layout));
    for (const Case& c : cohorts ? CohortCases(context, slots) : SetupCases(context, slots)) {
      for (const bool device_masks : {true, false}) {
        SCOPED_TRACE(
            std::format("context {} {}{}", context, c.Name(), device_masks ? "" : ", host masks"));
        const Lowered w = Lower<F>(ir_, c, state, device_masks, F::Policy());
        ASSERT_TRUE(w.lowered.has_value());
        ExpectWellFormed(w);
        if (::testing::Test::HasFatalFailure()) return;
        ExpectInputs(w, device_masks);
        // Each owner's own outputs, and nothing placed past the extent.
        std::uint32_t outputs = 0;
        for (const kn::OutputSlot& o : w.lowered->outputs) {
          EXPECT_LT(o.segment, c.segments.size());
          outputs += 1;
        }
        EXPECT_EQ(outputs, c.out == Out::kStateOnly ? 0U : c.segments.size());
        // Greedy owners keep the logits rows they chose from, one row each,
        // disjoint from each other and from every owner's chosen tokens.
        const auto& kept = w.lowered->retained;
        EXPECT_EQ(kept.size(), c.out == Out::kGreedy ? c.segments.size() : 0U);
        for (std::size_t i = 0; i < kept.size(); ++i) {
          EXPECT_EQ(kept[i].segment, i);
          EXPECT_GT(kept[i].bytes, 0U);
          EXPECT_EQ(kept[i].bytes % sizeof(float), 0U);
          EXPECT_EQ(kept[i].bytes, kept.front().bytes);
          if (i > 0) EXPECT_EQ(kept[i].device_address, kept[i - 1].device_address + kept[i].bytes);
          for (const kn::OutputSlot& o : w.lowered->outputs)
            EXPECT_TRUE(o.device_address + o.bytes <= kept[i].device_address ||
                        kept[i].device_address + kept[i].bytes <= o.device_address);
        }
        biggest = std::max(biggest, w.lowered->extent);
        owner_forms += w.owners;
        nodes += w.lowered->nodes.size();
        steps += w.lowered->plan.steps.size();
        ++shapes;
      }
    }
  }
  std::println(
      "{} lowered steps ({} with owner attention), {} nodes, {} plan steps, the largest "
      "activation extent {} bytes",
      shapes, owner_forms, nodes, steps, biggest);
  EXPECT_GT(shapes, 0U);
  EXPECT_GT(owner_forms, 0U);
}

TEST(GgmlLowerTest, PhysicalReportLinksRootsAndPreservesConcreteRepeatedSources) {
  const auto registry = PlanningRegistry();
  ir::Builder builder;
  builder.SetComponent(9);
  builder.SetOwner(0);
  const auto storage = builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({32, 2})));
  const auto x = builder.View(storage, ir::ShapeOf({16, 2}), {4, 128, 256, 256}, 4);
  builder.Output(builder.Add(x, x));
  auto graph = std::move(builder).Finish();
  ASSERT_TRUE(graph);
  auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
  ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
  const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
  auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, Device());
  ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
  ASSERT_EQ(lowered->plan.steps.size(), 1U);
  const auto& operation = lowered->plan.steps[0];
  ASSERT_EQ(operation.nodes.size(), 1U);
  const auto* concrete = operation.nodes[0];
  ASSERT_EQ(concrete->op, GGML_OP_ADD);
  ASSERT_EQ(concrete->src[0], concrete->src[1]);
  const auto* add = kg::PhysicalTensorOf(*lowered, concrete);
  const auto* a = kg::PhysicalTensorOf(*lowered, concrete->src[0]);
  const auto* b = kg::PhysicalTensorOf(*lowered, concrete->src[1]);
  ASSERT_NE(add, nullptr);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  EXPECT_EQ(a->id, b->id);
  ASSERT_NE(concrete->src[0]->view_src, nullptr);
  const auto* backing = kg::PhysicalTensorOf(*lowered, concrete->src[0]->view_src);
  ASSERT_NE(backing, nullptr);
  EXPECT_NE(backing->id, a->id);
  EXPECT_NE(add->id, a->id);
  const auto output = plan->graph.outputs()[0];
  EXPECT_EQ(add->tensor, output);
  EXPECT_EQ(add->producer, plan->graph.producer(output));
  auto root = std::ranges::find(lowered->physical_roots, output, &kg::PhysicalRoot::root);
  ASSERT_NE(root, lowered->physical_roots.end());
  EXPECT_EQ(root->backend_tensor, add->id);
  EXPECT_EQ(root->producer, add->producer);
  EXPECT_EQ(root->operation, ir::Primitive(ir::Op::kAdd));
  EXPECT_EQ(root->component, 9);
  EXPECT_EQ(root->bytes, 32 * sizeof(float));
  const auto count = lowered->physical_tensors.size();
  auto moved = std::move(*lowered);
  EXPECT_EQ(moved.physical_tensors.size(), count);
  EXPECT_EQ(kg::PhysicalTensorOf(moved, concrete)->id, add->id);
  EXPECT_EQ(kg::PhysicalTensorOf(moved, concrete->src[0])->id, a->id);
  std::string records;
  kg::StreamPhysicalPlanReport(moved, registry,
                               [&](std::string_view fragment) { records.append(fragment); });
  bool recipe = false, root_link = false, source_link = false, view_format = false;
  for (std::size_t begin = 0; begin < records.size();) {
    const auto end = records.find('\n', begin);
    ASSERT_NE(end, std::string::npos);
    auto parsed = llmp::base::json::Parse(std::string_view(records).substr(begin, end - begin));
    ASSERT_TRUE(parsed);
    const auto record = parsed->root();
    const auto kind = record.find("kind")->string();
    if (kind == "physical_plan") {
      EXPECT_EQ(record.find("descriptor_count")->int64(), moved.physical_tensors.size());
      EXPECT_EQ(record.find("graph_steps")->int64(), moved.plan.steps.size());
      EXPECT_EQ(record.find("routed_groups")->int64(), moved.routing.size());
      EXPECT_EQ(record.find("physical_roots")->int64(), moved.physical_roots.size());
    }
    if (kind == "physical_node") {
      const auto dtype = record.find("dtype"), shape = record.find("shape"),
                 strides = record.find("strides");
      ASSERT_TRUE(dtype && shape && strides);
      EXPECT_EQ(dtype->string(), "f32");
      ASSERT_EQ(shape->size(), 4U);
      ASSERT_EQ(strides->size(), 4U);
      if (record.find("id")->int64() == a->id) {
        // The input view is external to activation placement; its backing
        // tensor's width/strides cannot substitute for the operated view.
        EXPECT_EQ(shape->at(0).int64(), 16);
        EXPECT_EQ(shape->at(1).int64(), 2);
        EXPECT_EQ(strides->at(1).int64(), 128);
        EXPECT_EQ(record.find("view_offset")->int64(), 4);
        const auto semantic = record.find("ir_format");
        ASSERT_TRUE(semantic);
        EXPECT_EQ(semantic->find("encoding")->string(), "f32");
        EXPECT_EQ(semantic->find("layout")->string(), "dense");
        EXPECT_EQ(semantic->find("shape")->at(0).int64(), 16);
        view_format = true;
      }
    }
    if (kind == "launch_recipe") {
      const auto nodes = record.find("nodes"), reads = record.find("reads"),
                 writes = record.find("writes");
      ASSERT_TRUE(nodes && reads && writes);
      ASSERT_EQ(nodes->size(), 1U);
      EXPECT_EQ(nodes->at(0).int64(), add->id);
      ASSERT_EQ(reads->size(), 2U);
      EXPECT_EQ(reads->at(0).int64(), backing->id);
      EXPECT_EQ(reads->at(1).int64(), backing->id);
      ASSERT_EQ(writes->size(), 1U);
      EXPECT_EQ(writes->at(0).int64(), add->id);
      recipe = true;
    }
    if (kind == "physical_root" && record.find("root")->int64() == output.v) {
      EXPECT_EQ(record.find("backend_tensor")->int64(), add->id);
      EXPECT_EQ(record.find("producer")->int64(), add->producer.v);
      root_link = true;
    }
    if (kind == "physical_node" && record.find("id")->int64() == add->id) {
      const auto sources = record.find("sources");
      ASSERT_TRUE(sources);
      ASSERT_EQ(sources->size(), 2U);
      EXPECT_EQ(sources->at(0).int64(), a->id);
      EXPECT_EQ(sources->at(1).int64(), a->id);
      EXPECT_EQ(record.find("ir_node")->int64(), add->producer.v);
      source_link = true;
    }
    begin = end + 1;
  }
  EXPECT_TRUE(recipe);
  EXPECT_TRUE(root_link);
  EXPECT_TRUE(source_link);
  EXPECT_TRUE(view_format);
}

TEST(GgmlLowerTest, ProductArithmeticDescribesActualRoutingAndExplicitF32Requests) {
  const auto registry = PlanningRegistry();
  const pl::Policy policy{};
  const pl::SelectionView view(registry, Gb10(), policy, false, false);
  for (std::uint64_t rows : {1U, 17U}) {
    for (const auto accumulate : {ir::Accumulate::kDefault, ir::Accumulate::kF32}) {
      ir::Builder builder;
      const auto w =
          builder.Weight(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({64, 32})), {});
      const auto x =
          builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({64, rows})));
      const auto product = builder.MatMul(w, x, {.accumulate = accumulate});
      builder.Output(product);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph);
      EXPECT_EQ(view.IncumbentArithmetic(*graph, graph->node(graph->producer(product))),
                rows > 16 && accumulate == ir::Accumulate::kDefault
                    ? ir::ProductArithmetic::kBf16F32
                    : ir::ProductArithmetic::kImplementation);
    }
  }
}

TEST(GgmlLowerTest, PreparedBf16KeepsF32AccumulationForBothRequestsAndOptionalHints) {
  const auto registry = PlanningRegistry();
  const pl::Policy policy{};
  const pl::SelectionView view(registry, Gb10(), policy, false, false);
  for (const auto accumulate : {ir::Accumulate::kDefault, ir::Accumulate::kF32}) {
    for (const auto hint : {ir::ProductHint::kNone, ir::ProductHint::kHadamard}) {
      ir::Builder builder;
      const auto w =
          builder.Weight(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({64, 64})), {});
      const auto x = builder.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({64, 17})));
      const auto product = builder.MatMul(w, x, {.accumulate = accumulate, .hint = hint});
      builder.Output(product);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph);
      EXPECT_EQ(view.IncumbentArithmetic(*graph, graph->node(graph->producer(product))),
                ir::ProductArithmetic::kBf16F32);
    }
  }
}

TEST(GgmlLowerTest, PreparedBf16SealAllowsItsDeclaredBf16OutputWithoutWideningInputEquivalence) {
  const auto registry = PlanningRegistry();
  for (const auto input_encoding : {llmp::format::Encoding::kF32, llmp::format::Encoding::kBF16}) {
    ir::Builder builder;
    builder.SetOwner(0);
    const auto weight =
        builder.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({64, 64})));
    const auto input = builder.Input(ir::Dense(input_encoding, ir::ShapeOf({64, 17})));
    const std::array sources{weight, input};
    ir::TensorDesc output;
    output.format = ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({64, 17}));
    output.nb = ir::NaturalStrides(output.format);
    const std::array requested{output};
    const ir::ProductParams params{.arithmetic = ir::ProductArithmetic::kBf16F32};
    const auto product =
        builder.Emit(ir::Primitive(ir::Op::kMatMul), ir::ToBytes(params), sources, requested)[0];
    builder.Output(product);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    const pl::Policy policy{};
    const pl::SelectionView view(registry, Gb10(), policy, false, false);
    const auto& node = graph->node(graph->producer(product));
    const auto candidates = view.Candidates(*graph, node);
    if (input_encoding == llmp::format::Encoding::kF32) {
      EXPECT_TRUE(candidates.empty());  // No F32-input/BF16-output equivalence was declared.
      continue;
    }
    ASSERT_FALSE(candidates.empty());
    EXPECT_EQ(view.IncumbentArithmetic(*graph, node), ir::ProductArithmetic::kBf16F32);
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    ASSERT_EQ(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kGemmBf16Name);
    const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    ASSERT_EQ(lowered->plan.steps.size(), 1U);
    ASSERT_EQ(lowered->plan.steps[0].nodes.size(), 1U);
    const auto* concrete = lowered->plan.steps[0].nodes[0];
    EXPECT_EQ(kg::LlmpOpOf(concrete), kg::LlmpOp::kGemmBf16);
    EXPECT_EQ(concrete->type, GGML_TYPE_BF16);
    EXPECT_EQ(concrete->src[0]->type, GGML_TYPE_BF16);
    EXPECT_EQ(concrete->src[1]->type, GGML_TYPE_BF16);
    EXPECT_EQ(plan->graph.node(plan->steps[0].nodes[0]).Params<ir::ProductParams>().arithmetic,
              ir::ProductArithmetic::kBf16F32);
  }
}

TEST(GgmlLowerTest, MmvqSharingRequiresCanonicalQuantizerAndOriginalReduction) {
  const auto registry = PlanningRegistry();
  const pl::Policy policy{};
  const pl::SelectionView view(registry, Gb10(), policy, false, false);
  for (std::uint64_t rows : {1U, 8U, 17U}) {
    // K96 has a partial physical pad512 row; K512 is already padded.
    for (std::uint64_t k : {96U, 512U}) {
      ir::Builder builder;
      const auto w = builder.Weight({.encoding = llmp::format::Encoding::kQ8_0,
                                     .layout = llmp::format::Layout::kGgmlBlocks,
                                     .shape = ir::ShapeOf({k, 32})},
                                    {});
      const auto x = builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({k, rows})));
      const auto output = builder.MatMul(w, x);
      builder.Output(output);
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph);
      const auto& node = graph->node(graph->producer(output));
      EXPECT_EQ(view.IncumbentArithmetic(*graph, node),
                rows <= 8 ? ir::ProductArithmetic::kBlock32Q8SumF32
                          : ir::ProductArithmetic::kImplementation);
      auto prepared = graph->tensor(x);
      prepared.format.encoding = llmp::format::Encoding::kQ8_1;
      prepared.format.layout = llmp::format::Layout::kGgmlBlocks;
      prepared.nb = ir::NaturalStrides(prepared.format);
      auto params = node.Params<ir::ProductParams>();
      params.arithmetic = ir::ProductArithmetic::kBlock32Q8SumF32;
      const std::array<const ir::TensorDesc*, 2> src{&graph->tensor(w), &prepared};
      const std::array<const ir::TensorDesc*, 1> out{&graph->tensor(output)};
      const auto candidates = view.Candidates(node.key, src, out, ir::ToBytes(params));
      EXPECT_EQ(candidates.empty(), rows > 8);
      for (const auto candidate : candidates)
        EXPECT_EQ(registry.at(candidate).name, "llmp.mmvq.prepared");
      prepared.nb[1] += 36;
      EXPECT_TRUE(view.Candidates(node.key, src, out, ir::ToBytes(params)).empty());
      prepared.nb = ir::NaturalStrides(prepared.format);
      prepared.view_of = x;
      EXPECT_TRUE(view.Candidates(node.key, src, out, ir::ToBytes(params)).empty());
    }
  }
}

TEST(GgmlLowerTest, Iq2XxsAndQ2KUnlockVecQViaIncumbentArithmeticWithoutD126) {
  const auto registry = PlanningRegistry();
  const pl::Policy policy{};  // Zero D-126 numerical qualifications.
  const pl::SelectionView view(registry, Gb10(), policy, false, false);
  const auto has_step = [&](const auto& plan, std::string_view name) {
    return std::ranges::any_of(plan.steps, [&](const pl::Selected& step) {
      return registry.at(step.implementation).name == name;
    });
  };

  for (const auto enc : {llmp::format::Encoding::kIQ2_XXS, llmp::format::Encoding::kQ2_K}) {
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}}) {
      // 1) Routed Op::kMatMulId with Reshape(x, [K, 1, T]) input (as ffn.moe emits).
      {
        ir::Builder builder;
        const auto w_gate = builder.Weight({.encoding = enc,
                                            .layout = llmp::format::Layout::kGgmlBlocks,
                                            .shape = ir::ShapeOf({1024, 256, 32})},
                                           {.component = 1, .role = 0});
        const auto w_up = builder.Weight({.encoding = enc,
                                          .layout = llmp::format::Layout::kGgmlBlocks,
                                          .shape = ir::ShapeOf({1024, 256, 32})},
                                         {.component = 1, .role = 1});
        const auto x =
            builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1024, rows})));
        const auto ids =
            builder.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({8, rows})));
        const auto x3d = builder.Reshape(x, ir::ShapeOf({1024, 1, rows}));
        const auto g = builder.MatMulId(w_gate, x3d, ids);
        const auto u = builder.MatMulId(w_up, x3d, ids);
        builder.Output(g);
        builder.Output(u);
        auto graph = std::move(builder).Finish();
        ASSERT_TRUE(graph);
        EXPECT_EQ(view.IncumbentArithmetic(*graph, graph->node(graph->producer(g))),
                  ir::ProductArithmetic::kBlock32Q8SumF32);
        auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
        ASSERT_TRUE(plan);
        EXPECT_TRUE(has_step(*plan, "llmp.q8_1"));
        EXPECT_TRUE(has_step(*plan, "llmp.vecq.experts"));
        EXPECT_FALSE(has_step(*plan, "ggml.mul_mat_id.mmvq"));
      }

      // 2) Dense Op::kMatMul (e.g. shared experts) sharing input x.
      {
        ir::Builder builder;
        const auto w_gate = builder.Weight({.encoding = enc,
                                            .layout = llmp::format::Layout::kGgmlBlocks,
                                            .shape = ir::ShapeOf({1024, 256})},
                                           {.component = 1, .role = 0});
        const auto w_up = builder.Weight({.encoding = enc,
                                          .layout = llmp::format::Layout::kGgmlBlocks,
                                          .shape = ir::ShapeOf({1024, 256})},
                                         {.component = 1, .role = 1});
        const auto x =
            builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1024, rows})));
        const auto g = builder.MatMul(w_gate, x);
        const auto u = builder.MatMul(w_up, x);
        builder.Output(g);
        builder.Output(u);
        auto graph = std::move(builder).Finish();
        ASSERT_TRUE(graph);
        EXPECT_EQ(view.IncumbentArithmetic(*graph, graph->node(graph->producer(g))),
                  ir::ProductArithmetic::kBlock32Q8SumF32);
        auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
        ASSERT_TRUE(plan);
        EXPECT_TRUE(has_step(*plan, "llmp.q8_1"));
        EXPECT_TRUE(has_step(*plan, "llmp.vecq.dense"));
        EXPECT_FALSE(has_step(*plan, "ggml.mul_mat.mmvq"));
      }

      // 3) Routed gate + up + SwiGluClamp: Round-0 grouped_glu emits
      //    kMatMulIdGlu (F32 input) and Round-1 vecq_inputs upgrades it to
      //    llmp.q8_1 + llmp.vecq.experts_glu via kBlock32Q8SumF32 (zero D-126).
      {
        ir::Builder builder;
        const auto w_gate = builder.Weight({.encoding = enc,
                                            .layout = llmp::format::Layout::kGgmlBlocks,
                                            .shape = ir::ShapeOf({1024, 256, 32})},
                                           {.component = 1, .role = 0});
        const auto w_up = builder.Weight({.encoding = enc,
                                          .layout = llmp::format::Layout::kGgmlBlocks,
                                          .shape = ir::ShapeOf({1024, 256, 32})},
                                         {.component = 1, .role = 1});
        const auto x =
            builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1024, rows})));
        const auto ids =
            builder.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({8, rows})));
        const auto x3d = builder.Reshape(x, ir::ShapeOf({1024, 1, rows}));
        const auto g = builder.MatMulId(w_gate, x3d, ids);
        const auto u = builder.MatMulId(w_up, x3d, ids);
        const auto act =
            builder.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGluClamp, .limit = 7.0F});
        builder.Output(act);
        auto graph = std::move(builder).Finish();
        ASSERT_TRUE(graph);
        auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
        ASSERT_TRUE(plan);
        EXPECT_TRUE(has_step(*plan, "llmp.q8_1"));
        EXPECT_TRUE(has_step(*plan, "llmp.vecq.experts_glu"));
        EXPECT_FALSE(has_step(*plan, "ggml.mul_mat_id_glu.mmvq_fused"));
        EXPECT_FALSE(has_step(*plan, "ggml.mul_mat_id.mmvq"));
      }
    }
  }

  // 4) Negative controls:
  //    a) Unqualified routed Q5_1 does NOT claim kBlock32Q8SumF32 and stays on
  //       ggml.mul_mat_id.mmvq / ggml.mul_mat_id_glu.mmvq_fused.
  //    b) Routed IQ2_XXS gate+up+SwiGluClamp at rows=8 (> mmvq_fused's 4-row
  //       cap) stays on unfused llmp.vecq.experts (not llmp.vecq.experts_glu).
  {
    ir::Builder builder;
    const auto w = builder.Weight({.encoding = llmp::format::Encoding::kQ5_1,
                                   .layout = llmp::format::Layout::kGgmlBlocks,
                                   .shape = ir::ShapeOf({1024, 256, 32})},
                                  {});
    const auto x = builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1024, 4})));
    const auto ids = builder.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({8, 4})));
    const auto x3d = builder.Reshape(x, ir::ShapeOf({1024, 1, 4}));
    const auto out = builder.MatMulId(w, x3d, ids);
    builder.Output(out);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph);
    EXPECT_EQ(view.IncumbentArithmetic(*graph, graph->node(graph->producer(out))),
              ir::ProductArithmetic::kImplementation);
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
    ASSERT_TRUE(plan);
    EXPECT_FALSE(has_step(*plan, "llmp.vecq.experts"));
    EXPECT_TRUE(has_step(*plan, "ggml.mul_mat_id.mmvq"));
  }
  {
    ir::Builder builder;
    const auto w_gate = builder.Weight({.encoding = llmp::format::Encoding::kQ5_1,
                                        .layout = llmp::format::Layout::kGgmlBlocks,
                                        .shape = ir::ShapeOf({1024, 256, 32})},
                                       {.component = 1, .role = 0});
    const auto w_up = builder.Weight({.encoding = llmp::format::Encoding::kQ5_1,
                                      .layout = llmp::format::Layout::kGgmlBlocks,
                                      .shape = ir::ShapeOf({1024, 256, 32})},
                                     {.component = 1, .role = 1});
    const auto x = builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1024, 4})));
    const auto ids = builder.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({8, 4})));
    const auto x3d = builder.Reshape(x, ir::ShapeOf({1024, 1, 4}));
    const auto g = builder.MatMulId(w_gate, x3d, ids);
    const auto u = builder.MatMulId(w_up, x3d, ids);
    const auto act =
        builder.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGluClamp, .limit = 7.0F});
    builder.Output(act);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph);
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
    ASSERT_TRUE(plan);
    EXPECT_FALSE(has_step(*plan, "llmp.vecq.experts_glu"));
    EXPECT_TRUE(has_step(*plan, "ggml.mul_mat_id_glu.mmvq_fused"));
  }
  {
    ir::Builder builder;
    const auto w_gate = builder.Weight({.encoding = llmp::format::Encoding::kIQ2_XXS,
                                        .layout = llmp::format::Layout::kGgmlBlocks,
                                        .shape = ir::ShapeOf({1024, 256, 32})},
                                       {.component = 1, .role = 0});
    const auto w_up = builder.Weight({.encoding = llmp::format::Encoding::kIQ2_XXS,
                                      .layout = llmp::format::Layout::kGgmlBlocks,
                                      .shape = ir::ShapeOf({1024, 256, 32})},
                                     {.component = 1, .role = 1});
    const auto x = builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1024, 8})));
    const auto ids = builder.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({8, 8})));
    const auto x3d = builder.Reshape(x, ir::ShapeOf({1024, 1, 8}));
    const auto g = builder.MatMulId(w_gate, x3d, ids);
    const auto u = builder.MatMulId(w_up, x3d, ids);
    const auto act =
        builder.Glu(g, u, ir::GluParams{.kind = ir::GluKind::kSwiGluClamp, .limit = 7.0F});
    builder.Output(act);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph);
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
    ASSERT_TRUE(plan);
    EXPECT_TRUE(has_step(*plan, "llmp.q8_1"));
    EXPECT_TRUE(has_step(*plan, "llmp.vecq.experts"));
    EXPECT_FALSE(has_step(*plan, "llmp.vecq.experts_glu"));
    EXPECT_FALSE(has_step(*plan, "ggml.mul_mat_id_glu.mmvq_fused"));
  }
}

TEST(GgmlLowerTest, GroupedVecQRejectsUnknownPhysicalAndArithmeticContracts) {
  const auto registry = PlanningRegistry();
  const pl::Policy policy{};
  const pl::SelectionView selection(registry, Gb10(), policy, false, false);
  const auto dense = [](std::initializer_list<std::uint64_t> shape) {
    ir::TensorDesc t{.format = ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf(shape))};
    t.nb = ir::NaturalStrides(t.format);
    return t;
  };
  ir::TensorDesc weight{.format = {.encoding = llmp::format::Encoding::kQ8_0,
                                   .layout = llmp::format::Layout::kGgmlBlocks,
                                   .shape = ir::ShapeOf({64, 16, 3})}};
  weight.nb = ir::NaturalStrides(weight.format);
  auto input = dense({64, 3, 3}), output = dense({16, 3, 3});
  ir::ProductParams params{};
  const auto accepts = [&] {
    const std::array<const ir::TensorDesc*, 2> sources{&weight, &input};
    const std::array<const ir::TensorDesc*, 1> outputs{&output};
    return !selection
                .Candidates(ir::Fused(ir::FusedKind::kGroupedMatMul), sources, outputs,
                            ir::ToBytes(params))
                .empty();
  };
  ASSERT_TRUE(accepts());
  output.format.encoding = llmp::format::Encoding::kBF16;
  EXPECT_FALSE(accepts());
  output = dense({16, 3, 3});
  params.accumulate = ir::Accumulate::kF32;
  EXPECT_FALSE(accepts());
  params = {};
  weight.nb[2] += 34;
  EXPECT_FALSE(accepts());
  weight.nb = ir::NaturalStrides(weight.format);
  input.view_offset = 4;
  EXPECT_FALSE(accepts());
  input.view_offset = 0;
  input = dense({64, 3, 17});
  output = dense({16, 3, 17});
  EXPECT_FALSE(accepts());
  weight.format.shape = ir::ShapeOf({64, 16, 257});
  weight.nb = ir::NaturalStrides(weight.format);
  input = dense({64, 257, 1});
  output = dense({16, 257, 1});
  EXPECT_FALSE(accepts());
  weight.format.encoding = llmp::format::Encoding::kF32;
  weight.format.layout = llmp::format::Layout::kDense;
  weight.format.shape = ir::ShapeOf({64, 16, 3});
  weight.nb = ir::NaturalStrides(weight.format);
  input = dense({64, 3, 3});
  output = dense({16, 3, 3});
  EXPECT_FALSE(accepts());
}

TEST(GgmlLowerTest, GroupedVecQWorkspaceRejectsOutOfDomainBeforeByteArithmetic) {
  ir::Builder b;
  const auto weight = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({64, 16, 257})));
  const auto input = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({64, 257, 1})));
  const auto output =
      b.Fused(ir::FusedKind::kGroupedMatMul, std::array{weight, input}, ir::ProductParams{})[0];
  b.Output(output);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph);
  EXPECT_EQ(kg::WrittenBytes(*graph, output), UINT64_MAX);
}

// The vector forms' row bound is the policy's own vector_rows (a mapping's
// step rule sets it), never read from the decode-shaped bound's value: a
// VecQ product of 12 rows under max_decode_rows 8 alone remains one, under
// vector_rows 8 is not; past 16 rows, the kernel's own bound.
TEST(GgmlLowerTest, VectorRowsBoundTheVectorForms) {
  if (!kg::CompiledFor(kGb10)) GTEST_SKIP() << "no GB10 kernels in this build";
  const auto registry = PlanningRegistry();
  const auto vecq = [&](std::uint64_t rows, ex::SelectionPolicy policy) {
    const std::array operands{ex::OperandFormat{.operand = 0,
                                                .encoding = llmp::format::Encoding::kQ8_0,
                                                .layout = llmp::format::Layout::kGgmlBlocks,
                                                .ne = {64, 32, 1, 1}},
                              ex::OperandFormat{.operand = 1,
                                                .encoding = llmp::format::Encoding::kQ8_1,
                                                .layout = llmp::format::Layout::kGgmlBlocks,
                                                .ne = {64, rows, 1, 1}}};
    const ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                                    .operands = operands,
                                    .rows = rows,
                                    .k = 64,
                                    .n = 32,
                                    .arch = kGb10,
                                    .features = ex::FeaturesForArch(kGb10),
                                    .policy = policy};
    return std::ranges::any_of(ex::Candidates(registry, query), [&](std::size_t i) {
      return registry.at(i).name == "llmp.vecq.dense";
    });
  };
  EXPECT_TRUE(vecq(6, {}));
  EXPECT_TRUE(vecq(6, {.max_decode_rows = 4}));
  EXPECT_FALSE(vecq(6, {.max_decode_rows = 4, .vector_rows = 4}));
  EXPECT_FALSE(vecq(6, {.vector_rows = 4}));
  EXPECT_TRUE(vecq(4, {.max_decode_rows = 4, .vector_rows = 4}));
  EXPECT_TRUE(vecq(8, {.vector_rows = 32}));
  // Dense VecQ hands off to tensor-core ggml.mul_mat.mmq past the MMVQ row band (> 8 on GB10).
  EXPECT_FALSE(vecq(9, {}));
  EXPECT_FALSE(vecq(16, {.vector_rows = 32}));
  EXPECT_FALSE(vecq(17, {}));
}

// llmp.vecq takes every column count it computes; which of it and GGML's
// MMVQ runs a dense product, and whether its fused GLU is a candidate, is
// determined by the capability/SM-budget rank tiers (compact <= 64 SMs vs
// wide >= 65 SMs with kInt8Mma), keyed by encoding and column count.
TEST(GgmlLowerTest, MeasuredRanksChooseBetweenVecQAndMmvq) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = RankedRegistry();
  for (const auto encoding : {Encoding::kQ6_K, Encoding::kQ8_0, Encoding::kQ4_K, Encoding::kQ2_K}) {
    for (const std::uint32_t arch : {86U, 121U}) {
      if (!kg::CompiledFor(arch)) continue;
      for (const std::uint64_t rows : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U}) {
        SCOPED_TRACE(
            std::format("encoding {} arch {} rows {}", static_cast<int>(encoding), arch, rows));
        std::array operands{ex::OperandFormat{.operand = 0,
                                              .encoding = encoding,
                                              .layout = Layout::kGgmlBlocks,
                                              .ne = {256, 64, 1, 1}},
                            ex::OperandFormat{.operand = 1,
                                              .encoding = Encoding::kQ8_1,
                                              .layout = Layout::kGgmlBlocks,
                                              .ne = {256, rows, 1, 1}},
                            ex::OperandFormat{.operand = ex::kOutputOperand,
                                              .encoding = Encoding::kF32,
                                              .layout = Layout::kDense,
                                              .ne = {64, rows, 1, 1}}};
        auto params = ir::ToBytes(ir::ProductParams{});
        const bool gb10 = arch == 121;
        ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                                  .operands = operands,
                                  .rows = rows,
                                  .k = 256,
                                  .n = 64,
                                  .arch = arch,
                                  .features = ex::FeaturesForArch(arch),
                                  .params = params,
                                  .device_class = gb10 ? "sm_121" : "sm_86",
                                  .device_model = gb10 ? "NVIDIA GB10" : "",
                                  .multiprocessors = gb10 ? 48U : 80U};
        const auto candidates = [&] { return ex::Candidates(registry, query); };
        const auto has = [&](std::string_view name) {
          return std::ranges::any_of(candidates(),
                                     [&](std::size_t i) { return registry.at(i).name == name; });
        };
        // What the kernel computes is not a speed preference within the dense
        // vector band (MmvqRouted); past it, dense VecQ yields to tensor-core MMQ.
        const bool dense_vec = kg::MmvqRouted(encoding, arch, rows);
        EXPECT_EQ(has("llmp.vecq.dense"), dense_vec);
        if (!dense_vec) {
          EXPECT_FALSE(has("llmp.mmvq.prepared"));
          continue;
        }
        const bool mmvq = gb10 ? MmvqBand(encoding, rows)
                               : (encoding == Encoding::kQ8_0 && rows >= 5 && rows <= 8);
        ASSERT_FALSE(candidates().empty());
        EXPECT_EQ(registry.at(candidates().front()).name == "llmp.mmvq.prepared", mmvq);
        if (!mmvq) EXPECT_EQ(registry.at(candidates().front()).name, "llmp.vecq.dense");
        std::array glu_operands{operands[0], operands[0], operands[1], operands[2]};
        glu_operands[1].operand = 1;
        glu_operands[2].operand = 2;
        query.op = ir::Fused(ir::FusedKind::kMatMulGlu);
        query.operands = glu_operands;
        params = ir::ToBytes(ir::GluParams{.kind = ir::GluKind::kSwiGlu});
        for (const bool automatic : {true, false}) {
          query.automatic_fusion = automatic;
          EXPECT_EQ(has("llmp.vecq.glu"),
                    !(gb10 ? SplitGluBand(encoding, rows) : Sm86SplitGluBand(encoding, rows)));
        }
        // The same GLU with an FFN's outputs.
        glu_operands[0].ne[1] = glu_operands[1].ne[1] = glu_operands[3].ne[0] = 8192;
        query.n = 8192;
        for (const bool automatic : {true, false}) {
          query.automatic_fusion = automatic;
          EXPECT_EQ(has("llmp.vecq.glu"), !(gb10 ? SplitGluBand(encoding, rows, 8192)
                                                 : Sm86SplitGluBand(encoding, rows)));
        }
      }
    }
  }
}

// The planned graph follows the ranks: products in an MMVQ band take it over
// their shared Q8_1 rows, a GLU in its band stays separate, the rest keep
// llmp.vecq.
TEST(GgmlLowerTest, MeasuredRanksPlanMmvqProductsAndSeparateGlus) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = RankedRegistry();
  for (const auto encoding : {Encoding::kQ6_K, Encoding::kQ8_0, Encoding::kQ4_K}) {
    for (const std::uint32_t rows : {2U, 4U, 5U, 8U, 9U}) {
      SCOPED_TRACE(std::format("encoding {} rows {}", static_cast<int>(encoding), rows));
      ir::Builder b;
      b.SetComponent(1);
      const llmp::format::TensorFormat wf{
          .encoding = encoding, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({256, 64})};
      const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
      const auto gate = b.Weight(wf, {.component = 1, .role = 0});
      const auto up = b.Weight(wf, {.component = 1, .role = 1});
      const auto other = b.Weight(wf, {.component = 1, .role = 2});
      b.Output(b.Glu(b.MatMul(gate, x), b.MatMul(up, x), {.kind = ir::GluKind::kSwiGlu}));
      b.Output(b.MatMul(other, x));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
      pl::Policy policy;
      policy.numerical_candidates = {pl::NumericalChange::kQ8VectorReduction};
      auto plan = pl::Plan(graph->Clone(), registry, MeasuredGb10(), policy);
      ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
      std::size_t upstream = 0, mmq = 0, vecq = 0, separate = 0;
      for (const auto& step : plan->steps) {
        const auto& name = registry.at(step.implementation).name;
        upstream += name == "llmp.mmvq.prepared" || name == "ggml.mul_mat.mmvq";
        mmq += name == "ggml.mul_mat.mmq";
        vecq += name == "llmp.vecq.dense" || name == "llmp.vecq.glu";
        separate += name == "ggml.swiglu";
      }
      if (!kg::MmvqRouted(encoding, kGb10, rows)) {
        EXPECT_EQ(upstream, 0U);
        EXPECT_EQ(mmq, 3U);
        EXPECT_EQ(vecq, 0U);
        EXPECT_EQ(separate, 1U);
      } else {
        const bool mmvq = MmvqBand(encoding, rows), split = SplitGluBand(encoding, rows);
        EXPECT_EQ(upstream, mmvq ? (split ? 3U : 1U) : 0U);
        EXPECT_EQ(mmq, 0U);
        EXPECT_EQ(vecq, (mmvq ? 0U : 1U) + (split ? (mmvq ? 0U : 2U) : 1U));
        EXPECT_EQ(separate, split ? 1U : 0U);
      }
    }
  }
}

// A device rank row for a routed product (measured_ranks.h
// MeasuredRoutedMmvqRanks' form: ggml.mul_mat_id.mmvq first at an encoding,
// weight shape and row band) keeps that product, and the GLU of a pair of
// them, on GGML's MMVQ: no Q8_1 preparation takes them there. Another
// shape or row count keeps llmp.vecq.experts(_glu).
TEST(GgmlLowerTest, RoutedMmvqRankRowsKeepMeasuredProductsUnprepared) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  auto ranks = kg::MeasuredRanks();
  ranks.records.push_back({.device_class = "sm_121",
                           .device_model = "NVIDIA GB10",
                           .arch = 121,
                           .multiprocessors = 48,
                           .op = ir::Primitive(ir::Op::kMatMulId),
                           .encoding = Encoding::kQ4_K,
                           .layout = Layout::kGgmlBlocks,
                           .rows_min = 2,
                           .rows_max = 4,
                           .k = 256,
                           .n = 64,
                           .implementation = "ggml.mul_mat_id.mmvq",
                           .rank = 0});
  const auto registry =
      std::move(ex::Registry::Create(kg::PlanningImplementations(), std::move(ranks)).value());
  for (const std::uint32_t rows : {2U, 4U, 5U}) {
    for (const std::uint64_t n : {64U, 128U}) {
      for (const bool glu : {false, true}) {
        SCOPED_TRACE(std::format("rows {} n {} glu {}", rows, n, glu));
        ir::Builder b;
        b.SetComponent(1);
        const llmp::format::TensorFormat expert{.encoding = Encoding::kQ4_K,
                                                .layout = Layout::kGgmlBlocks,
                                                .shape = ir::ShapeOf({256, n, 4})};
        const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
        const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, rows})));
        const auto xr = b.Reshape(x, ir::ShapeOf({256, 1, rows}));
        const auto gate = b.Weight(expert, {.component = 1, .role = 0});
        if (glu) {
          const auto up = b.Weight(expert, {.component = 1, .role = 1});
          b.Output(b.Glu(b.MatMulId(gate, xr, ids), b.MatMulId(up, xr, ids),
                         {.kind = ir::GluKind::kSwiGlu}));
        } else {
          b.Output(b.MatMulId(gate, xr, ids));
        }
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
        pl::Policy policy;
        policy.numerical_candidates = {pl::NumericalChange::kQ8VectorReduction};
        auto plan = pl::Plan(graph->Clone(), registry, MeasuredGb10(), policy);
        ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
        std::size_t mmvq = 0, vecq = 0;
        for (const auto& step : plan->steps) {
          const auto& name = registry.at(step.implementation).name;
          mmvq += name == "ggml.mul_mat_id.mmvq";
          vecq += name == "llmp.vecq.experts" || name == "llmp.vecq.experts_glu";
        }
        const bool measured = rows <= 4 && n == 64;
        EXPECT_EQ(mmvq, measured ? (glu ? 2U : 1U) : 0U);
        EXPECT_EQ(vecq, measured ? 0U : 1U);
      }
    }
  }
}

TEST(GgmlLowerTest, OrdinaryWideVectorRoutingKeepsRoutedSiblingAndGroupedProducts) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = RankedRegistry();
  for (const std::uint32_t rows : {5U, 8U}) {
    SCOPED_TRACE(rows);
    ir::Builder b;
    b.SetComponent(1);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
    const llmp::format::TensorFormat ordinary{.encoding = Encoding::kQ8_0,
                                              .layout = Layout::kGgmlBlocks,
                                              .shape = ir::ShapeOf({256, 64})};
    const auto w = b.Weight(ordinary, {.component = 1, .role = 0});
    auto expert = ordinary;
    expert.shape = ir::ShapeOf({256, 64, 2});
    const auto ew = b.Weight(expert, {.component = 1, .role = 1});
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1, rows})));
    b.Output(b.MatMul(w, x));
    b.Output(b.MatMulId(ew, b.Reshape(x, ir::ShapeOf({256, 1, rows})), ids));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    pl::Policy policy;
    policy.numerical_candidates = {pl::NumericalChange::kQ8VectorReduction};
    auto plan = pl::Plan(graph->Clone(), registry, MeasuredGb10(), policy);
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    std::size_t upstream = 0, routed = 0;
    for (const auto& step : plan->steps) {
      const auto& name = registry.at(step.implementation).name;
      upstream += name == "llmp.mmvq.prepared" || name == "ggml.mul_mat.mmvq";
      routed += name == "llmp.vecq.experts";
    }
    EXPECT_EQ(upstream, 1U);
    EXPECT_EQ(routed, 1U);

    // The grouped entry has an independent predicate and retains its paired
    // preparation/product recipe in the same physical token class.
    ir::Builder grouped;
    const auto gw = grouped.Weight({.encoding = Encoding::kQ8_0,
                                    .layout = Layout::kGgmlBlocks,
                                    .shape = ir::ShapeOf({256, 128})},
                                   {});
    const auto gx = grouped.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, 2, rows})));
    const auto product = grouped.MatMul(grouped.Reshape(gw, ir::ShapeOf({256, 64, 2})),
                                        grouped.Permute(gx, {0, 2, 1, 3}));
    grouped.Output(grouped.Cont(grouped.Permute(product, {0, 2, 1, 3}), ir::ShapeOf({128, rows})));
    auto gg = std::move(grouped).Finish();
    ASSERT_TRUE(gg) << (gg ? "" : gg.error().detail);
    const std::vector<ir::TensorId> staged{gx};
    auto gp = pl::Plan(gg->Clone(), registry, MeasuredGb10(), policy,
                       {.staged = staged, .written = kg::WrittenBytes});
    ASSERT_TRUE(gp) << (gp ? "" : gp.error().detail);
    EXPECT_EQ(std::ranges::count_if(gp->steps,
                                    [&](const auto& step) {
                                      return registry.at(step.implementation).name ==
                                             "llmp.vecq.grouped";
                                    }),
              1);
  }
}

// Explicit prepared IR exercises the native lowering contract without granting
// any model numerical qualification. These are the serving tail's actual input
// geometries, including the gate/up broadcast and the down product's slot rows.
// FP4 activations are the alias's lossy opt-in (D-130): only the policy's
// fp4_activations choice puts an explicit Q4 source request on products of
// FP4 weights; otherwise the request stays undefined, which the patched GGML
// packs to Q8_1. Other weights never carry the request. The MXFP8 choice
// (mxfp8_activations, G6a) puts an explicit F8 request on products of MXFP4
// weights only.
TEST(GgmlLowerTest, Fp4ActivationsAreRequestedOnlyByTheOptIn) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t k = 512, n = 256, experts = 8, used = 2, tokens = 64;
  using llmp::format::Layout;
  for (const auto& [encoding, layout] : {std::pair{Encoding::kMxfp4, Layout::kGgmlBlocks},
                                         std::pair{Encoding::kNvfp4, Layout::kGgmlNvfp4Blocks},
                                         std::pair{Encoding::kQ8_0, Layout::kGgmlBlocks}})
    for (const int mode : {0, 1, 2}) {  // none, fp4_activations, mxfp8_activations
      const bool opt_in = mode == 1;
      const bool mxfp8 = mode == 2;
      SCOPED_TRACE(std::format("encoding {} mode {}", static_cast<int>(encoding), mode));
      const bool fp4 = encoding == Encoding::kMxfp4 || encoding == Encoding::kNvfp4;
      ir::Builder b;
      // GGML-layout NVFP4 is admitted as expert products only
      // (ggml.mul_mat_id.nvfp4); the other encodings also take a dense one.
      const bool dense = encoding != Encoding::kNvfp4;
      if (dense) {
        const auto w =
            b.Input({.encoding = encoding, .layout = layout, .shape = ir::ShapeOf({k, n})});
        const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({k, tokens})));
        b.Output(b.MatMul(w, x));
      }
      const auto we =
          b.Input({.encoding = encoding, .layout = layout, .shape = ir::ShapeOf({k, n, experts})});
      const auto xe = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({k, 1, tokens})));
      const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({used, tokens})));
      b.Output(b.MatMulId(we, xe, ids));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
      std::vector<co::StepInput> inputs;
      for (const auto id : graph->inputs())
        inputs.push_back({.tensor = id, .kind = co::InputKind::kFeatures});
      auto step_graph = graph->Clone();
      ASSERT_TRUE(step_graph) << step_graph.error().detail;
      const co::StepGraph step{
          .graph = std::move(*step_graph), .inputs = std::move(inputs), .weights = {}, .state = {}};
      const pl::StepShape shape{
          .segments = {
              {.rows = static_cast<std::uint32_t>(tokens), .outputs = 0, .want_head = false}}};
      pl::Policy policy;
      policy.products.fp4_activations = opt_in;
      policy.products.mxfp8_activations = mxfp8;
      auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy, {.shape = &shape});
      ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
      EXPECT_EQ(plan->products.fp4_activations, opt_in);
      EXPECT_EQ(plan->products.mxfp8_activations, mxfp8);
      auto device = Device();
      device.quant =
          [](const ggml_tensor*) -> std::expected<kg::QuantMulMatPath, kg::KernelFailure> {
        return kg::QuantMulMatPath::kTile;
      };
      auto lowered = kg::LowerStep({*plan, step, shape, {}}, registry, device);
      ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
      std::size_t products = 0;
      for (const auto* node : lowered->nodes) {
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) continue;
        ++products;
        EXPECT_EQ(node->op_params[3], opt_in && fp4 ? static_cast<std::int32_t>(GGML_PREC_Q4)
                                      : mxfp8 && encoding == Encoding::kMxfp4
                                          ? static_cast<std::int32_t>(GGML_PREC_F8)
                                          : static_cast<std::int32_t>(GGML_PREC_UNDEFINED));
      }
      EXPECT_EQ(products, dense ? 2U : 1U);
    }
}

TEST(GgmlLowerTest, RoutedPreparedTailShapesPreserveBroadcastAndPerSlot) {
  const auto registry = PlanningRegistry();
  for (const bool per_slot : {false, true})
    for (const std::uint64_t tokens : {1U, 2U, 3U, 4U}) {
      SCOPED_TRACE(per_slot);
      SCOPED_TRACE(tokens);
      constexpr std::uint64_t used = 8, experts = 128;
      const std::uint64_t k = per_slot ? 704 : 2816, n = per_slot ? 2816 : 1408;
      ir::Builder b;
      const auto w = b.Input(
          {.encoding = per_slot ? llmp::format::Encoding::kQ5_1 : llmp::format::Encoding::kQ4_K,
           .layout = llmp::format::Layout::kGgmlBlocks,
           .shape = ir::ShapeOf({k, n, experts})});
      const auto x = b.Input(
          ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({k, per_slot ? used : 1, tokens})));
      const auto ids =
          b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({used, tokens})));
      const auto q8 =
          b.Prepare(x, llmp::format::Encoding::kQ8_1, llmp::format::Layout::kGgmlBlocks);
      b.Output(b.MatMulId(w, q8, ids));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
      std::vector<co::StepInput> inputs;
      for (const auto id : graph->inputs())
        inputs.push_back({.tensor = id, .kind = co::InputKind::kFeatures});
      auto step_graph = graph->Clone();
      ASSERT_TRUE(step_graph) << step_graph.error().detail;
      const co::StepGraph step{
          .graph = std::move(*step_graph), .inputs = std::move(inputs), .weights = {}, .state = {}};
      const pl::StepShape shape{
          .segments = {
              {.rows = static_cast<std::uint32_t>(tokens), .outputs = 0, .want_head = false}}};
      pl::Policy policy;
      policy.vector_rows = 4;
      auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
      ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
      auto lowered = kg::LowerStep({*plan, step, shape, {}}, registry, Device());
      ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
      std::size_t products = 0;
      for (const auto* node : lowered->nodes)
        if (kg::LlmpOpOf(node) == kg::LlmpOp::kVecQ) {
          ++products;
          EXPECT_EQ(kg::LlmpOpInt(node, 0), tokens);
          EXPECT_EQ(kg::LlmpOpInt(node, 1), per_slot ? 1 : 0);
          ASSERT_NE(node->src[1], nullptr);
          EXPECT_EQ(kg::LlmpOpInt(node->src[1], 1), tokens * (per_slot ? used : 1));
        }
      EXPECT_EQ(products, 1U);
    }
}

// D-092: selection honours a policy's row_invariant as it does a verify
// shape's (SelectionView), so the lowering must too: a policy-only
// row-invariant plan's llmp.vecq runs each token in its one-token
// configuration, whatever the step's shape says.
TEST(GgmlLowerTest, APolicyRowInvariantPlanLowersVecQOneTokenAtATime) {
  const auto registry = PlanningRegistry();
  for (const bool policy_invariant : {false, true}) {
    SCOPED_TRACE(policy_invariant);
    constexpr std::uint64_t k = 1024, n = 256, tokens = 4;
    ir::Builder b;
    const auto w = b.Input({.encoding = llmp::format::Encoding::kQ4_K,
                            .layout = llmp::format::Layout::kGgmlBlocks,
                            .shape = ir::ShapeOf({k, n})});
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({k, tokens})));
    const auto q8 = b.Prepare(x, llmp::format::Encoding::kQ8_1, llmp::format::Layout::kGgmlBlocks);
    b.Output(b.MatMul(w, q8));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    std::vector<co::StepInput> inputs;
    for (const auto id : graph->inputs())
      inputs.push_back({.tensor = id, .kind = co::InputKind::kFeatures});
    auto step_graph = graph->Clone();
    ASSERT_TRUE(step_graph) << step_graph.error().detail;
    const co::StepGraph step{
        .graph = std::move(*step_graph), .inputs = std::move(inputs), .weights = {}, .state = {}};
    // An ordinary (not row-invariant) shape: only the policy asks.
    const pl::StepShape shape{
        .segments = {
            {.rows = static_cast<std::uint32_t>(tokens), .outputs = 0, .want_head = false}}};
    const pl::Policy policy{.row_invariant = policy_invariant};
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy);
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    EXPECT_EQ(plan->row_invariant, policy_invariant);
    ASSERT_TRUE(std::ranges::any_of(plan->steps, [&](const pl::Selected& s) {
      return registry.at(s.implementation).name == "llmp.vecq.dense";
    }));
    auto lowered = kg::LowerStep({*plan, step, shape, {}}, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    std::size_t products = 0;
    for (const auto* node : lowered->nodes)
      if (kg::LlmpOpOf(node) == kg::LlmpOp::kVecQ) {
        ++products;
        EXPECT_EQ(kg::LlmpOpInt(node, 0), tokens);
        EXPECT_EQ(kg::VecQOneToken(node), policy_invariant);
      }
    EXPECT_EQ(products, 1U);
  }
}

TEST(GgmlLowerTest, PreparedGluPreservesExactFormulaAndRefusesUnsupportedKinds) {
  const auto registry = PlanningRegistry();
  for (const bool routed : {false, true})
    for (const auto kind :
         {ir::GluKind::kSwiGlu, ir::GluKind::kSwiGluClamp, ir::GluKind::kGeGluTanh}) {
      SCOPED_TRACE(routed);
      SCOPED_TRACE(static_cast<unsigned>(kind));
      constexpr std::uint64_t k = 256, n = 16, tokens = 3;
      ir::Builder b;
      const llmp::format::TensorFormat weights{.encoding = llmp::format::Encoding::kQ8_0,
                                               .layout = llmp::format::Layout::kGgmlBlocks,
                                               .shape = ir::ShapeOf({k, n, routed ? 128U : 1U})};
      const auto gate = b.Input(weights), up = b.Input(weights);
      const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({k, tokens})));
      const auto q8 =
          b.Prepare(x, llmp::format::Encoding::kQ8_1, llmp::format::Layout::kGgmlBlocks);
      const ir::GluParams glu{.kind = kind,
                              .limit = kind == ir::GluKind::kSwiGluClamp ? 0.7F : 0.0F};
      if (routed) {
        const auto ids = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({8, tokens})));
        b.Output(b.Fused(ir::FusedKind::kMatMulIdGlu, std::array{gate, up, q8, ids},
                         ir::MoeExpertsParams{.glu = glu, .hidden = n})[0]);
      } else {
        b.Output(b.Fused(ir::FusedKind::kMatMulGlu, std::array{gate, up, q8}, glu)[0]);
      }
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
      std::vector<co::StepInput> inputs;
      for (const auto id : graph->inputs())
        inputs.push_back({.tensor = id, .kind = co::InputKind::kFeatures});
      auto step_graph = graph->Clone();
      ASSERT_TRUE(step_graph) << step_graph.error().detail;
      const co::StepGraph step{
          .graph = std::move(*step_graph), .inputs = std::move(inputs), .weights = {}, .state = {}};
      const pl::StepShape shape{
          .segments = {
              {.rows = static_cast<std::uint32_t>(tokens), .outputs = 0, .want_head = false}}};
      auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
      ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
      auto lowered = kg::LowerStep({*plan, step, shape, {}}, registry, Device());
      ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
      std::size_t products = 0;
      for (const auto* node : lowered->nodes)
        if (kg::LlmpOpOf(node) == kg::LlmpOp::kVecQ) {
          ++products;
          const auto expected = kind == ir::GluKind::kSwiGlu      ? kg::VecQGlu::kSwiglu
                                : kind == ir::GluKind::kGeGluTanh ? kg::VecQGlu::kGeGlu
                                                                  : kg::VecQGlu::kSwigluClamp;
          EXPECT_EQ(kg::LlmpOpInt(node, 2), static_cast<std::int64_t>(expected));
          EXPECT_FLOAT_EQ(kg::LlmpOpFloat(node, 3), glu.limit);
        }
      EXPECT_EQ(products, 1U);
    }
}

TEST(GgmlLowerTest, RoutedPreparedCapabilityRefusesRepeatingSlotsAndUnsupportedGlu) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  std::array operands{
      ex::OperandFormat{.operand = 0,
                        .encoding = Encoding::kQ8_0,
                        .layout = Layout::kGgmlBlocks,
                        .ne = {64, 16, 128, 1}},
      ex::OperandFormat{.operand = 1,
                        .encoding = Encoding::kQ8_1,
                        .layout = Layout::kGgmlBlocks,
                        .ne = {64, 1, 3, 1}},
      ex::OperandFormat{
          .operand = 2, .encoding = Encoding::kI32, .layout = Layout::kDense, .ne = {8, 3, 1, 1}}};
  ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMulId),
                            .operands = operands,
                            .rows = 3,
                            .k = 64,
                            .n = 16,
                            .arch = kGb10,
                            .features = ex::FeaturesForArch(kGb10),
                            .policy = {.vector_rows = 4}};
  const auto routed = [&] {
    return std::ranges::any_of(ex::Candidates(registry, query), [&](std::size_t i) {
      return registry.at(i).name == "llmp.vecq.experts";
    });
  };
  EXPECT_TRUE(routed());
  operands[1].ne[1] = 8;
  EXPECT_TRUE(routed());
  operands[1].ne[1] = 2;  // valid modulo-slot IR, unsupported by this kernel
  EXPECT_FALSE(routed());
  operands[1].ne[1] = 1;
  operands[1].ne[2] = 2;
  EXPECT_FALSE(routed());
  operands[1].ne[2] = 3;
  operands[2].ne[1] = 2;
  EXPECT_FALSE(routed());
  operands[2].ne[1] = 3;
  query.rows = 5;
  EXPECT_FALSE(routed());  // policy's four-row boundary stays in force

  std::array glu_operands{operands[0], operands[0], operands[1]};
  glu_operands[0].ne[2] = glu_operands[1].ne[2] = 1;
  glu_operands[1].operand = 1;
  glu_operands[2].operand = 2;
  glu_operands[2].ne = {64, 3, 1, 1};
  query.op = ir::Fused(ir::FusedKind::kMatMulGlu);
  query.operands = glu_operands;
  query.rows = 3;
  const auto fused = [&] {
    return std::ranges::any_of(ex::Candidates(registry, query), [&](std::size_t i) {
      return registry.at(i).name == "llmp.vecq.glu";
    });
  };
  ir::GluParams params{.kind = ir::GluKind::kGeGluTanh};
  auto params_bytes = ir::ToBytes(params);
  query.params = params_bytes;
  EXPECT_TRUE(fused());
  params.kind = ir::GluKind::kGeGluErf;
  params_bytes = ir::ToBytes(params);
  query.params = params_bytes;
  EXPECT_FALSE(fused());
  params.kind = ir::GluKind::kGeGluTanh;
  params.limit = 1;
  params_bytes = ir::ToBytes(params);
  query.params = params_bytes;
  EXPECT_FALSE(fused());
  params.limit = 0;
  params.swapped = true;
  params_bytes = ir::ToBytes(params);
  query.params = params_bytes;
  EXPECT_FALSE(fused());
}

TEST(GgmlLowerTest, GroupedVecQRequiresClosedSourceRecipeAndPaysBothLaunches) {
  // 0: native, 1: disabled, 2: missing implementation, 3: input weight,
  // 4: a weight view, 5: excess tokens, 6: wrong permutation despite equal
  // dimensions, 7: another reader of the product, 8: one group.
  for (unsigned scenario = 0; scenario < 12; ++scenario) {
    SCOPED_TRACE(scenario);
    const std::uint64_t k = 64, n = 16;
    const std::uint64_t groups = scenario == 8 ? 1 : 3;
    const std::uint32_t tokens = scenario == 5 ? 17U : 3U;
    const auto registry = PlanningRegistry(true, scenario != 2,
                                           scenario == 9    ? kg::kQuantizeQ8Name
                                           : scenario == 10 ? kg::kVecQName
                                                            : std::string_view{});
    ir::Builder b;
    const llmp::format::TensorFormat format{.encoding = llmp::format::Encoding::kQ8_0,
                                            .layout = llmp::format::Layout::kGgmlBlocks,
                                            .shape = ir::ShapeOf({k, n * groups})};
    const auto leaf =
        scenario == 3 ? b.Input(format) : b.Weight(format, {.expert_array = scenario == 11});
    auto weight = leaf;
    if (scenario == 4) weight = b.View(leaf, format.shape, ir::NaturalStrides(format), 0);
    weight = b.Reshape(weight, ir::ShapeOf({k, n, groups}));
    const auto input =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({k, groups, tokens})));
    const auto shuffled = b.Permute(input, scenario == 6 ? std::array<std::uint8_t, 4>{0, 1, 2, 3}
                                                         : std::array<std::uint8_t, 4>{0, 2, 1, 3});
    const auto product = b.MatMul(weight, shuffled);
    if (scenario == 7) b.Output(product);
    b.Output(b.Cont(b.Permute(product, {0, 2, 1, 3}), ir::ShapeOf({n * groups, tokens})));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    co::StepGraph step{.graph = std::move(*graph),
                       .inputs = {{.tensor = input, .kind = co::InputKind::kFeatures}},
                       .weights = {},
                       .state = {}};
    if (scenario != 3)
      step.weights.push_back(
          {.tensor = leaf, .ref = {}, .parts = {{"weight", llmp::format::PartRole::kData}}});
    pl::Policy policy;
    // This operator diagnostic proposes the actual changed reduction; it is
    // not a full-model numerical qualification.
    policy.numerical_candidates = {pl::NumericalChange::kQ8VectorReduction};
    if (scenario == 1) policy.disabled = {"grouped_vecq"};
    pl::Canonicalize(policy);
    std::vector<ir::TensorId> staged{input};
    if (scenario == 3) staged.push_back(leaf);
    const pl::StepShape shape{.segments = {{.rows = tokens, .outputs = 0, .want_head = false}}};
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                         {.staged = staged, .written = kg::WrittenBytes});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    const bool native = scenario == 0;
    EXPECT_EQ(std::ranges::count_if(plan->graph.nodes(),
                                    [](const auto& node) {
                                      return node.key == ir::Fused(ir::FusedKind::kGroupedMatMul);
                                    }),
              native ? 1 : 0);
    if (!native) continue;
    for (const auto& node : plan->graph.nodes())
      if (node.key == ir::Fused(ir::FusedKind::kGroupedMatMul)) {
        const auto bytes = kg::WrittenBytes(plan->graph, node.out[0]);
        EXPECT_GT(bytes, n * groups * tokens * sizeof(float));
        EXPECT_GE(plan->placement.extent, bytes);
      }
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    ASSERT_EQ(lowered->plan.steps.size(), 3U);
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kQuantizeQ8Name);
    EXPECT_EQ(lowered->plan.steps[1].implementation, kg::kVecQName);
    EXPECT_EQ(lowered->plan.steps[2].implementation, kg::kContName);
  }
}

TEST(GgmlLowerTest, DirectGroupedVecQRequiresPolicySourceAuthorityAndBothLaunches) {
  // Native direct2D reshape, default-off, quantized Input, direct3D Weight,
  // missing quantizer, missing VecQ, and expert-array WeightRef.
  for (unsigned scenario = 0; scenario < 7; ++scenario) {
    SCOPED_TRACE(scenario);
    const auto registry = PlanningRegistry(true, true,
                                           scenario == 4   ? kg::kQuantizeQ8Name
                                           : scenario == 5 ? kg::kVecQName
                                                           : std::string_view{});
    ir::Builder b;
    llmp::format::TensorFormat format{
        .encoding = llmp::format::Encoding::kQ8_0,
        .layout = llmp::format::Layout::kGgmlBlocks,
        .shape = scenario == 3 ? ir::ShapeOf({64, 16, 3}) : ir::ShapeOf({64, 48})};
    const auto leaf =
        scenario == 2 ? b.Input(format) : b.Weight(format, {.expert_array = scenario == 6});
    const auto weight = scenario == 3 ? leaf : b.Reshape(leaf, ir::ShapeOf({64, 16, 3}));
    const auto input = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({64, 3, 3})));
    b.Output(
        b.Fused(ir::FusedKind::kGroupedMatMul, std::array{weight, input}, ir::ProductParams{})[0]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    pl::Policy policy;
    if (scenario == 1) policy.disabled = {"grouped_vecq"};
    pl::Canonicalize(policy);
    std::vector<ir::TensorId> staged{input};
    if (scenario == 2) staged.push_back(leaf);
    auto plan = pl::Plan(std::move(*graph), registry, Gb10(), policy,
                         {.staged = staged, .written = kg::WrittenBytes});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    const bool admitted = scenario == 0 || scenario == 3;
    EXPECT_EQ(std::ranges::count_if(plan->graph.nodes(),
                                    [](const auto& node) {
                                      return node.key == ir::Fused(ir::FusedKind::kGroupedMatMul);
                                    }),
              admitted ? 1 : 0);
    if (!admitted) {
      EXPECT_GT(std::ranges::count_if(
                    plan->graph.nodes(),
                    [](const auto& node) { return node.key == ir::Primitive(ir::Op::kMatMul); }),
                0);
    }
  }
}

TEST(GgmlLowerTest, UngatedExpertCombineRequiresOptInAndFallsBackCompletely) {
  for (const std::uint32_t rows : {1U, 3U, 8U, 9U, 65535U, 65536U}) {
    for (const bool padded_ids : {false, true})
      for (const bool direct : {false, true}) {
        for (const unsigned mode : {0U, 1U, 2U}) {
          SCOPED_TRACE(rows);
          SCOPED_TRACE(direct);
          SCOPED_TRACE(padded_ids);
          SCOPED_TRACE(mode);
          const auto registry = PlanningRegistry(true, true, mode == 2 ? kg::kDsv4CombineName : "");
          pl::Policy policy;
          if (mode == 0) policy.disabled = {"moe_combine"};
          pl::Canonicalize(policy);
          ir::Builder b;
          const auto down =
              b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({16, 6, rows})));
          const auto ids_root = b.Input(
              ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({padded_ids ? 256U : 6U, rows})));
          const auto ids = padded_ids ? b.View(ids_root, ir::ShapeOf({6, rows}),
                                               {4, 1024, 1024ULL * rows, 1024ULL * rows}, 0)
                                      : ids_root;
          const auto weights =
              b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({6, rows})));
          const auto shared =
              b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({16, rows})));
          const std::array inputs = {down, ids_root, weights, shared};
          const std::array sources = {down, ids, weights, shared};
          b.Output(direct ? b.Fused(ir::FusedKind::kMoeCombine, sources)[0]
                          : b.Add(b.ExpertReduce(down, weights, ids, {}), shared));
          b.Output(ids);
          auto graph = std::move(b).Finish();
          ASSERT_TRUE(graph);
          co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
          for (auto input : inputs)
            step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
          const pl::StepShape shape{.segments = {{.rows = rows, .outputs = 0, .want_head = false}}};
          auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                               {.staged = std::vector<ir::TensorId>(inputs.begin(), inputs.end()),
                                .written = kg::WrittenBytes,
                                .within = kg::WithinRoot});
          ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
          const kn::Addresses addresses{};
          auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
          ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
          const bool native = mode == 1 && rows <= 65535;
          EXPECT_EQ(std::ranges::count_if(lowered->plan.steps,
                                          [](const auto& item) {
                                            return item.implementation == kg::kDsv4CombineName;
                                          }),
                    native ? 1 : 0);
          ASSERT_EQ(lowered->keep.size(), 2U);
          EXPECT_EQ(ggml_nbytes(lowered->keep[0]), 16U * rows * 4U);
          EXPECT_EQ(lowered->keep[1]->nb[0], 4U);
          EXPECT_EQ(lowered->keep[1]->nb[1], padded_ids ? 1024U : 24U);
          EXPECT_EQ(ggml_nbytes(lowered->keep[1]), (padded_ids ? 1024U : 24U) * (rows - 1U) + 24U);
          if (native) {
            ASSERT_EQ(lowered->plan.steps.size(), 1U);
            EXPECT_EQ(kg::LlmpOpInt(lowered->keep[0], 0), 1);
            EXPECT_EQ(lowered->keep[0]->src[1]->ne[0], 6);
          }
        }
      }
  }
}

TEST(GgmlLowerTest, UngatedExpertCombineOnlyIgnoresUnusedSingleColumnIdPitches) {
  const auto registry = PlanningRegistry();
  pl::Policy policy;
  policy.enabled = {"moe_combine"};
  pl::Canonicalize(policy);
  const pl::SelectionView selection(registry, Gb10(), policy, false, false);
  const auto tensor = [](llmp::format::Encoding encoding,
                         std::initializer_list<std::uint64_t> shape) {
    ir::TensorDesc t{.format = ir::Dense(encoding, ir::ShapeOf(shape))};
    t.nb = ir::NaturalStrides(t.format);
    return t;
  };
  for (const std::uint64_t used : {1U, 6U, 32U}) {
    SCOPED_TRACE(used);
    auto down = tensor(llmp::format::Encoding::kF32, {4096, used, 1});
    auto ids = tensor(llmp::format::Encoding::kI32, {used, 1});
    auto weights = tensor(llmp::format::Encoding::kF32, {used, 1});
    auto shared = tensor(llmp::format::Encoding::kF32, {4096, 1});
    auto output = shared;
    const std::array<const ir::TensorDesc*, 4> inputs{&down, &ids, &weights, &shared};
    const std::array<const ir::TensorDesc*, 1> outputs{&output};
    const auto accepts = [&] {
      const auto candidates =
          selection.Candidates(ir::Fused(ir::FusedKind::kMoeCombine), inputs, outputs, {});
      return std::ranges::any_of(candidates, [&](const auto candidate) {
        return registry.at(candidate).name == kg::kDsv4CombineName;
      });
    };
    ASSERT_TRUE(accepts());
    ids.nb = {4, 1024, 1024, 1024};  // Exact first-six-of256 learned-sort view.
    ASSERT_TRUE(accepts());
    ids.nb[0] = 8;
    EXPECT_FALSE(accepts());
    ids.nb[0] = 4;
    ids.view_offset = 2;
    EXPECT_FALSE(accepts());
    ids.view_offset = std::numeric_limits<std::uint64_t>::max() - 3;
    EXPECT_FALSE(accepts());  // Aligned offset, overflowing accessed I32 footprint.
    ids.view_offset = 4;
    EXPECT_TRUE(accepts());
    ids.view_offset = 0;
    weights.nb[1] += 4;
    EXPECT_FALSE(accepts());  // No relaxation for any other operand.
    weights.nb[1] -= 4;
    ids.format.encoding = llmp::format::Encoding::kF32;
    EXPECT_FALSE(accepts());
    ids.format.encoding = llmp::format::Encoding::kI32;
    down = tensor(llmp::format::Encoding::kF32, {4096, used, 2});
    ids = tensor(llmp::format::Encoding::kI32, {used, 2});
    weights = tensor(llmp::format::Encoding::kF32, {used, 2});
    shared = tensor(llmp::format::Encoding::kF32, {4096, 2});
    output = shared;
    ASSERT_TRUE(accepts());
    ids.nb = {4, 1024, 2048, 2048};
    EXPECT_TRUE(accepts());  // Strided column view across tokens is valid.
    ids.nb = {4, 1024, 1024, 1024};
    EXPECT_FALSE(accepts());  // Overlapping token rows are rejected.
  }
}

TEST(GgmlLowerTest, UngatedExpertCombineKeepsExistingGatedRecipe) {
  const auto registry = PlanningRegistry();
  pl::Policy policy;
  policy.enabled = {"moe_combine"};
  pl::Canonicalize(policy);
  for (const std::uint32_t rows : {3U, 9U, 512U})
    for (const bool direct : {false, true}) {
      SCOPED_TRACE(rows);
      SCOPED_TRACE(direct);
      ir::Builder b;
      const auto down =
          b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({16, 6, rows})));
      const auto ids = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({6, rows})));
      const auto weights = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({6, rows})));
      const auto shared = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({16, rows})));
      const auto gate = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1, rows})));
      const std::array inputs = {down, ids, weights, shared, gate};
      b.Output(direct ? b.Fused(ir::FusedKind::kMoeCombine, inputs)[0]
                      : b.Add(b.ExpertReduce(down, weights, ids, {}),
                              b.Mul(shared, b.Unary(gate, ir::UnaryFn::kSigmoid))));
      b.Output(ids);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph);
      co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
      for (auto input : inputs)
        step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
      const pl::StepShape shape{.segments = {{.rows = rows, .outputs = 0, .want_head = false}}};
      auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                           {.staged = std::vector<ir::TensorId>(inputs.begin(), inputs.end()),
                            .written = kg::WrittenBytes,
                            .within = kg::WithinRoot});
      ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
      const kn::Addresses addresses{};
      auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
      ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
      ASSERT_EQ(lowered->plan.steps.size(), 1U);
      EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kMoeCombineName);
      ASSERT_EQ(lowered->keep.size(), 2U);
      EXPECT_EQ(kg::LlmpOpOf(lowered->keep[0]), kg::LlmpOp::kMoeCombine);
      EXPECT_EQ(lowered->keep[0]->src[4]->ne[0], 1);
    }
}

TEST(GgmlLowerTest, UngatedExpertCombineChecksPackedBackingAlignmentAndAliases) {
  auto arena = kg::TensorArena::Create(16);
  ASSERT_TRUE(arena);
  auto* c = arena->context();
  auto* down = ggml_new_tensor_3d(c, GGML_TYPE_F32, 16, 6, 3);
  auto* weights = ggml_new_tensor_2d(c, GGML_TYPE_F32, 6, 3);
  auto* shared = ggml_new_tensor_2d(c, GGML_TYPE_F32, 16, 3);
  auto* result = kg::CombineSelectedWeights(c, down, weights, shared);
  kg::TensorArena::Bind(down, 0x100000);
  kg::TensorArena::Bind(weights, 0x200000);
  kg::TensorArena::Bind(shared, 0x300000);
  kg::TensorArena::Bind(result, 0x400000);
  ASSERT_TRUE(kg::CheckDsv4Combine(result));
  for (auto* operand : {down, weights, shared, result}) {
    const auto address = reinterpret_cast<std::uintptr_t>(operand->data);
    kg::TensorArena::Bind(operand, address + 1);
    EXPECT_FALSE(kg::CheckDsv4Combine(result));
    kg::TensorArena::Bind(operand, address);
    ASSERT_TRUE(kg::CheckDsv4Combine(result));
    operand->nb[1] += 4;
    EXPECT_FALSE(kg::CheckDsv4Combine(result));
    operand->nb[1] -= 4;
    ASSERT_TRUE(kg::CheckDsv4Combine(result));
  }
  for (auto* input : {down, weights, shared}) {
    kg::TensorArena::Bind(result, reinterpret_cast<std::uintptr_t>(input->data));
    EXPECT_FALSE(kg::CheckDsv4Combine(result));
  }
  kg::TensorArena::Bind(result, 0x400000);
  ASSERT_TRUE(kg::CheckDsv4Combine(result));
  down->ne[3] = 2;
  EXPECT_FALSE(kg::CheckDsv4Combine(result));
  down->ne[3] = 1;
  weights->type = GGML_TYPE_I32;
  EXPECT_FALSE(kg::CheckDsv4Combine(result));
}

TEST(GgmlLowerTest, BiasedRouteNativeChecksRejectInvalidPhysicalAndParameterContracts) {
  auto arena = kg::TensorArena::Create(32);
  ASSERT_TRUE(arena);
  auto* c = arena->context();
  auto* logits = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 3);
  auto* ids = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
  auto* route = kg::RouteBiasedTopK(c, logits, ids, 6, true, 1.5F);
  kg::TensorArena::Bind(logits, 0x100000);
  kg::TensorArena::Bind(ids, 0x200000);
  kg::TensorArena::Bind(route, 0x300000);
  ASSERT_TRUE(kg::CheckDsv4Route(route));
  for (auto* operand : {logits, ids, route}) {
    const auto address = reinterpret_cast<std::uintptr_t>(operand->data);
    kg::TensorArena::Bind(operand, address + 1);
    EXPECT_FALSE(kg::CheckDsv4Route(route));
    kg::TensorArena::Bind(operand, address);
    ASSERT_TRUE(kg::CheckDsv4Route(route));
  }
  kg::TensorArena::Bind(logits, UINT64_MAX - 3);
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  kg::TensorArena::Bind(logits, 0x100000);
  kg::TensorArena::Bind(route, 0x200000);
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  kg::TensorArena::Bind(route, 0x300000);
  ids->type = GGML_TYPE_I32;
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  ids->type = GGML_TYPE_F32;
  route->type = GGML_TYPE_F32;
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  route->type = GGML_TYPE_I32;
  ids->nb[1] += 4;
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  ids->nb[1] -= 4;
  kg::TensorArena::Bind(route, 0x100000);
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  kg::TensorArena::Bind(route, 0x300000);
  route->src[2] = ids;
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  route->src[2] = nullptr;
  ASSERT_TRUE(kg::CheckDsv4Route(route));
  for (const auto [index, value] :
       std::array<std::pair<std::size_t, std::int32_t>, 4>{{{1, 2}, {2, 0}, {3, 0}, {4, 4}}}) {
    const auto original = route->op_params[8 + index];
    route->op_params[8 + index] = value;
    EXPECT_FALSE(kg::CheckDsv4Route(route));
    route->op_params[8 + index] = original;
  }
  const auto scale = route->op_params[11];
  for (const float value :
       {-1.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    std::memcpy(&route->op_params[11], &value, sizeof(value));
    EXPECT_FALSE(kg::CheckDsv4Route(route));
  }
  route->op_params[11] = scale;
  ASSERT_TRUE(kg::CheckDsv4Route(route));
  auto* down = ggml_new_tensor_3d(c, GGML_TYPE_F32, 16, 6, 3);
  auto* shared = ggml_new_tensor_2d(c, GGML_TYPE_F32, 16, 3);
  auto* combine = kg::Dsv4Combine(c, down, route, shared);
  kg::TensorArena::Bind(down, 0x400000);
  kg::TensorArena::Bind(shared, 0x500000);
  kg::TensorArena::Bind(combine, 0x600000);
  EXPECT_FALSE(kg::CheckDsv4Combine(combine));  // legacy consumer expects interleaved rows
}

TEST(GgmlLowerTest, BiasedRouteRequiresOptInAndPaysBothPackedOutputPlanes) {
  for (const std::uint32_t rows : {1U, 3U, 16U, 17U, 512U}) {
    for (const unsigned mode : {0U, 1U, 2U, 3U}) {
      SCOPED_TRACE(rows);
      SCOPED_TRACE(mode);
      const auto registry = PlanningRegistry(true, true, mode == 2 ? kg::kDsv4RouteName : "");
      pl::Policy policy;
      if (mode == 0) policy.disabled = {"biased_route"};
      if (mode == 3) policy.disabled = {"route_reduce"};
      pl::Canonicalize(policy);
      ir::Builder b;
      const auto logits =
          b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({256, rows})));
      const auto ids = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({256})));
      const auto route = b.Route(logits, ids, {}, {},
                                 {.kind = ir::RouteKind::kSqrtSoftplusBias,
                                  .normalize = true,
                                  .experts = 256,
                                  .used = 6,
                                  .scale = 1.5F});
      b.Output(route[0]);
      b.Output(route[1]);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph);
      EXPECT_EQ(kg::WrittenBytes(*graph, route[0]), rows <= 16 ? 2U * 6U * rows * 4U : 0U);
      EXPECT_EQ(kg::WithinRoot(*graph, route[1]), rows <= 16 ? route[0] : ir::TensorId{});
      co::StepGraph step{.graph = std::move(*graph),
                         .inputs = {{.tensor = logits, .kind = co::InputKind::kFeatures},
                                    {.tensor = ids, .kind = co::InputKind::kFeatures}},
                         .weights = {},
                         .state = {}};
      const pl::StepShape shape{.segments = {{.rows = rows, .outputs = 0, .want_head = false}}};
      auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                           {.staged = std::vector<ir::TensorId>{logits, ids},
                            .written = kg::WrittenBytes,
                            .within = kg::WithinRoot});
      ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
      const kn::Addresses addresses{};
      auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
      ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
      const bool native = mode == 1 && rows <= 16;
      EXPECT_EQ(std::ranges::count_if(
                    lowered->plan.steps,
                    [](const auto& entry) { return entry.implementation == kg::kDsv4RouteName; }),
                native ? 1 : 0);
      ASSERT_EQ(lowered->keep.size(), 2U);
      const auto ids_leaf = std::ranges::find(lowered->leaves, ids, &kg::LoweredLeaf::primitive);
      ASSERT_NE(ids_leaf, lowered->leaves.end());
      EXPECT_EQ(std::ranges::count(lowered->leaves, ids, &kg::LoweredLeaf::primitive), 1);
      if (native) {
        ASSERT_EQ(lowered->plan.steps.size(), 1U);
        const auto* out_ids = lowered->keep[0];
        const auto* weights = lowered->keep[1];
        EXPECT_EQ(out_ids->type, GGML_TYPE_I32);
        EXPECT_EQ(weights->type, GGML_TYPE_F32);
        EXPECT_EQ(out_ids->view_src, weights->view_src);
        EXPECT_EQ(out_ids->view_offs, 0U);
        EXPECT_EQ(weights->view_offs, 6U * rows * 4U);
        EXPECT_EQ(ggml_nbytes(out_ids->view_src), 2U * 6U * rows * 4U);
        EXPECT_EQ(out_ids->nb[1], 24U);
        EXPECT_EQ(weights->nb[1], 24U);
      }
    }
  }
}

TEST(GgmlLowerTest, BiasedRouteRejectsUnsupportedSourcesAndPhysicalContracts) {
  const auto registry = PlanningRegistry();
  pl::Policy policy;
  policy.enabled = {"biased_route"};
  pl::Canonicalize(policy);
  const pl::SelectionView selection(registry, Gb10(), policy, false, false);
  const auto tensor = [](llmp::format::Encoding encoding, std::uint64_t width, std::uint64_t rows) {
    ir::TensorDesc t{.format = ir::Dense(encoding, ir::ShapeOf({width, rows}))};
    t.nb = ir::NaturalStrides(t.format);
    return t;
  };
  auto logits = tensor(llmp::format::Encoding::kF32, 256, 3);
  auto ids = tensor(llmp::format::Encoding::kF32, 256, 1);
  auto out = tensor(llmp::format::Encoding::kI32, 6, 3);
  auto weights = tensor(llmp::format::Encoding::kF32, 6, 3);
  std::array<const ir::TensorDesc*, 4> inputs{&logits, &ids, nullptr, nullptr};
  const std::array<const ir::TensorDesc*, 2> outputs{&out, &weights};
  ir::RouteParams params{.kind = ir::RouteKind::kSqrtSoftplusBias,
                         .normalize = true,
                         .experts = 256,
                         .used = 6,
                         .scale = 1.5F};
  const auto accepts = [&] {
    return !selection
                .Candidates(ir::Primitive(ir::Op::kRoute), inputs, outputs,
                            std::as_bytes(std::span(&params, 1)))
                .empty();
  };
  ASSERT_TRUE(accepts());
  inputs[2] = &logits;
  EXPECT_FALSE(accepts());
  inputs[2] = nullptr;
  inputs[3] = &ids;
  EXPECT_FALSE(accepts());
  inputs[3] = nullptr;
  ids.nb[1] += 4;
  EXPECT_FALSE(accepts());
  ids.nb[1] -= 4;
  weights.view_offset = 4;
  EXPECT_FALSE(accepts());
  weights.view_offset = 0;
  weights.format.encoding = llmp::format::Encoding::kI32;
  EXPECT_FALSE(accepts());
  weights.format.encoding = llmp::format::Encoding::kF32;
  params.experts = 128;
  EXPECT_FALSE(accepts());
  params.experts = 256;
  params.used = 33;
  EXPECT_FALSE(accepts());
  params.used = 6;
  params.scale = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(accepts());
  params.scale = 1.5F;
  logits = tensor(llmp::format::Encoding::kF32, 256, 17);
  out = tensor(llmp::format::Encoding::kI32, 6, 17);
  weights = tensor(llmp::format::Encoding::kF32, 6, 17);
  EXPECT_FALSE(accepts());
}

TEST(GgmlLowerTest, BiasedRouteBindsOwnedBiasAndRejectsChangedSource) {
  const auto registry = PlanningRegistry();
  ir::Builder b;
  const auto logits = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({256, 3})));
  const auto bias = b.Weight(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({256})), {});
  const auto out = b.Route(logits, bias, {}, {},
                           {.kind = ir::RouteKind::kSqrtSoftplusBias,
                            .normalize = true,
                            .experts = 256,
                            .used = 6,
                            .scale = 1.5F});
  b.Output(out[0]);
  b.Output(out[1]);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph);
  co::StepGraph step{
      .graph = std::move(*graph),
      .inputs = {{.tensor = logits, .kind = co::InputKind::kFeatures}},
      .weights = {{.tensor = bias, .ref = {}, .parts = {{"bias", llmp::format::PartRole::kData}}}},
      .state = {}};
  pl::Policy policy;
  policy.enabled = {"biased_route"};
  pl::Canonicalize(policy);
  const pl::StepShape shape{.segments = {{.rows = 3, .outputs = 0, .want_head = false}}};
  auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                       {.staged = std::vector<ir::TensorId>{logits},
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot});
  ASSERT_TRUE(plan);
  const kn::Addresses addresses{
      .weight = [](const ir::WeightRef& ref, llmp::format::PartRole part) -> std::uint64_t {
        return ref == ir::WeightRef{} && part == llmp::format::PartRole::kData ? 0x100000U : 0;
      },
      .weight_rows = {},
      .state = {},
      .save = {},
      .activations = 0x200000U,
      .activation_bytes = plan->placement.extent};
  auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
  ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
  ASSERT_EQ(lowered->plan.steps.size(), 1U);
  const auto* route = lowered->keep[0]->view_src;
  ASSERT_NE(route, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(route->src[1]->data), 0x100000U);
  EXPECT_EQ(kg::LlmpOpInt(route, 4), 2);
  step.weights[0].parts[0].second = llmp::format::PartRole::kBlockScales;
  EXPECT_FALSE(kg::LowerStep({*plan, step, shape, addresses}, registry, Device()));
}

TEST(GgmlLowerTest, SelectedHashRouteNativeChecksRejectAliasesAndLegacyCombine) {
  auto arena = kg::TensorArena::Create(32);
  ASSERT_TRUE(arena);
  auto* c = arena->context();
  auto* logits = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 3);
  auto* ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 6, 3);
  auto* route = kg::RouteSelectedIds(c, logits, ids, 6, true, 0x1p-14F, 1.5F);
  kg::TensorArena::Bind(logits, 0x100000);
  kg::TensorArena::Bind(ids, 0x200000);
  kg::TensorArena::Bind(route, 0x300000);
  ASSERT_TRUE(kg::CheckDsv4Route(route));
  for (auto* operand : {logits, ids, route}) {
    const auto address = reinterpret_cast<std::uintptr_t>(operand->data);
    kg::TensorArena::Bind(operand, address + 1);
    EXPECT_FALSE(kg::CheckDsv4Route(route));
    kg::TensorArena::Bind(operand, address);
    ASSERT_TRUE(kg::CheckDsv4Route(route));
  }
  ids->nb[1] += 4;
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  ids->nb[1] -= 4;
  kg::TensorArena::Bind(route, 0x100000);
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  kg::TensorArena::Bind(route, 0x300000);
  route->src[2] = ids;
  EXPECT_FALSE(kg::CheckDsv4Route(route));
  route->src[2] = nullptr;
  ASSERT_TRUE(kg::CheckDsv4Route(route));
  auto* down = ggml_new_tensor_3d(c, GGML_TYPE_F32, 16, 6, 3);
  auto* shared = ggml_new_tensor_2d(c, GGML_TYPE_F32, 16, 3);
  auto* combine = kg::Dsv4Combine(c, down, route, shared);
  kg::TensorArena::Bind(down, 0x400000);
  kg::TensorArena::Bind(shared, 0x500000);
  kg::TensorArena::Bind(combine, 0x600000);
  EXPECT_FALSE(kg::CheckDsv4Combine(combine));  // legacy consumer expects interleaved rows
}

TEST(GgmlLowerTest, SelectedHashRouteRequiresOptInAndPaysBothPackedOutputPlanes) {
  for (const std::uint32_t rows : {1U, 3U, 8U, 9U, 512U}) {
    for (const unsigned mode : {0U, 1U, 2U, 3U}) {
      SCOPED_TRACE(rows);
      SCOPED_TRACE(mode);
      const auto registry = PlanningRegistry(true, true, mode == 2 ? kg::kDsv4RouteName : "");
      pl::Policy policy;
      if (mode == 0) policy.disabled = {"hash_route"};
      if (mode == 3) policy.disabled = {"route_reduce"};
      pl::Canonicalize(policy);
      ir::Builder b;
      const auto logits =
          b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({256, rows})));
      const auto ids = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({6, rows})));
      const auto route = b.Route(logits, {}, ids, {},
                                 {.kind = ir::RouteKind::kHash,
                                  .normalize = true,
                                  .experts = 256,
                                  .used = 6,
                                  .scale = 1.5F});
      b.Output(route[0]);
      b.Output(route[1]);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph);
      EXPECT_EQ(kg::WrittenBytes(*graph, route[0]), 2U * 6U * rows * 4U);
      EXPECT_EQ(kg::WithinRoot(*graph, route[1]), route[0]);
      co::StepGraph step{.graph = std::move(*graph),
                         .inputs = {{.tensor = logits, .kind = co::InputKind::kFeatures},
                                    {.tensor = ids, .kind = co::InputKind::kFeatures}},
                         .weights = {},
                         .state = {}};
      const pl::StepShape shape{.segments = {{.rows = rows, .outputs = 0, .want_head = false}}};
      auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                           {.staged = std::vector<ir::TensorId>{logits, ids},
                            .written = kg::WrittenBytes,
                            .within = kg::WithinRoot});
      ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
      const kn::Addresses addresses{};
      auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
      ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
      const bool native = mode == 1 && rows <= 8;
      EXPECT_EQ(std::ranges::count_if(
                    lowered->plan.steps,
                    [](const auto& entry) { return entry.implementation == kg::kDsv4RouteName; }),
                native ? 1 : 0);
      ASSERT_EQ(lowered->keep.size(), 2U);
      const auto ids_leaf = std::ranges::find(lowered->leaves, ids, &kg::LoweredLeaf::primitive);
      ASSERT_NE(ids_leaf, lowered->leaves.end());
      EXPECT_EQ(std::ranges::count(lowered->leaves, ids, &kg::LoweredLeaf::primitive), 1);
      if (!native) {
        EXPECT_EQ(plan->tensors.at(route[0].v), plan->tensors.at(ids.v));
        EXPECT_EQ(lowered->keep[0], ids_leaf->tensor);
      }
      if (native) {
        ASSERT_EQ(lowered->plan.steps.size(), 1U);
        const auto* out_ids = lowered->keep[0];
        const auto* weights = lowered->keep[1];
        EXPECT_EQ(out_ids->type, GGML_TYPE_I32);
        EXPECT_EQ(weights->type, GGML_TYPE_F32);
        EXPECT_EQ(out_ids->view_src, weights->view_src);
        EXPECT_EQ(out_ids->view_offs, 0U);
        EXPECT_EQ(weights->view_offs, 6U * rows * 4U);
        EXPECT_EQ(ggml_nbytes(out_ids->view_src), 2U * 6U * rows * 4U);
        EXPECT_EQ(out_ids->nb[1], 24U);
        EXPECT_EQ(weights->nb[1], 24U);
      }
    }
  }
}

TEST(GgmlLowerTest, SelectedHashRouteRejectsUnsupportedSourcesAndPhysicalContracts) {
  const auto registry = PlanningRegistry();
  pl::Policy policy;
  policy.enabled = {"hash_route"};
  pl::Canonicalize(policy);
  const pl::SelectionView selection(registry, Gb10(), policy, false, false);
  const auto tensor = [](llmp::format::Encoding encoding, std::uint64_t width, std::uint64_t rows) {
    ir::TensorDesc t{.format = ir::Dense(encoding, ir::ShapeOf({width, rows}))};
    t.nb = ir::NaturalStrides(t.format);
    return t;
  };
  auto logits = tensor(llmp::format::Encoding::kF32, 256, 3);
  auto ids = tensor(llmp::format::Encoding::kI32, 6, 3);
  auto out = ids;
  auto weights = tensor(llmp::format::Encoding::kF32, 6, 3);
  std::array<const ir::TensorDesc*, 4> inputs{&logits, nullptr, &ids, nullptr};
  const std::array<const ir::TensorDesc*, 2> outputs{&out, &weights};
  ir::RouteParams params{
      .kind = ir::RouteKind::kHash, .normalize = true, .experts = 256, .used = 6, .scale = 1.5F};
  const auto accepts = [&] {
    return !selection
                .Candidates(ir::Primitive(ir::Op::kRoute), inputs, outputs,
                            std::as_bytes(std::span(&params, 1)))
                .empty();
  };
  ASSERT_TRUE(accepts());
  inputs[1] = &logits;
  EXPECT_FALSE(accepts());
  inputs[1] = nullptr;
  inputs[3] = &ids;
  EXPECT_FALSE(accepts());
  inputs[3] = nullptr;
  ids.nb[1] += 4;
  EXPECT_FALSE(accepts());
  ids.nb[1] -= 4;
  weights.view_offset = 4;
  EXPECT_FALSE(accepts());
  weights.view_offset = 0;
  weights.format.encoding = llmp::format::Encoding::kI32;
  EXPECT_FALSE(accepts());
  weights.format.encoding = llmp::format::Encoding::kF32;
  params.experts = 128;
  EXPECT_FALSE(accepts());
  params.experts = 256;
  params.used = 33;
  EXPECT_FALSE(accepts());
  params.used = 6;
  params.scale = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(accepts());
  params.scale = 1.5F;
  logits = tensor(llmp::format::Encoding::kF32, 256, 65536);
  ids = tensor(llmp::format::Encoding::kI32, 6, 65536);
  out = ids;
  weights = tensor(llmp::format::Encoding::kF32, 6, 65536);
  EXPECT_FALSE(accepts());
}

TEST(GgmlLowerTest, StandaloneHcPostKeepsNativeAndMissingImplementationDecomposes) {
  for (bool native : {true, false}) {
    SCOPED_TRACE(native);
    auto registry = PlanningRegistry(native);
    ir::Builder b;
    const auto y = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({17, 3})));
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({17, 4, 3})));
    const auto post = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({4, 3})));
    const auto comb = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({4, 4, 3})));
    b.Output(b.HcPost(y, x, post, comb, {.streams = 4}));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
    const std::vector<ir::TensorId> staged{y, x, post, comb};
    for (auto tensor : staged)
      step.inputs.push_back({.tensor = tensor, .kind = co::InputKind::kFeatures});
    const pl::StepShape shape{.segments = {{.rows = 3, .outputs = 0, .want_head = false}}};
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                         {.staged = staged, .written = kg::WrittenBytes});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    EXPECT_EQ(lowered->plan.steps.size(), native ? 1U : 39U);
    EXPECT_EQ(
        std::ranges::count_if(lowered->plan.steps,
                              [](const auto& s) { return s.implementation == kg::kHcPostName; }),
        native ? 1 : 0);
    if (native) EXPECT_EQ(lowered->nodes.back()->op, GGML_OP_DSV4_HC_POST);
  }
}

TEST(GgmlLowerTest, UnsupportedHcPostFormsStillLowerThroughPrimitives) {
  for (const std::uint32_t streams : {3U, 4U}) {
    // Three streams with a missing implementation, or four without one.
    const bool has_comb = streams == 3;
    const auto registry = PlanningRegistry(!has_comb);
    ir::Builder b;
    const auto y = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({17, 1})));
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({17, streams, 1})));
    const auto post = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({streams, 1})));
    std::vector<ir::TensorId> staged{y, x, post};
    ir::TensorId comb{};
    if (has_comb) {
      comb = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({streams, streams, 1})));
      staged.push_back(comb);
    }
    b.Output(b.HcPost(y, x, post, comb, {.streams = streams}));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
    for (auto tensor : staged)
      step.inputs.push_back({.tensor = tensor, .kind = co::InputKind::kFeatures});
    const pl::StepShape shape{.segments = {{.rows = 1, .outputs = 0, .want_head = false}}};
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                         {.staged = staged, .written = kg::WrittenBytes});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    EXPECT_EQ(lowered->plan.steps.size(), has_comb ? 23U : 11U);
    EXPECT_TRUE(std::ranges::none_of(
        lowered->plan.steps, [](const auto& s) { return s.implementation == kg::kHcPostName; }));
  }
}

TEST(GgmlLowerTest, StandaloneHcPostCapabilityRejectsOutsideNativeContract) {
  const auto registry = PlanningRegistry();
  const pl::Policy policy{};
  const pl::SelectionView selection(registry, Gb10(), policy, false, false);
  const auto tensor = [](std::initializer_list<std::uint64_t> shape) {
    ir::TensorDesc t{.format = ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf(shape))};
    t.nb = ir::NaturalStrides(t.format);
    return t;
  };
  auto y = tensor({17, 3}), x = tensor({17, 4, 3}), post = tensor({4, 3});
  auto comb = tensor({4, 4, 3}), out = tensor({17, 4, 3});
  std::array<const ir::TensorDesc*, 4> inputs{&y, &x, &post, &comb};
  const std::array<const ir::TensorDesc*, 1> outputs{&out};
  ir::HcParams params{.streams = 4};
  const auto accepts = [&] {
    return !selection
                .Candidates(ir::Primitive(ir::Op::kHcPost), inputs, outputs,
                            std::as_bytes(std::span(&params, 1)))
                .empty();
  };
  ASSERT_TRUE(accepts());
  params.streams = 3;
  EXPECT_FALSE(accepts());
  params.streams = 4;
  inputs[3] = nullptr;
  EXPECT_FALSE(accepts());
  inputs[3] = &comb;
  x.nb[0] = 2;
  EXPECT_FALSE(accepts());
  x = tensor({17, 4, 3});
  x.view_offset = 2;
  EXPECT_FALSE(accepts());
  x.view_offset = 0;
  post.format = ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({4, 3}));
  EXPECT_FALSE(accepts());
  post = tensor({4, 3});
  out = tensor({17, 4, 2});
  EXPECT_FALSE(accepts());
  // No allocation: the logical output exceeds CheckHcPost's grid contract.
  constexpr std::uint64_t width = 1ULL << 40;
  y = tensor({width, 1});
  x = tensor({width, 4, 1});
  post = tensor({4, 1});
  comb = tensor({4, 4, 1});
  out = tensor({width, 4, 1});
  EXPECT_FALSE(accepts());
}

TEST(GgmlLowerTest, Gemma2LowersEverySetupShape) { ExpectFamilyLowers<Gemma2Family>(); }

TEST(GgmlLowerTest, Gemma3LowersEverySetupShape) { ExpectFamilyLowers<Gemma3Family>(); }

TEST(GgmlLowerTest, Q8DenseCacheUsesBlockedPrimitiveAttentionAndStores) {
  for (const bool head128 : {false, true}) {
    SCOPED_TRACE(head128);
    Ir inputs{.spec = Gemma2Family::Spec(), .source = Gemma2Family::Source()};
    if (head128) {
      // A synthetic D128/GQA7 shape, independent of the checkpoint profile.
      for (auto& layer : inputs.spec.stages[0].layers) {
        for (auto& component : layer.components) {
          if (component.kind != "attention.dense") continue;
          for (auto& param : component.params) {
            if (param.name == "key_dim" || param.name == "value_dim" || param.name == "rope_dims")
              param.value = std::int64_t{128};
            if (param.name == "heads") param.value = std::int64_t{14};
            if (param.name == "kv_heads") param.value = std::int64_t{2};
          }
        }
      }
      for (auto& tensor : inputs.source.tensors) {
        auto& ne = tensor.format.shape.ne;
        if (tensor.name.ends_with(".attn_q.weight")) ne[1] = 14 * 128;
        if (tensor.name.ends_with(".attn_k.weight") || tensor.name.ends_with(".attn_v.weight"))
          ne[1] = 2 * 128;
        if (tensor.name.ends_with(".attn_output.weight")) ne[0] = 14 * 128;
      }
    }
    const auto bytes = co::KvCacheEncodingBytes(inputs.spec, llmp::format::Encoding::kQ8_0);
    ASSERT_TRUE(bytes) << bytes.error();
    ASSERT_TRUE(co::ApplyKvCacheEncoding(inputs.spec, llmp::format::Encoding::kQ8_0, *bytes));
    auto layout = co::StageLayoutUniform(inputs.spec, 0, 1536, 1025, kExtent);
    ASSERT_TRUE(layout) << layout.error();
    inputs.layout.emplace(std::move(*layout));
    const Cells cells = Gemma2Family::State(1536, 1025);
    for (const Case& c : {Case{.segments = {{0, 33, 0}, {1, 3, 5}, {2, 1, 256}}},
                          Case{.segments = {{0, 1, 256}, {1, 1, 300}}},
                          Case{.segments = {{0, 1025, 0}, {1, 2, 5}}}}) {
      const auto lowered = Lower<Gemma2Family>(inputs, c, cells, true, Gemma2Family::Policy());
      ASSERT_TRUE(lowered.lowered);
      ExpectWellFormed(lowered);
      EXPECT_EQ(lowered.owners,
                0U);  // F16-only owner fusion must fall back, not forge a dense Q8 view
      std::size_t attentions = 0, stores = 0;
      for (const auto& step : lowered.lowered->plan.steps) {
        if (step.implementation == kg::kFlashAttnVecQ8Name) ++attentions;
        if (step.implementation == kg::kSetRowsQuantName ||
            step.implementation == kg::kSetRowsQuantGroupName ||
            step.implementation == kg::kRopeSetRowsQuantName)
          ++stores;
      }
      EXPECT_EQ(attentions, Gemma2Family::P().layers * c.segments.size());
      EXPECT_GT(stores, 0U);
      for (const auto& state : lowered.step->state) {
        const auto& tensor = lowered.step->graph.tensor(state.tensor);
        EXPECT_EQ(tensor.format.encoding, llmp::format::Encoding::kQ8_0);
      }
    }
  }
}

TEST(GgmlLowerTest, QuantizedHead128CapabilityRefusesInvalidLayoutsBeforeLowering) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  const pl::Policy policy{};
  const pl::SelectionView selection(registry, Gb10(), policy, false, false);
  const auto tensor = [](Encoding encoding, std::initializer_list<std::uint64_t> shape) {
    ir::TensorDesc t{.format = {.encoding = encoding,
                                .layout = encoding == Encoding::kQ8_0 || encoding == Encoding::kQ4_0
                                              ? llmp::format::Layout::kGgmlBlocks
                                              : llmp::format::Layout::kDense,
                                .shape = ir::ShapeOf(shape)}};
    t.nb = ir::NaturalStrides(t.format);
    return t;
  };
  for (const auto encoding : {Encoding::kQ8_0, Encoding::kQ4_0}) {
    for (const std::uint64_t rows : {1U, 33U, 1025U}) {
      SCOPED_TRACE(std::format("encoding {} rows {}", static_cast<int>(encoding), rows));
      auto q = tensor(Encoding::kF32, {128, rows, 14});
      auto k = tensor(encoding, {128, 1280, 2});
      auto v = k;
      auto m = tensor(Encoding::kF16, {1280, rows + rows % 2});
      auto out = tensor(Encoding::kF32, {128, 14, rows});
      std::array<const ir::TensorDesc*, 4> inputs{&q, &k, &v, &m};
      const std::array<const ir::TensorDesc*, 1> outputs{&out};
      ir::AttnParams params{.scale = 0.125F, .softcap = 30.0F, .accumulate = ir::Accumulate::kF32};
      const auto accepts = [&] {
        return !selection
                    .Candidates(ir::Primitive(ir::Op::kAttention), inputs, outputs,
                                std::as_bytes(std::span(&params, 1)))
                    .empty();
      };
      ASSERT_TRUE(accepts());
      k.nb[2] += 2;
      EXPECT_FALSE(accepts());
      k.nb[2] -= 2;
      k.view_offset = 1;
      EXPECT_FALSE(accepts());
      k.view_offset = 0;
      v.format.shape.ne[2] = 1;
      EXPECT_FALSE(accepts());
      v = k;
      q.format.shape.ne[2] = 13;
      EXPECT_FALSE(accepts());
      q.format.shape.ne[2] = 14;
      params.softcap = std::numeric_limits<float>::infinity();
      EXPECT_FALSE(accepts());
      params.softcap = 30.0F;
      params.scale = std::numeric_limits<float>::quiet_NaN();
      EXPECT_FALSE(accepts());
      params.scale = 0.125F;
      k.nb[1] = std::uint64_t{1} << 32;
      EXPECT_FALSE(accepts());
      k = v;
      if (rows == 1025) {
        m.format.shape.ne[1] = rows;
        m.nb = ir::NaturalStrides(m.format);
        EXPECT_FALSE(accepts());
      }
    }
  }
}

TEST(GgmlLowerTest, QuantizedHead128CapabilityMatchesLaunchByteAndGridBounds) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  const pl::Policy policy{};
  const pl::SelectionView selection(registry, Gb10(), policy, false, false);
  // No allocation or GPU: compare descriptor admission with bound descriptors
  // at disjoint synthetic addresses. CheckFlashAttnVecQuant never reads payloads.
  const auto tensor = [](Encoding encoding, std::initializer_list<std::uint64_t> shape) {
    ir::TensorDesc t{.format = {.encoding = encoding,
                                .layout = encoding == Encoding::kQ8_0
                                              ? llmp::format::Layout::kGgmlBlocks
                                              : llmp::format::Layout::kDense,
                                .shape = ir::ShapeOf(shape)}};
    t.nb = ir::NaturalStrides(t.format);
    return t;
  };
  struct Case {
    std::uint64_t rows, heads, cells;
    bool broadcast_query, launch_valid, selected;
  };
  for (const auto c : {
           Case{8193, 128, 256, false, true, true},    // Q/output >512MiB, valid grid.
           Case{8193, 128, 8448, false, true, false},  // Launch grid exceeds its tail product.
           Case{32767, 512, 256, true, true, true},  // Output just below its 32-bit element bound.
           Case{32769, 512, 256, true, false, false},   // Output exceeds it.
           Case{32768, 128, 256, false, false, false},  // Q exceeds its byte bound.
       }) {
    SCOPED_TRACE(std::format("rows {} heads {} cells {} broadcast {}", c.rows, c.heads, c.cells,
                             c.broadcast_query));
    auto q = tensor(Encoding::kF32, {128, c.rows, c.heads});
    if (c.broadcast_query) q.nb = {4, 0, 512, 512 * c.heads};
    auto k = tensor(Encoding::kQ8_0, {128, c.cells, 1});
    auto v = k;
    auto mask = tensor(Encoding::kF16, {c.cells, c.rows + c.rows % 2});
    auto out = tensor(Encoding::kF32, {128, c.heads, c.rows});
    const std::array<const ir::TensorDesc*, 4> inputs{&q, &k, &v, &mask};
    const std::array<const ir::TensorDesc*, 1> outputs{&out};
    const ir::AttnParams params{.scale = 0.125F, .accumulate = ir::Accumulate::kF32};
    EXPECT_EQ(!selection
                   .Candidates(ir::Primitive(ir::Op::kAttention), inputs, outputs,
                               std::as_bytes(std::span(&params, 1)))
                   .empty(),
              c.selected);
    std::array<ggml_tensor, 5> gg{};
    const std::array<const ir::TensorDesc*, 5> descriptors{&q, &k, &v, &mask, &out};
    for (std::size_t i = 0; i < gg.size(); ++i) {
      gg[i].type = i == 1 || i == 2 ? GGML_TYPE_Q8_0 : i == 3 ? GGML_TYPE_F16 : GGML_TYPE_F32;
      gg[i].data = reinterpret_cast<void*>((i + 1) * (std::uintptr_t{1} << 36));
      for (std::size_t d = 0; d < 4; ++d) {
        gg[i].ne[d] = static_cast<std::int64_t>(descriptors[i]->format.shape.ne[d]);
        gg[i].nb[d] = descriptors[i]->nb[d];
      }
    }
    auto& node = gg.back();
    node.op = GGML_OP_FLASH_ATTN_EXT;
    for (std::size_t i = 0; i < 4; ++i) node.src[i] = &gg[i];
    std::memcpy(node.op_params, &params.scale, sizeof(float));
    node.op_params[3] = GGML_PREC_F32;
    EXPECT_EQ(kg::CheckFlashAttnVecQuant(&node).has_value(), c.launch_valid);
  }
}

// Product choices do not depend on an unrelated selected route. A standalone
// dense pair gets the same shared preparation under the explicit policy;
// enabling routing alone never opts its neighboring products into anything.
TEST(GgmlLowerTest, DensePairPolicyIsIndependentOfUnrelatedRouteSelection) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  for (const unsigned unrelated : {0U, 1U, 2U}) {
    for (const bool pair : {false, true}) {
      SCOPED_TRACE(unrelated);
      SCOPED_TRACE(pair);
      ir::Builder b;
      const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, 64})));
      const llmp::format::TensorFormat quant{.encoding = Encoding::kQ4_0,
                                             .layout = llmp::format::Layout::kGgmlBlocks,
                                             .shape = ir::ShapeOf({256, 128})};
      const ir::WeightRef a_ref{.role = 0}, b_ref{.role = 1};
      const auto a = b.Weight(quant, a_ref);
      const auto other = b.Weight(quant, b_ref);
      b.Output(b.MatMul(a, x));
      b.Output(b.MatMul(other, x));
      auto expert_format = quant;
      expert_format.shape = ir::ShapeOf({256, 128, 8});
      const ir::WeightRef gate_ref{.role = 2, .expert_array = true};
      const ir::WeightRef up_ref{.role = 3, .expert_array = true};
      const auto gate = b.Weight(expert_format, gate_ref);
      const auto up = b.Weight(expert_format, up_ref);
      const auto expert_x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, 1, 64})));
      const auto expert_ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({2, 64})));
      b.Output(b.MatMulId(gate, expert_x, expert_ids));
      b.Output(b.MatMulId(up, expert_x, expert_ids));
      const ir::WeightRef float_ref{.role = 4};
      const auto float_w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({256, 128})), float_ref);
      const auto float_x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, 3})));
      b.Output(b.MatMul(float_w, float_x));
      std::vector<ir::TensorId> staged{x, expert_x, expert_ids, float_x};
      if (unrelated == 1) {
        const auto logits = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, 3})));
        const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({6, 3})));
        staged.push_back(logits);
        staged.push_back(ids);
        const auto routed = b.Route(logits, {}, ids, {},
                                    {.kind = ir::RouteKind::kHash,
                                     .normalize = true,
                                     .experts = 256,
                                     .used = 6,
                                     .scale = 1.5F});
        b.Output(routed[0]);
        b.Output(routed[1]);
      }
      if (unrelated == 2) {
        const auto q = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({512, 3, 64})));
        const auto kv = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({512, 768, 1})));
        const auto mask = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({768, 32})));
        const auto sinks = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64})));
        staged.insert(staged.end(), {q, kv, mask, sinks});
        b.Output(b.Attention(q, kv, kv, mask, sinks,
                             {.scale = 0.044194173F,
                              .sinks = true,
                              .accumulate = ir::Accumulate::kF32,
                              .sparse_any = true,
                              .n_kv_max = 128}));
      }
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
      co::StepGraph step{.graph = std::move(*graph),
                         .inputs = {},
                         .weights = {{.tensor = a,
                                      .ref = a_ref,
                                      .parts = {{"pair.a", llmp::format::PartRole::kData}}},
                                     {.tensor = other,
                                      .ref = b_ref,
                                      .parts = {{"pair.b", llmp::format::PartRole::kData}}}},
                         .state = {}};
      step.weights.push_back({.tensor = gate,
                              .ref = gate_ref,
                              .parts = {{"pair.gate", llmp::format::PartRole::kData}}});
      step.weights.push_back(
          {.tensor = up, .ref = up_ref, .parts = {{"pair.up", llmp::format::PartRole::kData}}});
      step.weights.push_back({.tensor = float_w,
                              .ref = float_ref,
                              .parts = {{"pair.float", llmp::format::PartRole::kData}}});
      for (const auto tensor : staged)
        step.inputs.push_back({.tensor = tensor, .kind = co::InputKind::kFeatures});
      pl::Policy policy;
      policy.products.dense_pair = pair;
      policy.products.pair_experts = pair;
      policy.products.vector_floats = pair;
      policy.products.compact_experts = true;
      policy.products.pair_glu = true;
      policy.products.pair_glu_q8 = true;
      if (unrelated == 1) policy.enabled = {"hash_route"};
      const pl::StepShape shape{.segments = {{.rows = 64, .outputs = 0, .want_head = false}}};
      auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                           {.staged = staged,
                            .written = &kg::WrittenBytes,
                            .within = &kg::WithinRoot,
                            .shape = &shape});
      ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
      auto resolved = policy.products;
      resolved.compact_experts = false;  // This64-row step is below the default crossover.
      EXPECT_EQ(plan->products, resolved);
      const kn::Addresses addresses{};
      // The compact GLU policies are ineligible at 64 rows and must not
      // require the reader index that only their wide recipe consumes.
      auto device = Device();
      device.quant =
          [](const ggml_tensor*) -> std::expected<kg::QuantMulMatPath, kg::KernelFailure> {
        return kg::QuantMulMatPath::kTile;
      };
      auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, device,
                                   {.index_scratch_limit = 0});
      ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
      const auto count = [&](std::string_view name) {
        return std::ranges::count_if(lowered->plan.steps,
                                     [&](const auto& s) { return s.implementation == name; });
      };
      EXPECT_EQ(count(kg::kMulMatQPairDense), pair ? 1 : 0);
      EXPECT_EQ(count(kg::kMulMatIdQPair), pair ? 1 : 0);
      EXPECT_EQ(count(kg::kMulMatVecFRows), pair ? 1 : 0);
      EXPECT_EQ(count(kg::kDsv4RouteName), unrelated == 1 ? 1 : 0);
      EXPECT_EQ(count(kg::kMulMatIdQ2D2r), 0);
    }
  }
}

// A late-built norm scale is a dependency of the selected fusion, although
// the original RMS primitive only needs the already-built activation.
TEST(GgmlLowerTest, FusedExpansionWaitsForComputedNormScale) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  for (const auto encoding : {Encoding::kF16, Encoding::kBF16}) {
    for (const std::uint32_t rows : {1U, 32U}) {
      SCOPED_TRACE(static_cast<int>(encoding));
      SCOPED_TRACE(rows);
      ir::Builder b;
      const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({896, rows})));
      const auto weight = b.Input(ir::Dense(encoding, ir::ShapeOf({896})));
      const auto norm = b.RmsNorm(x, 1.0e-6F);
      const auto scale = b.Convert(weight, Encoding::kF32);
      b.Output(b.Mul(norm, scale));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph.has_value()) << graph.error().detail;
      co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
      for (const auto tensor : {x, weight})
        step.inputs.push_back({.tensor = tensor, .kind = co::InputKind::kFeatures});
      const std::vector<ir::TensorId> staged{x, weight};
      auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                           {.staged = staged, .written = &kg::WrittenBytes});
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      ASSERT_EQ(plan->steps.size(), 2U);
      EXPECT_EQ(registry.at(plan->steps[0].implementation).name, "ggml.convert");
      EXPECT_EQ(registry.at(plan->steps[1].implementation).name, kg::kRmsNormMulFused);
      const pl::StepShape shape{};
      const kn::Addresses addresses{};
      const kn::LowerInput input{*plan, step, shape, addresses};
      auto lowered = kg::LowerStep(input, registry, Device());
      ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
      ASSERT_EQ(lowered->plan.steps.size(), 2U);
      const auto& convert = lowered->plan.steps[0];
      const auto& fused = lowered->plan.steps[1];
      EXPECT_EQ(convert.implementation, "ggml.convert");
      EXPECT_EQ(fused.implementation, kg::kRmsNormMulFused);
      ASSERT_EQ(convert.nodes.size(), 1U);
      ASSERT_EQ(fused.nodes.size(), 2U);
      EXPECT_EQ(convert.nodes[0]->op, GGML_OP_CPY);
      EXPECT_EQ(fused.nodes[0]->op, GGML_OP_RMS_NORM);
      EXPECT_EQ(fused.nodes[1]->op, GGML_OP_MUL);
      EXPECT_EQ(fused.nodes[1]->src[0], fused.nodes[0]);
      EXPECT_EQ(fused.nodes[1]->src[1], convert.nodes[0]);
    }
  }
}

// A fused norm whose product the next step converts to F16 lowers to one
// llmp.rms_norm_mul_f16[.elide] step over [norm, mul, cpy] (eliding F32 mul
// when dead, writing both when live); a conversion of anything else stays its
// own step beside the fused norm.
TEST(GgmlLowerTest, FusedNormPairsWithTheConversionOfItsProductOnly) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  struct Mode {
    bool of_product;
    bool keep_product;
  };
  for (const auto [of_product, keep_product] :
       {Mode{true, false}, Mode{true, true}, Mode{false, true}}) {
    SCOPED_TRACE(std::format("of_product={} keep_product={}", of_product, keep_product));
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({896, 4})));
    const auto weight = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({896})));
    const auto product = b.Mul(b.RmsNorm(x, 1.0e-6F), weight);
    if (of_product) {
      if (keep_product) b.Output(product);
      b.Output(b.Convert(product, Encoding::kF16));
    } else {
      b.Output(product);
      b.Output(b.Convert(x, Encoding::kF16));
    }
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;
    co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
    for (const auto tensor : {x, weight})
      step.inputs.push_back({.tensor = tensor, .kind = co::InputKind::kFeatures});
    const std::vector<ir::TensorId> staged{x, weight};
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                         {.staged = staged, .written = &kg::WrittenBytes});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    ASSERT_EQ(plan->steps.size(), 2U);
    const pl::StepShape shape{};
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    const auto& steps = lowered->plan.steps;
    const auto named = [&](std::string_view name) {
      return std::ranges::count(steps, name, &kg::PlanStep::implementation);
    };
    if (!of_product) {
      EXPECT_EQ(named(kg::kRmsNormMulF16Name), 0);
      EXPECT_EQ(named(kg::kRmsNormMulF16ElideName), 0);
      EXPECT_EQ(named(kg::kRmsNormMulFused), 1);
      EXPECT_EQ(named("ggml.convert"), 1);
      continue;
    }
    ASSERT_EQ(steps.size(), 1U);
    const auto& paired = steps[0];
    EXPECT_EQ(paired.implementation,
              keep_product ? kg::kRmsNormMulF16Name : kg::kRmsNormMulF16ElideName);
    EXPECT_EQ(paired.operation, llmp::ir::Primitive(llmp::ir::Op::kConvert));
    ASSERT_EQ(paired.nodes.size(), 3U);
    EXPECT_EQ(paired.nodes[0]->op, GGML_OP_RMS_NORM);
    EXPECT_EQ(paired.nodes[1]->op, GGML_OP_MUL);
    EXPECT_EQ(paired.nodes[2]->op, GGML_OP_CPY);
    EXPECT_EQ(paired.nodes[2]->src[0], paired.nodes[1]);
  }
}

// Source logarithmic BF16 parameters stay external weight leaves. Their
// F32 cast and scalar arithmetic have ordinary paid activation placements.
TEST(GgmlLowerTest, Bf16LogParameterHasTransientPlacementAndStrictLowering) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  ir::Builder b;
  const ir::WeightRef ref{.stage = 0, .component = 0, .role = 0};
  // Structural CPU lowering only: own the source bytes through every bound
  // descriptor. Dense BF16 has one data part, not a multipart representation.
  alignas(256) std::array<std::uint16_t, 48> source{};
  static_assert(sizeof(source) == 96);
  const auto weight = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({48})), ref);
  const auto cast = b.Convert(weight, Encoding::kF32);
  const auto exponential = b.Unary(cast, ir::UnaryFn::kExp);
  const auto negative = b.Unary(exponential, ir::UnaryFn::kNeg);
  b.Output(negative);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  co::StepGraph step{.graph = std::move(*graph),
                     .inputs = {},
                     .weights = {{.tensor = weight,
                                  .ref = ref,
                                  .parts = {{"test.a_log", llmp::format::PartRole::kData}}}},
                     .state = {}};
  auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {}, {.written = &kg::WrittenBytes});
  ASSERT_TRUE(plan) << plan.error().detail;
  ASSERT_EQ(plan->steps.size(), 3U);
  EXPECT_EQ(step.graph.tensor(weight).format.encoding, Encoding::kBF16);
  EXPECT_EQ(step.graph.tensor(weight).format.layout, llmp::format::Layout::kDense);
  const auto source_bytes = pl::RootBytes(step.graph.tensor(weight));
  ASSERT_TRUE(source_bytes);
  EXPECT_EQ(*source_bytes, 96U);
  const auto placed = [&](ir::TensorId original) {
    const auto mapped = plan->tensors.at(original.v);
    return std::ranges::find(plan->placement.offsets, mapped,
                             &std::pair<ir::TensorId, std::uint64_t>::first);
  };
  EXPECT_EQ(placed(weight), plan->placement.offsets.end());
  for (const auto tensor : {cast, exponential, negative}) {
    const auto at = placed(tensor);
    ASSERT_NE(at, plan->placement.offsets.end());
    EXPECT_LE(at->second + 48U * sizeof(float), plan->placement.extent);
  }
  const pl::StepShape shape{};
  const auto source_address =
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(source.data()));
  const kn::Addresses addresses{
      .weight =
          [&](const ir::WeightRef& actual, llmp::format::PartRole part) {
            EXPECT_EQ(actual, ref);
            EXPECT_EQ(part, llmp::format::PartRole::kData);
            return actual == ref && part == llmp::format::PartRole::kData ? source_address : 0;
          },
      .weight_rows = {},
      .state = {},
      .save = {}};
  const kn::LowerInput input{*plan, step, shape, addresses};
  const auto lowered = kg::LowerStep(input, registry, Device());
  ASSERT_TRUE(lowered) << lowered.error().detail;
  ASSERT_EQ(lowered->plan.steps.size(), 3U);
  EXPECT_EQ(lowered->plan.steps[0].implementation, "ggml.convert");
  EXPECT_EQ(lowered->plan.steps[1].implementation, "ggml.unary");
  EXPECT_EQ(lowered->plan.steps[2].implementation, "ggml.unary");
  ASSERT_EQ(lowered->plan.steps[0].nodes.size(), 1U);
  const auto* bound = lowered->plan.steps[0].nodes[0]->src[0];
  ASSERT_NE(bound, nullptr);
  EXPECT_EQ(bound->type, GGML_TYPE_BF16);
  EXPECT_EQ(bound->data, source.data());
  EXPECT_EQ(bound->op, GGML_OP_NONE);
  EXPECT_EQ(bound->view_src, nullptr);
  EXPECT_EQ(bound->ne[0], 48);
  for (std::size_t d = 1; d < 4; ++d) {
    EXPECT_EQ(bound->ne[d], 1);
    EXPECT_EQ(bound->nb[d], sizeof(source));
  }
  EXPECT_EQ(bound->nb[0], sizeof(source[0]));
  EXPECT_TRUE(ggml_is_contiguous(bound));
  EXPECT_EQ(ggml_nbytes(bound), sizeof(source));
  EXPECT_TRUE(lowered->measuring);
  EXPECT_EQ(lowered->plan.steps[0].nodes[0]->type, GGML_TYPE_F32);
  EXPECT_EQ(lowered->extent, plan->placement.extent);
}

TEST(GgmlLowerTest, Bf16NormOffsetHasTransientPlacementAndStrictLowering) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  ir::Builder b;
  const ir::WeightRef ref{.stage = 0, .component = 0, .role = 0};
  // Structural CPU lowering only: own the source bytes through every bound
  // descriptor. Dense BF16 has one data part, not a multipart representation.
  alignas(256) std::array<std::uint16_t, 48> source{};
  static_assert(sizeof(source) == 96);
  const auto weight = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({48})), ref);
  const auto cast = b.Convert(weight, Encoding::kF32);
  const auto offset = b.Scale(cast, 1.0F, 1.0F);
  b.Output(offset);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << graph.error().detail;
  co::StepGraph step{.graph = std::move(*graph),
                     .inputs = {},
                     .weights = {{.tensor = weight,
                                  .ref = ref,
                                  .parts = {{"test.raw_norm", llmp::format::PartRole::kData}}}},
                     .state = {}};
  auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {}, {.written = &kg::WrittenBytes});
  ASSERT_TRUE(plan) << plan.error().detail;
  ASSERT_EQ(plan->steps.size(), 2U);
  EXPECT_EQ(step.graph.tensor(weight).format.encoding, Encoding::kBF16);
  EXPECT_EQ(step.graph.tensor(weight).format.layout, llmp::format::Layout::kDense);
  const auto source_bytes = pl::RootBytes(step.graph.tensor(weight));
  ASSERT_TRUE(source_bytes);
  EXPECT_EQ(*source_bytes, 96U);
  const auto placed = [&](ir::TensorId original) {
    const auto mapped = plan->tensors.at(original.v);
    return std::ranges::find(plan->placement.offsets, mapped,
                             &std::pair<ir::TensorId, std::uint64_t>::first);
  };
  EXPECT_EQ(placed(weight), plan->placement.offsets.end());
  for (const auto tensor : {cast, offset}) {
    const auto at = placed(tensor);
    ASSERT_NE(at, plan->placement.offsets.end());
    EXPECT_LE(at->second + 48U * sizeof(float), plan->placement.extent);
  }
  const pl::StepShape shape{};
  const auto source_address =
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(source.data()));
  const kn::Addresses addresses{
      .weight =
          [&](const ir::WeightRef& actual, llmp::format::PartRole part) {
            EXPECT_EQ(actual, ref);
            EXPECT_EQ(part, llmp::format::PartRole::kData);
            return actual == ref && part == llmp::format::PartRole::kData ? source_address : 0;
          },
      .weight_rows = {},
      .state = {},
      .save = {}};
  const kn::LowerInput input{*plan, step, shape, addresses};
  const auto lowered = kg::LowerStep(input, registry, Device());
  ASSERT_TRUE(lowered) << lowered.error().detail;
  ASSERT_EQ(lowered->plan.steps.size(), 2U);
  EXPECT_EQ(lowered->plan.steps[0].implementation, "ggml.convert");
  EXPECT_EQ(lowered->plan.steps[1].implementation, "ggml.scale");
  ASSERT_EQ(lowered->plan.steps[1].nodes.size(), 1U);
  const auto* shifted = lowered->plan.steps[1].nodes[0];
  EXPECT_EQ(shifted->type, GGML_TYPE_F32);
  EXPECT_EQ(shifted->op, GGML_OP_SCALE);
  EXPECT_EQ(shifted->src[0], lowered->plan.steps[0].nodes[0]);
  std::array<float, 2> scale_bias{};
  std::memcpy(scale_bias.data(), shifted->op_params, sizeof(scale_bias));
  EXPECT_EQ(scale_bias, (std::array<float, 2>{1.0F, 1.0F}));
  ASSERT_EQ(lowered->plan.steps[0].nodes.size(), 1U);
  const auto* bound = lowered->plan.steps[0].nodes[0]->src[0];
  ASSERT_NE(bound, nullptr);
  EXPECT_EQ(bound->type, GGML_TYPE_BF16);
  EXPECT_EQ(bound->data, source.data());
  EXPECT_EQ(bound->op, GGML_OP_NONE);
  EXPECT_EQ(bound->view_src, nullptr);
  EXPECT_EQ(bound->ne[0], 48);
  for (std::size_t d = 1; d < 4; ++d) {
    EXPECT_EQ(bound->ne[d], 1);
    EXPECT_EQ(bound->nb[d], sizeof(source));
  }
  EXPECT_EQ(bound->nb[0], sizeof(source[0]));
  EXPECT_TRUE(ggml_is_contiguous(bound));
  EXPECT_EQ(ggml_nbytes(bound), sizeof(source));
  EXPECT_TRUE(lowered->measuring);
  EXPECT_EQ(lowered->plan.steps[0].nodes[0]->type, GGML_TYPE_F32);
  EXPECT_EQ(lowered->extent, plan->placement.extent);
}

// The production registry keeps Llama 3's quantized store on the faster,
// accurate primitive decomposition, including a graph already fused by a caller.
TEST(GgmlLowerTest, Llama3QuantizedRopeStoreUsesPrimitiveDecomposition) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  for (const auto encoding : {Encoding::kQ8_0, Encoding::kQ4_0}) {
    for (const bool llama3 : {false, true}) {
      for (const bool fused : {false, true}) {
        SCOPED_TRACE(std::format("encoding={} llama3={} fused={}", static_cast<unsigned>(encoding),
                                 llama3, fused));
        ir::Builder b;
        const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 8, 3})));
        const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
        const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({3})));
        const auto cache = b.State({.encoding = encoding,
                                    .layout = llmp::format::Layout::kGgmlBlocks,
                                    .shape = ir::ShapeOf({1024, 32})},
                                   {});
        const ir::RopeParams params{.mode = ir::RopeMode::kNeox,
                                    .llama3 = llama3,
                                    .dims = 128,
                                    .original_context = 8192,
                                    .base = 1000000.0F,
                                    .scale = llama3 ? 0.125F : 1.0F,
                                    .beta_fast = 4.0F,
                                    .beta_slow = 1.0F};
        if (fused) {
          b.Output(b.Fused(ir::FusedKind::kRopeStore,
                           std::array{x, pos, cache, idx, ir::TensorId{}}, params)[0]);
        } else {
          const auto rope = b.Rope(x, pos, {}, params);
          b.Output(b.CacheStore(cache, b.Reshape(rope, ir::ShapeOf({1024, 3})), idx));
        }
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
        auto plan = pl::Plan(std::move(*graph), registry, Gb10(), {}, {});
        ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
        EXPECT_EQ(
            std::ranges::count(plan->graph.nodes(), ir::Primitive(ir::Op::kRope), &ir::Node::key),
            llama3 ? 1 : 0);
        EXPECT_EQ(std::ranges::count(plan->graph.nodes(), ir::Primitive(ir::Op::kCacheStore),
                                     &ir::Node::key),
                  llama3 ? 1 : 0);
        std::vector<std::string_view> selected;
        for (const auto& step : plan->steps)
          selected.push_back(registry.at(step.implementation).name);
        EXPECT_EQ(std::ranges::count(selected, kg::kSetRowsQuantName), llama3 ? 1 : 0);
        EXPECT_EQ(std::ranges::count(selected, kg::kRopeSetRowsQuantName), llama3 ? 0 : 1);
      }
    }
  }
}

// gpt-oss's YaRN over the unrounded correction range (RopeParams::
// yarn_unrounded): the fused kernels that form YaRN themselves round it, so
// their capabilities refuse it and the planner keeps the separate rotation
// (the owned launcher, rope_scaled.cuh) before a quantized cache store; the
// F16 rope-store runs the same launcher and stays fused.
TEST(GgmlLowerTest, UnroundedYarnKeepsTheOwnedRotationBeforeQuantizedStores) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  const ir::RopeParams params{.mode = ir::RopeMode::kNeox,
                              .yarn_unrounded = true,
                              .dims = 64,
                              .original_context = 4096,
                              .base = 150000.0F,
                              .scale = 1.0F / 32.0F,
                              .ext_factor = 1.0F,
                              .beta_fast = 32.0F,
                              .beta_slow = 1.0F};
  for (const auto encoding : {Encoding::kQ8_0, Encoding::kQ4_0, Encoding::kF16}) {
    SCOPED_TRACE(static_cast<unsigned>(encoding));
    const bool quantized = encoding != Encoding::kF16;
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 8, 3})));
    const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
    const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({3})));
    const auto cache =
        b.State(quantized ? llmp::format::TensorFormat{.encoding = encoding,
                                                       .layout = llmp::format::Layout::kGgmlBlocks,
                                                       .shape = ir::ShapeOf({512, 32})}
                          : ir::Dense(Encoding::kF16, ir::ShapeOf({512, 32})),
                {});
    const auto rope = b.Rope(x, pos, {}, params);
    b.Output(b.CacheStore(cache, b.Reshape(rope, ir::ShapeOf({512, 3})), idx));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    auto plan = pl::Plan(std::move(*graph), registry, Gb10(), {}, {});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    std::vector<std::string_view> selected;
    for (const auto& step : plan->steps) selected.push_back(registry.at(step.implementation).name);
    EXPECT_EQ(std::ranges::count(selected, kg::kRopeSetRowsQuantName), 0);
    if (quantized) {
      EXPECT_EQ(std::ranges::count(selected, kg::kSetRowsQuantName), 1);
      EXPECT_EQ(std::ranges::count_if(
                    selected, [](std::string_view n) { return n.starts_with("ggml.rope."); }),
                1);
    } else {
      EXPECT_EQ(std::ranges::count(selected, std::string_view("ggml.rope_set_rows.fused")), 1);
    }
  }

  // The capabilities themselves: the quantized rope-store and the Gemma
  // norm-rope take the rounded range and refuse the unrounded one.
  const auto rounded = [&] {
    auto r = params;
    r.yarn_unrounded = false;
    return r;
  }();
  const auto* store = kg::CapabilityOf(kg::kRopeSetRowsQuantName);
  ASSERT_NE(store, nullptr);
  const auto store_accepts = [&](const ir::RopeParams& r) {
    const auto bytes = ir::ToBytes(r);
    return store->accepts(ex::CapabilityQuery{.op = ir::Fused(ir::FusedKind::kRopeStore),
                                              .rows = 3,
                                              .k = 512,
                                              .arch = kGb10,
                                              .params = bytes});
  };
  EXPECT_TRUE(store_accepts(rounded));
  EXPECT_FALSE(store_accepts(params));
  const auto* norm = kg::CapabilityOf(kg::kGemmaNormRopeName);
  ASSERT_NE(norm, nullptr);
  const auto norm_accepts = [&](const ir::RopeParams& r) {
    const auto bytes = ir::ToBytes(ir::NormRopeParams{.eps = 1e-6F, .rope = r});
    return norm->accepts(ex::CapabilityQuery{.op = ir::Fused(ir::FusedKind::kRmsNormMulRope),
                                             .rows = 3,
                                             .k = 64,
                                             .arch = kGb10,
                                             .params = bytes});
  };
  EXPECT_TRUE(norm_accepts(rounded));
  EXPECT_FALSE(norm_accepts(params));
}

// RopeStore writes the cache, not its eliminated F32 rotation. Its descriptor
// must borrow the read operand, while a retained rotation still owns storage.
TEST(GgmlLowerTest, RopeStoreUsesReadOperandStandInWithoutAliasingRetainedRotation) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  for (const unsigned rotation_kind : {0U, 1U, 2U}) {
    const bool llama3 = rotation_kind == 1;
    const bool proportional = rotation_kind == 2;
    for (const bool retained : {false, true}) {
      for (const bool measuring : {true, false}) {
        SCOPED_TRACE(std::format("retained={} measuring={}", retained, measuring));
        ir::Builder b;
        const auto root = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 1, 4})));
        const auto x = b.View(root, ir::ShapeOf({64, 1, 3}), b.tensor(root).nb, 256);
        const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({3})));
        const auto idx = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({3})));
        const ir::StateRef ref{.stage = 0, .tensor = 0, .layer = 0, .segment = 0};
        const auto cache = b.State(ir::Dense(Encoding::kF16, ir::ShapeOf({64, 32})), ref);
        const auto target = b.View(cache, ir::ShapeOf({64, 16}), b.tensor(cache).nb, 128);
        const auto rope = b.Rope(x, pos, {},
                                 {.mode = ir::RopeMode::kNeox,
                                  .llama3 = llama3,
                                  .dims = 64,
                                  .original_context = llama3 ? 8192U : 0U,
                                  .base = 10000.0F,
                                  .scale = llama3 ? 0.125F : 1.0F,
                                  .beta_fast = 4.0F,
                                  .beta_slow = 1.0F,
                                  .rotated_dims = proportional ? 32U : UINT32_MAX});
        const auto flat = b.Reshape(rope, ir::ShapeOf({64, 3}));
        const auto rows = b.View(flat, ir::ShapeOf({64, 3}), b.tensor(flat).nb, 0);
        b.Output(b.CacheStore(target, rows, idx));
        if (retained) b.Output(rope);
        auto graph = std::move(b).Finish();
        ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
        co::StepGraph step{
            .graph = std::move(*graph),
            .inputs = {{.tensor = root, .kind = co::InputKind::kFeatures},
                       {.tensor = pos, .kind = co::InputKind::kPositions},
                       {.tensor = idx, .kind = co::InputKind::kStoreCells, .segment = 0}},
            .weights = {},
            .state = {{.tensor = cache, .ref = ref, .written = true}}};
        const std::vector<ir::TensorId> staged{root, pos, idx};
        auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                             {.staged = staged, .written = &kg::WrittenBytes});
        ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
        EXPECT_EQ(std::ranges::count(plan->applied, "rope_store", &pl::Applied::pattern),
                  retained || proportional ? 0 : 1);
        alignas(256) std::array<std::byte, 16384> activation{};
        alignas(256) std::array<std::byte, 4096> state{};
        ASSERT_LE(plan->placement.extent, activation.size());
        const kn::Addresses addresses{
            .weight = {},
            .weight_rows = {},
            .state =
                [&](const ir::StateRef& actual) {
                  EXPECT_EQ(actual, ref);
                  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(state.data()));
                },
            .save = {},
            .activations = measuring ? 0 : reinterpret_cast<std::uintptr_t>(activation.data()),
            .activation_bytes = activation.size()};
        const pl::StepShape shape{};
        const kn::LowerInput input{*plan, step, shape, addresses};
        auto lowered = kg::LowerStep(input, registry, Device());
        ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
        const auto rotation = std::ranges::find_if(
            lowered->nodes, [](const auto* node) { return node->op == GGML_OP_ROPE; });
        const auto store = std::ranges::find_if(
            lowered->nodes, [](const auto* node) { return node->op == GGML_OP_SET_ROWS; });
        ASSERT_NE(rotation, lowered->nodes.end());
        float extension = 0.0F;
        std::memcpy(&extension, (*rotation)->op_params + 7, sizeof(extension));
        EXPECT_FLOAT_EQ(extension, llama3 ? -1.0F : 0.0F);
        EXPECT_EQ((*rotation)->op_params[11], proportional ? 33 : 0);
        ASSERT_NE(store, lowered->nodes.end());
        EXPECT_EQ((*store)->data, state.data() + 128);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>((*rotation)->src[0]->data),
                  reinterpret_cast<std::uintptr_t>((*rotation)->src[0]->view_src->data) + 256);
        EXPECT_NE((*rotation)->data, (*store)->data);
        if (retained || proportional) {
          EXPECT_NE((*rotation)->data, (*rotation)->src[0]->data);
          EXPECT_EQ(lowered->plan.steps.size(), 2U);
          EXPECT_TRUE(kg::CheckRope(*rotation));
          EXPECT_TRUE(kg::CheckSetRows(*store));
        } else {
          EXPECT_EQ((*rotation)->data, (*rotation)->src[0]->data);
          ASSERT_EQ(lowered->plan.steps.size(), 1U);
          EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kRopeSetRowsFused);
          EXPECT_TRUE(kg::CheckRopeSetRows(*rotation, *store));
        }
        EXPECT_EQ(lowered->extent, plan->placement.extent);
      }
    }
  }
}

// Device preferences cannot rewrite an explicit primitive selection. The ordered
// norm/mul recipe remains unfused even when another caller prefers fused norms.
TEST(GgmlLowerTest, DirectLoweringPreservesPrimitiveSelectionAgainstDevicePreferences) {
  Ir ir_{.spec = Gemma2Family::Spec(), .source = Gemma2Family::Source()};
  const Cells state = Gemma2Family::State(8192, 128);
  auto layout = co::StageLayoutUniform(ir_.spec, 0, 8192, 128, kExtent);
  ASSERT_TRUE(layout.has_value());
  ir_.layout.emplace(std::move(*layout));
  const Case c{.segments = {{0, 1, 7}}, .out = Out::kHead};
  const pl::StepShape shape = IrShape(c, state);
  auto step =
      co::BuildStep(ir_.spec, 0, shape, {.tensors = ir_.source.tensors, .state = &*ir_.layout});
  ASSERT_TRUE(step.has_value());
  std::vector<ir::TensorId> staged;
  for (const co::StepInput& in : step->inputs) {
    if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
  }
  const pl::Policy policy = pl::ParsePolicy(
                                "max_decode_rows 16\ndisable grouped_stores\ndisable "
                                "rms_norm_mul\ndisable rms_norm_mul_rope\ndisable rope_store\n")
                                .value();
  auto plan = pl::Plan(step->graph.Clone(), ir_.registry, Gb10(), policy,
                       {.staged = staged, .written = &kg::WrittenBytes});
  ASSERT_TRUE(plan.has_value());
  const kn::Addresses addresses{};
  const kn::LowerInput input{*plan, *step, shape, addresses, 8192};
  const auto baseline = kg::LowerStep(input, ir_.registry, Device());
  ASSERT_TRUE(baseline) << (baseline ? "" : baseline.error().detail);
  kg::DeviceChoices fusing = Device();
  fusing.fuse_norms = true;
  const auto lowered = kg::LowerStep(input, ir_.registry, fusing);
  ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
  ASSERT_EQ(lowered->plan.steps.size(), baseline->plan.steps.size());
  std::size_t primitive_pairs = 0;
  for (std::size_t i = 0; i < lowered->plan.steps.size(); ++i) {
    EXPECT_EQ(lowered->plan.steps[i].implementation, baseline->plan.steps[i].implementation);
    EXPECT_NE(lowered->plan.steps[i].implementation, kg::kRmsNormMulFused);
    primitive_pairs += lowered->plan.steps[i].implementation == kg::kRmsNormMulUnfused;
  }
  EXPECT_GT(primitive_pairs, 0U);
}

// Upstream's routing as the capabilities model it (mmvq.cu
// ggml_cuda_should_use_mmvq at the pin): the GB10's bound for its types,
// the RTX 3080 Ti's (sm_86) default, Ada's k-quant bounds, and nothing for
// an unquantized type.
TEST(GgmlLowerTest, D64VectorSelectionKeepsItsPriorityWhileMmaReportsItsRealSupport) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  const std::array operands{
      ex::OperandFormat{
          .operand = 0, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {64, 1, 14, 1}},
      ex::OperandFormat{.operand = 1,
                        .encoding = Encoding::kF16,
                        .layout = Layout::kDense,
                        .ne = {64, 256, 2, 1}},
      ex::OperandFormat{.operand = 2,
                        .encoding = Encoding::kF16,
                        .layout = Layout::kDense,
                        .ne = {64, 256, 2, 1}},
      ex::OperandFormat{
          .operand = 3, .encoding = Encoding::kF16, .layout = Layout::kDense, .ne = {256, 1, 1, 1}},
      ex::OperandFormat{.operand = ex::kOutputOperand,
                        .encoding = Encoding::kF32,
                        .layout = Layout::kDense,
                        .ne = {64, 14, 1, 1}}};
  const ir::AttnParams params{.scale = .125F, .accumulate = ir::Accumulate::kF32};
  const auto candidates = ex::Candidates(registry, {.op = ir::Primitive(ir::Op::kAttention),
                                                    .operands = operands,
                                                    .rows = 1,
                                                    .k = 64,
                                                    .n = 64,
                                                    .arch = 121,
                                                    .features = ex::FeaturesForArch(121),
                                                    .params = ir::ToBytes(params)});
  ASSERT_FALSE(candidates.empty());
  EXPECT_EQ(registry.at(candidates.front()).name, "ggml.flash_attn_ext.vec");
  EXPECT_TRUE(std::ranges::any_of(candidates, [&](auto at) {
    return registry.at(at).name == "ggml.flash_attn_ext.mma_common";
  }));
}

// Head size 128's decode and prefill choice between the vector and the tensor-core kernels:
// the vector kernel for one row over short cells (or at a ratio of 1) on any kInt8Mma device
// (Turing/Ampere/Ada/Hopper/Blackwell), the grouped tensor-core kernel for a ratio above 4
// once the cells reach 8,192 where its tile forms (a multiple of 8; otherwise the vector kernel
// stays: F7a) and for several rows (F3: Muse Glimmer's 32 heads over 2).
TEST(GgmlLowerTest, D128AttentionChoosesTheVectorOrTheGroupedKernelAsUpstreamDoes) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  struct Case {
    std::uint64_t rows, cells, heads, kv;
    std::uint32_t arch;
    bool masked;
    bool vec, mma;
  };
  const ir::AttnParams params{.scale = .125F, .accumulate = ir::Accumulate::kF32};
  std::size_t tested = 0;
  for (const Case c :
       {Case{1, 2304, 32, 2, 121, true, true, false}, Case{1, 8448, 32, 2, 121, true, false, true},
        Case{2, 2304, 32, 2, 121, true, false, true}, Case{1, 2304, 8, 8, 121, true, true, false},
        Case{512, 2304, 32, 2, 121, true, false, true},
        Case{1, 2304, 16, 4, 121, true, true, false},
        // Ratios of 5 (Llama 4 Scout) and 12 form no grouped tile: the vector kernel past 8,192
        // cells.
        Case{1, 8448, 40, 8, 121, true, true, false}, Case{1, 8448, 96, 8, 121, true, true, false},
        // Unmasked 1-row D128 attention must stay on mma_common (vec_common requires a mask).
        Case{1, 2304, 16, 4, 121, false, false, true},
        // Ampere sm_86 (kInt8Mma without kHwFp8) inherits the same 1-row vector decode preference
        // and keeps unmasked 1-row D128 on mma_common.
        Case{1, 2304, 16, 8, 86, true, true, false}, Case{1, 8448, 32, 2, 86, true, false, true},
        Case{1, 2304, 16, 8, 86, false, false, true}}) {
    if (!kg::CompiledFor(c.arch)) continue;
    ++tested;
    SCOPED_TRACE(std::format("{} rows, {} cells, {} over {} heads, arch {}, masked {}", c.rows,
                             c.cells, c.heads, c.kv, c.arch, c.masked));
    std::vector<ex::OperandFormat> operands{ex::OperandFormat{.operand = 0,
                                                              .encoding = Encoding::kF32,
                                                              .layout = Layout::kDense,
                                                              .ne = {128, c.rows, c.heads, 1}},
                                            ex::OperandFormat{.operand = 1,
                                                              .encoding = Encoding::kF16,
                                                              .layout = Layout::kDense,
                                                              .ne = {128, c.cells, c.kv, 1}},
                                            ex::OperandFormat{.operand = 2,
                                                              .encoding = Encoding::kF16,
                                                              .layout = Layout::kDense,
                                                              .ne = {128, c.cells, c.kv, 1}}};
    if (c.masked) {
      operands.push_back(ex::OperandFormat{.operand = 3,
                                           .encoding = Encoding::kF16,
                                           .layout = Layout::kDense,
                                           .ne = {c.cells, c.rows, 1, 1}});
    }
    operands.push_back(ex::OperandFormat{.operand = ex::kOutputOperand,
                                         .encoding = Encoding::kF32,
                                         .layout = Layout::kDense,
                                         .ne = {128, c.heads, c.rows, 1}});
    const auto found = ex::Candidates(registry, {.op = ir::Primitive(ir::Op::kAttention),
                                                 .operands = operands,
                                                 .rows = c.rows,
                                                 .k = 128,
                                                 .n = 128,
                                                 .arch = c.arch,
                                                 .features = ex::FeaturesForArch(c.arch),
                                                 .params = ir::ToBytes(params)});
    const auto has = [&](std::string_view name) {
      return std::ranges::any_of(found, [&](auto at) { return registry.at(at).name == name; });
    };
    EXPECT_EQ(has("ggml.flash_attn_ext.vec_common"), c.vec);
    EXPECT_EQ(has("ggml.flash_attn_ext.mma_common"), c.mma);
  }
  EXPECT_GT(tested, 0U);
}

// VEncFA: an encoder tower's maskless F32 attention (attention.spatial's Q,
// K and transposed-view V) qualified for kF16AttentionOperands on a GB10
// plans as two F16 conversions and the group-one tensor-core flash kernel;
// unqualified, or at a head size no flash kernel compiles, it keeps its
// exact decomposition.
TEST(GgmlLowerTest, QualifiedTowerAttentionRunsTheMaskOptionalFlashKernel) {
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kPixels = 256, kHeads = 16;
  const auto graph = [](std::uint64_t dim) {
    ir::Builder b;
    b.SetComponent(1);
    b.SetOwner(0);
    const auto f32 = [](std::uint64_t a, std::uint64_t c, std::uint64_t d) {
      return ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({a, c, d}));
    };
    const auto q = b.Cont(b.Transpose(b.Input(f32(kPixels, dim, kHeads))));
    const auto k = b.Cont(b.Transpose(b.Input(f32(kPixels, dim, kHeads))));
    const auto v = b.Transpose(b.Input(f32(kPixels, dim, kHeads)));
    b.Output(b.Attention(q, k, v, {}, {},
                         {.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)))}));
    return std::move(b).Finish();
  };
  // The tower's grant, as typed admission projects it: the attention's
  // component, anchor and exact query shape on the GB10.
  const auto qualified = [](const ir::Graph& g) {
    const auto source = llmp::base::Sha256{}.Update("vencfa tower source").Finish();
    const auto semantic = llmp::base::Sha256{}.Update("vencfa tower spec").Finish();
    const auto evidence = llmp::base::Sha256{}.Update("vencfa synthetic evidence").Finish();
    std::vector<pl::NumericalQualification> entries;
    for (const auto& node : g.nodes()) {
      if (node.key != ir::Primitive(ir::Op::kAttention)) continue;
      std::vector<const ir::TensorDesc*> sources, outputs;
      for (const auto id : node.sources()) sources.push_back(id.valid() ? &g.tensor(id) : nullptr);
      for (const auto id : node.outputs()) outputs.push_back(&g.tensor(id));
      const auto shape = pl::ShapeOfNode(node.key, sources, outputs);
      entries.push_back({.change = pl::NumericalChange::kF16AttentionOperands,
                         .evidence = evidence,
                         .source = source,
                         .semantic = semantic,
                         .stage = 0,
                         .component = node.component,
                         .anchor = node.key,
                         .arch = kGb10,
                         .min_rows = shape.rows,
                         .max_rows = shape.rows,
                         .max_k = shape.k,
                         .max_n = shape.n,
                         .exact_shape = true});
    }
    pl::Policy policy;
    auto bound = pl::NumericalQualifications::Bind(entries, source, semantic);
    EXPECT_TRUE(bound) << (bound ? "" : bound.error());
    if (bound) policy.numerical = std::move(*bound);
    policy.active_stage = 0;
    return policy;
  };
  const auto names = [&](const pl::StepPlan& plan) {
    std::vector<std::string> out;
    for (const auto& step : plan.steps) out.push_back(registry.at(step.implementation).name);
    return out;
  };
  const auto flash = [](const std::vector<std::string>& steps) {
    return std::ranges::count_if(
        steps, [](const std::string& name) { return name.starts_with("ggml.flash_attn_ext"); });
  };
  for (const std::uint64_t dim : {72U, 64U}) {
    SCOPED_TRACE(dim);
    auto tower = graph(dim);
    ASSERT_TRUE(tower) << tower.error().detail;
    auto plan = pl::Plan(tower->Clone(), registry, MeasuredGb10(), qualified(*tower));
    ASSERT_TRUE(plan) << plan.error().detail;
    const auto applied =
        std::ranges::find(plan->applied, "f16_attention_operands", &pl::Applied::pattern);
    ASSERT_NE(applied, plan->applied.end());
    EXPECT_FALSE(applied->numerical_candidate);
    const auto steps = names(*plan);
    EXPECT_EQ(std::ranges::count(steps, "ggml.flash_attn_ext.mma_common"), 1);
    EXPECT_EQ(flash(steps), 1);
    EXPECT_EQ(std::ranges::count(steps, "ggml.convert"), 2);
    // Unqualified: the exact decomposition, no conversion and no flash kernel.
    auto exact = pl::Plan(tower->Clone(), registry, MeasuredGb10(), {});
    ASSERT_TRUE(exact) << exact.error().detail;
    EXPECT_TRUE(std::ranges::none_of(exact->applied, [](const pl::Applied& a) {
      return a.pattern == "f16_attention_operands";
    }));
    EXPECT_EQ(flash(names(*exact)), 0);
  }
  // A head size with no compiled flash kernel stays exact even when qualified.
  auto wide = graph(384);
  ASSERT_TRUE(wide) << wide.error().detail;
  auto plan = pl::Plan(wide->Clone(), registry, MeasuredGb10(), qualified(*wide));
  ASSERT_TRUE(plan) << plan.error().detail;
  EXPECT_TRUE(std::ranges::none_of(
      plan->applied, [](const pl::Applied& a) { return a.pattern == "f16_attention_operands"; }));
  EXPECT_EQ(flash(names(*plan)), 0);
}

TEST(GgmlLowerTest, CommonAttentionCapabilitiesGateParametersAndOutputEncoding) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  std::array operands{
      ex::OperandFormat{
          .operand = 0, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {128, 9, 8, 1}},
      ex::OperandFormat{.operand = 1,
                        .encoding = Encoding::kF16,
                        .layout = Layout::kDense,
                        .ne = {128, 257, 2, 1}},
      ex::OperandFormat{.operand = 2,
                        .encoding = Encoding::kF16,
                        .layout = Layout::kDense,
                        .ne = {128, 257, 2, 1}},
      ex::OperandFormat{
          .operand = 3, .encoding = Encoding::kF16, .layout = Layout::kDense, .ne = {264, 9, 1, 1}},
      ex::OperandFormat{.operand = ex::kOutputOperand,
                        .encoding = Encoding::kF32,
                        .layout = Layout::kDense,
                        .ne = {128, 8, 9, 1}}};
  const ir::AttnParams base{.scale = .125F, .accumulate = ir::Accumulate::kF32};
  const auto accepts = [&](const ir::AttnParams& p) {
    const auto found = ex::Candidates(registry, {.op = ir::Primitive(ir::Op::kAttention),
                                                 .operands = operands,
                                                 .rows = operands[0].ne[1],
                                                 .k = 128,
                                                 .n = 128,
                                                 .arch = 121,
                                                 .features = ex::FeaturesForArch(121),
                                                 .params = ir::ToBytes(p)});
    return std::ranges::any_of(
        found, [&](auto at) { return registry.at(at).name == "ggml.flash_attn_ext.mma_common"; });
  };
  ASSERT_TRUE(accepts(base));
  auto p = base;
  p.softcap = 50;
  EXPECT_TRUE(accepts(p));
  p.softcap = -1;
  EXPECT_FALSE(accepts(p));
  p.softcap = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(accepts(p));
  p = base;
  p.max_bias = 1;
  EXPECT_FALSE(accepts(p));
  p = base;
  p.scale = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(accepts(p));
  p = base;
  p.n_kv_max = 128;
  EXPECT_FALSE(accepts(p));
  p = base;
  p.accumulate = ir::Accumulate::kDefault;
  EXPECT_FALSE(accepts(p));
  operands.back().encoding = Encoding::kF16;
  EXPECT_FALSE(accepts(base));
  operands.back().encoding = Encoding::kF32;
  operands[0].ne[1] = 1025;
  operands[1].ne[1] = operands[2].ne[1] = 256;
  operands[3].ne = {256, 1025, 1, 1};
  EXPECT_FALSE(accepts(base));
  // Whole 32-row tiles: enough for every MMA plan since XM2 (this ratio of 4
  // plans 16-row tiles, which the 32-padded mask covers).
  operands[3].ne[1] = 1056;
  EXPECT_TRUE(accepts(base));
}

// F9a: heads 64, 80, 96 and 112 plan 64-row MMA tiles beyond 32 query rows (as D128); at one
// query head a KV head, where a 32-padded mask ends inside the last 64-row tile, the plan takes
// the 32-row tile (MLA-MHA2), so the capability accepts whole 32-row tiles there and refuses
// only a mask short of those.
TEST(GgmlLowerTest, CommonAttentionMaskPaddingFollowsTheThirtyTwoRowTileAtEveryCommonHead) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  for (const std::uint64_t head : {64U, 80U, 96U, 112U}) {
    std::array operands{ex::OperandFormat{.operand = 0,
                                          .encoding = Encoding::kF32,
                                          .layout = Layout::kDense,
                                          .ne = {head, 1100, 32, 1}},
                        ex::OperandFormat{.operand = 1,
                                          .encoding = Encoding::kF16,
                                          .layout = Layout::kDense,
                                          .ne = {head, 1280, 32, 1}},
                        ex::OperandFormat{.operand = 2,
                                          .encoding = Encoding::kF16,
                                          .layout = Layout::kDense,
                                          .ne = {head, 1280, 32, 1}},
                        ex::OperandFormat{.operand = 3,
                                          .encoding = Encoding::kF16,
                                          .layout = Layout::kDense,
                                          .ne = {1280, 1120, 1, 1}},
                        ex::OperandFormat{.operand = ex::kOutputOperand,
                                          .encoding = Encoding::kF32,
                                          .layout = Layout::kDense,
                                          .ne = {head, 32, 1100, 1}}};
    const ir::AttnParams base{.scale = .125F, .accumulate = ir::Accumulate::kF32};
    const auto accepts = [&] {
      const auto found = ex::Candidates(registry, {.op = ir::Primitive(ir::Op::kAttention),
                                                   .operands = operands,
                                                   .rows = operands[0].ne[1],
                                                   .k = static_cast<std::uint32_t>(head),
                                                   .n = static_cast<std::uint32_t>(head),
                                                   .arch = 121,
                                                   .features = ex::FeaturesForArch(121),
                                                   .params = ir::ToBytes(base)});
      return std::ranges::any_of(
          found, [&](auto at) { return registry.at(at).name == "ggml.flash_attn_ext.mma_common"; });
    };
    SCOPED_TRACE(head);
    EXPECT_TRUE(accepts());    // 1,120 mask rows: 35 whole tiles of 32 (17 of 64 and a partial one)
    operands[3].ne[1] = 1100;  // exact rows: the last 32-row tile reads past them
    EXPECT_FALSE(accepts());
    operands[3].ne[1] = 1152;
    EXPECT_TRUE(accepts());
    // Grouped (8 and 4 query heads a KV head: tiles of 8 or 16 rows) take the
    // 32-row padding too (XM2; before, the 64-row rule sent them to the
    // decomposed form at unaligned chunks of 1,024 rows or more).
    for (const std::uint64_t kv : {4U, 8U}) {
      operands[1].ne[2] = kv;
      operands[2].ne[2] = kv;
      operands[3].ne[1] = 1120;
      EXPECT_TRUE(accepts()) << kv;
      operands[3].ne[1] = 1100;
      EXPECT_FALSE(accepts()) << kv;
    }
    operands[1].ne[2] = 32;
    operands[2].ne[2] = 32;
  }
}

TEST(GgmlLowerTest, WidenedNormCapabilitiesGateRotationAndOutputSemantics) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  std::array operands{
      ex::OperandFormat{
          .operand = 0, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {128, 4, 3, 1}},
      ex::OperandFormat{
          .operand = 1, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {128, 1, 1, 1}},
      ex::OperandFormat{
          .operand = 2, .encoding = Encoding::kI32, .layout = Layout::kDense, .ne = {3, 1, 1, 1}},
      ex::OperandFormat{.operand = ex::kOutputOperand,
                        .encoding = Encoding::kF32,
                        .layout = Layout::kDense,
                        .ne = {128, 4, 3, 1}}};
  const ir::NormRopeParams base{.eps = 1e-6F,
                                .rope = {.mode = ir::RopeMode::kNeox,
                                         .dims = 128,
                                         .original_context = 4096,
                                         .base = 10000.F,
                                         .scale = 1.F,
                                         .attn_factor = 1.F,
                                         .beta_fast = 32.F,
                                         .beta_slow = 1.F}};
  const auto accepts = [&](const ir::NormRopeParams& p) {
    const auto found = ex::Candidates(registry, {.op = ir::Fused(ir::FusedKind::kRmsNormMulRope),
                                                 .operands = operands,
                                                 .rows = 3,
                                                 .k = 128,
                                                 .arch = 121,
                                                 .features = ex::FeaturesForArch(121),
                                                 .params = ir::ToBytes(p)});
    return !found.empty();
  };
  ASSERT_TRUE(accepts(base));
  auto p = base;
  p.rope.mode = ir::RopeMode::kNormal;
  EXPECT_FALSE(accepts(p));
  p = base;
  p.rope.dims = 64;
  EXPECT_FALSE(accepts(p));
  p = base;
  p.rope.inverse = true;
  EXPECT_FALSE(accepts(p));
  p = base;
  p.rope.offset = 2;
  EXPECT_FALSE(accepts(p));
  p = base;
  p.rope.table = true;
  EXPECT_FALSE(accepts(p));
  p = base;
  p.eps = -1;
  EXPECT_FALSE(accepts(p));
  operands.back().encoding = Encoding::kF16;
  EXPECT_FALSE(accepts(base));
}

TEST(GgmlLowerTest, PrepareCapabilityDistinguishesItsOutputEncoding) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  const std::array operands{
      ex::OperandFormat{.operand = 0, .encoding = Encoding::kF32, .layout = Layout::kDense},
      ex::OperandFormat{.operand = ex::kOutputOperand,
                        .encoding = Encoding::kQ8_1,
                        .layout = Layout::kGgmlBlocks}};
  // The ordinary SelectionView supplies output encodings; a shape-only
  // query cannot claim a Q8_1 preparation for another target.
  for (const auto output : {Encoding::kQ8_1, Encoding::kF16, Encoding::kQ8_0}) {
    auto formats = operands;
    formats[1].encoding = output;
    const auto candidates = ex::Candidates(registry, {.op = ir::Primitive(ir::Op::kPrepare),
                                                      .operands = formats,
                                                      .rows = 1,
                                                      .k = 256,
                                                      .arch = 121});
    const bool q8 = std::ranges::any_of(
        candidates, [&](auto at) { return registry.at(at).name == "llmp.q8_1"; });
    EXPECT_EQ(q8, output == Encoding::kQ8_1);
  }
}

// GGML's fill computes F32 and F16 only (CheckFill): the capability says so,
// so a BF16 or I32 fill plans another implementation instead of a refused
// step.
TEST(GgmlLowerTest, FillCapabilityTakesOnlyTheEncodingsItsKernelFills) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  for (const auto output : {Encoding::kF32, Encoding::kF16, Encoding::kBF16, Encoding::kI32}) {
    const std::array operands{ex::OperandFormat{
        .operand = ex::kOutputOperand, .encoding = output, .layout = Layout::kDense}};
    const auto candidates = ex::Candidates(registry, {.op = ir::Primitive(ir::Op::kFill),
                                                      .operands = operands,
                                                      .rows = 1,
                                                      .k = 64,
                                                      .arch = 121});
    const bool fill = std::ranges::any_of(
        candidates, [&](auto at) { return registry.at(at).name == "ggml.fill"; });
    EXPECT_EQ(fill, output == Encoding::kF32 || output == Encoding::kF16)
        << llmp::format::Info(output).name;
  }
}

// llmp.argmax reads rows in place, strided or not, but each row's floats
// packed (CheckArgmax): the capability refuses at plan time what the kernel
// would refuse at launch.
TEST(GgmlLowerTest, ArgmaxCapabilityTakesStridedRowsOfPackedFloatsOnly) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kVocab = 1000, kPadded = 1024, kRows = 4;
  const auto accepts = [&](std::optional<ex::OperandMemory> memory,
                           std::array<std::uint64_t, 4> ne = {kVocab, kRows, 1, 1}) {
    const std::array operands{ex::OperandFormat{.operand = 0,
                                                .encoding = Encoding::kF32,
                                                .layout = Layout::kDense,
                                                .ne = ne,
                                                .memory = memory}};
    const auto candidates = ex::Candidates(
        registry,
        {.op = ir::Primitive(ir::Op::kArgmax), .operands = operands, .rows = ne[1], .arch = 121});
    return std::ranges::any_of(candidates,
                               [&](auto at) { return registry.at(at).name == "llmp.argmax"; });
  };
  const auto rows = [](std::uint64_t nb0, std::uint64_t nb1, std::uint64_t offset = 0) {
    return ex::OperandMemory{.nb = {nb0, nb1, nb1 * kRows, nb1 * kRows}, .view_offset = offset};
  };
  EXPECT_TRUE(accepts(std::nullopt));                          // descriptors alone
  EXPECT_TRUE(accepts(rows(4, kVocab * 4)));                   // packed
  EXPECT_TRUE(accepts(rows(4, kPadded * 4)));                  // a padded head's rows, in place
  EXPECT_FALSE(accepts(rows(8, kPadded * 8)));                 // elements not packed
  EXPECT_FALSE(accepts(rows(4, (kPadded * 4) + 2)));           // rows not whole floats apart
  EXPECT_FALSE(accepts(rows(4, 32)));                          // overlapping rows
  EXPECT_FALSE(accepts(rows(4, kPadded * 4, 2)));              // a misaligned view
  EXPECT_FALSE(accepts(std::nullopt, {kVocab, kRows, 2, 1}));  // not one matrix
}

// llmp.sample (T6a) takes the rows kind only, over rows as the argmax reads
// them, with packed I32 parameters a row; the other kinds stay the
// reference executor's.
TEST(GgmlLowerTest, SampleCapabilityTakesTheRowsKindOnly) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kVocab = 1000, kPadded = 1024, kRows = 4;
  const auto accepts = [&](ir::SampleKind kind, std::uint64_t padded, std::uint64_t params_nb1) {
    const ir::SampleParams p{.kind = kind};
    const std::array operands{
        ex::OperandFormat{.operand = 0,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {kVocab, kRows, 1, 1},
                          .memory = ex::OperandMemory{.nb = {4, padded * 4, padded * 4 * kRows,
                                                             padded * 4 * kRows}}},
        ex::OperandFormat{.operand = 1,
                          .encoding = Encoding::kI32,
                          .layout = Layout::kDense,
                          .ne = {10, kRows, 1, 1},
                          .memory = ex::OperandMemory{
                              .nb = {4, params_nb1, params_nb1 * kRows, params_nb1 * kRows}}}};
    const auto candidates = ex::Candidates(registry, {.op = ir::Primitive(ir::Op::kSample),
                                                      .operands = operands,
                                                      .rows = kRows,
                                                      .arch = 121,
                                                      .params = std::as_bytes(std::span(&p, 1))});
    return std::ranges::any_of(candidates,
                               [&](auto at) { return registry.at(at).name == "llmp.sample"; });
  };
  EXPECT_TRUE(accepts(ir::SampleKind::kRows, kVocab, 40));
  EXPECT_TRUE(accepts(ir::SampleKind::kRows, kPadded, 40));   // a padded head's rows, in place
  EXPECT_FALSE(accepts(ir::SampleKind::kRows, kPadded, 48));  // parameters not packed
  EXPECT_FALSE(accepts(ir::SampleKind::kSeeded, kVocab, 40));
  EXPECT_FALSE(accepts(ir::SampleKind::kGreedy, kVocab, 40));
}

TEST(GgmlLowerTest, StatelessSharedQ8PreparationLowersUnderDefaultPolicy) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  constexpr std::uint64_t k = 2304;
  const auto registry = PlanningRegistry();
  for (const std::uint32_t rows : {1U, 2U, 8U}) {
    SCOPED_TRACE(rows);
    ir::Builder b;
    b.SetComponent(1);
    b.SetOwner(0);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({k, rows})), "packed_f32");
    const auto q4 = b.Weight(
        {.encoding = Encoding::kQ4_K, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({k, 64})},
        {.component = 1, .role = 0}, "q4_weight");
    const auto q6 = b.Weight(
        {.encoding = Encoding::kQ6_K, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({k, 64})},
        {.component = 1, .role = 1}, "q6_weight");
    b.Output(b.MatMul(q4, x));
    b.Output(b.MatMul(q6, x));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), pl::Policy{});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);

    std::size_t quantizers = 0, prepared_products = 0;
    for (const auto& selected : plan->steps) {
      const auto& name = registry.at(selected.implementation).name;
      quantizers += name == "llmp.q8_1";
      prepared_products += name == "llmp.mmvq.prepared";
    }
    ASSERT_EQ(quantizers, 1U);
    ASSERT_EQ(prepared_products, 2U);

    const std::array weights{
        co::StepWeight{.tensor = q4,
                       .ref = {.component = 1, .role = 0},
                       .parts = {{"q4_weight", llmp::format::PartRole::kData}}},
        co::StepWeight{.tensor = q6,
                       .ref = {.component = 1, .role = 1},
                       .parts = {{"q6_weight", llmp::format::PartRole::kData}}}};
    const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), weights};
    auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    EXPECT_TRUE(lowered->measuring);
    EXPECT_LE(lowered->physical_tensors.size(), lowered->descriptor_bound);
    std::size_t lowered_quantizers = 0, lowered_prepared_products = 0;
    for (const auto& step : lowered->plan.steps) {
      lowered_quantizers += step.implementation == "llmp.q8_1";
      lowered_prepared_products += step.implementation == "llmp.mmvq.prepared";
    }
    EXPECT_EQ(lowered_quantizers, 1U);
    EXPECT_EQ(lowered_prepared_products, 2U);

    const auto prep = std::ranges::find_if(plan->graph.nodes(), [](const ir::Node& node) {
      return node.key == ir::Primitive(ir::Op::kPrepare);
    });
    ASSERT_NE(prep, plan->graph.nodes().end());
    ASSERT_EQ(prep->nsrc, 1U);
    ASSERT_EQ(prep->nout, 1U);
    const auto input_id = prep->src[0];
    const auto prepared_id = prep->out[0];
    EXPECT_EQ(plan->graph.tensor(input_id).format.encoding, Encoding::kF32);
    EXPECT_EQ(plan->graph.tensor(input_id).format.layout, Layout::kDense);
    EXPECT_EQ(plan->graph.tensor(prepared_id).format.encoding, Encoding::kQ8_1);
    EXPECT_EQ(plan->graph.tensor(prepared_id).format.layout, Layout::kGgmlBlocks);
    const auto input =
        std::ranges::find(lowered->physical_tensors, input_id, &kg::PhysicalTensor::tensor);
    const auto prepared =
        std::ranges::find(lowered->physical_tensors, prepared_id, &kg::PhysicalTensor::tensor);
    ASSERT_NE(input, lowered->physical_tensors.end());
    ASSERT_NE(prepared, lowered->physical_tensors.end());
    ASSERT_NE(input->descriptor, nullptr);
    ASSERT_NE(prepared->descriptor, nullptr);
    EXPECT_EQ(input->root, plan->graph.root(input_id));
    EXPECT_EQ(prepared->root, plan->graph.root(prepared_id));
    const std::uint64_t padded_row_bytes = ((k + 511) / 512) * 512 / 32 * 36;
    EXPECT_EQ(kg::WrittenBytes(plan->graph, plan->graph.root(prepared_id)),
              padded_row_bytes * rows);

    std::size_t actual_prepared_products = 0;
    for (const ggml_tensor* node : lowered->nodes) {
      if (kg::LlmpOpOf(node) != kg::LlmpOp::kMmvqPrepared) continue;
      ++actual_prepared_products;
      ASSERT_NE(node->src[1], nullptr);
      ASSERT_NE(node->src[2], nullptr);
      EXPECT_EQ(node->src[1], prepared->descriptor);
      EXPECT_EQ(node->src[2], input->descriptor);
    }
    EXPECT_EQ(actual_prepared_products, 2U);

    const auto q8_root = std::ranges::find(lowered->physical_roots, plan->graph.root(prepared_id),
                                           &kg::PhysicalRoot::root);
    ASSERT_NE(q8_root, lowered->physical_roots.end());
    EXPECT_GE(q8_root->bytes, kg::WrittenBytes(plan->graph, q8_root->root));

    const auto disjoint = [](const kg::PhysicalRoot& a, const kg::PhysicalRoot& c) {
      return a.offset + a.bytes <= c.offset || c.offset + c.bytes <= a.offset;
    };
    for (const auto output : plan->graph.outputs()) {
      const auto output_root = std::ranges::find(lowered->physical_roots, plan->graph.root(output),
                                                 &kg::PhysicalRoot::root);
      ASSERT_NE(output_root, lowered->physical_roots.end());
      EXPECT_TRUE(disjoint(*q8_root, *output_root));
    }

    kn::Addresses bound_addresses{};
    bound_addresses.weight = [](const ir::WeightRef& ref,
                                llmp::format::PartRole part) -> std::uint64_t {
      if (part != llmp::format::PartRole::kData || ref.component != 1) return 0;
      return ref.role == 0 ? 0x10000000U : ref.role == 1 ? 0x20000000U : 0;
    };
    bound_addresses.activations = 0x80000000U;
    bound_addresses.activation_bytes = plan->placement.extent + 4096;
    bound_addresses.activation_alignment = 4096;
    auto bound = kg::LowerStep(kn::LowerInput(*plan, io, bound_addresses), registry, Device());
    ASSERT_TRUE(bound) << (bound ? "" : bound.error().detail);
    EXPECT_FALSE(bound->measuring);
    EXPECT_LE(bound->physical_tensors.size(), bound->descriptor_bound);
    const auto bound_prep = std::ranges::find_if(bound->plan.steps, [](const kg::PlanStep& step) {
      return step.implementation == "llmp.q8_1";
    });
    ASSERT_NE(bound_prep, bound->plan.steps.end());
    ASSERT_EQ(bound_prep->nodes.size(), 1U);
    const auto* bound_q8 = kg::PhysicalTensorOf(*bound, bound_prep->nodes[0]);
    ASSERT_NE(bound_q8, nullptr);
    ASSERT_EQ(bound_q8->root, plan->graph.root(prepared_id));
    EXPECT_GE(bound->extent, kg::WrittenBytes(plan->graph, bound_q8->root));
  }
}

TEST(GgmlLowerTest, StatelessPrepareRefusesUnsupportedTargetAndSourceForms) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();
  const auto rejected = [&](Encoding source_encoding, Encoding target_encoding,
                            Layout target_layout) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(source_encoding, ir::ShapeOf({2304, 2})));
    const auto weight = b.Weight({.encoding = Encoding::kQ4_K,
                                  .layout = Layout::kGgmlBlocks,
                                  .shape = ir::ShapeOf({2304, 64})},
                                 {.component = 1, .role = 0});
    const auto prepared = b.Prepare(x, target_encoding, target_layout);
    b.Output(b.MatMul(weight, prepared));
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph) << (graph ? "" : graph.error().detail);
    if (!graph) return;
    EXPECT_FALSE(pl::Plan(graph->Clone(), registry, Gb10(), pl::Policy{}));
  };
  rejected(Encoding::kF32, Encoding::kQ8_0, Layout::kGgmlBlocks);
  rejected(Encoding::kF16, Encoding::kQ8_1, Layout::kGgmlBlocks);
}

TEST(GgmlLowerTest, CapabilitiesRouteAsUpstream) {
  using llmp::format::Encoding;
  EXPECT_TRUE(kg::MmvqRouted(Encoding::kQ4_0, 121, 8));
  EXPECT_FALSE(kg::MmvqRouted(Encoding::kQ4_0, 121, 9));
  EXPECT_TRUE(kg::MmvqRouted(Encoding::kQ2_K, 121, 6));
  EXPECT_FALSE(kg::MmvqRouted(Encoding::kQ2_K, 121, 7));
  EXPECT_TRUE(kg::MmvqRouted(Encoding::kQ8_0, 86, 8));
  EXPECT_FALSE(kg::MmvqRouted(Encoding::kQ2_K, 89, 5));
  EXPECT_TRUE(kg::MmvqRouted(Encoding::kQ3_K, 89, 6));
  EXPECT_FALSE(kg::MmvqRouted(Encoding::kF16, 121, 1));
  // The fused quantized GLU takes one column of gate and up weights of one
  // type (MulMatVecQGluFusible), so a mixed pair stays two products.
  const ex::Capability* glu = kg::CapabilityOf("ggml.mul_mat_geglu.mmvq_fused");
  ASSERT_NE(glu, nullptr);
  ASSERT_NE(glu->accepts, nullptr);
  const ir::GluParams geglu{.kind = ir::GluKind::kGeGluTanh};
  using llmp::format::Layout;
  std::array<ex::OperandFormat, 3> operands{
      {{.operand = 0, .encoding = Encoding::kQ4_0, .layout = Layout::kGgmlBlocks},
       {.operand = 1, .encoding = Encoding::kQ4_0, .layout = Layout::kGgmlBlocks},
       {.operand = 2, .encoding = Encoding::kF32, .layout = Layout::kDense}}};
  ex::CapabilityQuery query{.op = glu->op,
                            .operands = operands,
                            .rows = 1,
                            .k = 2560,
                            .n = 10240,
                            .arch = 121,
                            .params = std::as_bytes(std::span(&geglu, 1))};
  EXPECT_TRUE(glu->accepts(query));
  query.rows = 2;
  EXPECT_FALSE(glu->accepts(query));
  query.rows = 1;
  operands[1].encoding = Encoding::kQ6_K;
  EXPECT_FALSE(glu->accepts(query));
  // Every declared capability is a capability of its implementation's IR
  // key and, but for the module's own families, stands alone.
  for (const kg::CapabilityDeclaration& d : kg::CapabilityDeclarations()) {
    ASSERT_NE(d.capability, nullptr) << d.name;
    EXPECT_EQ(kg::CapabilityOf(d.name), d.capability) << d.name;
    EXPECT_FALSE(kg::AcceptsTextOf(d.name).empty()) << d.name;
    EXPECT_TRUE(d.capability->group.empty() || d.capability->group == "ggml.mul_mat" ||
                d.capability->group == "ggml.mul_mat_id" ||
                d.capability->group == "ggml.flash_attn_ext")
        << d.name;
  }
}

TEST(GgmlLowerTest, Fp4IndexScoringRequiresHardwareAndPreservesEncoding) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  for (bool rounded : {false, true}) {
    ir::Builder b;
    b.SetOwner(0);
    auto q = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 32, 1})));
    auto k = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({128, 1, 32})));
    auto w = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({32})));
    const ir::RoundedIndexScoreParams fp4{.query = ir::QueryRounding::kFp4};
    if (rounded)
      b.Output(
          b.RoundedIndexScore(q, k, w, b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1}))), fp4));
    else
      b.Output(b.IndexScore(q, k, w, b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({32}))), fp4));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
    const std::vector staged(step.graph.inputs().begin(), step.graph.inputs().end());
    for (auto input : staged)
      step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
    const pl::StepShape shape{.segments = {{.rows = 1, .outputs = 1}}};
    auto facts = Gb10();
    facts.features = ex::kF16Mma;
    auto plan_with = [&](std::uint64_t alignment) {
      return pl::Plan(step.graph.Clone(), registry, facts, {},
                      {.staged = staged,
                       .written = kg::WrittenBytes,
                       .shape = &shape,
                       .activation_alignment = alignment});
    };
    EXPECT_FALSE(plan_with(256));
    facts.features |= ex::kHwFp4;
    EXPECT_FALSE(plan_with(2));
    auto plan = plan_with(256);
    ASSERT_TRUE(plan) << plan.error().detail;
    auto lowered = kg::LowerStep({*plan, step, shape, {}, 256}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->plan.steps.size(), 1U);
    EXPECT_EQ(kg::LlmpOpOf(lowered->nodes.back()), kg::LlmpOp::kFp4IndexScore);
  }
}
TEST(GgmlLowerTest, StructuralRegistryIncludesOnlyDeclaredConcreteRecipeContracts) {
  const auto entries = kg::PlanningImplementations();
  const auto registry = ex::Registry::Create(entries);
  ASSERT_TRUE(registry) << registry.error().detail;
  for (const auto& recipe : kg::RecipeDeclarations()) {
    const auto at = registry->Find(recipe.name);
    ASSERT_TRUE(at) << recipe.name;
    const auto& entry = registry->at(*at);
    const auto* capability = kg::CapabilityOf(recipe.name);
    EXPECT_EQ(entry.operation, capability ? capability->op : recipe.operation) << recipe.name;
    EXPECT_FALSE(recipe.numerical_contract.empty()) << recipe.name;
    EXPECT_NE(entry.variant.find(recipe.numerical_contract), std::string::npos) << recipe.name;
    EXPECT_EQ(entry.capability.has_value(), capability != nullptr) << recipe.name;
  }
  const auto helper = registry->Find(kg::kVecQName);
  ASSERT_TRUE(helper);
  EXPECT_FALSE(registry->at(*helper).capability);
}

// Descriptor-only lowering: no backend, launch or device work is created.
// The direct view output is important: a later reshape cannot hide the view's
// agreement with the IR. Q8 axis zero is singleton in storage blocks.
TEST(GgmlLowerTest, SingletonStorageUnitAxesLowerWithCanonicalUnobservableStrides) {
  const auto registry = PlanningRegistry();
  for (const auto encoding : {llmp::format::Encoding::kF32, llmp::format::Encoding::kQ8_0}) {
    for (const bool single_first : {false, true}) {
      for (const bool reshape : {false, true}) {
        SCOPED_TRACE(static_cast<unsigned>(encoding));
        SCOPED_TRACE(single_first);
        SCOPED_TRACE(reshape);
        ir::Builder builder;
        builder.SetOwner(0);
        auto format = ir::Dense(
            encoding, ir::ShapeOf({encoding == llmp::format::Encoding::kF32 ? 14U : 14U * 32U}));
        if (encoding == llmp::format::Encoding::kQ8_0)
          format.layout = llmp::format::Layout::kGgmlBlocks;
        const auto per = ir::UnitElements(format);
        const auto unit = ir::UnitBytes(format);
        const auto root = builder.Input(format);
        const auto shape = single_first ? ir::ShapeOf({per, 4, 3}) : ir::ShapeOf({4 * per, 1, 3});
        const std::array<std::uint64_t, 4> strides =
            single_first ? std::array<std::uint64_t, 4>{123456, unit, 4 * unit, 987655}
                         : std::array<std::uint64_t, 4>{unit, 123456, 4 * unit, 987655};
        const auto view = builder.View(root, shape, strides, unit);
        ASSERT_TRUE(builder.ok());
        EXPECT_TRUE(ir::IsContiguous(builder.tensor(view)));
        // Moving the other singleton axis first must not introduce a fake
        // native transposition, either, even when that view is returned directly.
        const bool permute = !single_first && per == 1;
        const auto value = permute ? builder.Permute(view, {1, 0, 2, 3}) : view;
        builder.Output(reshape ? builder.Reshape(value, ir::ShapeOf({12 * per})) : value);
        auto graph = std::move(builder).Finish();
        ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
        const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
        auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
        ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
        const kn::Addresses addresses{};
        auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
        ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
        ASSERT_EQ(lowered->inputs.size(), 1U);
        ASSERT_EQ(lowered->outputs.size(), 1U);
        EXPECT_EQ(lowered->outputs[0].device_address, lowered->inputs[0].device_address + unit);
        EXPECT_EQ(lowered->outputs[0].bytes, 12 * unit);
        EXPECT_TRUE(lowered->plan.steps.empty());  // No materialization was introduced.
        const auto mapped = plan->tensors.at(view.v);
        const auto found = std::ranges::find_if(lowered->physical_tensors, [&](const auto& value) {
          return value.tensor == mapped && value.descriptor->op == GGML_OP_VIEW;
        });
        ASSERT_NE(found, lowered->physical_tensors.end());
        const auto* native = found->descriptor;
        EXPECT_TRUE(ggml_is_contiguous(native));
        EXPECT_FALSE(ggml_is_permuted(native));
        if (permute) {
          const auto permuted = std::ranges::find_if(lowered->physical_tensors, [&](const auto& t) {
            return t.tensor == plan->tensors.at(value.v) && t.descriptor->op == GGML_OP_PERMUTE;
          });
          ASSERT_NE(permuted, lowered->physical_tensors.end());
          EXPECT_EQ(permuted->descriptor->nb[0], unit);
          EXPECT_FALSE(ggml_is_permuted(permuted->descriptor));
          EXPECT_TRUE(ggml_is_contiguous(permuted->descriptor));
        }
        // Preserve the representable trailing stride; only the inactive
        // first axis or the false permutation at axis one needs adjustment.
        const auto expected = std::array<std::uint64_t, 4>{unit, single_first ? unit : 4 * unit,
                                                           4 * unit, strides[3]};
        for (std::size_t axis = 0; axis < expected.size(); ++axis) {
          EXPECT_EQ(native->ne[axis], static_cast<std::int64_t>(shape.ne[axis]));
          EXPECT_EQ(native->nb[axis], expected[axis]);
        }
        // Compare every addressed storage unit, including a nonzero root
        // offset. Both descriptors must identify exactly the same bytes.
        for (std::uint64_t i2 = 0; i2 < shape.ne[2]; ++i2)
          for (std::uint64_t i1 = 0; i1 < shape.ne[1]; ++i1)
            for (std::uint64_t i0 = 0; i0 < shape.ne[0] / per; ++i0)
              EXPECT_EQ(i0 * native->nb[0] + i1 * native->nb[1] + i2 * native->nb[2],
                        i0 * strides[0] + i1 * strides[1] + i2 * strides[2]);
      }
    }
  }
}

TEST(GgmlLowerTest, SingletonNormalizationPreservesHarmlessPaddedRouteIdPitches) {
  const auto registry = PlanningRegistry();
  for (const std::uint64_t rows : {1U, 3U}) {
    SCOPED_TRACE(rows);
    ir::Builder builder;
    builder.SetOwner(0);
    const auto root =
        builder.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({256, rows})));
    const std::array<std::uint64_t, 4> strides{4, 1024, 1024 * rows, 1024 * rows};
    const auto ids = builder.View(root, ir::ShapeOf({6, rows}), strides, 0);
    // Spatial result ports are contiguous. Keep the single-row direct alias;
    // explicitly copy the multirow padded view into its supported result port.
    builder.Output(rows == 1 ? ids : builder.Cont(ids));
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    const auto mapped = plan->tensors.at(ids.v);
    const auto found = std::ranges::find_if(lowered->physical_tensors, [&](const auto& value) {
      return value.tensor == mapped && value.descriptor->op == GGML_OP_VIEW;
    });
    ASSERT_NE(found, lowered->physical_tensors.end());
    const auto* native = found->descriptor;
    for (std::size_t axis = 0; axis < strides.size(); ++axis)
      EXPECT_EQ(native->nb[axis], strides[axis]);
    EXPECT_FALSE(ggml_is_permuted(native));
    EXPECT_EQ(ggml_is_contiguous(native), rows == 1);
    EXPECT_EQ(native->view_offs, 0U);
    EXPECT_EQ(native->view_src, native->src[0]);
    ASSERT_EQ(lowered->inputs.size(), 1U);
    ASSERT_EQ(lowered->outputs.size(), 1U);
    EXPECT_EQ(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(native->data)),
              lowered->inputs[0].device_address);
    EXPECT_EQ(ggml_nbytes(native), 1024 * (rows - 1) + 24);
    EXPECT_EQ(lowered->outputs[0].bytes, 24 * rows);
    if (rows == 1) {
      EXPECT_EQ(lowered->outputs[0].device_address, lowered->inputs[0].device_address);
      EXPECT_TRUE(lowered->plan.steps.empty());
    } else {
      // Exactly the requested copy reads the original padded view: no hidden
      // view materialization, and the second row still uses the1024-byte pitch.
      ASSERT_EQ(lowered->plan.steps.size(), 1U);
      ASSERT_EQ(lowered->plan.steps[0].nodes.size(), 1U);
      const auto* copy = lowered->plan.steps[0].nodes[0];
      EXPECT_EQ(copy->op, GGML_OP_CONT);
      EXPECT_EQ(copy->src[0], native);
      EXPECT_TRUE(ggml_is_contiguous(copy));
      EXPECT_EQ(copy->nb[1], 24U);
      EXPECT_EQ(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(copy->data)),
                lowered->outputs[0].device_address);
    }
  }
}

TEST(GgmlLowerTest, CanonicalSingletonStridesKeepLiveGapsAndRootBoundsExact) {
  ir::Builder builder;
  builder.SetOwner(0);
  const auto format = ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({16}));
  const auto root = builder.Input(format);
  const auto gap = builder.View(root, ir::ShapeOf({4, 1, 3}), {4, 123456, 20, 987655}, 0);
  ASSERT_TRUE(builder.ok());
  EXPECT_FALSE(ir::IsContiguous(builder.tensor(gap)));
  builder.Output(builder.Cont(gap));
  auto graph = std::move(builder).Finish();
  ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
  const auto registry = PlanningRegistry();
  auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
  ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
  const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
  const kn::Addresses addresses{};
  auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
  ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
  const auto mapped = plan->tensors.at(gap.v);
  const auto found = std::ranges::find_if(lowered->physical_tensors, [&](const auto& value) {
    return value.tensor == mapped && value.descriptor->op == GGML_OP_VIEW;
  });
  ASSERT_NE(found, lowered->physical_tensors.end());
  EXPECT_EQ(found->descriptor->nb[0], 4U);
  EXPECT_EQ(found->descriptor->nb[2], 20U);  // The live gap is never canonicalized away.
  EXPECT_FALSE(ggml_is_contiguous(found->descriptor));
  ASSERT_EQ(lowered->plan.steps.size(), 1U);
  EXPECT_EQ(lowered->plan.steps[0].nodes[0]->op, GGML_OP_CONT);

  ir::Builder bad_reshape;
  const auto gap_root = bad_reshape.Input(format);
  const auto gap_view =
      bad_reshape.View(gap_root, ir::ShapeOf({4, 1, 3}), {4, 123456, 20, 987655}, 0);
  bad_reshape.Reshape(gap_view, ir::ShapeOf({12}));
  EXPECT_FALSE(bad_reshape.ok());  // Singleton tolerance does not permit a live-gap reshape.
  ir::Builder out_of_bounds;
  const auto short_root =
      out_of_bounds.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({12})));
  out_of_bounds.View(short_root, ir::ShapeOf({4, 1, 3}), {4, 123456, 20, 987655}, 0);
  EXPECT_FALSE(out_of_bounds.ok());
}

// Pure inventory tests deliberately do not allocate an arena. The two graphs
// have the same node/tensor counts, so changing used experts must change native
// capacity from the real reduction source rather than a fixed imported bound.
TEST(GgmlLowerConstruction, ReductionUsesActualWidthAndChecksOverflow) {
  const auto graph = [](std::uint64_t used) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({16, used, 1})));
    const auto w = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({used, 1})));
    const auto ids = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({used, 1})));
    const auto scale = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1, used, 1})));
    b.Output(b.ExpertReduce(x, w, ids, scale));
    return std::move(b).Finish();
  };
  std::array<std::size_t, 2> counts{};
  for (const auto [index, width] : {std::pair{0U, 2U}, std::pair{1U, 10U}}) {
    auto original = graph(width);
    ASSERT_TRUE(original);
    auto clone = original->Clone();
    ASSERT_TRUE(clone) << clone.error().detail;
    pl::StepPlan plan{.graph = std::move(*clone),
                      .steps = {},
                      .regions = {},
                      .placement = {},
                      .applied = {},
                      .from = {},
                      .tensors = {},
                      .decomposed = {}};
    const co::GraphBuildIO io{*original, original->inputs(), original->outputs(), {}};
    const kn::Addresses addresses{};
    auto inventory = kg::LowerConstructionOf({plan, io, addresses});
    ASSERT_TRUE(inventory) << (inventory ? "" : inventory.error().detail);
    counts[index] = inventory->descriptors;
    // An impossible source width is refused by inventory, before arena sizing
    // can truncate it. Test corruption bypasses the normal graph verifier.
    auto& source = const_cast<ir::TensorDesc&>(plan.graph.tensor(ir::TensorId{0}));
    source.format.shape.ne[1] = UINT64_MAX;
    EXPECT_FALSE(kg::LowerConstructionOf({plan, io, addresses}));
    source.format.shape.ne[1] = UINT32_MAX;
    EXPECT_FALSE(kg::LowerConstructionOf({plan, io, addresses}));  // Physical ID width.
  }
  EXPECT_EQ(counts[1] - counts[0], 16U);
}

TEST(GgmlLowerConstruction, ActualReplacedOutputsAndCommitSavesAreCounted) {
  ir::Builder b;
  const auto logits = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({8, 1})));
  const auto route = b.Route(logits, {}, {}, {}, {.experts = 8, .used = 2});
  const auto rows = b.Input(ir::Dense(llmp::format::Encoding::kI64, ir::ShapeOf({1})));
  b.Output(route[0]);
  b.Output(route[1]);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph);
  co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
  auto cloned = step.graph.Clone();
  ASSERT_TRUE(cloned);
  pl::StepPlan plan{.graph = std::move(*cloned),
                    .steps = {},
                    .regions = {},
                    .placement = {},
                    .applied = {},
                    .from = {},
                    .tensors = {},
                    .decomposed = {}};
  const pl::StepShape shape{.phase = pl::Phase::kVerify, .segments = {{.rows = 1}}};
  const kn::Addresses addresses{};
  const kn::LowerInput input{plan, step, shape, addresses};
  const auto initial = kg::LowerConstructionOf(input);
  ASSERT_TRUE(initial);
  pl::Applied replacement;
  replacement.replaced.push_back(step.graph.producer(route[0]));
  ASSERT_EQ(step.graph.node(replacement.replaced.front()).nout, 2U);
  plan.applied.push_back(std::move(replacement));
  const auto replaced = kg::LowerConstructionOf(input);
  ASSERT_TRUE(replaced);
  EXPECT_EQ(replaced->descriptors - initial->descriptors, 2U);
  // Inventory follows actual save entries, independently of owner/row bounds.
  for (std::uint32_t layer = 0; layer < 3; ++layer)
    step.saves.push_back(
        {.layer = layer, .what = "router weights", .tensor = route[1], .rows = rows});
  const auto saves = kg::LowerConstructionOf(input);
  ASSERT_TRUE(saves);
  EXPECT_EQ(saves->descriptors - replaced->descriptors, 12U);
  step.saves.clear();
  const auto cleared = kg::LowerConstructionOf(input);
  ASSERT_TRUE(cleared);
  EXPECT_EQ(cleared->bytes, replaced->bytes);
  plan.applied.back().replaced.front() = ir::NodeId{UINT32_MAX - 1};
  EXPECT_FALSE(kg::LowerConstructionOf(input));
  plan.applied.back().replaced.front() = ir::NodeId{};
  EXPECT_FALSE(kg::LowerConstructionOf(input));
}

TEST(GgmlLowerTest, BackendOwnsInt32IndexBounds) {
  // RE-037: [n_kv, rows] F32 permuted puts its plane stride (2^31 bytes
  // here) in a dimension GGML takes as int.
  ir::Builder b;
  const ir::TensorId scores =
      b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({65536, 8192})));
  const ir::TensorId p = b.Permute(scores, {0, 2, 1, 3});
  EXPECT_EQ(b.tensor(p).nb[1], 65536ULL * 8192 * 4);
  auto g = std::move(b).Finish();
  ASSERT_TRUE(g.has_value());
  EXPECT_FALSE(kg::CheckIrIndexBounds(*g).has_value());

  // The same past the rank: a transpose's source's plane stride (GGML's
  // permute holds all four), and flash attention's mask plane at 262,144
  // cells and 4,096 rows (nb32 is int32).
  {
    ir::Builder t;
    t.Transpose(t.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({65536, 8192}))));
    auto r = std::move(t).Finish();
    ASSERT_TRUE(r.has_value());
    EXPECT_FALSE(kg::CheckIrIndexBounds(*r).has_value());
  }
  {
    ir::Builder a;
    const ir::TensorId q = a.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({8, 4096})));
    const ir::TensorId k =
        a.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({8, 262144})));
    const ir::TensorId mask =
        a.Input(ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({262144, 4096})));
    a.Attention(q, k, k, mask, {}, ir::AttnParams{});
    auto r = std::move(a).Finish();
    ASSERT_TRUE(r.has_value());
    EXPECT_FALSE(kg::CheckIrIndexBounds(*r).has_value());
  }

  ir::Builder wide;
  wide.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({std::uint64_t{1} << 31})));
  auto w = std::move(wide).Finish();
  ASSERT_TRUE(w.has_value());
  EXPECT_FALSE(kg::CheckIrIndexBounds(*w).has_value());

  // Within the limits a large weight's last stride may exceed it: it is past
  // the rank.
  ir::Builder ok;
  ok.Weight(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({4096, 262144})),
            ir::WeightRef{.role = 1});
  auto accepted = std::move(ok).Finish();
  ASSERT_TRUE(accepted.has_value());
  EXPECT_TRUE(kg::CheckIrIndexBounds(*accepted).has_value());
}

TEST(GgmlLowerTest, FusedAttentionCannotHideOriginalInt32StrideRequirements) {
  const auto make = [](bool fused) {
    ir::Builder builder;
    const auto q = builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({8, 4096})));
    const auto raw =
        builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({8, 1, 131072})));
    const auto compressed =
        builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({8, 1, 131072})));
    const auto mask =
        builder.Input(ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({262144, 4096})));
    ir::TensorId out;
    if (fused) {
      out = builder.Fused(ir::FusedKind::kStateBankAttention, std::array{q, raw, compressed, mask},
                          ir::AttnParams{})[0];
    } else {
      const auto joined = builder.Concat(raw, compressed, 2);
      const auto keys = builder.Permute(joined, {0, 2, 1, 3});
      out = builder.Attention(q, keys, keys, mask, {}, ir::AttnParams{});
    }
    builder.Output(out);
    return std::move(builder).Finish();
  };
  auto primitive = make(false);
  auto fused = make(true);
  ASSERT_TRUE(primitive);
  ASSERT_TRUE(fused);
  EXPECT_FALSE(kg::CheckIrIndexBounds(*primitive));
  // The primitive attention is now hidden inside a fusion, whose leaf mask's
  // plane stride lies past its rank. It must not erase the original bound.
  EXPECT_TRUE(kg::CheckIrIndexBounds(*fused));
  pl::StepPlan plan{.graph = std::move(*fused),
                    .steps = {},
                    .regions = {},
                    .placement = {},
                    .applied = {},
                    .from = {},
                    .tensors = {},
                    .decomposed = {}};
  const co::GraphBuildIO io{*primitive, primitive->inputs(), primitive->outputs(), {}};
  const kn::Addresses addresses{};
  auto lowered = kg::LowerStep({plan, io, addresses}, PlanningRegistry(), Device());
  ASSERT_FALSE(lowered);
  EXPECT_EQ(lowered.error().error, kg::KernelError::kRejected);
  EXPECT_NE(lowered.error().detail.find("stride 2 exceeds int32 indexing"), std::string::npos);
}

TEST(GgmlLowerTest, ForwardInterleavedRopeCapabilityRequiresActualSectionsAndPositionPlanes) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto* capability = kg::CapabilityOf("ggml.rope.ext");
  ASSERT_NE(capability, nullptr);
  std::array operands{
      ex::OperandFormat{
          .operand = 0, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {128, 1, 5, 1}},
      ex::OperandFormat{
          .operand = 1, .encoding = Encoding::kI32, .layout = Layout::kDense, .ne = {20, 1, 1, 1}},
      ex::OperandFormat{.operand = ex::kOutputOperand,
                        .encoding = Encoding::kF32,
                        .layout = Layout::kDense,
                        .ne = {128, 1, 5, 1}}};
  const ir::RopeParams valid{.mode = ir::RopeMode::kInterleavedMulti,
                             .dims = 64,
                             .original_context = 262144,
                             .base = 1.0e7F,
                             .sections = {11, 11, 10, 0}};
  const auto accepts = [&](ir::RopeParams params) {
    const auto bytes = ir::ToBytes(params);
    const ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kRope),
                                    .operands = operands,
                                    .rows = 5,
                                    .arch = kGb10,
                                    .params = bytes};
    return capability->accepts(query);
  };
  EXPECT_TRUE(accepts(valid));
  operands[1].ne[0] = 5;
  EXPECT_FALSE(accepts(valid));
  operands[1].ne[0] = 20;
  auto params = valid;
  params.sections = {0, 0, 0, 32};
  EXPECT_FALSE(accepts(params));
  params = valid;
  params.sections[0] = UINT32_MAX;
  EXPECT_FALSE(accepts(params));
  params = valid;
  params.inverse = true;
  EXPECT_FALSE(accepts(params));
  params = valid;
  params.offset = 3;
  EXPECT_FALSE(accepts(params));
  params = valid;
  params.dims = 130;
  EXPECT_FALSE(accepts(params));
  params = valid;
  params.rotated_dims = 32;
  EXPECT_FALSE(accepts(params));
  // GGML's vision rotation (I1): pairs (i, i + dims) over exactly a head
  // of 2 · dims from its first value (rope.cu rope_vision), nothing else.
  params = valid;
  params.mode = ir::RopeMode::kVision;
  EXPECT_TRUE(accepts(params));
  params.dims = 32;
  EXPECT_FALSE(accepts(params));
  params.dims = 64;
  params.offset = 2;
  EXPECT_FALSE(accepts(params));
  params = valid;
  params.mode = ir::RopeMode::kMulti;
  EXPECT_TRUE(accepts(params));
  // CheckRopeExt's scalar domain: no YaRN or Llama 3 scaling in a
  // multi-section mode, finite parameters, positive base, scale and
  // attention factor; refused here so the planner falls back.
  params = valid;
  params.ext_factor = 1.0F;
  EXPECT_FALSE(accepts(params));
  params = valid;
  params.llama3 = true;
  EXPECT_FALSE(accepts(params));
  for (const float bad : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    params = valid;
    params.scale = bad;
    EXPECT_FALSE(accepts(params)) << bad;
    params = valid;
    params.base = bad;
    EXPECT_FALSE(accepts(params)) << bad;
    params = valid;
    params.attn_factor = bad;
    EXPECT_FALSE(accepts(params)) << bad;
  }
  params = valid;
  params.beta_fast = std::numeric_limits<float>::infinity();
  EXPECT_FALSE(accepts(params));
  params = valid;
  params.scale = 0.5F;
  params.attn_factor = 1.5F;
  EXPECT_TRUE(accepts(params));
  operands[2].ne[0] = 64;
  EXPECT_FALSE(accepts(valid));
  operands[2].ne[0] = 128;
  operands[0].encoding = Encoding::kBF16;
  EXPECT_FALSE(accepts(valid));
  operands[0].encoding = Encoding::kF32;
  // Earlier ordinary NORMAL/NEOX routes retain their existing domain.
  operands[1].ne[0] = 5;
  params = valid;
  params.sections = {};
  params.mode = ir::RopeMode::kNormal;
  EXPECT_TRUE(accepts(params));
  params.mode = ir::RopeMode::kNeox;
  EXPECT_TRUE(accepts(params));
}

TEST(GgmlLowerTest, ForwardMultiSectionRopeLowersToNativeMode) {
  for (auto mode : {ir::RopeMode::kMulti, ir::RopeMode::kInterleavedMulti}) {
    const auto registry = PlanningRegistry();
    ir::Builder builder;
    builder.SetOwner(0);
    const auto x = builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({128, 1, 5})));
    const auto positions =
        builder.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({20})));
    const ir::RopeParams params{.mode = mode,
                                .dims = 64,
                                .original_context = 262144,
                                .base = 1.0e7F,
                                .sections = {11, 11, 10, 0}};
    const auto value = builder.Rope(x, positions, {}, params);
    builder.Output(value);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    ASSERT_EQ(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, "ggml.rope.ext");
    const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    const auto actual = std::ranges::find_if(lowered->physical_tensors, [&](const auto& tensor) {
      return tensor.tensor == plan->tensors.at(value.v) && tensor.descriptor->op == GGML_OP_ROPE;
    });
    ASSERT_NE(actual, lowered->physical_tensors.end());
    const auto* native = actual->descriptor;
    EXPECT_EQ(native->op_params[2],
              mode == ir::RopeMode::kMulti ? GGML_ROPE_TYPE_MROPE : GGML_ROPE_TYPE_IMROPE);
    EXPECT_EQ(native->op_params[1], 64);
    EXPECT_EQ(native->src[1]->ne[0], 4 * native->src[0]->ne[2]);
    for (std::size_t i = 0; i < params.sections.size(); ++i)
      EXPECT_EQ(native->op_params[11 + i], static_cast<std::int32_t>(params.sections[i]));
    EXPECT_EQ(native->op_params[15], 0);
  }
}

TEST(GgmlLowerTest, WeightLeafByteSizeMismatchRefusedAtBind) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const auto registry = PlanningRegistry();

  auto make_graph = [](Encoding weight_enc) {
    ir::Builder b;
    b.SetOwner(0);
    const auto w = b.Weight(
        {.encoding = weight_enc, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({128, 64})},
        {.component = 1, .role = 0});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 1})));
    b.Output(b.MatMul(w, x));
    return std::pair{w, std::move(b).Finish()};
  };

  auto [w_id, planned_graph] = make_graph(Encoding::kQ4_0);
  ASSERT_TRUE(planned_graph) << planned_graph.error().detail;
  auto plan = pl::Plan(planned_graph->Clone(), registry, Gb10(), pl::Policy{});
  ASSERT_TRUE(plan) << plan.error().detail;

  // Baseline succeeds when primitive graph and planned graph agree on weight extent.
  const std::array weights{co::StepWeight{.tensor = w_id,
                                          .ref = {.component = 1, .role = 0},
                                          .parts = {{"w", llmp::format::PartRole::kData}}}};
  const co::GraphBuildIO ok_io{*planned_graph, planned_graph->inputs(), planned_graph->outputs(),
                               weights};
  auto ok_lowered = kg::LowerStep(kn::LowerInput(*plan, ok_io, {}), registry, Device());
  ASSERT_TRUE(ok_lowered) << ok_lowered.error().detail;

  // 1. Mismatched primitive weight format extent (kPq2_0 34B/128 vs kQ4_0 36B/128) is refused at
  // Bind.
  auto [bad_w_id, mismatched_graph] = make_graph(Encoding::kPq2_0);
  ASSERT_TRUE(mismatched_graph) << mismatched_graph.error().detail;
  ASSERT_EQ(bad_w_id, w_id);
  const co::GraphBuildIO bad_io{*mismatched_graph, mismatched_graph->inputs(),
                                mismatched_graph->outputs(), weights};
  auto bad_lowered = kg::LowerStep(kn::LowerInput(*plan, bad_io, {}), registry, Device());
  ASSERT_FALSE(bad_lowered.has_value());
  EXPECT_NE(bad_lowered.error().detail.find(
                "a weight leaf's bound GGML byte size disagrees with its readable extent"),
            std::string::npos)
      << bad_lowered.error().detail;

  // 2. Expert-array weight whose bound expert_part bytes are smaller than ggml_nbytes(t) is
  // refused.
  const std::array expert_weights{
      co::StepWeight{.tensor = w_id,
                     .ref = {.component = 1, .role = 0, .expert_array = true},
                     .parts = {{"w", llmp::format::PartRole::kData}}}};
  const co::GraphBuildIO expert_io{*planned_graph, planned_graph->inputs(),
                                   planned_graph->outputs(), expert_weights};
  kn::Addresses short_expert_addresses{};
  short_expert_addresses.expert_part =
      [](std::uint16_t, std::string_view) -> std::optional<kn::ExpertPartBinding> {
    return kn::ExpertPartBinding{.address = 0x10000, .bytes = 16, .pitch = 0, .format = {}};
  };
  auto short_expert =
      kg::LowerStep(kn::LowerInput(*plan, expert_io, short_expert_addresses), registry, Device());
  ASSERT_FALSE(short_expert.has_value());
  EXPECT_NE(short_expert.error().detail.find(
                "an expert weight's bound bytes are smaller than ggml_nbytes"),
            std::string::npos)
      << short_expert.error().detail;
}

TEST(GgmlLowerTest, CausalMaskHintMatchesMaskProducerMetadata) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();

  struct Case {
    const char* name;
    ir::MaskKind kind;
    std::uint32_t window;
    bool ring;
    bool frozen;
    bool with_spans;
    bool raw_host_mask;
    std::uint32_t past;
    std::uint32_t capacity;
    bool want_causal;
  };
  const std::array cases{
      Case{"causal_linear", ir::MaskKind::kCausal, 0, false, false, false, false, 0, 2048, true},
      Case{"window_unwrapped_ring", ir::MaskKind::kWindow, 256, true, false, false, false, 0, 2048,
           true},
      Case{"window_wrapped_ring", ir::MaskKind::kWindow, 256, true, false, false, false, 1800, 2048,
           false},
      Case{"causal_bidirectional_spans", ir::MaskKind::kCausal, 0, false, false, true, false, 0,
           2048, false},
      Case{"ahead_mask", ir::MaskKind::kAhead, 256, true, false, false, false, 0, 512, false},
      Case{"frozen_drafter_mask", ir::MaskKind::kCausal, 0, false, true, false, false, 0, 2048,
           false},
      Case{"raw_host_mask_input", ir::MaskKind::kCausal, 0, false, false, false, true, 0, 2048,
           false},
  };

  constexpr std::uint32_t kRows = 256;
  constexpr std::uint32_t kCells = 512;
  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.name);
    ir::Builder b;
    b.SetOwner(0);
    const auto q = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({512, kRows, 16, 1})),
                            {.component = 1, .role = 0});
    const auto k = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({512, kCells, 2, 1})),
                            {.component = 1, .role = 1});
    const auto v = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({512, kCells, 2, 1})),
                            {.component = 1, .role = 2});
    std::vector<co::StepWeight> step_weights{
        {.tensor = q,
         .ref = {.component = 1, .role = 0},
         .parts = {{"q", llmp::format::PartRole::kData}}},
        {.tensor = k,
         .ref = {.component = 1, .role = 1},
         .parts = {{"k", llmp::format::PartRole::kData}}},
        {.tensor = v,
         .ref = {.component = 1, .role = 2},
         .parts = {{"v", llmp::format::PartRole::kData}}},
    };
    std::vector<co::StepInput> step_inputs;
    ir::TensorId mask{};
    if (tc.raw_host_mask) {
      mask = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kCells, kRows, 1, 1})),
                      {.component = 1, .role = 3});
      step_weights.push_back({.tensor = mask,
                              .ref = {.component = 1, .role = 3},
                              .parts = {{"m", llmp::format::PartRole::kData}}});
    } else {
      const auto positions = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kRows})));
      const auto pos_view = b.View(positions, ir::ShapeOf({kRows}), {4, 0, 0, 0}, 0);
      const auto held = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kCells})));
      step_inputs.push_back(
          {.tensor = positions, .kind = co::InputKind::kPositions, .segment = ir::kJoinedSegment});
      step_inputs.push_back(
          {.tensor = held,
           .kind = co::InputKind::kCellPositions,
           .segment = 0,
           .cells = {.capacity = tc.capacity, .ring = tc.ring, .frozen = tc.frozen},
           .read = kCells});
      const ir::MaskParams mp{.kind = tc.kind, .window = tc.window};
      if (tc.with_spans) {
        const auto ends = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kRows})));
        step_inputs.push_back({.tensor = ends, .kind = co::InputKind::kSpanEnds, .segment = 0});
        mask = b.MaskBuild(pos_view, held, ends, kRows, mp, Encoding::kF16);
      } else {
        mask = b.MaskBuild(pos_view, held, kRows, mp, Encoding::kF16);
      }
    }
    const auto attn = b.Attention(
        q, k, v, mask, {}, {.scale = 1.0f / std::sqrt(512.0f), .accumulate = ir::Accumulate::kF32});
    b.Output(attn);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step_inputs) {
      if (in.kind != co::InputKind::kCellPositions) {
        staged.push_back(in.tensor);
      }
    }
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {}, {.staged = staged});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);

    const co::StepGraph step{
        .graph = std::move(*graph),
        .inputs = std::move(step_inputs),
        .weights = std::move(step_weights),
        .state = {},
    };
    const pl::StepShape shape{
        .segments = {{.rows = kRows, .past = tc.past, .outputs = 0, .want_head = false}}};
    const kn::Addresses addresses{};
    kg::LowerOptions options;
    options.frozen_host_masks = true;
    auto lowered =
        kg::LowerStep({*plan, step, shape, addresses, tc.capacity}, registry, Device(), options);
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);

    const auto it = std::ranges::find_if(lowered->physical_tensors, [&](const auto& pt) {
      return pt.tensor == plan->tensors.at(attn.v) && pt.descriptor->op == GGML_OP_FLASH_ATTN_EXT;
    });
    ASSERT_NE(it, lowered->physical_tensors.end());
    EXPECT_EQ(kg::FlashAttnCausalMask(it->descriptor), tc.want_causal);
  }
}

TEST(GgmlLowerTest, FusedMmvqMoeEnforcesPerArchMmidMaxBatch) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const ex::Registry reg = PlanningRegistry();
  const auto add_idx = reg.Find(kg::kMulMatIdAddQFused);
  const auto glu_idx = reg.Find(kg::kMulMatIdGluQFused);
  ASSERT_TRUE(add_idx.has_value());
  ASSERT_TRUE(glu_idx.has_value());
  const auto& add_impl = reg.at(*add_idx);
  const auto& glu_impl = reg.at(*glu_idx);

  auto check_add = [&](std::uint32_t arch, Encoding enc, std::uint64_t rows) {
    const std::array<ex::OperandFormat, 5> ops = {{
        {.operand = 0, .encoding = enc, .layout = Layout::kGgmlBlocks, .ne = {512, 256, 8, 1}},
        {.operand = 1,
         .encoding = Encoding::kF32,
         .layout = Layout::kDense,
         .ne = {512, 1, rows, 1}},
        {.operand = 2, .encoding = Encoding::kI32, .layout = Layout::kDense, .ne = {2, rows, 1, 1}},
        {.operand = 3, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {256, 8, 1, 1}},
        {.operand = ex::kOutputOperand,
         .encoding = Encoding::kF32,
         .layout = Layout::kDense,
         .ne = {256, 2, rows, 1}},
    }};
    ex::CapabilityQuery q{};
    q.op = ir::Fused(ir::FusedKind::kMatMulIdAdd);
    q.arch = arch;
    q.features = ex::FeaturesForArch(arch);
    q.rows = rows;
    q.k = 512;
    q.n = 256;
    q.operands = ops;
    return add_impl.capability->accepts(q);
  };
  auto check_glu = [&](std::uint32_t arch, Encoding enc, std::uint64_t rows) {
    const ir::MoeExpertsParams params{.glu = {.kind = ir::GluKind::kSwiGluOai, .limit = 7.0F},
                                      .hidden = 256};
    const auto param_bytes = ir::ToBytes(params);
    const std::array<ex::OperandFormat, 5> ops = {{
        {.operand = 0, .encoding = enc, .layout = Layout::kGgmlBlocks, .ne = {512, 256, 8, 1}},
        {.operand = 1, .encoding = enc, .layout = Layout::kGgmlBlocks, .ne = {512, 256, 8, 1}},
        {.operand = 2,
         .encoding = Encoding::kF32,
         .layout = Layout::kDense,
         .ne = {512, rows, 1, 1}},
        {.operand = 3, .encoding = Encoding::kI32, .layout = Layout::kDense, .ne = {2, rows, 1, 1}},
        {.operand = ex::kOutputOperand,
         .encoding = Encoding::kF32,
         .layout = Layout::kDense,
         .ne = {256, 2, rows, 1}},
    }};
    ex::CapabilityQuery q{};
    q.op = ir::Fused(ir::FusedKind::kMatMulIdGlu);
    q.arch = arch;
    q.features = ex::FeaturesForArch(arch);
    q.rows = rows;
    q.k = 512;
    q.n = 256;
    q.params = param_bytes;
    q.operands = ops;
    return glu_impl.capability->accepts(q);
  };

  // On Ampere/Turing+ (sm_86), upstream get_mmvq_mmid_max_batch caps Q3_K at 5.
  if (check_add(86, Encoding::kQ4_K, 1)) {
    EXPECT_TRUE(check_add(86, Encoding::kQ3_K, 5));
    EXPECT_FALSE(check_add(86, Encoding::kQ3_K, 6));
    EXPECT_TRUE(check_add(86, Encoding::kQ4_K, 6));
    EXPECT_TRUE(check_glu(86, Encoding::kQ3_K, 4));
    EXPECT_FALSE(check_glu(86, Encoding::kQ3_K, 5));
    EXPECT_TRUE(check_glu(86, Encoding::kMxfp4, 2));
    EXPECT_FALSE(check_glu(86, Encoding::kMxfp4, 3));
  }
  // On Blackwell (sm_121), Q3_K goes up to 8 while MXFP4 add caps at 4 (MMQ owns rows=8).
  if (check_add(121, Encoding::kQ4_K, 1)) {
    EXPECT_TRUE(check_add(121, Encoding::kQ3_K, 6));
    EXPECT_TRUE(check_add(121, Encoding::kMxfp4, 4));
    EXPECT_FALSE(check_add(121, Encoding::kMxfp4, 5));
  }
}

TEST(GgmlLowerTest, QkvBiasRopeFusesExl3Qwen25C4Sequence) {
  using llmp::format::Encoding;
  constexpr std::uint64_t kRows = 4;
  constexpr std::uint64_t kHeadDim = 64;
  constexpr std::uint64_t kQHeads = 14;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kQDim = kHeadDim * kQHeads;
  constexpr std::uint64_t kKvDim = kHeadDim * kKvHeads;

  const ex::Registry registry = PlanningRegistry();
  ir::Builder b;
  const auto q_src = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kQDim, kRows})));
  const auto v_src = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kKvDim, kRows})));
  const auto k_src = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kKvDim, kRows})));
  const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kRows})));
  const auto q_bias =
      b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kQDim})), {.component = 1, .role = 0});
  const auto k_bias =
      b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kKvDim})), {.component = 1, .role = 1});
  const auto v_bias =
      b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kKvDim})), {.component = 1, .role = 2});

  // Produce F16 Q/V/K activations whose logical lifetimes end at their bias
  // adds, mirroring TrellisSiblingProducts (exl3_mgemm) on Qwen2.5-0.5B EXL3.
  const auto q_raw = b.Cont(q_src);
  const auto v_raw = b.Cont(v_src);
  const auto k_raw = b.Cont(k_src);

  const auto q_add = b.Add(q_raw, q_bias);
  const auto q_conv = b.Convert(q_add, Encoding::kF32);
  const auto v_add = b.Add(v_raw, v_bias);
  const auto k_add = b.Add(k_raw, k_bias);
  const auto k_conv = b.Convert(k_add, Encoding::kF32);

  const ir::RopeParams rp{
      .mode = ir::RopeMode::kNeox, .dims = kHeadDim, .offset = 0, .base = 1000000.0f};
  const auto q_rope =
      b.Rope(b.Reshape(q_conv, ir::ShapeOf({kHeadDim, kQHeads, kRows})), pos, {}, rp);
  const auto v_heads = b.Reshape(v_add, ir::ShapeOf({kHeadDim, kKvHeads, kRows}));
  const auto k_rope =
      b.Rope(b.Reshape(k_conv, ir::ShapeOf({kHeadDim, kKvHeads, kRows})), pos, {}, rp);

  b.Output(q_rope);
  b.Output(k_rope);
  b.Output(v_heads);

  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);

  std::vector<co::StepInput> step_inputs{
      {.tensor = q_src, .kind = co::InputKind::kTokens, .segment = ir::kJoinedSegment},
      {.tensor = v_src, .kind = co::InputKind::kTokens, .segment = ir::kJoinedSegment},
      {.tensor = k_src, .kind = co::InputKind::kTokens, .segment = ir::kJoinedSegment},
      {.tensor = pos, .kind = co::InputKind::kPositions, .segment = ir::kJoinedSegment},
  };
  std::vector<co::StepWeight> step_weights{
      {.tensor = q_bias,
       .ref = {.component = 1, .role = 0},
       .parts = {{"q_bias", llmp::format::PartRole::kData}}},
      {.tensor = k_bias,
       .ref = {.component = 1, .role = 1},
       .parts = {{"k_bias", llmp::format::PartRole::kData}}},
      {.tensor = v_bias,
       .ref = {.component = 1, .role = 2},
       .parts = {{"v_bias", llmp::format::PartRole::kData}}},
  };
  const std::vector<ir::TensorId> staged{q_src, v_src, k_src, pos};
  auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {}, {.staged = staged});
  ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);

  const co::StepGraph step{
      .graph = std::move(*graph),
      .inputs = std::move(step_inputs),
      .weights = std::move(step_weights),
      .state = {},
  };
  const pl::StepShape shape{
      .segments = {{.rows = kRows, .past = 0, .outputs = 0, .want_head = false}}};
  const kn::Addresses addresses{};
  auto lowered = kg::LowerStep({*plan, step, shape, addresses, 256}, registry, Device());
  ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);

  std::size_t qkv_bias_rope_steps = 0;
  std::size_t add_steps = 0;
  std::size_t rope_steps = 0;
  std::size_t f16_to_f32_converts = 0;
  for (const auto& s : lowered->plan.steps) {
    if (s.implementation == kg::kQkvBiasRopeName) {
      ++qkv_bias_rope_steps;
      EXPECT_EQ(s.nodes.size(), 7U);
    } else if (s.implementation == kg::kAddName) {
      ++add_steps;
    } else if (s.implementation == kg::kRopeName || s.implementation == kg::kRopeExtName) {
      ++rope_steps;
    } else if (s.implementation == "ggml.convert" && !s.nodes.empty() &&
               s.nodes[0]->type == GGML_TYPE_F32) {
      ++f16_to_f32_converts;
    }
  }
  EXPECT_EQ(qkv_bias_rope_steps, 1U);
  EXPECT_EQ(add_steps, 0U);
  EXPECT_EQ(rope_steps, 0U);
  EXPECT_EQ(f16_to_f32_converts, 0U);

  // Also verify non-measuring bind passes CheckQkvBiasRope on the final
  // PlacePhysical() addresses (disjoint despite pre-fusion logical reuse).
  kn::Addresses bound_addresses{};
  bound_addresses.weight = [](const ir::WeightRef& ref,
                              llmp::format::PartRole part) -> std::uint64_t {
    if (part != llmp::format::PartRole::kData || ref.component != 1) return 0;
    return 0x10000000U + (static_cast<std::uint64_t>(ref.role) * 0x10000U);
  };
  bound_addresses.activations = 0x80000000U;
  bound_addresses.activation_bytes = lowered->extent;
  auto bound = kg::LowerStep({*plan, step, shape, bound_addresses, 256}, registry, Device());
  ASSERT_TRUE(bound) << (bound ? "" : bound.error().detail);
  const auto bound_fused = std::ranges::count_if(bound->plan.steps, [](const auto& s) {
    return s.implementation == kg::kQkvBiasRopeName && s.nodes.size() == 7U;
  });
  EXPECT_EQ(bound_fused, 1);
}

TEST(GgmlLowerTest, Track2CCRouterBf16VecDualGateAndShortConvAddLowering) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  // Fix 2: router_f32 (Accumulate::kF32) selects and lowers to llmp.mul_mat.bf16_vec
  // for both BF16 (rows 1..4) and F32 (rows 1..8) weights.
  for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}}) {
    ir::Builder b;
    const auto w = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, 128})),
                            ir::WeightRef{.component = 1, .role = 1});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2304, rows})));
    b.Output(b.MatMul(w, x, {.accumulate = ir::Accumulate::kF32}));
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_TRUE(std::ranges::any_of(
        plan->steps,
        [&](const auto& s) { return registry.at(s.implementation).name == kg::kMulMatBf16Vec; }))
        << "router_f32 BF16 rows=" << rows;
  }
  for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{8}}) {
    ir::Builder b;
    const auto w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({2688, 128})),
                            ir::WeightRef{.component = 1, .role = 1});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2688, rows})));
    b.Output(b.MatMul(w, x, {.accumulate = ir::Accumulate::kF32}));
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_TRUE(std::ranges::any_of(
        plan->steps,
        [&](const auto& s) { return registry.at(s.implementation).name == kg::kMulMatBf16Vec; }))
        << "router_f32 F32 rows=" << rows;
  }

  // Fix 3: DualGateProjTanhMix selects llmp.dual_gate_proj_tanh_mix for both
  // decode (rows=1..4) and tiled prefill (rows > 4) with BF16 & F32 weights.
  for (const Encoding w_enc : {Encoding::kBF16, Encoding::kF32}) {
    for (const std::uint64_t rows :
         {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{8}, std::uint64_t{64}}) {
      ir::Builder b;
      const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2304, rows})));
      const auto m = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2304, rows})));
      const auto down = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, rows})));
      const auto fw = b.Weight(ir::Dense(w_enc, ir::ShapeOf({64, 2304})),
                               ir::WeightRef{.component = 1, .role = 1});
      const auto gw = b.Weight(ir::Dense(w_enc, ir::ShapeOf({64, 2304})),
                               ir::WeightRef{.component = 1, .role = 2});
      const auto f_raw = b.MatMul(fw, down);
      const auto g_raw = b.MatMul(gw, down);
      b.Output(b.Fused(ir::FusedKind::kTanhGateMix, std::array{x, m, f_raw, g_raw})[0]);
      auto built = std::move(b).Finish();
      ASSERT_TRUE(built);
      const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
      ASSERT_TRUE(plan) << plan.error().detail;
      const bool fused = std::ranges::any_of(plan->steps, [&](const auto& s) {
        return registry.at(s.implementation).name == kg::kDualGateProjTanhMixName;
      });
      EXPECT_TRUE(fused) << "rows=" << rows;
    }
  }

  // Fix 4: ShortConvAddMatch fuses kShortConv -> kAdd (contiguous carry & strided Slot view)
  // under the real GGML CUDA registry.
  for (const bool strided_slot : {false, true}) {
    ir::Builder b;
    constexpr std::uint64_t kW = 64;
    constexpr std::uint64_t kR = 4;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kR})));
    const auto taps = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({4, kW})),
                               ir::WeightRef{.component = 1, .role = 1});
    const auto idx = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
    const auto h0 =
        b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({3 * kW, 1})), ir::StateRef{.tensor = 0});
    const auto conv = b.Fused(
        ir::FusedKind::kShortConv, std::array{x, taps, idx, ir::TensorId{}, ir::TensorId{}, h0},
        ir::ShortConvParams{.scale = 0.5f, .dynamic_heads = 0, .owners = 1, .residual = 1})[0];
    ir::TensorId addend{};
    if (!strided_slot) {
      addend = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kR})));
    } else {
      const auto residual = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, 4, kR})));
      const auto rd = b.tensor(residual);
      const auto v = b.View(residual, ir::ShapeOf({kW, 1, kR}),
                            {rd.nb[0], rd.nb[1], rd.nb[2], rd.nb[2] * kR}, 2 * rd.nb[1]);
      addend = b.Reshape(b.Cont(v), ir::ShapeOf({kW, kR}));
    }
    b.Output(b.Add(addend, conv));
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_TRUE(std::ranges::any_of(
        plan->steps,
        [&](const auto& s) { return registry.at(s.implementation).name == kg::kShortConvName; }))
        << "strided_slot=" << strided_slot;
    EXPECT_FALSE(std::ranges::any_of(
        plan->steps,
        [&](const auto& s) { return registry.at(s.implementation).name == kg::kAddName; }))
        << "strided_slot=" << strided_slot;
  }
}

TEST(GgmlLowerTest, Track2CHBf16SiblingsPlansAndLowersToSingleStep) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  const std::array<std::uint64_t, 6> ns{2304, 256, 256, 1152, 18, 2304};
  for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({2304, rows})));
    std::vector<ir::TensorId> ys;
    std::vector<co::StepWeight> weights;
    for (std::size_t i = 0; i < ns.size(); ++i) {
      const ir::WeightRef ref{.component = 1, .role = static_cast<std::uint16_t>(i)};
      const auto wi = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({2304, ns[i]})), ref);
      weights.push_back(co::StepWeight{
          .tensor = wi,
          .ref = ref,
          .parts = {{"w" + std::to_string(i), llmp::format::PartRole::kData}},
      });
      ys.push_back(b.MatMul(wi, x));
    }
    for (const auto y : ys) b.Output(y);
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    const auto sib_steps = std::ranges::count_if(plan->steps, [&](const auto& s) {
      return registry.at(s.implementation).name == kg::kMulMatBf16Siblings;
    });
    EXPECT_EQ(sib_steps, 1) << "rows=" << rows;
    EXPECT_FALSE(std::ranges::any_of(
        plan->steps,
        [&](const auto& s) { return registry.at(s.implementation).name == kg::kMulMatBf16Vec; }))
        << "rows=" << rows;
    const co::GraphBuildIO io{*built, built->inputs(), built->outputs(), weights};
    auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;
    const auto lowered_sib = std::ranges::count_if(lowered->plan.steps, [&](const auto& s) {
      return s.implementation == kg::kMulMatBf16Siblings;
    });
    EXPECT_EQ(lowered_sib, 1) << "rows=" << rows;
  }
}

TEST(GgmlLowerTest, Track2CQFusedL2ClipLowersToSingleStep) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};

  // Case 1: Mul(q, q_scale) -> L2Clip(q)
  // Case 2: RmsNorm(q) -> Mul(q, q_scale) -> L2Clip(q) -> Scale(q)
  // Case 3: RmsNorm(k) -> L2Clip(k)
  // Case 4: Mul(rel, rel_scale) -> L2Clip(rel) -> Mul(rel, tau [1, 1, rows])
  for (const int mode : {1, 2, 3, 4}) {
    ir::Builder b;
    b.SetOwner(0);
    const std::uint64_t dim = (mode == 4) ? 16 : 128;
    const std::uint64_t heads = (mode == 3) ? 2 : 18;
    const std::uint64_t rows = 4;
    ir::TensorId t = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({dim, heads, rows})));
    std::vector<co::StepWeight> weights;
    if (mode == 2 || mode == 3) {
      t = b.RmsNorm(t, 1e-6f);
    }
    if (mode == 1 || mode == 2 || mode == 4) {
      const ir::WeightRef ref{.component = 1, .role = 1};
      const auto w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({dim, heads})), ref);
      weights.push_back(co::StepWeight{
          .tensor = w, .ref = ref, .parts = {{"scale", llmp::format::PartRole::kData}}});
      t = b.Mul(t, w);
    }
    t = b.Fused(ir::FusedKind::kL2Clip, std::array{t},
                ir::L2ClipParams{.threshold = 22.627417f, .eps = 1e-6f})[0];
    if (mode == 2) {
      t = b.Scale(t, 0.08838835f);
    }
    if (mode == 4) {
      const auto tau = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 1, rows})));
      t = b.Mul(t, tau);
    }
    b.Output(t);
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    const co::GraphBuildIO io{*built, built->inputs(), built->outputs(), weights};
    auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;
    const auto fused_steps = std::ranges::count_if(lowered->plan.steps, [&](const auto& s) {
      return s.implementation == kg::kFusedL2ClipName;
    });
    const auto clip_steps = std::ranges::count_if(
        lowered->plan.steps, [&](const auto& s) { return s.implementation == kg::kL2ClipName; });
    EXPECT_EQ(fused_steps, 1) << "mode=" << mode;
    EXPECT_EQ(clip_steps, 0) << "mode=" << mode;
  }
}

TEST(GgmlLowerTest, Track2CUBlockMixRmsNormLowersToSingleStep) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};

  // Mode 1: BlockMix(q=1) -> Reshape -> RmsNormMul (mix dead -> .elide)
  // Mode 2: BlockMix(q=1) -> Reshape -> RmsNormMul (mix live -> emit_mix)
  // Mode 3: BlockMix(q=1) -> Reshape -> RmsNorm (unweighted, mix dead -> .elide)
  // Mode 4: BlockMix(q=3) -> 3x Cont(View) -> 3x RmsNormMul (rows=4 -> .elide, 0 cont/norm)
  for (const int mode : {1, 2, 3, 4}) {
    ir::Builder b;
    b.SetOwner(0);
    constexpr std::uint64_t kW = 2304;
    constexpr std::uint64_t kN = 4;
    const std::uint64_t q = (mode == 4) ? 3 : 1;
    const std::uint64_t rows = (mode == 4) ? 4 : 2;
    const auto entries = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kN, rows})));
    const auto partial = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, rows})));
    std::vector<co::StepWeight> weights;
    const ir::WeightRef q_ref{.component = 1, .role = 0};
    const auto queries = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, q})), q_ref);
    weights.push_back(co::StepWeight{
        .tensor = queries, .ref = q_ref, .parts = {{"query", llmp::format::PartRole::kData}}});
    const auto mix = b.Fused(ir::FusedKind::kBlockMix, std::array{entries, queries, partial},
                             ir::BlockMixParams{.eps = 1e-6f})[0];
    if (mode == 4) {
      const std::uint64_t nb0 = sizeof(float);
      const std::uint64_t nb1 = kW * nb0;
      const std::uint64_t nb2 = q * nb1;
      for (std::uint64_t k = 0; k < q; ++k) {
        const auto view_shape = ir::ShapeOf({kW, rows});
        const std::array<std::uint64_t, 4> strides{nb0, nb2, nb2 * rows, nb2 * rows};
        const auto v = b.View(mix, view_shape, strides, k * nb1);
        const auto cont = b.Cont(v);
        const ir::WeightRef w_ref{.component = 2, .role = static_cast<std::uint16_t>(k)};
        const auto w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), w_ref);
        weights.push_back(co::StepWeight{
            .tensor = w, .ref = w_ref, .parts = {{"norm", llmp::format::PartRole::kData}}});
        const auto normed = b.Mul(b.RmsNorm(cont, 1e-6f), w);
        b.Output(normed);
      }
    } else {
      const auto flat = b.Reshape(mix, ir::ShapeOf({kW, rows}));
      ir::TensorId out = b.RmsNorm(flat, 1e-6f);
      if (mode != 3) {
        const ir::WeightRef w_ref{.component = 2, .role = 0};
        const auto w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), w_ref);
        weights.push_back(co::StepWeight{
            .tensor = w, .ref = w_ref, .parts = {{"norm", llmp::format::PartRole::kData}}});
        out = b.Mul(out, w);
      }
      b.Output(out);
      if (mode == 2) b.Output(mix);
    }
    // Residual streams (`entries`) stay live across the layer in real models.
    b.Output(entries);
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << "mode=" << mode;
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
    ASSERT_TRUE(plan) << "mode=" << mode << ": " << plan.error().detail;
    const co::GraphBuildIO io{*built, built->inputs(), built->outputs(), weights};
    auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, Device());
    ASSERT_TRUE(lowered) << "mode=" << mode << ": " << lowered.error().detail;

    const std::string_view want_impl =
        (mode == 2) ? kg::kBlockMixRmsNormName : kg::kBlockMixRmsNormElideName;
    const auto fused_steps = std::ranges::count_if(
        lowered->plan.steps, [&](const auto& s) { return s.implementation == want_impl; });
    const auto mix_steps = std::ranges::count_if(
        lowered->plan.steps, [&](const auto& s) { return s.implementation == kg::kBlockMixName; });
    const auto norm_steps = std::ranges::count_if(lowered->plan.steps, [&](const auto& s) {
      return s.implementation == kg::kRmsNormMulFused || s.implementation == kg::kRmsNormName;
    });
    const auto cont_steps = std::ranges::count_if(
        lowered->plan.steps, [&](const auto& s) { return s.implementation == kg::kContName; });
    EXPECT_EQ(fused_steps, 1) << "mode=" << mode;
    EXPECT_EQ(mix_steps, 0) << "mode=" << mode;
    EXPECT_EQ(norm_steps, 0) << "mode=" << mode;
    EXPECT_EQ(cont_steps, 0) << "mode=" << mode;
  }
}

TEST(GgmlLowerTest, StridedGateContFusesIntoSigmoidMulBf16) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();
  const pl::PlanOptions opts{
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  constexpr std::uint64_t kHeadDim = 256;
  constexpr std::uint64_t kHeads = 24;
  constexpr std::uint64_t kRows = 16;
  for (const std::uint64_t extra_row_heads : {std::uint64_t{0}, std::uint64_t{4}}) {
    const std::uint64_t row_floats = (kHeadDim * 2 * kHeads) + (extra_row_heads * kHeadDim);
    ir::Builder b;
    b.SetOwner(0);
    const auto q_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({row_floats, kRows})));
    const auto att = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHeadDim * kHeads, kRows})));
    // Produce q_full as an activation whose LAST logical consumer is Cont(gate_view),
    // mirroring Qwen3.8-27B full-attention so logical placement reuses q_full's slot
    // for mul/bf16. PlacePhysical() must re-place the fused step disjointly.
    const auto q_full = b.Scale(q_in, 1.0f);
    const std::uint64_t nb0 = sizeof(float);
    const std::uint64_t nb1 = kHeadDim * 2 * nb0;
    const std::uint64_t nb2 = row_floats * nb0;
    const auto gate_view = b.View(q_full, ir::ShapeOf({kHeadDim, kHeads, kRows}),
                                  {nb0, nb1, nb2, nb2 * kRows}, kHeadDim * nb0);
    const auto gate = b.Cont(gate_view, ir::ShapeOf({kHeadDim * kHeads, kRows}));
    const auto sig = b.Unary(gate, ir::UnaryFn::kSigmoid);
    const auto mul = b.Mul(att, sig);
    const auto bf16 = b.Convert(mul, Encoding::kBF16);
    b.Output(bf16);
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << "extra_row_heads=" << extra_row_heads;
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, opts);
    ASSERT_TRUE(plan) << "extra_row_heads=" << extra_row_heads << ": " << plan.error().detail;
    const co::GraphBuildIO io{*built, built->inputs(), built->outputs(), {}};
    auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, Device());
    ASSERT_TRUE(lowered) << "extra_row_heads=" << extra_row_heads << ": " << lowered.error().detail;

    const auto fused_steps = std::ranges::count_if(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kSigmoidMulBf16Name;
    });
    const auto cont_steps = std::ranges::count_if(
        lowered->plan.steps, [](const auto& s) { return s.implementation == kg::kContName; });
    EXPECT_EQ(fused_steps, 1) << "extra_row_heads=" << extra_row_heads;
    EXPECT_EQ(cont_steps, 0) << "extra_row_heads=" << extra_row_heads;
  }
}

TEST(GgmlLowerTest, Track2DDShortConvKvPrepLowering) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};

  // Test both static (sliding) and dynamic (global) K/V ShortConv + L2Clip/RmsNorm + CacheStore
  // for 1 owner (C1) and 2 owners (C2).
  for (const bool dynamic : {false, true}) {
    for (const std::uint64_t owners : {std::uint64_t{1}, std::uint64_t{2}}) {
      ir::Builder b;
      b.SetOwner(0);
      constexpr std::uint64_t kDim = 128;
      constexpr std::uint64_t kHeads = 2;
      constexpr std::uint64_t kWidth = kDim * kHeads;
      constexpr std::uint64_t kKernel = 4;
      constexpr std::uint64_t kN = 1;
      const std::uint64_t total = owners * kN;
      constexpr std::uint64_t kCap = 64;

      const auto kx = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth, total})));
      const auto vx = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kWidth, total})));
      const auto ktaps = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kKernel, kWidth})));
      const auto vtaps = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kKernel, kWidth})));
      const auto state_row = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1})));
      const ir::TensorId kcoeffs =
          dynamic ? b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kKernel, kHeads, total})))
                  : ir::TensorId{};
      const ir::TensorId vcoeffs =
          dynamic ? b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kKernel, kHeads, total})))
                  : ir::TensorId{};

      std::vector<ir::TensorId> khists, vhists, kcaches, vcaches, store_ids;
      for (std::uint64_t o = 0; o < owners; ++o) {
        khists.push_back(
            b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({(kKernel - 1) * kWidth, 1}))));
        vhists.push_back(
            b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({(kKernel - 1) * kWidth, 1}))));
        kcaches.push_back(b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kWidth, kCap}))));
        vcaches.push_back(b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kWidth, kCap}))));
        store_ids.push_back(b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kN}))));
      }

      const ir::ShortConvParams sp{
          .scale = dynamic ? 0.33333334f : 0.4472136f,
          .dynamic_heads = dynamic ? static_cast<std::uint32_t>(kHeads) : 0U,
          .owners = static_cast<std::uint8_t>(owners),
          .residual = 1};
      std::vector<ir::TensorId> ksrcs{kx, ktaps, state_row, kcoeffs, ir::TensorId{}};
      std::vector<ir::TensorId> vsrcs{vx, vtaps, state_row, vcoeffs, ir::TensorId{}};
      for (std::uint64_t o = 0; o < owners; ++o) {
        ksrcs.push_back(khists[o]);
        vsrcs.push_back(vhists[o]);
      }
      const auto k_conv = b.Fused(ir::FusedKind::kShortConv, ksrcs, sp)[0];
      const auto v_conv = b.Fused(ir::FusedKind::kShortConv, vsrcs, sp)[0];

      const auto v_norm = b.RmsNorm(b.Reshape(v_conv, ir::ShapeOf({kDim, kHeads, total})), 1e-6f);
      const auto k_clip = b.Fused(ir::FusedKind::kL2Clip,
                                  std::array{b.Reshape(k_conv, ir::ShapeOf({kDim, kHeads, total}))},
                                  ir::L2ClipParams{.threshold = 22.627417f, .eps = 1e-6f})[0];

      const auto k_rows = b.Reshape(k_clip, ir::ShapeOf({kWidth, total}));
      const auto v_rows = b.Reshape(v_norm, ir::ShapeOf({kWidth, total}));
      const auto knb = b.tensor(k_rows).nb;
      const auto vnb = b.tensor(v_rows).nb;
      for (std::uint64_t o = 0; o < owners; ++o) {
        const auto sshape = ir::ShapeOf({kWidth, kN});
        const auto ks =
            b.View(k_rows, sshape, {knb[0], knb[1], knb[1] * kN, knb[1] * kN}, o * kN * knb[1]);
        const auto vs =
            b.View(v_rows, sshape, {vnb[0], vnb[1], vnb[1] * kN, vnb[1] * kN}, o * kN * vnb[1]);
        b.Output(b.CacheStore(kcaches[o], ks, store_ids[o]));
        b.Output(b.CacheStore(vcaches[o], vs, store_ids[o]));
      }

      auto built = std::move(b).Finish();
      ASSERT_TRUE(built) << "dynamic=" << dynamic << " owners=" << owners;
      const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
      ASSERT_TRUE(plan) << plan.error().detail;
      const co::GraphBuildIO io{*built, built->inputs(), built->outputs(), {}};
      auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, Device());
      ASSERT_TRUE(lowered) << lowered.error().detail;

      const auto fused_steps = std::ranges::count_if(lowered->plan.steps, [&](const auto& s) {
        return s.implementation == kg::kShortConvKvPrepName;
      });
      const auto sconv_steps = std::ranges::count_if(lowered->plan.steps, [&](const auto& s) {
        return s.implementation == kg::kShortConvName;
      });
      const auto clip_steps = std::ranges::count_if(
          lowered->plan.steps, [&](const auto& s) { return s.implementation == kg::kL2ClipName; });
      const auto norm_steps = std::ranges::count_if(
          lowered->plan.steps, [&](const auto& s) { return s.implementation == kg::kRmsNormName; });
      const auto store_steps = std::ranges::count_if(lowered->plan.steps, [&](const auto& s) {
        return s.implementation == "llmp.set_rows.grouped" ||
               s.implementation == kg::kSetRowsName || s.implementation == kg::kSetRowsExtName;
      });
      EXPECT_EQ(fused_steps, 1) << "dynamic=" << dynamic << " owners=" << owners;
      EXPECT_EQ(sconv_steps, 0) << "dynamic=" << dynamic << " owners=" << owners;
      EXPECT_EQ(clip_steps, 0) << "dynamic=" << dynamic << " owners=" << owners;
      EXPECT_EQ(norm_steps, 0) << "dynamic=" << dynamic << " owners=" << owners;
      EXPECT_EQ(store_steps, 0) << "dynamic=" << dynamic << " owners=" << owners;
    }
  }
}

TEST(GgmlLowerTest, AudioGluHalvesSigmoidLowersAndValidates) {
  const auto registry = PlanningRegistry();
  for (const std::uint64_t images : {std::uint64_t{1}, std::uint64_t{2}}) {
    ir::Builder b(64);
    b.SetOwner(0);
    constexpr std::uint64_t kW = 95, kH = 1, kC = 1024;
    const auto x_in =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kW, kH, kC * 2, images})));
    const auto x = b.Cont(x_in);
    const std::uint64_t plane = kW * kH;
    const std::uint64_t half = plane * kC;
    const std::uint64_t full = half * 2;
    const auto shape = ir::ShapeOf({kW, kH, kC, images});
    const std::uint64_t image_stride = images > 1 ? full * 4 : half * 4;
    const std::array<std::uint64_t, 4> strides{4, kW * 4, plane * 4, image_stride};
    auto first = b.View(x, shape, strides, 0);
    auto second = b.View(x, shape, strides, half * 4);
    if (images > 1) {
      first = b.Cont(first);
      second = b.Cont(second);
    }
    b.Output(b.Mul(first, b.Unary(second, ir::UnaryFn::kSigmoid)));
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    const co::GraphBuildIO io{*built, built->inputs(), built->outputs(), {}};
    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 30U;
    addr.activation_alignment = 256;
    auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, addr), registry, Device());
    ASSERT_TRUE(lowered) << "images=" << images << ": " << lowered.error().detail;
  }
}

TEST(GgmlLowerTest, BlockMixDualRmsNormConcatFusesAndRefusesInvalidShapes) {
  const auto registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  const auto run_case = [&](std::uint64_t queries, bool with_bf16, bool swap_inputs) {
    ir::Builder b;
    b.SetOwner(0);
    const auto entries = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({64, 2, 16})));
    std::vector<co::StepWeight> weights;
    const ir::WeightRef q_ref{.component = 1, .role = 0};
    const auto query =
        b.Weight(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({64, queries})), q_ref);
    weights.push_back(co::StepWeight{
        .tensor = query, .ref = q_ref, .parts = {{"query", llmp::format::PartRole::kData}}});
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({64, 16})));
    const auto mix = b.Fused(ir::FusedKind::kBlockMix, std::array{entries, query},
                             ir::BlockMixParams{.eps = 1e-6f})[0];
    ir::TensorId msg{};
    if (queries == 1) {
      msg = b.Reshape(mix, ir::ShapeOf({64, 16}));
    } else {
      const std::uint64_t row_stride = 4ULL * 64ULL * queries;
      const auto s = ir::ShapeOf({64, 16});
      msg = b.Cont(b.View(mix, s, {4, row_stride, row_stride * 16, row_stride * 16}, 0));
    }
    const auto dual = b.Fused(ir::FusedKind::kDualRmsNormConcat,
                              swap_inputs ? std::array{msg, x} : std::array{x, msg},
                              ir::NormParams{.eps = 1e-6f})[0];
    const auto out = with_bf16 ? b.Convert(dual, llmp::format::Encoding::kBF16) : dual;
    b.Output(out);
    b.Output(msg);
    auto built = std::move(b).Finish();
    EXPECT_TRUE(built);
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, aligned_opts);
    EXPECT_TRUE(plan) << plan.error().detail;
    const co::GraphBuildIO io{*built, built->inputs(), built->outputs(), weights};
    auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, Device());
    EXPECT_TRUE(lowered) << lowered.error().detail;
    return std::move(*lowered);
  };

  // Positive 1: BlockMix (q=1) -> DualRmsNormConcat(x, mix) -> Convert(BF16) fuses into one step.
  {
    const auto lowered = run_case(/*queries=*/1, /*with_bf16=*/true, /*swap_inputs=*/false);
    EXPECT_EQ(std::ranges::count_if(lowered.plan.steps,
                                    [](const auto& s) {
                                      return s.implementation ==
                                             kg::kBlockMixDualRmsNormConcatBf16Name;
                                    }),
              1);
    EXPECT_EQ(std::ranges::count_if(lowered.plan.steps,
                                    [](const auto& s) {
                                      return s.implementation == kg::kDualRmsNormConcatBf16Name ||
                                             s.implementation == kg::kBlockMixName;
                                    }),
              0);
  }
  // Positive 2: BlockMix (q=1) -> DualRmsNormConcat(x, mix) (F32 output) fuses into one step.
  {
    const auto lowered = run_case(/*queries=*/1, /*with_bf16=*/false, /*swap_inputs=*/false);
    EXPECT_EQ(std::ranges::count_if(lowered.plan.steps,
                                    [](const auto& s) {
                                      return s.implementation == kg::kBlockMixDualRmsNormConcatName;
                                    }),
              1);
  }
  // Refusal 1: q > 1 does not fuse into BlockMixDualRmsNormConcat.
  {
    const auto lowered = run_case(/*queries=*/3, /*with_bf16=*/true, /*swap_inputs=*/false);
    EXPECT_EQ(std::ranges::count_if(lowered.plan.steps,
                                    [](const auto& s) {
                                      return s.implementation ==
                                                 kg::kBlockMixDualRmsNormConcatBf16Name ||
                                             s.implementation == kg::kBlockMixDualRmsNormConcatName;
                                    }),
              0);
  }
  // Refusal 2: swapped inputs (mix as src[0] instead of src[1]) does not fuse.
  {
    const auto lowered = run_case(/*queries=*/1, /*with_bf16=*/true, /*swap_inputs=*/true);
    EXPECT_EQ(std::ranges::count_if(lowered.plan.steps,
                                    [](const auto& s) {
                                      return s.implementation ==
                                                 kg::kBlockMixDualRmsNormConcatBf16Name ||
                                             s.implementation == kg::kBlockMixDualRmsNormConcatName;
                                    }),
              0);
  }
}

TEST(GgmlLowerTest, HcCorridorTiledLowersAndBindsWithMoeCombineAndTailVariants) {
  const auto registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  constexpr std::uint64_t kWidth = 64;
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint64_t kRank = 32;
  constexpr std::uint64_t kRows = 32;
  constexpr std::uint64_t kUsed = 2;

  for (const bool fused_fold : {false, true}) {
    const std::uint64_t width = fused_fold ? kWidth : 72;
    const std::uint64_t hw = width * kStreams;
    ir::Builder b;
    b.SetOwner(0);
    const auto down_in =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, kUsed, kRows})));
    const auto ids = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({kUsed, kRows})));
    const auto probs =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kUsed, kRows})));
    const auto shared =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, kRows})));
    const auto shared_gate =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1, kRows})));
    const auto streams_in =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, kStreams, kRows})));
    const auto norm_w = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({hw})));
    const auto inject_w =
        b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({hw, kStreams})));
    const auto logits =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kStreams, kRows})));

    std::vector<co::StepWeight> weights;
    const ir::WeightRef down_ref{.component = 1, .role = 0};
    const auto w_down =
        b.Weight(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({hw, kRank})), down_ref);
    weights.push_back(co::StepWeight{
        .tensor = w_down, .ref = down_ref, .parts = {{"w_down", llmp::format::PartRole::kData}}});
    const ir::WeightRef up_ref{.component = 1, .role = 1};
    const auto w_up =
        b.Weight(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({kRank, hw})), up_ref);
    weights.push_back(co::StepWeight{
        .tensor = w_up, .ref = up_ref, .parts = {{"w_up", llmp::format::PartRole::kData}}});

    // Make MoE combine's `down` input a live activation whose natural lifetime ends at combine.
    const auto down_act = b.Scale(down_in, 1.0f);
    const auto combined = b.Fused(ir::FusedKind::kMoeCombine,
                                  std::array{down_act, ids, probs, shared, shared_gate}, {})[0];
    const std::array prep_enc{llmp::format::Encoding::kBF16, llmp::format::Encoding::kF32,
                              llmp::format::Encoding::kF32};
    const auto prep_outs =
        b.Fused(ir::FusedKind::kHcPrep, std::array{streams_in, norm_w, inject_w, combined, logits},
                ir::HcNormPostParams{.eps = 1e-6f, .streams = kStreams}, prep_enc);
    const auto xn = prep_outs[0];
    const auto mm_down = b.MatMul(w_down, xn);
    const std::array half_enc{llmp::format::Encoding::kBF16};
    const auto hc_lo =
        b.Fused(ir::FusedKind::kScaledUnary, std::array{mm_down},
                ir::ScaledUnaryParams{.scale = 1.0f, .fn = ir::UnaryFn::kSilu}, half_enc)[0];
    ir::TensorId folded{};
    if (fused_fold) {
      folded = b.Fused(ir::FusedKind::kMatMulHcFold, std::array{w_up, hc_lo, xn},
                       ir::HcFoldParams{.streams = kStreams})[0];
    } else {
      ir::TensorDesc up_req;
      up_req.format.encoding = llmp::format::Encoding::kBF16;
      up_req.format.layout = llmp::format::Layout::kDense;
      const auto mm_up = b.Emit(ir::Primitive(ir::Op::kMatMul), {}, std::array{w_up, hc_lo},
                                std::span(&up_req, 1))[0];
      folded = b.Fused(ir::FusedKind::kHcFold, std::array{xn, mm_up},
                       ir::HcFoldParams{.streams = kStreams})[0];
    }
    b.Output(prep_outs[1]);
    b.Output(prep_outs[2]);
    b.Output(folded);

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    co::StepGraph step{.graph = std::move(*built), .inputs = {}, .weights = weights, .state = {}};
    std::vector<ir::TensorId> staged;
    for (const auto input : step.graph.inputs()) {
      staged.push_back(input);
      step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
    }
    const pl::StepShape shape{.segments = {{.rows = kRows, .outputs = kRows}}};
    pl::PlanOptions opts = aligned_opts;
    opts.staged = staged;
    opts.shape = &shape;
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 30U;
    addr.activation_alignment = 256;
    addr.weight = [down_ref](const ir::WeightRef& ref, llmp::format::PartRole) -> std::uint64_t {
      return ref == down_ref ? 0x60000000ULL : 0x61000000ULL;
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << "fused_fold=" << fused_fold << ": " << lowered.error().detail;

    const auto tiled_count = std::ranges::count_if(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kHcCorridorTiledName ||
             s.implementation == kg::kHcCorridorTiledBf16OutName ||
             s.implementation == kg::kHcCorridorTiledBf16Name ||
             s.implementation == kg::kHcCorridorTiledBf16InName;
    });
    const auto elided_count = std::ranges::count_if(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kHcCorridorElidedName;
    });
    EXPECT_EQ(tiled_count, 1) << "fused_fold=" << fused_fold;
    EXPECT_EQ(elided_count, fused_fold ? 3 : 4) << "fused_fold=" << fused_fold;
    const auto tiled_it = std::ranges::find_if(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kHcCorridorTiledName ||
             s.implementation == kg::kHcCorridorTiledBf16OutName ||
             s.implementation == kg::kHcCorridorTiledBf16Name ||
             s.implementation == kg::kHcCorridorTiledBf16InName;
    });
    ASSERT_NE(tiled_it, lowered->plan.steps.end());
    EXPECT_EQ(tiled_it->nodes.size(), fused_fold ? 5U : 6U) << "fused_fold=" << fused_fold;

    const auto built_plan = ex::Plan::Build(registry, lowered->plan.Choices());
    ASSERT_TRUE(built_plan) << "fused_fold=" << fused_fold << ": " << built_plan.error().detail
                            << " at step " << built_plan.error().operation;
    const auto resolved = ex::Resolve(registry, *built_plan);
    ASSERT_TRUE(resolved) << "fused_fold=" << fused_fold << ": " << resolved.error().detail;
  }
}

TEST(GgmlLowerTest, HcCorridorTiledSkipsOnOverlappingPlannerOffsets) {
  const auto registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  constexpr std::uint64_t kWidth = 64;
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint64_t kHw = kWidth * kStreams;
  constexpr std::uint64_t kRank = 32;
  constexpr std::uint64_t kRows = 32;
  constexpr std::uint64_t kUsed = 2;

  ir::Builder b;
  b.SetOwner(0);
  const auto down_in =
      b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kWidth, kUsed, kRows})));
  const auto ids = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({kUsed, kRows})));
  const auto probs = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kUsed, kRows})));
  const auto shared =
      b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kWidth, kRows})));
  const auto shared_gate =
      b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({1, kRows})));
  const auto streams_in =
      b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kWidth, kStreams, kRows})));
  const auto norm_w = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kHw})));
  const auto inject_w =
      b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({kHw, kStreams})));
  const auto logits =
      b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kStreams, kRows})));

  std::vector<co::StepWeight> weights;
  const ir::WeightRef down_ref{.component = 1, .role = 0};
  const auto w_down =
      b.Weight(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({kHw, kRank})), down_ref);
  weights.push_back(co::StepWeight{
      .tensor = w_down, .ref = down_ref, .parts = {{"w_down", llmp::format::PartRole::kData}}});
  const ir::WeightRef up_ref{.component = 1, .role = 1};
  const auto w_up =
      b.Weight(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({kRank, kHw})), up_ref);
  weights.push_back(co::StepWeight{
      .tensor = w_up, .ref = up_ref, .parts = {{"w_up", llmp::format::PartRole::kData}}});

  const auto down_act = b.Scale(down_in, 1.0f);
  const auto combined = b.Fused(ir::FusedKind::kMoeCombine,
                                std::array{down_act, ids, probs, shared, shared_gate}, {})[0];
  const std::array prep_enc{llmp::format::Encoding::kBF16, llmp::format::Encoding::kF32,
                            llmp::format::Encoding::kF32};
  const auto prep_outs =
      b.Fused(ir::FusedKind::kHcPrep, std::array{streams_in, norm_w, inject_w, combined, logits},
              ir::HcNormPostParams{.eps = 1e-6f, .streams = kStreams}, prep_enc);
  const auto xn = prep_outs[0];
  const auto mm_down = b.MatMul(w_down, xn);
  const std::array half_enc{llmp::format::Encoding::kBF16};
  const auto hc_lo =
      b.Fused(ir::FusedKind::kScaledUnary, std::array{mm_down},
              ir::ScaledUnaryParams{.scale = 1.0f, .fn = ir::UnaryFn::kSilu}, half_enc)[0];
  const auto folded = b.Fused(ir::FusedKind::kMatMulHcFold, std::array{w_up, hc_lo, xn},
                              ir::HcFoldParams{.streams = kStreams})[0];
  b.Output(prep_outs[1]);
  b.Output(prep_outs[2]);
  b.Output(folded);

  auto built = std::move(b).Finish();
  ASSERT_TRUE(built);
  co::StepGraph step{.graph = std::move(*built), .inputs = {}, .weights = weights, .state = {}};
  std::vector<ir::TensorId> staged;
  for (const auto input : step.graph.inputs()) {
    staged.push_back(input);
    step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
  }
  const pl::StepShape shape{.segments = {{.rows = kRows, .outputs = kRows}}};
  pl::PlanOptions opts = aligned_opts;
  opts.staged = staged;
  opts.shape = &shape;
  auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {}, opts);
  ASSERT_TRUE(plan) << plan.error().detail;

  // Force an overlapping planner byte offset between MoE combine's `down_act` input and `mm_down`.
  const auto down_tid = plan->tensors[down_act.v];
  const auto mm_down_tid = plan->tensors[mm_down.v];
  auto down_off = std::ranges::find_if(plan->placement.offsets,
                                       [down_tid](const auto& p) { return p.first == down_tid; });
  auto mm_off = std::ranges::find_if(
      plan->placement.offsets, [mm_down_tid](const auto& p) { return p.first == mm_down_tid; });
  ASSERT_NE(down_off, plan->placement.offsets.end());
  ASSERT_NE(mm_off, plan->placement.offsets.end());
  mm_off->second = down_off->second;

  kn::Addresses addr{};
  addr.activations = 0x10000000ULL;
  addr.activation_bytes = 1ULL << 30U;
  addr.activation_alignment = 256;
  addr.weight = [down_ref](const ir::WeightRef& ref, llmp::format::PartRole) -> std::uint64_t {
    return ref == down_ref ? 0x60000000ULL : 0x61000000ULL;
  };
  auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
  ASSERT_TRUE(lowered) << lowered.error().detail;

  std::string step_summary;
  for (const auto& s : lowered->plan.steps) {
    step_summary += std::format("{}({}) ", s.implementation, s.nodes.size());
  }
  EXPECT_EQ(std::ranges::count_if(lowered->plan.steps,
                                  [](const auto& s) {
                                    return s.implementation == kg::kHcCorridorTiledName ||
                                           s.implementation == kg::kHcCorridorTiledBf16OutName ||
                                           s.implementation == kg::kHcCorridorTiledBf16Name ||
                                           s.implementation == kg::kHcCorridorTiledBf16InName ||
                                           s.implementation == kg::kHcCorridorElidedName;
                                  }),
            0)
      << step_summary;
  const auto built_plan = ex::Plan::Build(registry, lowered->plan.Choices());
  ASSERT_TRUE(built_plan) << built_plan.error().detail;
}

TEST(GgmlLowerTest, HcCorridorTiledLowersQuantizedWeightsForPrefillOnly) {
  const auto registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  constexpr std::uint64_t kWidth = 64;
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint64_t kHw = kWidth * kStreams;
  constexpr std::uint64_t kRank = 32;
  constexpr std::uint64_t kRows = 32;

  for (const bool fused_fold : {false, true}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto streams_in =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kWidth, kStreams, kRows})));
    const auto norm_w = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kHw})));
    const auto inject_w =
        b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({kHw, kStreams})));
    const auto out_in =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kWidth, kRows})));
    const auto logits =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kStreams, kRows})));

    std::vector<co::StepWeight> weights;
    const ir::WeightRef down_ref{.component = 1, .role = 0};
    ir::TensorDesc w_down_desc;
    w_down_desc.format = llmp::format::TensorFormat{.encoding = llmp::format::Encoding::kQ8_0,
                                                    .layout = llmp::format::Layout::kGgmlBlocks,
                                                    .shape = ir::ShapeOf({kHw, kRank})};
    const auto w_down = b.Weight(w_down_desc.format, down_ref);
    weights.push_back(co::StepWeight{
        .tensor = w_down, .ref = down_ref, .parts = {{"w_down", llmp::format::PartRole::kData}}});

    const ir::WeightRef up_ref{.component = 1, .role = 1};
    ir::TensorDesc w_up_desc;
    w_up_desc.format = llmp::format::TensorFormat{.encoding = llmp::format::Encoding::kQ8_0,
                                                  .layout = llmp::format::Layout::kGgmlBlocks,
                                                  .shape = ir::ShapeOf({kRank, kHw})};
    const auto w_up = b.Weight(w_up_desc.format, up_ref);
    weights.push_back(co::StepWeight{
        .tensor = w_up, .ref = up_ref, .parts = {{"w_up", llmp::format::PartRole::kData}}});

    const std::array prep_enc{llmp::format::Encoding::kBF16, llmp::format::Encoding::kF32,
                              llmp::format::Encoding::kF32};
    const auto prep_outs =
        b.Fused(ir::FusedKind::kHcPrep, std::array{streams_in, norm_w, inject_w, out_in, logits},
                ir::HcNormPostParams{.eps = 1e-6f, .streams = kStreams}, prep_enc);
    const auto xn = prep_outs[0];
    const auto mm_down = b.MatMul(w_down, xn);
    const std::array half_enc{llmp::format::Encoding::kBF16};
    const auto hc_lo =
        b.Fused(ir::FusedKind::kScaledUnary, std::array{mm_down},
                ir::ScaledUnaryParams{.scale = 1.0f, .fn = ir::UnaryFn::kSilu}, half_enc)[0];
    ir::TensorId folded{};
    if (fused_fold) {
      folded = b.Fused(ir::FusedKind::kMatMulHcFold, std::array{w_up, hc_lo, xn},
                       ir::HcFoldParams{.streams = kStreams})[0];
    } else {
      ir::TensorDesc up_req;
      up_req.format.encoding = llmp::format::Encoding::kBF16;
      up_req.format.layout = llmp::format::Layout::kDense;
      const auto mm_up = b.Emit(ir::Primitive(ir::Op::kMatMul), {}, std::array{w_up, hc_lo},
                                std::span(&up_req, 1))[0];
      folded = b.Fused(ir::FusedKind::kHcFold, std::array{xn, mm_up},
                       ir::HcFoldParams{.streams = kStreams})[0];
    }
    b.Output(prep_outs[1]);
    b.Output(prep_outs[2]);
    b.Output(folded);

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    co::StepGraph step{.graph = std::move(*built), .inputs = {}, .weights = weights, .state = {}};
    std::vector<ir::TensorId> staged;
    for (const auto input : step.graph.inputs()) {
      staged.push_back(input);
      step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
    }
    const pl::StepShape shape{.segments = {{.rows = kRows, .outputs = kRows}}};
    pl::PlanOptions opts = aligned_opts;
    opts.staged = staged;
    opts.shape = &shape;
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {}, opts);
    ASSERT_TRUE(plan) << "fused_fold=" << fused_fold << ": " << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 30U;
    addr.activation_alignment = 256;
    addr.weight = [down_ref](const ir::WeightRef& ref, llmp::format::PartRole) -> std::uint64_t {
      return ref == down_ref ? 0x60000000ULL : 0x61000000ULL;
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << "fused_fold=" << fused_fold << ": " << lowered.error().detail;

    const auto tiled_it = std::ranges::find_if(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kHcCorridorTiledName ||
             s.implementation == kg::kHcCorridorTiledBf16OutName ||
             s.implementation == kg::kHcCorridorTiledBf16Name ||
             s.implementation == kg::kHcCorridorTiledBf16InName;
    });
    ASSERT_NE(tiled_it, lowered->plan.steps.end()) << "fused_fold=" << fused_fold;
    std::vector<const ggml_tensor*> cnodes(tiled_it->nodes.begin(), tiled_it->nodes.end());
    auto scratch = kg::PlanHcCorridorTiled(cnodes, false, false);
    ASSERT_TRUE(scratch) << scratch.error().detail;
    const std::uint64_t want_half = ((kHw * kRank * 2U) + 255U) & ~std::uint64_t{255};
    EXPECT_EQ(*scratch, want_half * 2U);
  }
}

TEST(GgmlLowerTest, GatedShortConvVerifyLowersBothPlanes) {
  const ex::Registry registry = PlanningRegistry();
  const pl::PlanOptions aligned_opts{
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  for (const std::uint8_t save_bx : {std::uint8_t{0}, std::uint8_t{1}}) {
    SCOPED_TRACE(save_bx == 0 ? "update" : "verify_save_bx");
    ir::Builder b;
    const auto bcx = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({192, 6})));
    const ir::WeightRef taps_ref{.component = 0, .role = 1};
    const auto taps =
        b.Weight(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({3, 64})), taps_ref);
    const auto idx = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({1})));
    const ir::StateRef h0_ref{.tensor = 0, .layer = 0, .segment = 0};
    const ir::StateRef h1_ref{.tensor = 0, .layer = 0, .segment = 1};
    const auto h0 = b.State(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({128, 1})), h0_ref);
    const auto h1 = b.State(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({128, 1})), h1_ref);
    const auto outs = b.Fused(ir::FusedKind::kGatedShortConv, std::array{bcx, taps, idx, h0, h1},
                              ir::GatedShortConvParams{.owners = 2, .save_bx = save_bx});
    b.Output(outs[0]);
    if (save_bx != 0) b.Output(outs[1]);

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = bcx, .kind = co::InputKind::kFeatures},
                   {.tensor = idx, .kind = co::InputKind::kStoreCells}},
        .weights = {{.tensor = taps,
                     .ref = taps_ref,
                     .parts = {{"taps", llmp::format::PartRole::kData}}}},
        .state = {{.tensor = h0, .ref = h0_ref, .read = true, .written = save_bx == 0},
                  {.tensor = h1, .ref = h1_ref, .read = true, .written = save_bx == 0}},
    };
    const pl::StepShape shape{
        .phase = save_bx != 0 ? pl::Phase::kVerify : pl::Phase::kPrefill,
        .segments = {{.rows = 3, .outputs = 3}, {.rows = 3, .outputs = 3}},
    };
    pl::PlanOptions opts = aligned_opts;
    opts.staged = {bcx, idx};
    opts.shape = &shape;
    const pl::DeviceFacts device =
        kg::CompiledFor(kGb10) ? Gb10() : pl::DeviceFacts{.device_class = "sm_86", .arch = 86};
    const auto plan = pl::Plan(step.graph.Clone(), registry, device, {}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 26U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
      return 0x60000000ULL;
    };
    addr.state = [](const ir::StateRef& ref) -> std::uint64_t {
      return 0x70000000ULL + (static_cast<std::uint64_t>(ref.segment) * 0x10000ULL);
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;
    const auto it = std::ranges::find_if(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kGatedShortConvName;
    });
    ASSERT_NE(it, lowered->plan.steps.end());
  }
}

TEST(GgmlLowerTest, QuantizedSingleRowMatMulUsesGuardedRowPrimitive) {
  const ex::Registry registry = PlanningRegistry(true, true, "llmp.vecq.dense");
  const pl::DeviceFacts device =
      kg::CompiledFor(kGb10) ? Gb10() : pl::DeviceFacts{.device_class = "sm_86", .arch = 86};
  const pl::PlanOptions base_opts{
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};

  EXPECT_EQ(kg::MmvqRowsPerBlockFor(llmp::format::Encoding::kQ4_1, 5376, 1), 1);
  EXPECT_EQ(kg::MmvqRowsPerBlockFor(llmp::format::Encoding::kQ4_1, 5376, 4), 2);

  struct Case {
    std::uint64_t rows;
    bool row_invariant;
    std::string_view want_plan_impl;
    std::string_view want_lower_impl;
  };
  constexpr std::array<Case, 4> kCases{{
      // Single column: Q4_1 [5376, 1] has rows_per_block == 1 -> prepared/ordinary MMVQ is valid.
      {1, false, "llmp.mmvq.prepared", kg::kMmvqPreparedName},
      // Multi-column in MMVQ band (e.g. C4 Markov conf_proj with 4 slots): rows_per_block == 2
      // does not divide ne[1] == 1 -> neither ordinary MMVQ nor llmp.mmvq.prepared may be
      // selected; must pick the guarded row primitive.
      {4, false, "ggml.mul_mat.mmvq_rows", kg::kMulMatVecQRows},
      // rows == 16 with row_invariant -> guarded row primitive.
      {16, true, "ggml.mul_mat.mmvq_rows", kg::kMulMatVecQRows},
      // rows == 16 ordinary -> MMQ tile path (never unguarded MMVQ).
      {16, false, "ggml.mul_mat.mmq", kg::kMulMatQ},
  }};

  for (const Case& tc : kCases) {
    SCOPED_TRACE(std::format("rows={} row_invariant={}", tc.rows, tc.row_invariant));
    ir::Builder b;
    const ir::WeightRef w_ref{.component = 0, .role = 0};
    const auto w = b.Weight(llmp::format::TensorFormat{.encoding = llmp::format::Encoding::kQ4_1,
                                                       .layout = llmp::format::Layout::kGgmlBlocks,
                                                       .shape = ir::ShapeOf({5376, 1})},
                            w_ref);
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({5376, tc.rows})));
    const auto y = b.MatMul(w, x);
    b.Output(y);

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures}},
        .weights = {{.tensor = w,
                     .ref = w_ref,
                     .parts = {{"conf_proj", llmp::format::PartRole::kData}}}},
        .state = {},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kDraft,
        .segments = {{.rows = static_cast<std::uint32_t>(tc.rows),
                      .outputs = static_cast<std::uint32_t>(tc.rows)}},
        .row_invariant = tc.row_invariant,
    };
    pl::PlanOptions opts = base_opts;
    opts.row_invariant = tc.row_invariant;
    opts.staged = {x};
    opts.shape = &shape;
    const auto plan = pl::Plan(step.graph.Clone(), registry, device, {}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    const auto plan_mm = std::ranges::find_if(plan->steps, [&](const pl::Selected& s) {
      const auto& cap = registry.at(s.implementation).capability;
      return cap.has_value() && cap->op == ir::Primitive(ir::Op::kMatMul);
    });
    ASSERT_NE(plan_mm, plan->steps.end());
    EXPECT_EQ(registry.at(plan_mm->implementation).name, tc.want_plan_impl);

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 26U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
      return 0x60000000ULL;
    };
    kg::DeviceChoices choices = Device();
    choices.row_invariant = tc.row_invariant;
    choices.mmvq_row_footprint_ok = [](const ggml_tensor* n) {
      const auto e = EncodingOf(n->src[0]->type);
      if (!e) return false;
      const int rpb = kg::MmvqRowsPerBlockFor(*e, static_cast<std::uint64_t>(n->src[0]->ne[0]),
                                              static_cast<std::uint64_t>(n->src[1]->ne[1]));
      return kg::CheckMmvqRowFootprint(n, rpb).has_value();
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, choices);
    ASSERT_TRUE(lowered) << lowered.error().detail;

    const auto lower_mm = std::ranges::find_if(lowered->plan.steps, [](const auto& s) {
      return s.operation == ir::Primitive(ir::Op::kMatMul);
    });
    ASSERT_NE(lower_mm, lowered->plan.steps.end());
    EXPECT_EQ(lower_mm->implementation, tc.want_lower_impl);
  }
}

// Regression (LiLiCorr kLcFeatUpW: K=5, N=1024): F16/BF16 mul_mat + 1D F32 bias
// whose K produces a non-16-byte-aligned row stride (nb[1] = 10 for F16, 20 for F32)
// must NOT fuse into llmp.mul_mat_cublas_bias (which requires 16-byte aligned operands
// and strides), falling back cleanly to separate mul_mat + add that pass Validate.
TEST(GgmlLowerTest, MulMatCublasBiasSkipsUnalignedStride) {
  const ex::Registry registry = PlanningRegistry(true, true, "llmp.vecq.dense");
  const pl::DeviceFacts device =
      kg::CompiledFor(kGb10) ? Gb10() : pl::DeviceFacts{.device_class = "sm_86", .arch = 86};
  const pl::PlanOptions base_opts{
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};
  constexpr std::uint64_t kK = 5;
  constexpr std::uint64_t kN = 1024;
  constexpr std::uint64_t kM = 32;

  for (const auto w_enc : {llmp::format::Encoding::kF16, llmp::format::Encoding::kBF16}) {
    ir::Builder b;
    const ir::WeightRef w_ref{.component = 0, .role = 1};
    const ir::WeightRef b_ref{.component = 0, .role = 2};
    const auto w = b.Weight(ir::Dense(w_enc, ir::ShapeOf({kK, kN})), w_ref);
    const auto bias = b.Weight(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kN})), b_ref);
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kK, kM})));
    const auto mm = b.MatMul(w, x);
    const auto y = b.Add(mm, bias);
    b.Output(y);

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures}},
        .weights = {{.tensor = w,
                     .ref = w_ref,
                     .parts = {{"feat_up_w", llmp::format::PartRole::kData}}},
                    {.tensor = bias,
                     .ref = b_ref,
                     .parts = {{"feat_up_b", llmp::format::PartRole::kData}}}},
        .state = {},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kDraft,
        .segments = {{.rows = static_cast<std::uint32_t>(kM),
                      .outputs = static_cast<std::uint32_t>(kM)}},
    };
    pl::PlanOptions opts = base_opts;
    opts.staged = {x};
    opts.shape = &shape;
    const auto plan = pl::Plan(step.graph.Clone(), registry, device, {}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 26U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, llmp::format::PartRole) -> std::uint64_t {
      return ref.role == 1 ? 0x60000000ULL : 0x60100000ULL;
    };
    // LowerStep validates every lowered step (including CheckMulMatCublasBias);
    // before the fix this failed with "llmp.mul_mat_cublas_bias requires 16-byte aligned operands".
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;

    bool saw_fused = false;
    bool saw_mm = false;
    bool saw_add = false;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kMulMatCublasBiasName) saw_fused = true;
      if (s.operation == ir::Primitive(ir::Op::kMatMul)) saw_mm = true;
      if (s.operation == ir::Primitive(ir::Op::kAdd)) saw_add = true;
    }
    EXPECT_FALSE(saw_fused) << "unaligned K=5 must not fuse into llmp.mul_mat_cublas_bias";
    EXPECT_TRUE(saw_mm);
    EXPECT_TRUE(saw_add);
  }
}

// Regression (gemma3:270m-Q4_0 / gemma3:1b-Q4_0 boot measurement failure):
// When `fused.glu_mul_mat` is lowered via `ggml.glu_mul_mat.mmq` or
// `ggml.glu_mul_mat_add.mmq`, `Lowering::MakeFused` aliases the elided `glu`
// (and `product` in the `_add` case) onto `result->data`. `CheckGluMulMatQ`
// must accept these elided intermediates instead of rejecting them as an
// output overlapping an operand.
TEST(GgmlLowerTest, GluMulMatMmqLowersAndValidatesWithElidedIntermediates) {
  const ex::Registry registry = PlanningRegistry();
  const pl::DeviceFacts device =
      kg::CompiledFor(kGb10) ? Gb10() : pl::DeviceFacts{.device_class = "sm_86", .arch = 86};
  const pl::PlanOptions base_opts{
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; }};

  constexpr std::uint64_t kHidden = 640;
  constexpr std::uint64_t kFf = 2048;
  constexpr std::uint64_t kRows = 64;

  for (const bool with_add : {false, true}) {
    SCOPED_TRACE(with_add ? "ggml.glu_mul_mat_add.mmq" : "ggml.glu_mul_mat.mmq");
    ir::Builder b;
    const ir::WeightRef w_ref{.component = 0, .role = 0};
    const auto w_down =
        b.Weight(llmp::format::TensorFormat{.encoding = llmp::format::Encoding::kQ4_0,
                                            .layout = llmp::format::Layout::kGgmlBlocks,
                                            .shape = ir::ShapeOf({kFf, kHidden})},
                 w_ref);
    const auto gate = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kFf, kRows})));
    const auto up = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kFf, kRows})));
    const auto glu = b.Glu(gate, up, ir::GluParams{.kind = ir::GluKind::kGeGluTanh});
    const auto prod = b.MatMul(w_down, glu);
    ir::TensorId residual{};
    ir::TensorId out = prod;
    if (with_add) {
      residual = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kHidden, kRows})));
      out = b.Add(prod, residual);
    }
    b.Output(out);

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = gate, .kind = co::InputKind::kFeatures},
                   {.tensor = up, .kind = co::InputKind::kFeatures}},
        .weights = {{.tensor = w_down,
                     .ref = w_ref,
                     .parts = {{"ffn_down", llmp::format::PartRole::kData}}}},
        .state = {},
    };
    if (with_add) {
      step.inputs.push_back({.tensor = residual, .kind = co::InputKind::kFeatures});
    }
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = static_cast<std::uint32_t>(kRows), .outputs = 1}},
    };
    pl::PlanOptions opts = base_opts;
    opts.staged = with_add ? std::vector<ir::TensorId>{gate, up, residual}
                           : std::vector<ir::TensorId>{gate, up};
    opts.shape = &shape;
    const auto plan = pl::Plan(step.graph.Clone(), registry, device, {}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    const std::string_view expected_impl = with_add ? kg::kGluMulMatAddMmq : kg::kGluMulMatMmq;
    const auto planned = std::ranges::find_if(plan->steps, [&](const pl::Selected& s) {
      return registry.at(s.implementation).name == expected_impl;
    });
    ASSERT_NE(planned, plan->steps.end()) << "expected planner to select " << expected_impl;

    // Test both measuring mode (boot step measurement) and concrete addresses.
    for (const bool measuring : {true, false}) {
      kn::Addresses addr{};
      if (!measuring) {
        addr.activations = 0x10000000ULL;
        addr.activation_bytes = 1ULL << 26U;
        addr.activation_alignment = 256;
        addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
          return 0x60000000ULL;
        };
      }
      auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
      ASSERT_TRUE(lowered) << (measuring ? "[measuring] " : "[concrete] ")
                           << lowered.error().detail;

      const auto fused = std::ranges::find_if(
          lowered->plan.steps, [&](const auto& s) { return s.implementation == expected_impl; });
      ASSERT_NE(fused, lowered->plan.steps.end());
      ASSERT_EQ(fused->nodes.size(), with_add ? 3U : 2U);
      // Confirm the elided intermediate aliasing that triggered the regression.
      const ggml_tensor* dst = fused->nodes.back();
      EXPECT_EQ(fused->nodes[0]->data, dst->data);
      if (with_add) {
        EXPECT_EQ(fused->nodes[1]->data, dst->data);
      }
    }
  }
}

TEST(GgmlLowerTest, MlaMergedKvBFusesTransposedWeightMatMulWithoutF16Cont) {
  // Lower the absorbed MLA NoPE query projection with merged F16 kv_b:
  //   kb_t = View(kvb, [kv_lora_rank, qk_nope_dim, heads, 1])
  //   w_kb = Cont(Permute(kb_t, {1, 0, 2, 3}))
  //   q_abs = MatMul(w_kb, Permute(q_nope, {0, 2, 1, 3}))
  // Lowering must fuse Cont + MatMul into llmp.mul_mat_transposed_w so zero
  // F16 ggml.cont (cpy_scalar<__half>) launches remain on decode or verify.
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kQkNope = 256;
  constexpr std::uint64_t kVDim = 256;
  constexpr std::uint64_t kHeads = 16;
  constexpr std::uint64_t kElem = 2;

  const ex::Registry registry = PlanningRegistry();
  const pl::DeviceFacts device =
      kg::CompiledFor(kGb10) ? Gb10() : pl::DeviceFacts{.device_class = "sm_86", .arch = 86};

  for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}}) {
    ir::Builder b;
    const ir::WeightRef kvb_ref{.component = 0, .role = 0, .layer = 0};
    const auto kvb = b.Weight(
        ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({kKvLora, kHeads * (kQkNope + kVDim)})),
        kvb_ref);
    const auto q_nope =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kQkNope, kHeads, rows, 1})));

    const std::uint64_t row_bytes = kKvLora * kElem;
    const std::uint64_t head_bytes = (kQkNope + kVDim) * row_bytes;
    const std::uint64_t total_bytes = kHeads * head_bytes;
    const auto kb_t = b.View(kvb, ir::ShapeOf({kKvLora, kQkNope, kHeads, 1}),
                             {kElem, row_bytes, head_bytes, total_bytes}, 0);
    const auto w_kb = b.Cont(b.Permute(kb_t, {1, 0, 2, 3}));
    const auto q_abs = b.MatMul(w_kb, b.Permute(q_nope, {0, 2, 1, 3}));
    b.Output(q_abs);

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;
    co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = q_nope, .kind = co::InputKind::kFeatures}},
        .weights = {{.tensor = kvb,
                     .ref = kvb_ref,
                     .parts = {{"kv_b", llmp::format::PartRole::kData}}}},
        .state = {},
    };
    const pl::StepShape shape{
        .phase = rows == 1 ? pl::Phase::kDecode : pl::Phase::kVerify,
        .segments = {{.rows = static_cast<std::uint32_t>(rows), .outputs = 1}},
    };
    pl::PlanOptions opts;
    opts.staged = {q_nope};
    opts.shape = &shape;
    const auto plan = pl::Plan(step.graph.Clone(), registry, device, {}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    for (const bool measuring : {true, false}) {
      kn::Addresses addr{};
      if (!measuring) {
        addr.activations = 0x10000000ULL;
        addr.activation_bytes = 1ULL << 26U;
        addr.activation_alignment = 256;
        addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
          return 0x60000000ULL;
        };
      }
      auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
      ASSERT_TRUE(lowered) << "rows=" << rows << (measuring ? " [measuring] " : " [concrete] ")
                           << lowered.error().detail;

      std::size_t fused_count = 0;
      std::size_t f16_cont_count = 0;
      for (const auto& s : lowered->plan.steps) {
        if (s.implementation == kg::kMulMatTransposedWName) {
          ++fused_count;
          EXPECT_EQ(s.nodes.size(), 2U);
        }
        if (s.implementation == kg::kContName && !s.nodes.empty() &&
            s.nodes[0]->type == GGML_TYPE_F16) {
          ++f16_cont_count;
        }
      }
      EXPECT_EQ(fused_count, 1U) << "rows=" << rows;
      EXPECT_EQ(f16_cont_count, 0U) << "rows=" << rows;
    }
  }
}

TEST(GgmlLowerTest, MulMatTransposedWRespectsRowInvarianceAndLaneConstraint) {
  const auto registry = PlanningRegistry();
  const pl::DeviceFacts device =
      kg::CompiledFor(kGb10) ? Gb10() : pl::DeviceFacts{.device_class = "sm_86", .arch = 86};

  constexpr std::uint64_t kKvRank = 512;
  constexpr std::uint64_t kQkNope = 64;
  constexpr std::uint64_t kHeads = 8;
  constexpr std::uint64_t kRows = 4;
  constexpr std::uint64_t kRawCols = kKvRank + 128;
  constexpr std::uint64_t kElem = 2;

  ir::Builder b;
  const ir::WeightRef w_ref{.component = 0, .role = 0};
  const auto kvb =
      b.Weight(llmp::format::TensorFormat{.encoding = llmp::format::Encoding::kF16,
                                          .layout = llmp::format::Layout::kDense,
                                          .shape = ir::ShapeOf({kRawCols, kQkNope * kHeads})},
               w_ref);
  const std::uint64_t row_bytes = kRawCols * kElem;
  const std::uint64_t head_bytes = kQkNope * row_bytes;
  const auto merged_kb_t = b.View(kvb, ir::ShapeOf({kKvRank, kQkNope, kHeads}),
                                  {kElem, row_bytes, head_bytes, kHeads * head_bytes}, 0);
  const auto perm_w = b.Permute(merged_kb_t, {1, 0, 2, 3});
  const auto cont_w = b.Cont(perm_w);
  const auto x =
      b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kQkNope, kRows, kHeads})));
  const auto mul = b.MatMul(cont_w, x);
  const auto branch_in =
      b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kKvRank, kRows, kHeads})));
  const auto branch_scale = b.Scale(branch_in, 2.0f);
  const auto out = b.Add(mul, branch_scale);
  b.Output(out);

  auto built = std::move(b).Finish();
  ASSERT_TRUE(built);
  const ir::NodeId cont_node = built->producer(cont_w);
  const ir::NodeId mul_node = built->producer(mul);
  const ir::NodeId branch_node = built->producer(branch_scale);
  ASSERT_TRUE(cont_node.valid());
  ASSERT_TRUE(mul_node.valid());
  ASSERT_TRUE(branch_node.valid());

  co::StepGraph step{
      .graph = std::move(*built),
      .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures},
                 {.tensor = branch_in, .kind = co::InputKind::kFeatures}},
      .weights = {{.tensor = kvb, .ref = w_ref, .parts = {{"kvb", llmp::format::PartRole::kData}}}},
      .state = {},
  };

  const auto run_case = [&](bool row_invariant, pl::Phase phase, bool assign_lane_1,
                            bool cublas_on_stream) {
    const pl::StepShape shape{
        .phase = phase,
        .segments = {{.rows = static_cast<std::uint32_t>(kRows),
                      .outputs = static_cast<std::uint32_t>(kRows)}},
        .row_invariant = row_invariant,
    };
    pl::PlanOptions opts{
        .row_invariant = row_invariant,
        .staged = std::vector<ir::TensorId>{x, branch_in},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; },
    };
    if (assign_lane_1) {
      opts.lanes = {
          {cont_node, {.lane = 1, .region = 1}},
          {mul_node, {.lane = 1, .region = 1}},
          {branch_node, {.lane = 2, .region = 1}},
      };
      if (cublas_on_stream) {
        opts.on_stream = [](std::string_view name) {
          return name == kg::kMulMatCublas || name == kg::kMulMatTransposedWName;
        };
      }
    }
    const auto plan = pl::Plan(step.graph.Clone(), registry, device, {}, opts);
    EXPECT_TRUE(plan) << plan.error().detail;
    if (!plan) return std::pair<std::size_t, std::size_t>{0U, 0U};

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 26U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
      return 0x60000000ULL;
    };
    kg::DeviceChoices choices = Device();
    choices.row_invariant = row_invariant;
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, choices);
    EXPECT_TRUE(lowered) << lowered.error().detail;
    if (!lowered) return std::pair<std::size_t, std::size_t>{0U, 0U};

    std::size_t fused_count = 0;
    std::size_t f16_cont_count = 0;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kMulMatTransposedWName) ++fused_count;
      if (s.implementation == kg::kContName && !s.nodes.empty() &&
          s.nodes[0]->type == GGML_TYPE_F16) {
        ++f16_cont_count;
      }
    }
    return std::pair{fused_count, f16_cont_count};
  };

  // Control: prefill on lane 0 fuses cont + mul_mat into llmp.mul_mat_transposed_w.
  EXPECT_EQ(run_case(false, pl::Phase::kPrefill, false, false),
            (std::pair<std::size_t, std::size_t>{1U, 0U}));
  // D-092 verify (row_invariant = true) must NOT fuse into cuBLAS strided batched GEMM.
  EXPECT_EQ(run_case(true, pl::Phase::kVerify, false, false),
            (std::pair<std::size_t, std::size_t>{0U, 1U}));
  // Both ops on off-stream lane (lane = 1) must NOT fuse into a UsesCublas implementation.
  EXPECT_EQ(run_case(false, pl::Phase::kPrefill, true, false),
            (std::pair<std::size_t, std::size_t>{0U, 1U}));
  // Cross-lane (cont on lane = 1, cuBLAS matmul kept on lane = 0) must NOT fuse either.
  EXPECT_EQ(run_case(false, pl::Phase::kPrefill, true, true),
            (std::pair<std::size_t, std::size_t>{0U, 1U}));
}

TEST(GgmlLowerTest, MulMatAddBf16VecAndSinkhornF16IoSelectAndLowerCleanly) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();

  for (const Encoding w_enc : {Encoding::kF16, Encoding::kBF16, Encoding::kF32}) {
    for (const bool broadcast_bias : {true, false}) {
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{8}}) {
        ir::Builder b;
        const ir::WeightRef w_ref{.component = 1, .role = 1};
        const auto w = b.Weight(ir::Dense(w_enc, ir::ShapeOf({256, 128})), w_ref);
        const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, rows})));
        const auto bias =
            b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, broadcast_bias ? 1 : rows})));
        b.Output(b.Add(b.MatMul(w, x), bias));
        auto built = std::move(b).Finish();
        ASSERT_TRUE(built);

        const co::StepGraph step{
            .graph = std::move(*built),
            .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures},
                       {.tensor = bias, .kind = co::InputKind::kFeatures}},
            .weights = {{.tensor = w,
                         .ref = w_ref,
                         .parts = {{"w", llmp::format::PartRole::kData}}}},
            .state = {},
        };
        const pl::StepShape shape{
            .phase = rows <= 4 ? pl::Phase::kDecode : pl::Phase::kPrefill,
            .segments = {{.rows = static_cast<std::uint32_t>(rows),
                          .outputs = static_cast<std::uint32_t>(rows)}},
        };
        const pl::PlanOptions opts{
            .staged = std::vector<ir::TensorId>{x, bias},
            .written = &kg::WrittenBytes,
            .within = &kg::WithinRoot,
            .shape = &shape,
            .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; },
        };
        const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {}, opts);
        ASSERT_TRUE(plan) << plan.error().detail;
        EXPECT_TRUE(std::ranges::any_of(plan->steps,
                                        [&](const auto& s) {
                                          return registry.at(s.implementation).name ==
                                                 kg::kMulMatAddBf16Vec;
                                        }))
            << "missing kMulMatAddBf16Vec for enc=" << static_cast<int>(w_enc)
            << " broadcast=" << broadcast_bias << " rows=" << rows;

        kn::Addresses addr{};
        addr.activations = 0x10000000ULL;
        addr.activation_bytes = 1ULL << 26U;
        addr.activation_alignment = 256;
        addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
          return 0x60000000ULL;
        };
        auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
        ASSERT_TRUE(lowered) << lowered.error().detail;
        EXPECT_TRUE(std::ranges::any_of(lowered->plan.steps, [](const auto& s) {
          return s.implementation == kg::kMulMatAddBf16Vec;
        }));
      }
    }
  }

  // F16 I/O kSinkhornHcPostPre lowers cleanly to llmp.hc.sinkhorn_post_pre_corridor.
  {
    constexpr std::uint64_t kW = 256;
    constexpr std::uint64_t kHc = 4;
    constexpr std::uint64_t kM = (2 + kHc) * kHc;
    ir::Builder b;
    const auto y = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 4})));
    const auto residual = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 4})));
    const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 4})));
    const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 4})));
    const ir::WeightRef fn_ref{.component = 1, .role = 1};
    const ir::WeightRef scale_ref{.component = 1, .role = 2};
    const ir::WeightRef base_ref{.component = 1, .role = 3};
    const ir::WeightRef norm_ref{.component = 1, .role = 4};
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), fn_ref);
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), scale_ref);
    const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), base_ref);
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), norm_ref);
    const ir::TensorId post =
        b.HcPost(y, residual, post_in, comb_in, {.streams = static_cast<std::uint32_t>(kHc)});
    const ir::SinkhornPreParams params{.streams = static_cast<std::uint32_t>(kHc),
                                       .eps = 1e-6F,
                                       .hc_eps = 1e-6F,
                                       .iterations = 20};
    const auto outs =
        ir::Decompose(b, ir::Fused(ir::FusedKind::kSinkhornHcPre), ir::ToBytes(params),
                      std::array{post, fn, scale, base, norm}, {});
    const auto out_span = outs.span();
    b.Output(post);
    b.Output(b.Convert(out_span[0], Encoding::kF16));
    b.Output(out_span[1]);
    b.Output(out_span[2]);
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = y, .kind = co::InputKind::kFeatures},
                   {.tensor = residual, .kind = co::InputKind::kFeatures},
                   {.tensor = post_in, .kind = co::InputKind::kFeatures},
                   {.tensor = comb_in, .kind = co::InputKind::kFeatures}},
        .weights =
            {{.tensor = fn, .ref = fn_ref, .parts = {{"fn", llmp::format::PartRole::kData}}},
             {.tensor = scale,
              .ref = scale_ref,
              .parts = {{"scale", llmp::format::PartRole::kData}}},
             {.tensor = base, .ref = base_ref, .parts = {{"base", llmp::format::PartRole::kData}}},
             {.tensor = norm, .ref = norm_ref, .parts = {{"norm", llmp::format::PartRole::kData}}}},
        .state = {},
    };
    const pl::StepShape shape{.phase = pl::Phase::kDecode,
                              .segments = {{.rows = 4U, .outputs = 4U}}};
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{y, residual, post_in, comb_in},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; },
    };
    pl::Policy policy;
    policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor"};
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 26U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
      return 0x60000000ULL;
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;
    EXPECT_TRUE(std::ranges::any_of(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kSinkhornPostPreCorridorName;
    }));
  }

  // Quantized MatMul + [N, 1] broadcast bias at rows > 1 must NOT match ggml.mul_mat_add.mmq
  // (which requires a same-shape residual) and must stay an unfused MatMul + Add.
  for (const std::uint32_t q_rows : {4U, 12U}) {
    ir::Builder b;
    const ir::WeightRef w_ref{.component = 2, .role = 1};
    const auto w = b.Weight({.encoding = Encoding::kQ8_0,
                             .layout = llmp::format::Layout::kGgmlBlocks,
                             .shape = ir::ShapeOf({256, 128})},
                            w_ref);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, q_rows})));
    const auto bias = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 1})));
    b.Output(b.Add(b.MatMul(w, x), bias));
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);

    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures},
                   {.tensor = bias, .kind = co::InputKind::kFeatures}},
        .weights = {{.tensor = w, .ref = w_ref, .parts = {{"w", llmp::format::PartRole::kData}}}},
        .state = {},
    };
    const pl::StepShape shape{
        .phase = q_rows <= 4U ? pl::Phase::kDecode : pl::Phase::kPrefill,
        .segments = {{.rows = q_rows, .outputs = q_rows}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{x, bias},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; },
    };
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_FALSE(std::ranges::any_of(plan->steps, [&](const auto& s) {
      return registry.at(s.implementation).name == kg::kMulMatAddMmq;
    }));

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 26U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
      return 0x60000000ULL;
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;
    EXPECT_FALSE(std::ranges::any_of(
        lowered->plan.steps, [](const auto& s) { return s.implementation == kg::kMulMatAddMmq; }));
  }
}

TEST(GgmlLowerTest, MulMatBf16VecF16InputAndWithinRootSubOutputLowering) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();

  // 1. F16/BF16/F32 weights with F16 and BF16 inputs across KDA g_b [128, 8192],
  // MLA indexer [4096, 128] / [4096, 32], and MoE router [4096, 288] select and
  // lower cleanly to llmp.mul_mat.bf16_vec.
  struct ShapeCase {
    std::uint64_t k;
    std::uint64_t n;
    std::uint64_t rows;
  };
  for (const auto& sc :
       {ShapeCase{128, 8192, 1}, ShapeCase{128, 8192, 4}, ShapeCase{4096, 128, 1},
        ShapeCase{4096, 32, 1}, ShapeCase{4096, 288, 1}, ShapeCase{4096, 288, 4}}) {
    for (const Encoding w_enc : {Encoding::kF16, Encoding::kBF16}) {
      for (const Encoding x_enc : {Encoding::kF16, Encoding::kBF16}) {
        SCOPED_TRACE(std::format("k={} n={} rows={} w={} x={}", sc.k, sc.n, sc.rows,
                                 static_cast<int>(w_enc), static_cast<int>(x_enc)));
        ir::Builder b;
        const ir::WeightRef w_ref{.component = 1, .role = 1};
        const auto w = b.Weight(ir::Dense(w_enc, ir::ShapeOf({sc.k, sc.n})), w_ref);
        const auto x = b.Input(ir::Dense(x_enc, ir::ShapeOf({sc.k, sc.rows})));
        b.Output(b.MatMul(w, x));
        auto built = std::move(b).Finish();
        ASSERT_TRUE(built);
        const co::StepGraph step{
            .graph = std::move(*built),
            .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures}},
            .weights = {{.tensor = w,
                         .ref = w_ref,
                         .parts = {{"w", llmp::format::PartRole::kData}}}},
            .state = {},
        };
        const pl::StepShape shape{
            .phase = pl::Phase::kDecode,
            .segments = {{.rows = static_cast<std::uint32_t>(sc.rows),
                          .outputs = static_cast<std::uint32_t>(sc.rows)}},
        };
        const pl::PlanOptions opts{
            .staged = std::vector<ir::TensorId>{x},
            .written = &kg::WrittenBytes,
            .within = &kg::WithinRoot,
            .shape = &shape,
            .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 256; },
        };
        const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {}, opts);
        ASSERT_TRUE(plan) << plan.error().detail;
        const std::string_view expected_impl =
            (w_enc == Encoding::kBF16 && x_enc == Encoding::kBF16) ? kg::kGemmBf16Name
                                                                   : kg::kMulMatBf16Vec;
        std::string selected_names;
        for (const auto& s : plan->steps) {
          if (!selected_names.empty()) selected_names += ",";
          selected_names += registry.at(s.implementation).name;
        }
        EXPECT_TRUE(std::ranges::any_of(
            plan->steps,
            [&](const auto& s) { return registry.at(s.implementation).name == expected_impl; }))
            << "missing " << expected_impl << " for k=" << sc.k << " n=" << sc.n
            << " rows=" << sc.rows << " w=" << static_cast<int>(w_enc)
            << " x=" << static_cast<int>(x_enc) << " picked=" << selected_names;
        kn::Addresses addr{};
        addr.activations = 0x10000000ULL;
        addr.activation_bytes = 1ULL << 26U;
        addr.activation_alignment = 256;
        addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
          return 0x60000000ULL;
        };
        auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
        ASSERT_TRUE(lowered) << lowered.error().detail;
        EXPECT_TRUE(std::ranges::any_of(
            lowered->plan.steps, [&](const auto& s) { return s.implementation == expected_impl; }));
      }
    }
  }

  // 2. Multi-output fused op (kSinkhornHcPostPre) whose sub-output has WithinRoot != root
  // (root_alignment == 0) still selects kMulMatBf16Vec for both router_f32 [4096, 288]
  // and Convert(F32->F16) [4096, 128], while an unaligned weight (root_alignment == 0) rejects it.
  {
    constexpr std::uint64_t kW = 4096;
    constexpr std::uint64_t kHc = 4;
    constexpr std::uint64_t kM = (2 + kHc) * kHc;
    ir::Builder b;
    const auto y = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 1})));
    const auto residual = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 1})));
    const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 1})));
    const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 1})));
    const ir::WeightRef fn_ref{.component = 1, .role = 1};
    const ir::WeightRef scale_ref{.component = 1, .role = 2};
    const ir::WeightRef base_ref{.component = 1, .role = 3};
    const ir::WeightRef norm_ref{.component = 1, .role = 4};
    const ir::WeightRef router_ref{.component = 2, .role = 1};
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})), fn_ref);
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), scale_ref);
    const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), base_ref);
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), norm_ref);
    const auto router_w = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 288})), router_ref);
    const auto post = b.HcPost(y, residual, post_in, comb_in, {.streams = 4});
    const ir::SinkhornPreParams params{
        .streams = 4, .eps = 1e-6F, .hc_eps = 1e-6F, .iterations = 20};
    const auto outs =
        ir::Decompose(b, ir::Fused(ir::FusedKind::kSinkhornHcPre), ir::ToBytes(params),
                      std::array{post, fn, scale, base, norm}, {});
    const auto out_span = outs.span();
    b.Output(out_span[0]);
    b.Output(out_span[1]);
    b.Output(out_span[2]);
    b.Output(b.MatMul(router_w, out_span[0]));
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = y, .kind = co::InputKind::kFeatures},
                   {.tensor = residual, .kind = co::InputKind::kFeatures},
                   {.tensor = post_in, .kind = co::InputKind::kFeatures},
                   {.tensor = comb_in, .kind = co::InputKind::kFeatures}},
        .weights =
            {{.tensor = fn, .ref = fn_ref, .parts = {{"fn", llmp::format::PartRole::kData}}},
             {.tensor = scale,
              .ref = scale_ref,
              .parts = {{"scale", llmp::format::PartRole::kData}}},
             {.tensor = base, .ref = base_ref, .parts = {{"base", llmp::format::PartRole::kData}}},
             {.tensor = norm, .ref = norm_ref, .parts = {{"norm", llmp::format::PartRole::kData}}},
             {.tensor = router_w,
              .ref = router_ref,
              .parts = {{"router", llmp::format::PartRole::kData}}}},
        .state = {},
    };
    const pl::StepShape shape{.phase = pl::Phase::kDecode,
                              .segments = {{.rows = 1U, .outputs = 1U}}};
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{y, residual, post_in, comb_in},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy;
    policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor"};
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_TRUE(std::ranges::any_of(plan->steps, [&](const auto& s) {
      return registry.at(s.implementation).name == kg::kMulMatBf16Vec;
    }));
    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef&, llmp::format::PartRole) -> std::uint64_t {
      return 0x60000000ULL;
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;
    EXPECT_TRUE(std::ranges::any_of(
        lowered->plan.steps, [](const auto& s) { return s.implementation == kg::kMulMatBf16Vec; }));
  }

  // Unaligned weight (root_alignment == 0 on Op::kWeight) must still reject kMulMatBf16Vec.
  {
    ir::Builder b;
    const auto w = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({256, 128})),
                            ir::WeightRef{.component = 3, .role = 1});
    const auto x = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({256, 1})));
    b.Output(b.MatMul(w, x));
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built);
    const pl::PlanOptions unaligned_opts{
        .root_alignment = [](const ir::Graph&, ir::TensorId) -> std::uint64_t { return 0; }};
    const auto plan = pl::Plan(built->Clone(), registry, Gb10(), {}, unaligned_opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_FALSE(std::ranges::any_of(plan->steps, [&](const auto& s) {
      return registry.at(s.implementation).name == kg::kMulMatBf16Vec;
    }));
  }
}

TEST(GgmlLowerTest, SinkhornDualNormedCorridorLowersAndFeedsRouterAndF16Consumers) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kW = 4096;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 10};

  ir::Builder b;
  const auto y_f16 = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 1})));
  const auto residual = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 1})));
  const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 1})));
  const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 1})));
  const auto fn = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW * kHc, kM})),
                           ir::WeightRef{.component = 1, .role = 0});
  const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})),
                              ir::WeightRef{.component = 1, .role = 1});
  const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})),
                             ir::WeightRef{.component = 1, .role = 2});
  const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})),
                             ir::WeightRef{.component = 1, .role = 3});
  const auto w_router = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 288})),
                                 ir::WeightRef{.component = 1, .role = 4});
  const auto w_f16 = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW, 128})),
                              ir::WeightRef{.component = 1, .role = 5});

  const auto y_f32 = b.Convert(b.Reshape(y_f16, ir::ShapeOf({kW, 1})), Encoding::kF32);
  const auto h_out = b.HcPost(y_f32, residual, post_in, comb_in, {.streams = 4});
  const auto pre_outs =
      ir::Decompose(b, ir::Fused(ir::FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                    std::array{h_out, fn, scale, base, norm}, {});
  ASSERT_EQ(pre_outs.n, 3U);
  const auto normed = pre_outs[0];
  const auto router_out = b.MatMul(w_router, normed);
  const auto f16_prod_out = b.MatMul(w_f16, b.Convert(normed, Encoding::kF16));
  b.Output(h_out);
  b.Output(router_out);
  b.Output(f16_prod_out);
  b.Output(pre_outs[1]);
  b.Output(pre_outs[2]);
  auto built = std::move(b).Finish();
  ASSERT_TRUE(built);

  const co::StepGraph step{
      .graph = std::move(*built),
      .inputs =
          {
              {.tensor = y_f16, .kind = co::InputKind::kFeatures},
              {.tensor = residual, .kind = co::InputKind::kFeatures},
              {.tensor = post_in, .kind = co::InputKind::kFeatures},
              {.tensor = comb_in, .kind = co::InputKind::kFeatures},
          },
      .weights =
          {
              {.tensor = fn,
               .ref = {.component = 1, .role = 0},
               .parts = {{"fn", PartRole::kData}}},
              {.tensor = scale,
               .ref = {.component = 1, .role = 1},
               .parts = {{"sc", PartRole::kData}}},
              {.tensor = base,
               .ref = {.component = 1, .role = 2},
               .parts = {{"ba", PartRole::kData}}},
              {.tensor = norm,
               .ref = {.component = 1, .role = 3},
               .parts = {{"nm", PartRole::kData}}},
              {.tensor = w_router,
               .ref = {.component = 1, .role = 4},
               .parts = {{"r", PartRole::kData}}},
              {.tensor = w_f16,
               .ref = {.component = 1, .role = 5},
               .parts = {{"p", PartRole::kData}}},
          },
      .state = {},
  };
  const pl::StepShape shape{
      .phase = pl::Phase::kDecode,
      .segments = {{.rows = 1, .outputs = 1}},
  };
  const pl::PlanOptions opts{
      .staged = std::vector<ir::TensorId>{y_f16, residual, post_in, comb_in},
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .shape = &shape,
      .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
        return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
      },
      .activation_alignment = 256,
  };
  pl::Policy policy;
  policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor"};
  pl::Canonicalize(policy);
  const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
  ASSERT_TRUE(plan) << plan.error().detail;

  kn::Addresses addr{};
  addr.activations = 0x10000000ULL;
  addr.activation_bytes = 1ULL << 28U;
  addr.activation_alignment = 256;
  addr.weight = [](const ir::WeightRef& ref, PartRole) -> std::uint64_t {
    return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL);
  };
  auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
  ASSERT_TRUE(lowered) << lowered.error().detail;

  int corridors = 0;
  int bf16_vecs = 0;
  int bf16_vec_f32_in = 0;
  int bf16_vec_f16_in = 0;
  int converts = 0;
  for (const auto& s : lowered->plan.steps) {
    if (s.implementation == kg::kSinkhornPostPreCorridorName) {
      ++corridors;
      ASSERT_EQ(s.nodes.size(), 1U);
      const auto cp = kg::SinkhornCorridorParamsOf(s.nodes[0]);
      EXPECT_EQ(cp.f16_normed, 2U);
    } else if (s.implementation == kg::kMulMatBf16Vec) {
      ++bf16_vecs;
      ASSERT_EQ(s.nodes.size(), 1U);
      const ggml_tensor* x_in = s.nodes[0]->src[1];
      EXPECT_EQ(reinterpret_cast<std::uintptr_t>(x_in->data) % 256U, 0U);
      if (x_in->type == GGML_TYPE_F32) ++bf16_vec_f32_in;
      if (x_in->type == GGML_TYPE_F16) ++bf16_vec_f16_in;
    } else if (s.implementation == "ggml.convert") {
      ++converts;
    }
  }
  EXPECT_EQ(corridors, 1);
  EXPECT_EQ(bf16_vecs, 2);
  EXPECT_EQ(bf16_vec_f32_in, 1);
  EXPECT_EQ(bf16_vec_f16_in, 1);
  EXPECT_EQ(converts, 0);
}

TEST(GgmlLowerTest, ShiftedSinkhornCarriesPreviousAndNextPre) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kW = 64;
  constexpr std::uint64_t kHc = 4;

  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 10};

  for (const unsigned kRows : {1U, 32U, 33U, 128U, 288U, 289U, 1024U}) {
    ir::Builder b;
    const auto x0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, kRows})));
    const auto post0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kRows})));
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})),
                             {.component = 1, .role = 0});
    const auto scale =
        b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), {.component = 1, .role = 1});
    const auto base =
        b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), {.component = 1, .role = 2});
    const auto norm =
        b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), {.component = 1, .role = 3});

    const auto init = b.Fused(ir::FusedKind::kSinkhornHcInit,
                              std::array{x0, fn, scale, base, norm, post0}, kParams);
    ASSERT_EQ(init.n, 4U);
    for (unsigned i = 0; i < 4; ++i) b.Output(init[i]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    const co::StepGraph step{
        .graph = std::move(*graph),
        .inputs =
            {
                {.tensor = x0, .kind = co::InputKind::kFeatures},
                {.tensor = post0, .kind = co::InputKind::kFeatures},
            },
        .weights =
            {
                {.tensor = fn,
                 .ref = {.component = 1, .role = 0},
                 .parts = {{"fn", PartRole::kData}}},
                {.tensor = scale,
                 .ref = {.component = 1, .role = 1},
                 .parts = {{"sc", PartRole::kData}}},
                {.tensor = base,
                 .ref = {.component = 1, .role = 2},
                 .parts = {{"bs", PartRole::kData}}},
                {.tensor = norm,
                 .ref = {.component = 1, .role = 3},
                 .parts = {{"nm", PartRole::kData}}},
            },
        .state = {},
    };
    const pl::StepShape shape{
        .phase = kRows == 1 ? pl::Phase::kDecode : pl::Phase::kPrefill,
        .segments = {{.rows = kRows, .outputs = kRows}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{x0, post0},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy;
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL);
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;

    const auto layout =
        kg::SinkhornCorridorShape(kW, kHc, kRows, false, false, false, false, 0, true);
    ASSERT_TRUE(layout);
    const auto it = std::ranges::find_if(lowered->plan.steps, [](const auto& s) {
      return s.implementation == kg::kSinkhornPreCorridorName;
    });
    if (kRows <= 32 || kRows > 288) {
      EXPECT_EQ(it, lowered->plan.steps.end()) << kRows;
      continue;
    }
    ASSERT_NE(it, lowered->plan.steps.end());
    ASSERT_EQ(it->nodes.size(), 1U);
    EXPECT_NE(it->nodes[0]->src[5], nullptr);
    EXPECT_EQ(ggml_nbytes(it->nodes[0]), layout->output_bytes);
  }
}

TEST(GgmlLowerTest, SinkhornBf16ResidualCarryCompactsInternalAndLeavesFinalF32) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kW = 64;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kRows = 8;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 10};

  auto run_case = [&](bool enable_candidate) {
    ir::Builder b;
    const auto y0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto y1 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto y2 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto x0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, kRows})));
    const auto post0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kRows})));
    const auto comb0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, kRows})));
    const auto fn = b.Weight(ir::Dense(Encoding::kBF16, ir::ShapeOf({kW * kHc, kM})),
                             {.component = 1, .role = 0});
    const auto scale =
        b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})), {.component = 1, .role = 1});
    const auto base =
        b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})), {.component = 1, .role = 2});
    const auto norm =
        b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})), {.component = 1, .role = 3});

    const auto c0 = b.Fused(ir::FusedKind::kSinkhornHcPostPre,
                            std::array{y0, x0, post0, comb0, fn, scale, base, norm}, kParams);
    const auto c1 = b.Fused(ir::FusedKind::kSinkhornHcPostPre,
                            std::array{y1, c0[0], c0[2], c0[3], fn, scale, base, norm}, kParams);
    const auto c2 = b.Fused(ir::FusedKind::kSinkhornHcPostPre,
                            std::array{y2, c1[0], c1[2], c1[3], fn, scale, base, norm}, kParams);
    b.Output(c2[0]);
    b.Output(c2[1]);
    b.Output(c2[2]);
    b.Output(c2[3]);

    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    const co::StepGraph step{
        .graph = std::move(*graph),
        .inputs =
            {
                {.tensor = y0, .kind = co::InputKind::kFeatures},
                {.tensor = y1, .kind = co::InputKind::kFeatures},
                {.tensor = y2, .kind = co::InputKind::kFeatures},
                {.tensor = x0, .kind = co::InputKind::kFeatures},
                {.tensor = post0, .kind = co::InputKind::kFeatures},
                {.tensor = comb0, .kind = co::InputKind::kFeatures},
            },
        .weights =
            {
                {.tensor = fn,
                 .ref = {.component = 1, .role = 0},
                 .parts = {{"fn", PartRole::kData}}},
                {.tensor = scale,
                 .ref = {.component = 1, .role = 1},
                 .parts = {{"sc", PartRole::kData}}},
                {.tensor = base,
                 .ref = {.component = 1, .role = 2},
                 .parts = {{"bs", PartRole::kData}}},
                {.tensor = norm,
                 .ref = {.component = 1, .role = 3},
                 .parts = {{"nm", PartRole::kData}}},
            },
        .state = {},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = kRows, .outputs = kRows}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{y0, y1, y2, x0, post0, comb0},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy;
    if (enable_candidate) {
      policy.numerical_candidates = {pl::NumericalChange::kBf16ResidualCarry};
    }
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL);
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;

    const auto f32_layout = kg::SinkhornCorridorShape(kW, kHc, kRows, true, false, false, false);
    const auto bf16_layout = kg::SinkhornCorridorShape(kW, kHc, kRows, true, false, false, true);
    ASSERT_TRUE(f32_layout.has_value());
    ASSERT_TRUE(bf16_layout.has_value());
    EXPECT_LT(bf16_layout->output_bytes, f32_layout->output_bytes);

    std::vector<const ggml_tensor*> corridors;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kSinkhornPostPreCorridorName) {
        ASSERT_EQ(s.nodes.size(), 1U);
        corridors.push_back(s.nodes[0]);
      }
    }
    ASSERT_EQ(corridors.size(), 3U);

    if (enable_candidate) {
      // c0: F32 in -> BF16 out
      EXPECT_EQ(corridors[0]->src[1]->type, GGML_TYPE_F32);
      EXPECT_EQ(kg::SinkhornCorridorParamsOf(corridors[0]).bf16_h_out, 1U);
      EXPECT_EQ(ggml_nbytes(corridors[0]), bf16_layout->output_bytes);
      // c1: BF16 in -> BF16 out
      EXPECT_EQ(corridors[1]->src[1]->type, GGML_TYPE_BF16);
      EXPECT_EQ(kg::SinkhornCorridorParamsOf(corridors[1]).bf16_h_out, 1U);
      EXPECT_EQ(ggml_nbytes(corridors[1]), bf16_layout->output_bytes);
      // c2 (final): BF16 in -> F32 out
      EXPECT_EQ(corridors[2]->src[1]->type, GGML_TYPE_BF16);
      EXPECT_EQ(kg::SinkhornCorridorParamsOf(corridors[2]).bf16_h_out, 0U);
      EXPECT_EQ(ggml_nbytes(corridors[2]), f32_layout->output_bytes);
    } else {
      for (const ggml_tensor* corr : corridors) {
        EXPECT_EQ(corr->src[1]->type, GGML_TYPE_F32);
        EXPECT_EQ(kg::SinkhornCorridorParamsOf(corr).bf16_h_out, 0U);
        EXPECT_EQ(ggml_nbytes(corr), f32_layout->output_bytes);
      }
    }
  };

  run_case(/*enable_candidate=*/true);
  run_case(/*enable_candidate=*/false);
}

TEST(GgmlLowerTest, Task4FusesKdaDecayGateNormGateF16OutAndSinkhornYAdd) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kW = 4096;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 10};

  ir::Builder b;
  const auto y_shared = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, 1})));
  const auto y_routed = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, 1})));
  const auto residual = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, 1})));
  const auto post_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, 1})));
  const auto comb_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kHc, kHc, 1})));
  const auto fn = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kW * kHc, kM})),
                           ir::WeightRef{.component = 1, .role = 0});
  const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})),
                              ir::WeightRef{.component = 1, .role = 1});
  const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})),
                             ir::WeightRef{.component = 1, .role = 2});
  const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})),
                             ir::WeightRef{.component = 1, .role = 3});
  const auto h_out =
      b.HcPost(b.Add(y_shared, y_routed), residual, post_in, comb_in, {.streams = 4});
  const auto pre_outs =
      ir::Decompose(b, ir::Fused(ir::FusedKind::kSinkhornHcPre), ir::ToBytes(kParams),
                    std::array{h_out, fn, scale, base, norm}, {});
  ASSERT_EQ(pre_outs.n, 3U);

  // KDA decay gate chain on 32 heads x 128 head_dim (4096 total)
  const auto alpha = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 32, 1})));
  const auto dt_b = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 32, 1})),
                             ir::WeightRef{.component = 1, .role = 4});
  const auto a_h = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 32, 1})),
                            ir::WeightRef{.component = 1, .role = 5});
  const auto gate = b.Scale(
      b.Unary(b.Mul(b.Add(alpha, dt_b), b.Scale(a_h, -1.0F)), ir::UnaryFn::kSigmoid), -5.0F);

  // KDA NormGate -> Reshape -> Convert(F16)
  const auto ng_o = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 32, 1})));
  const auto ng_w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({128})),
                             ir::WeightRef{.component = 1, .role = 6});
  const auto ng_z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 32, 1})));
  const auto ng = b.Fused(ir::FusedKind::kNormGate, std::array{ng_o, ng_w, ng_z},
                          ir::NormGateParams{.eps = 1e-5F, .gate = ir::NormGateFn::kSigmoid});
  const auto ng_f16 = b.Convert(b.Reshape(ng[0], ir::ShapeOf({4096, 1})), Encoding::kF16);

  b.Output(h_out);
  b.Output(pre_outs[0]);
  b.Output(pre_outs[1]);
  b.Output(pre_outs[2]);
  b.Output(gate);
  b.Output(ng_f16);
  auto built = std::move(b).Finish();
  ASSERT_TRUE(built);

  const co::StepGraph step{
      .graph = std::move(*built),
      .inputs =
          {
              {.tensor = y_shared, .kind = co::InputKind::kFeatures},
              {.tensor = y_routed, .kind = co::InputKind::kFeatures},
              {.tensor = residual, .kind = co::InputKind::kFeatures},
              {.tensor = post_in, .kind = co::InputKind::kFeatures},
              {.tensor = comb_in, .kind = co::InputKind::kFeatures},
              {.tensor = alpha, .kind = co::InputKind::kFeatures},
              {.tensor = ng_o, .kind = co::InputKind::kFeatures},
              {.tensor = ng_z, .kind = co::InputKind::kFeatures},
          },
      .weights =
          {
              {.tensor = fn,
               .ref = {.component = 1, .role = 0},
               .parts = {{"fn", PartRole::kData}}},
              {.tensor = scale,
               .ref = {.component = 1, .role = 1},
               .parts = {{"sc", PartRole::kData}}},
              {.tensor = base,
               .ref = {.component = 1, .role = 2},
               .parts = {{"ba", PartRole::kData}}},
              {.tensor = norm,
               .ref = {.component = 1, .role = 3},
               .parts = {{"nm", PartRole::kData}}},
              {.tensor = dt_b,
               .ref = {.component = 1, .role = 4},
               .parts = {{"dt", PartRole::kData}}},
              {.tensor = a_h,
               .ref = {.component = 1, .role = 5},
               .parts = {{"ah", PartRole::kData}}},
              {.tensor = ng_w,
               .ref = {.component = 1, .role = 6},
               .parts = {{"nw", PartRole::kData}}},
          },
      .state = {},
  };
  const pl::StepShape shape{
      .phase = pl::Phase::kDecode,
      .segments = {{.rows = 1, .outputs = 1}},
  };
  const pl::PlanOptions opts{
      .staged = std::vector<ir::TensorId>{y_shared, y_routed, residual, post_in, comb_in, alpha,
                                          ng_o, ng_z},
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .shape = &shape,
      .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
        return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
      },
      .activation_alignment = 256,
  };
  pl::Policy policy;
  policy.enabled = {"sinkhorn_hc_pre", "sinkhorn_hc_corridor", "norm_gate_f16_out",
                    "kda_decay_gate"};
  pl::Canonicalize(policy);
  const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
  ASSERT_TRUE(plan) << plan.error().detail;

  kn::Addresses addr{};
  addr.activations = 0x10000000ULL;
  addr.activation_bytes = 1ULL << 28U;
  addr.activation_alignment = 256;
  addr.weight = [](const ir::WeightRef& ref, PartRole) -> std::uint64_t {
    return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL);
  };
  auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
  ASSERT_TRUE(lowered) << lowered.error().detail;

  int corridors_with_y_add = 0;
  int decay_gates = 0;
  int norm_gates_f16 = 0;
  int converts = 0;
  int adds = 0;
  for (const auto& s : lowered->plan.steps) {
    if (s.implementation == kg::kSinkhornPostPreCorridorName) {
      if (s.nodes[0]->src[8] != nullptr) ++corridors_with_y_add;
    } else if (s.implementation == kg::kKdaDecayGateName) {
      ++decay_gates;
    } else if (s.implementation == kg::kGdnNormGateName) {
      if (s.nodes[0]->type == GGML_TYPE_F16) ++norm_gates_f16;
    } else if (s.implementation == "ggml.convert") {
      ++converts;
    } else if (s.implementation == "llmp.add_vec4" || s.implementation == "ggml.add") {
      ++adds;
    }
  }
  EXPECT_EQ(corridors_with_y_add, 1);
  EXPECT_EQ(decay_gates, 1);
  EXPECT_EQ(norm_gates_f16, 1);
  EXPECT_EQ(converts, 0);
  EXPECT_EQ(adds, 0);
}

// Regression test: q_permuted_12 (zero-copy Permute(q_base, {0, 2, 1, 3})) produces
// strides {4, 4*D, 4*D*rows*n, 4*D*rows} that only AcceptsOwnerAttentionMla supports.
// When a q_permuted_12 graph falls through AcceptsOwnerAttentionMla (e.g. rows=16 NoPE
// MLA or non-MLA H_kv>1), AcceptsOwnerAttention and AcceptsOwnerAttentionCommon must
// reject it rather than fusing a graph that CheckFlashAttnOwners{,Common} would reject
// at runtime. Non-permuted owner attention and MLA rows<=8 must still fuse.
TEST(GgmlLowerTest, OwnerAttentionRejectsPermutedQueryOutsideMla) {
  const ex::Registry registry = PlanningRegistry();

  struct Case {
    std::string_view name;
    std::uint64_t kd;
    std::uint64_t heads;
    std::uint64_t kv_heads;
    std::uint32_t rows;
    bool q_permuted_12;
    bool expect_fused;
  };
  const std::array<Case, 4> cases = {{
      {.name = "nope_mla_rows16_permuted_rejected_by_common",
       .kd = 512,
       .heads = 64,
       .kv_heads = 1,
       .rows = 16,
       .q_permuted_12 = true,
       .expect_fused = false},
      {.name = "non_mla_hkv4_rows2_permuted_rejected_by_owner_and_common",
       .kd = 256,
       .heads = 8,
       .kv_heads = 4,
       .rows = 2,
       .q_permuted_12 = true,
       .expect_fused = false},
      {.name = "nope_mla_rows4_permuted_accepted_by_mla",
       .kd = 512,
       .heads = 64,
       .kv_heads = 1,
       .rows = 4,
       .q_permuted_12 = true,
       .expect_fused = true},
      {.name = "non_mla_hkv4_rows2_packed_accepted_by_owner",
       .kd = 256,
       .heads = 8,
       .kv_heads = 4,
       .rows = 2,
       .q_permuted_12 = false,
       .expect_fused = true},
  }};

  constexpr std::uint32_t kOwners = 2;
  constexpr std::uint64_t kCells = 256;
  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.name);
    pl::StepShape shape;
    shape.phase = pl::Phase::kDecode;
    for (std::uint32_t o = 0; o < kOwners; ++o) {
      shape.segments.push_back(
          {.slot = static_cast<std::uint8_t>(o), .rows = tc.rows, .outputs = tc.rows});
    }

    ir::Builder b;
    b.SetJoined();
    ir::TensorId joined{};
    if (tc.q_permuted_12) {
      const auto q_base = b.Input(ir::Dense(llmp::format::Encoding::kF32,
                                            ir::ShapeOf({tc.kd, tc.rows * kOwners, tc.heads, 1})));
      joined = b.Permute(q_base, {0, 2, 1, 3});
    } else {
      joined = b.Input(ir::Dense(llmp::format::Encoding::kF32,
                                 ir::ShapeOf({tc.kd, tc.heads, tc.rows * kOwners, 1})));
    }
    std::array<ir::TensorId, kOwners> outputs{}, masks{};
    const std::uint64_t padded_mask_rows = (tc.rows + 31) / 32 * 32;
    for (std::uint8_t o = 0; o < kOwners; ++o) {
      b.SetOwner(o);
      const auto qpos = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({tc.rows})));
      const auto cells = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({kCells})));
      masks[o] = b.MaskBuild(qpos, cells, padded_mask_rows, {.exact_rows = false});
    }
    for (std::uint8_t o = 0; o < kOwners; ++o) {
      b.SetOwner(o);
      const auto cache_fmt =
          ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({tc.kd, tc.kv_heads, kCells}));
      const auto k_state = b.State(cache_fmt, {.tensor = 0, .segment = o});
      const auto v_state =
          tc.kv_heads == 1 ? k_state : b.State(cache_fmt, {.tensor = 1, .segment = o});
      const auto qview = b.View(joined, ir::ShapeOf({tc.kd, tc.heads, tc.rows, 1}),
                                b.tensor(joined).nb, o * tc.rows * b.tensor(joined).nb[2]);
      const auto key =
          b.View(k_state, ir::ShapeOf({tc.kd, tc.kv_heads, kCells}), b.tensor(k_state).nb, 0);
      const auto val =
          b.View(v_state, ir::ShapeOf({tc.kd, tc.kv_heads, kCells}), b.tensor(v_state).nb, 0);
      const auto attn = b.Attention(b.Permute(qview, {0, 2, 1, 3}), b.Permute(key, {0, 2, 1, 3}),
                                    b.Permute(val, {0, 2, 1, 3}), masks[o], {},
                                    {.scale = 1.0F, .accumulate = ir::Accumulate::kF32});
      outputs[o] = b.Reshape(attn, ir::ShapeOf({tc.kd * tc.heads, tc.rows}));
    }
    b.SetJoined();
    b.Output(b.Concat(outputs[0], outputs[1], 1));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    pl::Policy policy{};
    pl::Canonicalize(policy);
    const pl::PlanOptions opts{
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .activation_alignment = 256,
    };
    const auto plan = pl::Plan(std::move(*graph), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    const auto owner_count =
        std::ranges::count(plan->applied, "owner_attention", &pl::Applied::pattern);
    EXPECT_EQ(owner_count, tc.expect_fused ? 1 : 0);
  }
}

// The absorbed-MLA owner decode reads V as K's prefix (one buffer). A one-KV-head
// D512/512 layer with its own V cache of K's layout (Gemma 4 E2B's global layers)
// matched every other fact it checked, so selection chose it and the lowering's
// node check refused the step at Start. The owners' K and V roots now decide.
TEST(GgmlLowerTest, OwnerMlaDecodeRequiresVToShareKsStorage) {
  const ex::Registry registry = PlanningRegistry();
  constexpr std::uint32_t kOwners = 2;
  constexpr std::uint64_t kD = 512, kHeads = 8, kCells = 256;
  for (const bool shared : {true, false}) {
    SCOPED_TRACE(shared ? "V is K's buffer" : "V has its own cache");
    pl::StepShape shape;
    shape.phase = pl::Phase::kDecode;
    for (std::uint32_t o = 0; o < kOwners; ++o)
      shape.segments.push_back({.slot = static_cast<std::uint8_t>(o), .rows = 1, .outputs = 1});
    ir::Builder b;
    b.SetJoined();
    const auto q_base =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kD, kOwners, kHeads, 1})));
    const auto joined = b.Permute(q_base, {0, 2, 1, 3});
    std::array<ir::TensorId, kOwners> outputs{}, masks{};
    for (std::uint8_t o = 0; o < kOwners; ++o) {
      b.SetOwner(o);
      const auto qpos = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({1})));
      const auto cells = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({kCells})));
      masks[o] = b.MaskBuild(qpos, cells, 32, {.exact_rows = false});
    }
    for (std::uint8_t o = 0; o < kOwners; ++o) {
      b.SetOwner(o);
      const auto cache_fmt = ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({kD, 1, kCells}));
      const auto k_state = b.State(cache_fmt, {.tensor = 0, .segment = o});
      const auto v_state = shared ? k_state : b.State(cache_fmt, {.tensor = 1, .segment = o});
      const auto qview = b.View(joined, ir::ShapeOf({kD, kHeads, 1, 1}), b.tensor(joined).nb,
                                o * b.tensor(joined).nb[2]);
      const auto key = b.View(k_state, ir::ShapeOf({kD, 1, kCells}), b.tensor(k_state).nb, 0);
      const auto val = b.View(v_state, ir::ShapeOf({kD, 1, kCells}), b.tensor(v_state).nb, 0);
      const auto attn = b.Attention(b.Permute(qview, {0, 2, 1, 3}), b.Permute(key, {0, 2, 1, 3}),
                                    b.Permute(val, {0, 2, 1, 3}), masks[o], {},
                                    {.scale = 1.0F, .accumulate = ir::Accumulate::kF32});
      outputs[o] = b.Reshape(attn, ir::ShapeOf({kD * kHeads, 1}));
    }
    b.SetJoined();
    b.Output(b.Concat(outputs[0], outputs[1], 1));
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;
    pl::Policy policy{};
    pl::Canonicalize(policy);
    const pl::PlanOptions opts{
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .activation_alignment = 256,
    };
    const auto plan = pl::Plan(std::move(*graph), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    const auto mla = std::ranges::count_if(plan->steps, [&](const pl::Selected& s) {
      return registry.at(s.implementation).name == kg::kFlashAttnOwnersMlaName;
    });
    EXPECT_EQ(mla, shared ? 1 : 0);
  }
}

TEST(GgmlLowerTest, Wave8CTf32HalfWeightRouterCapabilityAndLowering) {
  const ex::Registry registry = PlanningRegistry();

  struct Case {
    std::string_view name;
    llmp::format::Encoding w_enc;
    std::uint64_t rows;
    ir::Accumulate acc;
    bool expect_tf32;
  };
  const std::array<Case, 7> cases = {{
      {.name = "f16_router_f32_n8192_accepted",
       .w_enc = llmp::format::Encoding::kF16,
       .rows = 8192,
       .acc = ir::Accumulate::kF32,
       .expect_tf32 = true},
      {.name = "f16_router_f32_n17_accepted",
       .w_enc = llmp::format::Encoding::kF16,
       .rows = 17,
       .acc = ir::Accumulate::kF32,
       .expect_tf32 = true},
      {.name = "f16_router_f32_n16_rejected_keeps_mmf",
       .w_enc = llmp::format::Encoding::kF16,
       .rows = 16,
       .acc = ir::Accumulate::kF32,
       .expect_tf32 = false},
      {.name = "bf16_router_f32_n8192_accepted",
       .w_enc = llmp::format::Encoding::kBF16,
       .rows = 8192,
       .acc = ir::Accumulate::kF32,
       .expect_tf32 = true},
      {.name = "f16_router_f32_n8_rejected_keeps_mmvf",
       .w_enc = llmp::format::Encoding::kF16,
       .rows = 8,
       .acc = ir::Accumulate::kF32,
       .expect_tf32 = false},
      {.name = "f16_default_acc_n8192_rejected",
       .w_enc = llmp::format::Encoding::kF16,
       .rows = 8192,
       .acc = ir::Accumulate::kDefault,
       .expect_tf32 = false},
      {.name = "f32_router_n8192_accepted",
       .w_enc = llmp::format::Encoding::kF32,
       .rows = 8192,
       .acc = ir::Accumulate::kF32,
       .expect_tf32 = true},
  }};

  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.name);
    ir::Builder b;
    b.SetOwner(0);
    const ir::WeightRef ref{.component = 1, .role = 0};
    const auto w = b.Weight(ir::Dense(tc.w_enc, ir::ShapeOf({4096, 288})), ref);
    const std::array<co::StepWeight, 1> weights = {co::StepWeight{
        .tensor = w,
        .ref = ref,
        .parts = {{"router", llmp::format::PartRole::kData}},
    }};
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({4096, tc.rows})));
    const ir::ProductParams params{.accumulate = tc.acc};
    const auto y = b.Emit(ir::Primitive(ir::Op::kMatMul), ir::ToBytes(params), std::array{w, x})[0];
    b.Output(y);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    pl::Policy policy{};
    policy.numerical_candidates.push_back(ir::NumericalChange::kTf32ProductInput);
    pl::Canonicalize(policy);
    const pl::PlanOptions opts{
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .activation_alignment = 256,
    };
    const auto plan = pl::Plan(graph->Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    const auto matmul_node = std::ranges::find_if(plan->graph.nodes(), [](const ir::Node& node) {
      return node.key == ir::Primitive(ir::Op::kMatMul);
    });
    ASSERT_NE(matmul_node, plan->graph.nodes().end());
    EXPECT_EQ(
        matmul_node->Params<ir::ProductParams>().arithmetic == ir::ProductArithmetic::kTf32F32,
        tc.expect_tf32);

    if (tc.expect_tf32) {
      const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), weights};
      auto dev = Device();
      dev.mul_mat = [](const ggml_tensor*) { return kg::MulMatPath::kTensorCore; };
      const auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, dev);
      ASSERT_TRUE(lowered) << lowered.error().detail;
      ASSERT_EQ(lowered->plan.steps.size(), 1U);
      EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kMulMatCublas);
      EXPECT_TRUE(kg::Tf32Product(lowered->plan.steps[0].nodes[0]));
    }
  }
}

TEST(GgmlLowerTest, KdaDecayChunkAndNormGateLowering) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kD = 128;
  constexpr std::uint64_t kH = 4;
  constexpr std::uint64_t kT = 64;

  enum class Mode { kDecayChunkNormGate, kDecayChunkOnly, kDecayAsOutput, kDecayMultiConsumer };
  for (const Mode mode : {Mode::kDecayChunkNormGate, Mode::kDecayChunkOnly, Mode::kDecayAsOutput,
                          Mode::kDecayMultiConsumer}) {
    ir::Builder b;
    const auto q = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
    const auto k = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
    const auto v = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
    const auto alpha = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
    const auto dt_b = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, 1})),
                               ir::WeightRef{.component = 1, .role = 0});
    const auto a_in = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({1, kH, 1})),
                               ir::WeightRef{.component = 1, .role = 1});
    const auto beta_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, kH, kT})));
    const ir::StateRef state_ref{.stage = 0, .tensor = 0, .layer = 0, .segment = 0};
    const auto state = b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kD, kH})), state_ref);

    const auto decay = b.Fused(ir::FusedKind::kKdaDecayGate, std::array{alpha, dt_b, a_in},
                               ir::KdaDecayGateParams{.out_scale = -5.0F, .a_scale = -1.0F})[0];
    // Intervening unrelated op between kKdaDecayGate and kGdnStep to exercise non-adjacent sinking.
    const auto beta = b.Unary(beta_in, ir::UnaryFn::kSigmoid);
    const auto step_out = b.Fused(ir::FusedKind::kGdnStep, std::array{q, k, v, decay, beta, state},
                                  ir::GdnStepParams{.write = false})[0];

    std::vector<co::StepWeight> weights{
        {.tensor = dt_b, .ref = {.component = 1, .role = 0}, .parts = {{"dt", PartRole::kData}}},
        {.tensor = a_in, .ref = {.component = 1, .role = 1}, .parts = {{"ai", PartRole::kData}}},
    };
    std::vector<co::StepInput> inputs{
        {.tensor = q, .kind = co::InputKind::kFeatures},
        {.tensor = k, .kind = co::InputKind::kFeatures},
        {.tensor = v, .kind = co::InputKind::kFeatures},
        {.tensor = alpha, .kind = co::InputKind::kFeatures},
        {.tensor = beta_in, .kind = co::InputKind::kFeatures},
    };
    std::vector<ir::TensorId> staged{q, k, v, alpha, beta_in};

    if (mode == Mode::kDecayChunkNormGate) {
      const auto ng_w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kD})),
                                 ir::WeightRef{.component = 1, .role = 2});
      const auto ng_z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
      weights.push_back(
          {.tensor = ng_w, .ref = {.component = 1, .role = 2}, .parts = {{"nw", PartRole::kData}}});
      inputs.push_back({.tensor = ng_z, .kind = co::InputKind::kFeatures});
      staged.push_back(ng_z);
      const auto ng =
          b.Fused(ir::FusedKind::kNormGate, std::array{step_out, ng_w, ng_z},
                  ir::NormGateParams{.eps = 1e-5F, .gate = ir::NormGateFn::kSigmoid})[0];
      b.Output(ng);
    } else {
      b.Output(step_out);
      if (mode == Mode::kDecayAsOutput) {
        b.Output(decay);
      } else if (mode == Mode::kDecayMultiConsumer) {
        b.Output(b.Scale(decay, 2.0F));
      }
    }

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;

    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = std::move(inputs),
        .weights = std::move(weights),
        .state = {{.tensor = state, .ref = state_ref}},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = static_cast<std::uint32_t>(kT), .outputs = 1}},
    };
    const pl::PlanOptions opts{
        .staged = std::move(staged),
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy{};
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL);
    };
    addr.state = [](const ir::StateRef& ref) -> std::uint64_t {
      return 0x80000000ULL + (static_cast<std::uint64_t>(ref.tensor) * 0x1000000ULL);
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;

    int decay_gates = 0;
    int fused_chunks = 0;
    int norm_gates = 0;
    int decay_chunks = 0;
    int decay_chunk_norm_gates = 0;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kKdaDecayGateName) ++decay_gates;
      if (s.implementation == kg::kKdaFusedChunkName) ++fused_chunks;
      if (s.implementation == kg::kGdnNormGateName) ++norm_gates;
      if (s.implementation == kg::kKdaDecayChunkName) ++decay_chunks;
      if (s.implementation == kg::kKdaDecayChunkNormGateName) ++decay_chunk_norm_gates;
    }

    if (mode == Mode::kDecayChunkNormGate) {
      EXPECT_EQ(decay_gates, 0);
      EXPECT_EQ(fused_chunks, 0);
      EXPECT_EQ(norm_gates, 0);
      EXPECT_EQ(decay_chunks, 0);
      EXPECT_EQ(decay_chunk_norm_gates, 1);
    } else if (mode == Mode::kDecayChunkOnly) {
      EXPECT_EQ(decay_gates, 0);
      EXPECT_EQ(fused_chunks, 0);
      EXPECT_EQ(decay_chunks, 1);
      EXPECT_EQ(decay_chunk_norm_gates, 0);
    } else {
      EXPECT_EQ(decay_gates, 1);
      EXPECT_EQ(fused_chunks, 1);
      EXPECT_EQ(decay_chunks, 0);
      EXPECT_EQ(decay_chunk_norm_gates, 0);
    }
  }
}

TEST(GgmlLowerTest, KdaConvDecayChunkAndNormGateLowering) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kD = 128;
  constexpr std::uint64_t kH = 4;
  constexpr std::uint64_t kC = 3 * kH * kD;
  constexpr std::uint64_t kQk = 2 * kH * kD;
  constexpr std::uint64_t kT = 64;

  enum class Mode { kConvDecayChunkNormGate, kConvDecayChunkOnly, kConvAsOutput };
  for (const Mode mode :
       {Mode::kConvDecayChunkNormGate, Mode::kConvDecayChunkOnly, Mode::kConvAsOutput}) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kC, kT})));
    const auto conv_w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({4, kC})),
                                 ir::WeightRef{.component = 1, .role = 0});
    const auto alpha = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
    const auto dt_b = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, 1})),
                               ir::WeightRef{.component = 1, .role = 1});
    const auto a_in = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({1, kH, 1})),
                               ir::WeightRef{.component = 1, .role = 2});
    const auto beta_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, kH, kT})));
    const auto state_row = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const ir::StateRef conv_state_ref{.stage = 0, .tensor = 0, .layer = 0, .segment = 0};
    const ir::StateRef rec_state_ref{.stage = 0, .tensor = 1, .layer = 0, .segment = 0};
    const auto conv_state =
        b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({3 * kC, 1})), conv_state_ref);
    const auto rec_state =
        b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({kD * kD * kH, 1})), rec_state_ref);

    const auto conv =
        b.Fused(ir::FusedKind::kGdnConv, std::array{x, conv_state, conv_w},
                ir::GdnConvParams{
                    .eps = 1e-6F, .scale = 1.0F / 11.313708F, .qk_channels = kQk, .head = kD})[0];
    // Intervening GdnHistory + CacheStore(conv_state) between kGdnConv and kGdnStep:
    // lowering defers CacheStore past the fused chunk so conv_state is read before overwrite.
    const auto hist =
        b.Fused(ir::FusedKind::kGdnHistory, std::array{x}, ir::GdnHistoryParams{.taps = 3})[0];
    b.CacheStore(conv_state, hist, state_row);

    const std::uint64_t el = 4;
    const auto nb = std::array<std::uint64_t, 4>{el, kD * el, kC * el, kC * kT * el};
    const auto q = b.View(conv, ir::ShapeOf({kD, kH, kT, 1}), nb, 0);
    const auto k = b.View(conv, ir::ShapeOf({kD, kH, kT, 1}), nb, kH * kD * el);
    const auto v = b.View(conv, ir::ShapeOf({kD, kH, kT, 1}), nb, 2 * kH * kD * el);

    const auto decay = b.Fused(ir::FusedKind::kKdaDecayGate, std::array{alpha, dt_b, a_in},
                               ir::KdaDecayGateParams{.out_scale = -5.0F, .a_scale = -1.0F})[0];
    const auto beta = b.Unary(beta_in, ir::UnaryFn::kSigmoid);
    const auto step_out =
        b.Fused(ir::FusedKind::kGdnStep, std::array{q, k, v, decay, beta, rec_state, state_row},
                ir::GdnStepParams{.write = true})[0];

    std::vector<co::StepWeight> weights{
        {.tensor = conv_w, .ref = {.component = 1, .role = 0}, .parts = {{"cw", PartRole::kData}}},
        {.tensor = dt_b, .ref = {.component = 1, .role = 1}, .parts = {{"dt", PartRole::kData}}},
        {.tensor = a_in, .ref = {.component = 1, .role = 2}, .parts = {{"ai", PartRole::kData}}},
    };
    std::vector<co::StepInput> inputs{
        {.tensor = x, .kind = co::InputKind::kFeatures},
        {.tensor = alpha, .kind = co::InputKind::kFeatures},
        {.tensor = beta_in, .kind = co::InputKind::kFeatures},
        {.tensor = state_row, .kind = co::InputKind::kPositions},
    };
    std::vector<ir::TensorId> staged{x, alpha, beta_in, state_row};

    if (mode == Mode::kConvDecayChunkNormGate) {
      const auto ng_w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kD})),
                                 ir::WeightRef{.component = 1, .role = 3});
      const auto ng_z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
      weights.push_back(
          {.tensor = ng_w, .ref = {.component = 1, .role = 3}, .parts = {{"nw", PartRole::kData}}});
      inputs.push_back({.tensor = ng_z, .kind = co::InputKind::kFeatures});
      staged.push_back(ng_z);
      const auto ng =
          b.Fused(ir::FusedKind::kNormGate, std::array{step_out, ng_w, ng_z},
                  ir::NormGateParams{.eps = 1e-5F, .gate = ir::NormGateFn::kSigmoid})[0];
      b.Output(ng);
    } else {
      b.Output(step_out);
      if (mode == Mode::kConvAsOutput) {
        b.Output(conv);
      }
    }

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;

    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = std::move(inputs),
        .weights = std::move(weights),
        .state = {{.tensor = conv_state, .ref = conv_state_ref},
                  {.tensor = rec_state, .ref = rec_state_ref}},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = static_cast<std::uint32_t>(kT), .outputs = 1}},
    };
    const pl::PlanOptions opts{
        .staged = std::move(staged),
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy{};
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL);
    };
    addr.state = [](const ir::StateRef& ref) -> std::uint64_t {
      return 0x80000000ULL + (static_cast<std::uint64_t>(ref.tensor) * 0x1000000ULL);
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;

    int gdn_convs = 0;
    int decay_gates = 0;
    int conv_decay_chunks = 0;
    int conv_decay_chunk_ngs = 0;
    std::optional<std::size_t> fused_pos;
    std::optional<std::size_t> set_rows_pos;
    for (std::size_t idx = 0; idx < lowered->plan.steps.size(); ++idx) {
      const auto& s = lowered->plan.steps[idx];
      if (s.implementation == kg::kGdnConvName) ++gdn_convs;
      if (s.implementation == kg::kKdaDecayGateName) ++decay_gates;
      if (s.implementation == kg::kKdaConvDecayChunkName) {
        ++conv_decay_chunks;
        fused_pos = idx;
      }
      if (s.implementation == kg::kKdaConvDecayChunkNormGateName) {
        ++conv_decay_chunk_ngs;
        fused_pos = idx;
      }
      if (s.implementation == "ggml.set_rows" || s.implementation == "ggml.set_rows.ext") {
        set_rows_pos = idx;
      }
    }

    if (mode == Mode::kConvDecayChunkNormGate) {
      EXPECT_EQ(gdn_convs, 0);
      EXPECT_EQ(decay_gates, 0);
      EXPECT_EQ(conv_decay_chunks, 0);
      EXPECT_EQ(conv_decay_chunk_ngs, 1);
      ASSERT_TRUE(fused_pos.has_value());
      ASSERT_TRUE(set_rows_pos.has_value());
      EXPECT_GT(*set_rows_pos, *fused_pos);
    } else if (mode == Mode::kConvDecayChunkOnly) {
      EXPECT_EQ(gdn_convs, 0);
      EXPECT_EQ(decay_gates, 0);
      EXPECT_EQ(conv_decay_chunks, 1);
      EXPECT_EQ(conv_decay_chunk_ngs, 0);
      ASSERT_TRUE(fused_pos.has_value());
      ASSERT_TRUE(set_rows_pos.has_value());
      EXPECT_GT(*set_rows_pos, *fused_pos);
    } else {
      EXPECT_EQ(gdn_convs, 1);
      EXPECT_EQ(conv_decay_chunks, 0);
      EXPECT_EQ(conv_decay_chunk_ngs, 0);
    }
  }
}

TEST(GgmlLowerTest, KdaOwnersStepFusedLowering) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kD = 128;
  constexpr std::uint64_t kH = 4;
  constexpr std::uint64_t kC = 3 * kH * kD;

  enum class Mode { kBoth, kDecayOnly, kBetaOnly, kNeitherOutput, kMultiToken };
  for (const Mode mode :
       {Mode::kBoth, Mode::kDecayOnly, Mode::kBetaOnly, Mode::kNeitherOutput, Mode::kMultiToken}) {
    const std::uint32_t n_tok = mode == Mode::kMultiToken ? 4 : 1;
    ir::Builder b;
    const auto conv = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kC, n_tok})));
    const auto alpha = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, n_tok})));
    const auto dt_b = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, 1})),
                               ir::WeightRef{.component = 1, .role = 0});
    const auto a_in = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({1, kH, 1})),
                               ir::WeightRef{.component = 1, .role = 1});
    const auto beta_raw = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, kH, n_tok, 1})));
    const auto state_row = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const ir::StateRef state_ref{.stage = 0, .tensor = 0, .layer = 0, .segment = 0};
    const auto state =
        b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({kD * kD * kH, 1})), state_ref);

    const auto decay = b.Fused(ir::FusedKind::kKdaDecayGate, std::array{alpha, dt_b, a_in},
                               ir::KdaDecayGateParams{.out_scale = -5.0F, .a_scale = -1.0F})[0];
    const auto beta = b.Unary(beta_raw, ir::UnaryFn::kSigmoid);
    const auto step_out = b.Fused(
        ir::FusedKind::kGdnOwnersStep, std::array{conv, decay, beta, state_row, state},
        ir::GdnOwnersStepParams{
            .owners = 1, .k_heads = kH, .head = kD, .grouped = false, .read_only = false})[0];
    b.Output(step_out);
    if (mode == Mode::kDecayOnly || mode == Mode::kNeitherOutput) {
      b.Output(beta);
    }
    if (mode == Mode::kBetaOnly || mode == Mode::kNeitherOutput) {
      b.Output(decay);
    }

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;

    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = conv, .kind = co::InputKind::kFeatures},
                   {.tensor = alpha, .kind = co::InputKind::kFeatures},
                   {.tensor = beta_raw, .kind = co::InputKind::kFeatures},
                   {.tensor = state_row, .kind = co::InputKind::kPositions}},
        .weights = {{.tensor = dt_b,
                     .ref = {.component = 1, .role = 0},
                     .parts = {{"dt", PartRole::kData}}},
                    {.tensor = a_in,
                     .ref = {.component = 1, .role = 1},
                     .parts = {{"ai", PartRole::kData}}}},
        .state = {{.tensor = state, .ref = state_ref}},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kDecode,
        .segments = {{.rows = n_tok, .outputs = 1}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{conv, alpha, beta_raw, state_row},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy{};
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 26U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL);
    };
    addr.state = [](const ir::StateRef& ref) -> std::uint64_t {
      return 0x80000000ULL + (static_cast<std::uint64_t>(ref.tensor) * 0x1000000ULL);
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;

    int decay_gates = 0;
    int unaries = 0;
    int owners_plain = 0;
    int owners_fused = 0;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kKdaDecayGateName) ++decay_gates;
      if (s.implementation == "ggml.unary") ++unaries;
      if (s.implementation == kg::kKdaOwnersStepName) ++owners_plain;
      if (s.implementation == kg::kKdaOwnersStepFusedName) ++owners_fused;
    }

    if (mode == Mode::kBoth) {
      EXPECT_EQ(decay_gates, 0);
      EXPECT_EQ(unaries, 0);
      EXPECT_EQ(owners_plain, 0);
      EXPECT_EQ(owners_fused, 1);
    } else if (mode == Mode::kDecayOnly) {
      EXPECT_EQ(decay_gates, 0);
      EXPECT_EQ(unaries, 1);
      EXPECT_EQ(owners_plain, 0);
      EXPECT_EQ(owners_fused, 1);
    } else if (mode == Mode::kBetaOnly) {
      EXPECT_EQ(decay_gates, 1);
      EXPECT_EQ(unaries, 0);
      EXPECT_EQ(owners_plain, 0);
      EXPECT_EQ(owners_fused, 1);
    } else {
      EXPECT_EQ(decay_gates, 1);
      EXPECT_EQ(unaries, 1);
      EXPECT_EQ(owners_plain, 1);
      EXPECT_EQ(owners_fused, 0);
    }
  }
}

TEST(GgmlLowerTest, StridedBatchedCublasElidesPermuteCont) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  ir::Builder b;
  const ir::TensorId w_vb = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({512, 256, 64, 1})),
                                     ir::WeightRef{.component = 1, .role = 0});
  const ir::TensorId att = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({512, 64, 64, 1})));
  const ir::TensorId perm_in = b.Permute(att, {0, 2, 1, 3});
  const ir::TensorId v_out = b.MatMul(w_vb, perm_in);
  const ir::TensorId v_perm = b.Permute(v_out, {0, 2, 1, 3});
  const ir::TensorId v_cont = b.Cont(v_perm);
  const ir::TensorId out = b.Reshape(v_cont, ir::ShapeOf({256ULL * 64ULL, 64ULL}));
  b.Output(out);

  auto built = std::move(b).Finish();
  ASSERT_TRUE(built) << built.error().detail;

  const co::StepGraph step{
      .graph = std::move(*built),
      .inputs = {{.tensor = att, .kind = co::InputKind::kFeatures}},
      .weights = {{.tensor = w_vb,
                   .ref = {.component = 1, .role = 0},
                   .parts = {{"vb", PartRole::kData}}}},
      .state = {},
  };
  const pl::StepShape shape{
      .phase = pl::Phase::kPrefill,
      .segments = {{.rows = 64, .outputs = 1}},
  };
  const pl::PlanOptions opts{
      .staged = std::vector<ir::TensorId>{att},
      .written = &kg::WrittenBytes,
      .within = &kg::WithinRoot,
      .shape = &shape,
      .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
        return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
      },
      .activation_alignment = 256,
  };
  pl::Policy policy{};
  pl::Canonicalize(policy);
  const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
  ASSERT_TRUE(plan) << plan.error().detail;

  kn::Addresses addr{};
  addr.activations = 0x10000000ULL;
  addr.activation_bytes = 1ULL << 28U;
  addr.activation_alignment = 256;
  addr.weight = [](const ir::WeightRef&, PartRole) -> std::uint64_t { return 0x60000000ULL; };
  auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
  ASSERT_TRUE(lowered) << lowered.error().detail;

  int cublas_steps = 0;
  int cont_steps = 0;
  const ggml_tensor* mm_node = nullptr;
  for (const auto& s : lowered->plan.steps) {
    if (s.implementation == kg::kMulMatCublas) {
      ++cublas_steps;
      ASSERT_EQ(s.nodes.size(), 1U);
      mm_node = s.nodes[0];
    }
    if (s.implementation == "ggml.cont") ++cont_steps;
  }
  EXPECT_EQ(cublas_steps, 1);
  EXPECT_EQ(cont_steps, 0);
  ASSERT_NE(mm_node, nullptr);
  EXPECT_EQ(mm_node->ne[0], 256);
  EXPECT_EQ(mm_node->ne[1], 64);
  EXPECT_EQ(mm_node->ne[2], 64);
  EXPECT_EQ(mm_node->nb[1], sizeof(float) * 256U * 64U);
  EXPECT_EQ(mm_node->nb[2], sizeof(float) * 256U);
  // Output reshape views the same storage address that strided MulMatCublas writes.
  const ggml_tensor* reshape_out = nullptr;
  for (const ggml_tensor* n : lowered->nodes) {
    if (n->op == GGML_OP_RESHAPE && n->ne[0] == 256LL * 64LL && n->ne[1] == 64) {
      reshape_out = n;
    }
  }
  ASSERT_NE(reshape_out, nullptr);
  EXPECT_NE(mm_node->data, nullptr);
  EXPECT_EQ(mm_node->data, reshape_out->data);
}

namespace {

class MockExl3Mxfp8Call final : public kn::SelectedCall {
 public:
  explicit MockExl3Mxfp8Call(const kn::SelectedSource* owner) : SelectedCall(owner) {}
  std::uint64_t scratch_bytes() const override { return 0; }
  std::uint64_t host_bytes() const override { return 64; }
  std::uint64_t launches() const override { return 1; }
  std::expected<std::unique_ptr<kn::BoundSelectedCall>, kn::KernelFailure> Bind(
      const llmp::execution::Implementation& /*impl*/, kn::SelectedLaunch& /*launch*/,
      kn::SelectedWorkspace /*scratch*/) const override {
    return std::unexpected(kn::KernelFailure{.detail = "mock call does not bind"});
  }
};

class MockExl3Mxfp8Source final : public kn::SelectedSource {
 public:
  struct RecordedInput {
    std::string impl;
    kn::StorageType type = kn::StorageType::kOther;
    std::uint64_t bytes = 0;
  };
  mutable std::vector<RecordedInput> recorded;

  std::vector<llmp::execution::Implementation> Implementations() const override {
    using llmp::execution::Capability;
    using llmp::execution::Implementation;
    using llmp::execution::OperandRule;
    using llmp::format::Encoding;
    using llmp::format::Layout;
    static constexpr std::array kTrellis = {Encoding::kExl3Trellis};
    static constexpr std::array kTiles = {Layout::kExl3Tiles};
    static constexpr std::array kF32 = {Encoding::kF32};
    static constexpr std::array kDense = {Layout::kDense};
    static constexpr std::array<Encoding, 2> kF32OrF16 = {Encoding::kF32, Encoding::kF16};
    static constexpr std::array<OperandRule, 3> kLinearRules = {{
        {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
        {.operand = 1, .encodings = kF32OrF16, .layouts = kDense},
        {.operand = llmp::execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
    }};
    static constexpr std::array<OperandRule, 4> kSib2Rules = {{
        {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
        {.operand = 1, .encodings = kTrellis, .layouts = kTiles},
        {.operand = 2, .encodings = kF32OrF16, .layouts = kDense},
        {.operand = llmp::execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
    }};
    auto accepts_mxfp8 = +[](const llmp::execution::CapabilityQuery& q) {
      if (q.params.size() < sizeof(ir::ProductParams)) return false;
      ir::ProductParams pp{};
      std::memcpy(&pp, q.params.data(), sizeof(pp));
      return pp.arithmetic == ir::ProductArithmetic::kMxfp8F32;
    };
    Implementation lin;
    lin.name = "exl3.device.linear.mxfp8.f32_input";
    lin.operation = ir::Primitive(ir::Op::kMatMul);
    lin.source = "exl3";
    lin.revision = "mock";
    lin.variant = "mock exl3 mxfp8 linear";
    lin.capability = Capability{
        .op = ir::Primitive(ir::Op::kMatMul),
        .operands = kLinearRules,
        .device = {.needs = llmp::execution::kHwFp8 | llmp::execution::kBlockScaledMma},
        .shape = {.min_rows = 128, .k_multiple = 128, .n_multiple = 128},
        .priority = 100,
        .accepts = accepts_mxfp8,
        .product_arithmetic =
            +[](const llmp::execution::CapabilityQuery&) {
              return ir::ProductArithmetic::kMxfp8F32;
            },
    };
    Implementation sib2;
    sib2.name = "exl3.device.sibling2_linear.mxfp8";
    sib2.operation = ir::Fused(ir::FusedKind::kPreparedProducts);
    sib2.source = "exl3";
    sib2.revision = "mock";
    sib2.variant = "mock exl3 mxfp8 sibling2";
    sib2.capability = Capability{
        .op = ir::Fused(ir::FusedKind::kPreparedProducts),
        .operands = kSib2Rules,
        .device = {.needs = llmp::execution::kHwFp8 | llmp::execution::kBlockScaledMma},
        .shape = {.min_rows = 128, .k_multiple = 128, .n_multiple = 128},
        .priority = 110,
        .accepts = accepts_mxfp8,
        .product_arithmetic =
            +[](const llmp::execution::CapabilityQuery&) {
              return ir::ProductArithmetic::kMxfp8F32;
            },
    };
    static constexpr std::array<OperandRule, 3> kLinearF32Rules = {{
        {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
        {.operand = 1, .encodings = kF32, .layouts = kDense},
        {.operand = llmp::execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
    }};
    Implementation fallback;
    fallback.name = "exl3.device.linear.f32_input";
    fallback.operation = ir::Primitive(ir::Op::kMatMul);
    fallback.source = "exl3";
    fallback.revision = "mock";
    fallback.variant = "mock exl3 f16 fallback";
    fallback.capability = Capability{
        .op = ir::Primitive(ir::Op::kMatMul),
        .operands = kLinearF32Rules,
        .priority = 50,
    };
    return {std::move(lin), std::move(sib2), std::move(fallback)};
  }
  std::vector<llmp::execution::TunedShape> Tuning(std::uint32_t /*arch*/) const override {
    return {};
  }
  bool Owns(std::string_view implementation) const override {
    return implementation == "exl3.device.linear.mxfp8.f32_input" ||
           implementation == "exl3.device.sibling2_linear.mxfp8" ||
           implementation == "exl3.device.linear.f32_input";
  }
  std::uint64_t persistent_bytes() const override { return 0; }
  std::expected<std::unique_ptr<kn::SelectedCall>, kn::KernelFailure> Lower(
      const llmp::execution::Implementation& impl, const ir::Node& /*node*/,
      std::span<const kn::SelectedOperand> inputs,
      std::span<const kn::SelectedOperand> /*outputs*/) const override {
    const auto& x = inputs.back();
    const auto xf = x.tensor.facts();
    recorded.push_back(RecordedInput{
        .impl = impl.name,
        .type = xf.type,
        .bytes = xf.bytes,
    });
    return std::make_unique<MockExl3Mxfp8Call>(this);
  }
  std::expected<std::unique_ptr<kn::SelectedLaunch>, kn::KernelFailure> Launch(
      int /*device*/, llmp::providers::DeviceExecution& /*execution*/,
      llmp::providers::StreamId /*stream*/, kn::SelectedWorkspace /*persistent*/) const override {
    return std::unexpected(kn::KernelFailure{.detail = "mock source does not launch"});
  }
};

llmp::format::TensorFormat Exl3WeightFormat(std::uint64_t k, std::uint64_t n) {
  return llmp::format::TensorFormat{
      .encoding = llmp::format::Encoding::kExl3Trellis,
      .params = {.k_bits = 4, .codebook = llmp::format::Codebook::kMul1},
      .layout = llmp::format::Layout::kExl3Tiles,
      .shape = ir::ShapeOf({k, n}),
  };
}

std::vector<std::pair<std::string, llmp::format::PartRole>> Exl3WeightParts(
    const llmp::format::TensorFormat& fmt, std::string_view prefix) {
  std::vector<std::pair<std::string, llmp::format::PartRole>> parts;
  const auto extents = llmp::format::PartsOf(fmt);
  if (extents) {
    for (const auto& extent : extents->parts()) {
      parts.emplace_back(std::format("{}.{}", prefix, static_cast<unsigned>(extent.role)),
                         extent.role);
    }
  }
  return parts;
}

}  // namespace

TEST(GgmlLowerTest, KdaConvDecayChunkNormGateMxfp8Lowering) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  MockExl3Mxfp8Source mock_source;
  auto decls = kg::PlanningImplementations();
  for (auto& impl : mock_source.Implementations()) decls.push_back(std::move(impl));
  const auto registry = llmp::execution::Registry::Create(std::move(decls)).value();

  constexpr std::uint64_t kD = 128;
  constexpr std::uint64_t kH = 4;
  constexpr std::uint64_t kW = kH * kD;
  constexpr std::uint64_t kC = 3 * kW;
  constexpr std::uint64_t kQk = 2 * kW;
  constexpr std::uint64_t kOutN = 256;

  enum class Case { kMxfp8Elided, kSmallRows, kEscapingNg };
  for (const Case tc : {Case::kMxfp8Elided, Case::kSmallRows, Case::kEscapingNg}) {
    mock_source.recorded.clear();
    const std::uint64_t kT = tc == Case::kSmallRows ? 64 : 128;
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kC, kT})));
    const auto conv_w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({4, kC})),
                                 ir::WeightRef{.component = 1, .role = 0});
    const auto alpha = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
    const auto dt_b = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, 1})),
                               ir::WeightRef{.component = 1, .role = 1});
    const auto a_in = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({1, kH, 1})),
                               ir::WeightRef{.component = 1, .role = 2});
    const auto beta_in = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, kH, kT})));
    const auto ng_w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kD})),
                               ir::WeightRef{.component = 1, .role = 3});
    const auto ng_z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kD, kH, kT})));
    const auto wo = b.Weight(Exl3WeightFormat(kW, kOutN), ir::WeightRef{.component = 1, .role = 4});
    const auto state_row = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    const ir::StateRef conv_state_ref{.stage = 0, .tensor = 0, .layer = 0, .segment = 0};
    const ir::StateRef rec_state_ref{.stage = 0, .tensor = 1, .layer = 0, .segment = 0};
    const auto conv_state =
        b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({3 * kC, 1})), conv_state_ref);
    const auto rec_state =
        b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({kD * kD * kH, 1})), rec_state_ref);

    const auto conv =
        b.Fused(ir::FusedKind::kGdnConv, std::array{x, conv_state, conv_w},
                ir::GdnConvParams{
                    .eps = 1e-6F, .scale = 1.0F / 11.313708F, .qk_channels = kQk, .head = kD})[0];
    const auto hist =
        b.Fused(ir::FusedKind::kGdnHistory, std::array{x}, ir::GdnHistoryParams{.taps = 3})[0];
    b.CacheStore(conv_state, hist, state_row);

    const std::uint64_t el = 4;
    const auto nb = std::array<std::uint64_t, 4>{el, kD * el, kC * el, kC * kT * el};
    const auto q = b.View(conv, ir::ShapeOf({kD, kH, kT, 1}), nb, 0);
    const auto k = b.View(conv, ir::ShapeOf({kD, kH, kT, 1}), nb, kW * el);
    const auto v = b.View(conv, ir::ShapeOf({kD, kH, kT, 1}), nb, 2 * kW * el);

    const auto decay = b.Fused(ir::FusedKind::kKdaDecayGate, std::array{alpha, dt_b, a_in},
                               ir::KdaDecayGateParams{.out_scale = -5.0F, .a_scale = -1.0F})[0];
    const auto beta = b.Unary(beta_in, ir::UnaryFn::kSigmoid);
    const auto step_out =
        b.Fused(ir::FusedKind::kGdnStep, std::array{q, k, v, decay, beta, rec_state, state_row},
                ir::GdnStepParams{.write = true})[0];
    const auto ng = b.Fused(ir::FusedKind::kNormGate, std::array{step_out, ng_w, ng_z},
                            ir::NormGateParams{.eps = 1e-5F, .gate = ir::NormGateFn::kSigmoid})[0];
    const auto ng_flat = b.Reshape(ng, ir::ShapeOf({kW, kT}));
    const auto y = b.MatMul(wo, ng_flat);
    b.Output(y);
    if (tc == Case::kEscapingNg) {
      b.Output(ng);
    }

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;

    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures},
                   {.tensor = alpha, .kind = co::InputKind::kFeatures},
                   {.tensor = beta_in, .kind = co::InputKind::kFeatures},
                   {.tensor = ng_z, .kind = co::InputKind::kFeatures},
                   {.tensor = state_row, .kind = co::InputKind::kPositions}},
        .weights = {{.tensor = conv_w,
                     .ref = {.component = 1, .role = 0},
                     .parts = {{"cw", PartRole::kData}}},
                    {.tensor = dt_b,
                     .ref = {.component = 1, .role = 1},
                     .parts = {{"dt", PartRole::kData}}},
                    {.tensor = a_in,
                     .ref = {.component = 1, .role = 2},
                     .parts = {{"ai", PartRole::kData}}},
                    {.tensor = ng_w,
                     .ref = {.component = 1, .role = 3},
                     .parts = {{"nw", PartRole::kData}}},
                    {.tensor = wo,
                     .ref = {.component = 1, .role = 4},
                     .parts = Exl3WeightParts(Exl3WeightFormat(kW, kOutN), "wo")}},
        .state = {{.tensor = conv_state, .ref = conv_state_ref},
                  {.tensor = rec_state, .ref = rec_state_ref}},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = static_cast<std::uint32_t>(kT), .outputs = 1}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{x, alpha, beta_in, ng_z, state_row},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy{};
    policy.numerical_candidates.push_back(pl::NumericalChange::kMxfp8ProductInput);
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole role) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL) +
             (static_cast<std::uint64_t>(role) * 0x100000ULL);
    };
    addr.state = [](const ir::StateRef& ref) -> std::uint64_t {
      return 0x80000000ULL + (static_cast<std::uint64_t>(ref.tensor) * 0x1000000ULL);
    };
    const kg::LowerOptions lower_opts{.selected_source = &mock_source};
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device(), lower_opts);
    ASSERT_TRUE(lowered) << lowered.error().detail;

    const ggml_tensor* ng_tensor = nullptr;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kKdaConvDecayChunkNormGateName) {
        ASSERT_FALSE(s.nodes.empty());
        ng_tensor = s.nodes.back();
      }
    }
    ASSERT_NE(ng_tensor, nullptr);
    ASSERT_EQ(mock_source.recorded.size(), 1U);
    const std::uint64_t expected_mxfp8 = kg::mxfp8::RowsLayout{.k = kW, .rows = kT}.bytes();
    if (tc == Case::kMxfp8Elided) {
      EXPECT_EQ(ng_tensor->type, GGML_TYPE_I8);
      EXPECT_EQ(ggml_nbytes(ng_tensor), expected_mxfp8);
      EXPECT_EQ(mock_source.recorded[0].impl, "exl3.device.linear.mxfp8.f32_input");
      EXPECT_EQ(mock_source.recorded[0].type, kn::StorageType::kI8);
      EXPECT_EQ(mock_source.recorded[0].bytes, expected_mxfp8);
    } else {
      EXPECT_EQ(ng_tensor->type, GGML_TYPE_F32);
      EXPECT_EQ(mock_source.recorded[0].type, kn::StorageType::kF32);
    }
  }
}

TEST(GgmlLowerTest, SinkhornCorridorMxfp8Lowering) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  MockExl3Mxfp8Source mock_source;
  auto decls = kg::PlanningImplementations();
  for (auto& impl : mock_source.Implementations()) decls.push_back(std::move(impl));
  const auto registry = llmp::execution::Registry::Create(std::move(decls)).value();

  constexpr std::uint64_t kW = 512;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr std::uint64_t kN = 256;
  constexpr ir::SinkhornPreParams kParams{
      .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 10};

  enum class Case { kMxfp8OnlyLinear, kMxfp8OnlySibling2, kDualMxfp8, kSmallRows, kEscapingOnly };
  for (const Case tc : {Case::kMxfp8OnlyLinear, Case::kMxfp8OnlySibling2, Case::kDualMxfp8,
                        Case::kSmallRows, Case::kEscapingOnly}) {
    mock_source.recorded.clear();
    const std::uint64_t kRows = tc == Case::kSmallRows ? 64 : 128;
    ir::Builder b;
    const auto x0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, kRows})));
    const auto y0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})),
                             ir::WeightRef{.component = 1, .role = 0});
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})),
                                ir::WeightRef{.component = 1, .role = 1});
    const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})),
                               ir::WeightRef{.component = 1, .role = 2});
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})),
                               ir::WeightRef{.component = 1, .role = 3});
    const auto w0 = b.Weight(Exl3WeightFormat(kW, kN), ir::WeightRef{.component = 1, .role = 4});
    const auto w1 = b.Weight(Exl3WeightFormat(kW, kN), ir::WeightRef{.component = 1, .role = 5});

    // Corridor 0: kSinkhornHcInit
    const auto init_outs =
        b.Fused(ir::FusedKind::kSinkhornHcInit, std::array{x0, fn, scale, base, norm}, kParams);
    const auto normed0 = init_outs[0];
    const auto post0 = init_outs[1];
    const auto comb0 = init_outs[2];
    // Corridor 1: kSinkhornHcPostPre
    const auto post_outs =
        b.Fused(ir::FusedKind::kSinkhornHcPostPre,
                std::array{y0, x0, post0, comb0, fn, scale, base, norm}, kParams);
    const auto h1 = post_outs[0];
    const auto normed1 = post_outs[1];
    b.Output(h1);

    std::vector<co::StepWeight> weights{
        {.tensor = fn, .ref = {.component = 1, .role = 0}, .parts = {{"fn", PartRole::kData}}},
        {.tensor = scale, .ref = {.component = 1, .role = 1}, .parts = {{"sc", PartRole::kData}}},
        {.tensor = base, .ref = {.component = 1, .role = 2}, .parts = {{"ba", PartRole::kData}}},
        {.tensor = norm, .ref = {.component = 1, .role = 3}, .parts = {{"no", PartRole::kData}}},
    };
    const auto add_exl3_weight = [&](ir::TensorId tid, std::uint16_t role, const char* prefix) {
      weights.push_back({.tensor = tid,
                         .ref = {.component = 1, .role = role},
                         .parts = Exl3WeightParts(Exl3WeightFormat(kW, kN), prefix)});
    };

    if (tc == Case::kEscapingOnly) {
      b.Output(normed0);
      b.Output(normed1);
    } else if (tc == Case::kMxfp8OnlySibling2) {
      add_exl3_weight(w0, 4, "w0");
      add_exl3_weight(w1, 5, "w1");
      const auto prod0 = b.Fused(ir::FusedKind::kPreparedProducts, std::array{w0, w1, normed0},
                                 ir::ProductParams{.arithmetic = ir::ProductArithmetic::kMxfp8F32});
      const auto prod1 = b.Fused(ir::FusedKind::kPreparedProducts, std::array{w0, w1, normed1},
                                 ir::ProductParams{.arithmetic = ir::ProductArithmetic::kMxfp8F32});
      b.Output(prod0[0]);
      b.Output(prod0[1]);
      b.Output(prod1[0]);
      b.Output(prod1[1]);
    } else {
      add_exl3_weight(w0, 4, "w0");
      b.Output(b.MatMul(w0, normed0));
      b.Output(b.MatMul(w0, normed1));
      if (tc == Case::kDualMxfp8) {
        b.Output(b.Unary(normed0, ir::UnaryFn::kSilu));
        b.Output(b.Unary(normed1, ir::UnaryFn::kSilu));
      }
    }

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;

    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = x0, .kind = co::InputKind::kFeatures},
                   {.tensor = y0, .kind = co::InputKind::kFeatures}},
        .weights = std::move(weights),
        .state = {},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = static_cast<std::uint32_t>(kRows), .outputs = 1}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{x0, y0},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy{};
    policy.numerical_candidates.push_back(pl::NumericalChange::kMxfp8ProductInput);
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole role) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL) +
             (static_cast<std::uint64_t>(role) * 0x100000ULL);
    };
    const kg::LowerOptions lower_opts{.selected_source = &mock_source};
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device(), lower_opts);
    ASSERT_TRUE(lowered) << lowered.error().detail;

    const ggml_tensor* init_blob = nullptr;
    const ggml_tensor* post_blob = nullptr;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kSinkhornPreCorridorName) {
        ASSERT_EQ(s.nodes.size(), 1U);
        init_blob = s.nodes[0];
      }
      if (s.implementation == kg::kSinkhornPostPreCorridorName) {
        ASSERT_EQ(s.nodes.size(), 1U);
        post_blob = s.nodes[0];
      }
    }
    ASSERT_NE(init_blob, nullptr);
    ASSERT_NE(post_blob, nullptr);

    std::uint32_t expected_mode = 0U;
    if (tc == Case::kMxfp8OnlyLinear || tc == Case::kMxfp8OnlySibling2) {
      expected_mode = 1U;
    } else if (tc == Case::kDualMxfp8) {
      expected_mode = 2U;
    }
    const auto init_layout =
        kg::SinkhornCorridorShape(kW, kHc, kRows, false, false, false, false, expected_mode);
    const auto post_layout =
        kg::SinkhornCorridorShape(kW, kHc, kRows, true, false, false, false, expected_mode);
    ASSERT_TRUE(init_layout.has_value());
    ASSERT_TRUE(post_layout.has_value());

    EXPECT_EQ(kg::SinkhornCorridorParamsOf(init_blob).mxfp8_normed, expected_mode);
    EXPECT_EQ(ggml_nbytes(init_blob), init_layout->output_bytes);
    EXPECT_EQ(kg::SinkhornCorridorParamsOf(post_blob).mxfp8_normed, expected_mode);
    EXPECT_EQ(ggml_nbytes(post_blob), post_layout->output_bytes);

    if (tc != Case::kEscapingOnly) {
      ASSERT_EQ(mock_source.recorded.size(), 2U);
      const std::uint64_t expected_mxfp8 = kg::mxfp8::RowsLayout{.k = kW, .rows = kRows}.bytes();
      for (const auto& rec : mock_source.recorded) {
        if (expected_mode != 0U) {
          EXPECT_EQ(rec.type, kn::StorageType::kI8);
          EXPECT_EQ(rec.bytes, expected_mxfp8);
        } else {
          EXPECT_EQ(rec.type, kn::StorageType::kF32);
        }
      }
    }
  }
}

TEST(GgmlLowerTest, SinkhornCorridorF16AndDualMxfp8Lowering) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  MockExl3Mxfp8Source mock_source;
  auto decls = kg::PlanningImplementations();
  for (auto& impl : mock_source.Implementations()) decls.push_back(std::move(impl));
  const auto registry = llmp::execution::Registry::Create(std::move(decls)).value();

  constexpr std::uint64_t kW = 512;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr std::uint64_t kN = 256;
  constexpr std::uint64_t kRows = 128;

  enum class Case {
    kF16Mxfp8OnlyLinear,
    kF16Mxfp8OnlySibling2,
    kF16DualMxfp8,
    kDualNormedF32Mxfp8Only,
    kDualNormedF32DualMxfp8,
    kDualNormedF16Mxfp8Only,
    kDualNormedF16DualMxfp8,
  };
  for (const Case tc : {Case::kF16Mxfp8OnlyLinear, Case::kF16Mxfp8OnlySibling2, Case::kF16DualMxfp8,
                        Case::kDualNormedF32Mxfp8Only, Case::kDualNormedF32DualMxfp8,
                        Case::kDualNormedF16Mxfp8Only, Case::kDualNormedF16DualMxfp8}) {
    mock_source.recorded.clear();
    const bool is_dual = tc == Case::kDualNormedF32Mxfp8Only ||
                         tc == Case::kDualNormedF32DualMxfp8 ||
                         tc == Case::kDualNormedF16Mxfp8Only || tc == Case::kDualNormedF16DualMxfp8;
    const bool is_f16 = !is_dual;
    const ir::SinkhornPreParams params{
        .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 10, .dual_normed = is_dual};

    ir::Builder b;
    const auto x0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, kRows})));
    const auto y0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})),
                             ir::WeightRef{.component = 1, .role = 0});
    const auto scale = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})),
                                ir::WeightRef{.component = 1, .role = 1});
    const auto base = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})),
                               ir::WeightRef{.component = 1, .role = 2});
    const auto norm = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})),
                               ir::WeightRef{.component = 1, .role = 3});
    const auto w0 = b.Weight(Exl3WeightFormat(kW, kN), ir::WeightRef{.component = 1, .role = 4});
    const auto w1 = b.Weight(Exl3WeightFormat(kW, kN), ir::WeightRef{.component = 1, .role = 5});

    const std::vector<Encoding> init_encs =
        is_dual
            ? std::vector<Encoding>{Encoding::kF32, Encoding::kF32, Encoding::kF32, Encoding::kF16}
            : std::vector<Encoding>{Encoding::kF16, Encoding::kF32, Encoding::kF32};
    const std::vector<Encoding> post_encs =
        is_dual
            ? std::vector<Encoding>{Encoding::kF32, Encoding::kF32, Encoding::kF32, Encoding::kF32,
                                    Encoding::kF16}
            : std::vector<Encoding>{Encoding::kF32, Encoding::kF16, Encoding::kF32, Encoding::kF32};

    const auto init_outs = b.Fused(ir::FusedKind::kSinkhornHcInit,
                                   std::array{x0, fn, scale, base, norm}, params, init_encs);
    const auto normed0 = init_outs[0];
    const auto post0 = init_outs[1];
    const auto comb0 = init_outs[2];
    const auto normed0_f16 = is_dual ? init_outs[3] : ir::TensorId{};

    const auto post_outs =
        b.Fused(ir::FusedKind::kSinkhornHcPostPre,
                std::array{y0, x0, post0, comb0, fn, scale, base, norm}, params, post_encs);
    const auto h1 = post_outs[0];
    const auto normed1 = post_outs[1];
    const auto normed1_f16 = is_dual ? post_outs[4] : ir::TensorId{};
    b.Output(h1);

    std::vector<co::StepWeight> weights{
        {.tensor = fn, .ref = {.component = 1, .role = 0}, .parts = {{"fn", PartRole::kData}}},
        {.tensor = scale, .ref = {.component = 1, .role = 1}, .parts = {{"sc", PartRole::kData}}},
        {.tensor = base, .ref = {.component = 1, .role = 2}, .parts = {{"ba", PartRole::kData}}},
        {.tensor = norm, .ref = {.component = 1, .role = 3}, .parts = {{"no", PartRole::kData}}},
    };
    const auto add_exl3_weight = [&](ir::TensorId tid, std::uint16_t role, const char* prefix) {
      weights.push_back({.tensor = tid,
                         .ref = {.component = 1, .role = role},
                         .parts = Exl3WeightParts(Exl3WeightFormat(kW, kN), prefix)});
    };

    if (tc == Case::kF16Mxfp8OnlySibling2) {
      add_exl3_weight(w0, 4, "w0");
      add_exl3_weight(w1, 5, "w1");
      const auto prod0 = b.Fused(ir::FusedKind::kPreparedProducts, std::array{w0, w1, normed0},
                                 ir::ProductParams{.arithmetic = ir::ProductArithmetic::kMxfp8F32});
      const auto prod1 = b.Fused(ir::FusedKind::kPreparedProducts, std::array{w0, w1, normed1},
                                 ir::ProductParams{.arithmetic = ir::ProductArithmetic::kMxfp8F32});
      b.Output(prod0[0]);
      b.Output(prod0[1]);
      b.Output(prod1[0]);
      b.Output(prod1[1]);
    } else if (tc == Case::kF16Mxfp8OnlyLinear || tc == Case::kF16DualMxfp8) {
      add_exl3_weight(w0, 4, "w0");
      b.Output(b.MatMul(w0, normed0));
      b.Output(b.MatMul(w0, normed1));
      if (tc == Case::kF16DualMxfp8) {
        b.Output(b.Convert(normed0, Encoding::kF32));
        b.Output(b.Convert(normed1, Encoding::kF32));
      }
    } else if (tc == Case::kDualNormedF32Mxfp8Only || tc == Case::kDualNormedF32DualMxfp8) {
      add_exl3_weight(w0, 4, "w0");
      b.Output(b.MatMul(w0, normed0));
      b.Output(b.MatMul(w0, normed1));
      // Non-MXFP8 F16 reader keeps normed_f16 alive.
      b.Output(b.Convert(normed0_f16, Encoding::kF32));
      b.Output(b.Convert(normed1_f16, Encoding::kF32));
      if (tc == Case::kDualNormedF32DualMxfp8) {
        b.Output(b.Unary(normed0, ir::UnaryFn::kSilu));
        b.Output(b.Unary(normed1, ir::UnaryFn::kSilu));
      }
    } else {
      // DualNormedF16Mxfp8Only (mode 3) or DualNormedF16DualMxfp8 (mode 4):
      // F32 normed has a non-MXFP8 reader; EXL3 MXFP8 reads normed_f16.
      add_exl3_weight(w0, 4, "w0");
      b.Output(b.Unary(normed0, ir::UnaryFn::kSilu));
      b.Output(b.Unary(normed1, ir::UnaryFn::kSilu));
      b.Output(b.MatMul(w0, normed0_f16));
      b.Output(b.MatMul(w0, normed1_f16));
      if (tc == Case::kDualNormedF16DualMxfp8) {
        b.Output(b.Convert(normed0_f16, Encoding::kF32));
        b.Output(b.Convert(normed1_f16, Encoding::kF32));
      }
    }

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;

    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = x0, .kind = co::InputKind::kFeatures},
                   {.tensor = y0, .kind = co::InputKind::kFeatures}},
        .weights = std::move(weights),
        .state = {},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = static_cast<std::uint32_t>(kRows), .outputs = 1}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{x0, y0},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy{};
    policy.numerical_candidates.push_back(pl::NumericalChange::kMxfp8ProductInput);
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole role) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL) +
             (static_cast<std::uint64_t>(role) * 0x100000ULL);
    };
    const kg::LowerOptions lower_opts{.selected_source = &mock_source};
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device(), lower_opts);
    ASSERT_TRUE(lowered) << lowered.error().detail;

    const ggml_tensor* init_blob = nullptr;
    const ggml_tensor* post_blob = nullptr;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kSinkhornPreCorridorName) {
        ASSERT_EQ(s.nodes.size(), 1U);
        init_blob = s.nodes[0];
      }
      if (s.implementation == kg::kSinkhornPostPreCorridorName) {
        ASSERT_EQ(s.nodes.size(), 1U);
        post_blob = s.nodes[0];
      }
    }
    ASSERT_NE(init_blob, nullptr);
    ASSERT_NE(post_blob, nullptr);

    std::uint32_t expected_mode = 0U;
    switch (tc) {
      case Case::kF16Mxfp8OnlyLinear:
      case Case::kF16Mxfp8OnlySibling2:
      case Case::kDualNormedF32Mxfp8Only:
        expected_mode = 1U;
        break;
      case Case::kF16DualMxfp8:
      case Case::kDualNormedF32DualMxfp8:
        expected_mode = 2U;
        break;
      case Case::kDualNormedF16Mxfp8Only:
        expected_mode = 3U;
        break;
      case Case::kDualNormedF16DualMxfp8:
        expected_mode = 4U;
        break;
    }
    const auto init_layout =
        kg::SinkhornCorridorShape(kW, kHc, kRows, false, is_f16, is_dual, false, expected_mode);
    const auto post_layout =
        kg::SinkhornCorridorShape(kW, kHc, kRows, true, is_f16, is_dual, false, expected_mode);
    ASSERT_TRUE(init_layout.has_value());
    ASSERT_TRUE(post_layout.has_value());

    EXPECT_EQ(kg::SinkhornCorridorParamsOf(init_blob).mxfp8_normed, expected_mode);
    EXPECT_EQ(ggml_nbytes(init_blob), init_layout->output_bytes);
    EXPECT_EQ(kg::SinkhornCorridorParamsOf(post_blob).mxfp8_normed, expected_mode);
    EXPECT_EQ(ggml_nbytes(post_blob), post_layout->output_bytes);

    ASSERT_EQ(mock_source.recorded.size(), 2U);
    const std::uint64_t expected_mxfp8 = kg::mxfp8::RowsLayout{.k = kW, .rows = kRows}.bytes();
    for (const auto& rec : mock_source.recorded) {
      EXPECT_EQ(rec.type, kn::StorageType::kI8);
      EXPECT_EQ(rec.bytes, expected_mxfp8);
    }
  }
}

TEST(GgmlLowerTest, BatchedF16MulMatRoutesToCublasFromTwoRows) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kK = 128;
  constexpr std::uint64_t kN = 512;
  constexpr std::uint64_t kBatch = 64;

  for (const std::uint64_t m : {1ULL, 2ULL, 4ULL, 6ULL, 8ULL, 9ULL}) {
    SCOPED_TRACE("m=" + std::to_string(m));
    ir::Builder b;
    b.SetOwner(0);
    const ir::WeightRef ref{.component = 1, .role = 0};
    const auto w = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kK, kN, kBatch})), ref);
    const std::array<co::StepWeight, 1> weights = {co::StepWeight{
        .tensor = w,
        .ref = ref,
        .parts = {{"w_vb", PartRole::kData}},
    }};
    const auto x = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({kK, m, kBatch})));
    const auto y = b.MatMul(w, x);
    b.Output(y);
    const auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    const pl::PlanOptions opts{
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .activation_alignment = 256,
    };
    const auto plan = pl::Plan(graph->Clone(), registry, Gb10(), pl::Policy{}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), weights};
    auto dev = Device();
    dev.mul_mat = [](const ggml_tensor*) { return kg::MulMatPath::kVector; };
    const auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, dev);
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->plan.steps.size(), 1U);
    if (m >= 2ULL) {
      EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kMulMatCublas);
    } else {
      EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kMulMatVector);
    }
  }
}

// With F32 activations, the strided-batched F16 product keeps the device's
// MMF selection up to MMF's 16 columns: on GB10, MMF measured as fast as
// cuBLAS plus the activations' F16 conversion, up to 3.9x faster (RE-100).
// A device that does not select MMF, and 17 columns, keep cuBLAS.
TEST(GgmlLowerTest, BatchedF16MulMatWithF32ActivationsKeepsMmfToSixteenRows) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  constexpr std::uint64_t kK = 192;
  constexpr std::uint64_t kN = 512;
  constexpr std::uint64_t kBatch = 64;
  for (const bool mmf : {true, false}) {
    for (const std::uint64_t m : {2ULL, 4ULL, 8ULL, 9ULL, 16ULL, 17ULL}) {
      SCOPED_TRACE("mmf=" + std::to_string(mmf) + " m=" + std::to_string(m));
      ir::Builder b;
      b.SetOwner(0);
      const ir::WeightRef ref{.component = 1, .role = 0};
      const auto w = b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({kK, kN, kBatch})), ref);
      const std::array<co::StepWeight, 1> weights = {co::StepWeight{
          .tensor = w,
          .ref = ref,
          .parts = {{"w_kb", PartRole::kData}},
      }};
      const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kK, m, kBatch})));
      b.Output(b.MatMul(w, x));
      const auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      const pl::PlanOptions opts{
          .written = &kg::WrittenBytes,
          .within = &kg::WithinRoot,
          .activation_alignment = 256,
      };
      const auto plan = pl::Plan(graph->Clone(), registry, Gb10(), pl::Policy{}, opts);
      ASSERT_TRUE(plan) << plan.error().detail;
      const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), weights};
      auto dev = Device();
      dev.mul_mat = [mmf](const ggml_tensor*) {
        return mmf ? kg::MulMatPath::kTensorCore : kg::MulMatPath::kCublas;
      };
      const auto lowered = kg::LowerStep(kn::LowerInput(*plan, io, {}), registry, dev);
      ASSERT_TRUE(lowered) << lowered.error().detail;
      ASSERT_EQ(lowered->plan.steps.size(), 1U);
      EXPECT_EQ(lowered->plan.steps[0].implementation,
                mmf && m <= 16 ? kg::kMulMatTensorCore : kg::kMulMatCublas);
    }
  }
}

// W_vb's product with F32 activations followed by Permute+Cont keeps the
// copy, except past 8 columns at batches of at most 16, where cuBLAS writing
// the copy's layout directly (3a) measured faster than MMF and the copy
// (RE-100).
TEST(GgmlLowerTest, BatchedF16MulMatWithF32ActivationsFoldsItsCopyWhereCublasWins) {
  using llmp::format::Encoding;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();
  struct Case {
    std::uint64_t heads, rows;
    bool folded;
  };
  for (const Case want : {Case{16, 12, true}, Case{16, 16, true}, Case{16, 8, false},
                          Case{64, 12, false}, Case{64, 16, false}, Case{64, 4, false}}) {
    SCOPED_TRACE("heads=" + std::to_string(want.heads) + " rows=" + std::to_string(want.rows));
    ir::Builder b;
    const ir::TensorId w_vb =
        b.Weight(ir::Dense(Encoding::kF16, ir::ShapeOf({512, 128, want.heads, 1})),
                 ir::WeightRef{.component = 1, .role = 0});
    const ir::TensorId att =
        b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({512, want.heads, want.rows, 1})));
    const ir::TensorId v_out = b.MatMul(w_vb, b.Permute(att, {0, 2, 1, 3}));
    const ir::TensorId v_cont = b.Cont(b.Permute(v_out, {0, 2, 1, 3}));
    b.Output(b.Reshape(v_cont, ir::ShapeOf({128ULL * want.heads, want.rows})));
    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;
    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = att, .kind = co::InputKind::kFeatures}},
        .weights = {{.tensor = w_vb,
                     .ref = {.component = 1, .role = 0},
                     .parts = {{"vb", PartRole::kData}}}},
        .state = {},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = static_cast<std::uint32_t>(want.rows), .outputs = 1}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{att},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    pl::Policy policy{};
    pl::Canonicalize(policy);
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy, opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef&, PartRole) -> std::uint64_t { return 0x60000000ULL; };
    auto dev = Device();
    dev.mul_mat = [](const ggml_tensor*) { return kg::MulMatPath::kTensorCore; };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, dev);
    ASSERT_TRUE(lowered) << lowered.error().detail;
    int cublas = 0, mmf = 0, conts = 0;
    std::string names;  // The plan, on a mismatch.
    for (const auto& s : lowered->plan.steps) {
      names.append(s.implementation).append(" ");
      cublas += s.implementation == kg::kMulMatCublas ? 1 : 0;
      mmf += s.implementation == kg::kMulMatTensorCore ? 1 : 0;
      conts += s.implementation == "ggml.cont" ? 1 : 0;
    }
    // Unfolded, the product keeps whatever the planner chose (up to 8 columns
    // its vector kernel) and the copy stays.
    EXPECT_EQ(cublas, want.folded ? 1 : 0) << names;
    if (want.folded) EXPECT_EQ(mmf, 0) << names;
    EXPECT_EQ(conts, want.folded ? 0 : 1) << names;
  }
}

TEST(GgmlLowerTest, SinkhornCorridorNativeMxfp8ElidesQuantize) {
  // The MXFP8 GEMM plans only where this build has sm_121a block-scaled code.
  if (!kg::CompiledFor(kGb10) || !kg::CompiledForBlockScaledMma(kGb10))
    GTEST_SKIP() << "plans for sm_121; this build has no sm_121 code (narrow "
                    "LLMP_CUDA_ARCHITECTURES)";
  using llmp::format::Encoding;
  using llmp::format::Layout;
  using llmp::format::PartRole;
  const auto registry = PlanningRegistry();

  constexpr std::uint64_t kW = 512;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kM = (2 + kHc) * kHc;
  constexpr std::uint64_t kN = 256;
  constexpr std::uint64_t kRows = 128;

  enum class Case { kMxfp8Only, kDualMxfp8 };
  for (const Case tc : {Case::kMxfp8Only, Case::kDualMxfp8}) {
    SCOPED_TRACE(tc == Case::kMxfp8Only ? "mxfp8_only" : "dual_mxfp8");
    const ir::SinkhornPreParams params{
        .streams = 4, .eps = 1e-5F, .hc_eps = 1e-6F, .iterations = 10};

    ir::Builder b;
    const auto x0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kHc, kRows})));
    const auto y0 = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kW, kRows})));
    const auto fn = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW * kHc, kM})),
                             ir::WeightRef{.component = 1, .role = 0});
    const auto alpha = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({3})),
                                ir::WeightRef{.component = 1, .role = 1});
    const auto bias = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kM})),
                               ir::WeightRef{.component = 1, .role = 2});
    const auto norm_w = b.Weight(ir::Dense(Encoding::kF32, ir::ShapeOf({kW})),
                                 ir::WeightRef{.component = 1, .role = 3});
    const auto w_mxfp8 = b.Weight(
        llmp::format::TensorFormat{
            .encoding = Encoding::kMxfp8,
            .layout = Layout::kScaleAtoms,
            .shape = ir::ShapeOf({kW, kN}),
        },
        ir::WeightRef{.component = 2, .role = 0});

    std::vector<co::StepWeight> weights{
        {.tensor = fn, .ref = {.component = 1, .role = 0}, .parts = {{"fn", PartRole::kData}}},
        {.tensor = alpha,
         .ref = {.component = 1, .role = 1},
         .parts = {{"alpha", PartRole::kData}}},
        {.tensor = bias, .ref = {.component = 1, .role = 2}, .parts = {{"bias", PartRole::kData}}},
        {.tensor = norm_w,
         .ref = {.component = 1, .role = 3},
         .parts = {{"norm_w", PartRole::kData}}},
        {.tensor = w_mxfp8,
         .ref = {.component = 2, .role = 0},
         .parts = {{"w_mxfp8.codes", PartRole::kCodes},
                   {"w_mxfp8.scales", PartRole::kBlockScales}}},
    };

    const auto init =
        b.Fused(ir::FusedKind::kSinkhornHcInit, std::array{x0, fn, alpha, bias, norm_w}, params);
    const auto normed0 = init[0];
    const auto post0 = init[1];
    const auto comb0 = init[2];
    const auto post = b.Fused(ir::FusedKind::kSinkhornHcPostPre,
                              std::array{y0, x0, post0, comb0, fn, alpha, bias, norm_w}, params);
    const auto h1 = post[0];
    const auto normed1 = post[1];
    b.Output(h1);

    const auto prep0 = b.Prepare(normed0, Encoding::kMxfp8, Layout::kScaleAtoms);
    const auto prep1 = b.Prepare(normed1, Encoding::kMxfp8, Layout::kScaleAtoms);
    b.Output(b.MatMul(w_mxfp8, prep0));
    b.Output(b.MatMul(w_mxfp8, prep1));
    if (tc == Case::kDualMxfp8) {
      b.Output(b.Unary(normed0, ir::UnaryFn::kSilu));
      b.Output(b.Unary(normed1, ir::UnaryFn::kSilu));
    }

    auto built = std::move(b).Finish();
    ASSERT_TRUE(built) << built.error().detail;

    const co::StepGraph step{
        .graph = std::move(*built),
        .inputs = {{.tensor = x0, .kind = co::InputKind::kFeatures},
                   {.tensor = y0, .kind = co::InputKind::kFeatures}},
        .weights = std::move(weights),
        .state = {},
    };
    const pl::StepShape shape{
        .phase = pl::Phase::kPrefill,
        .segments = {{.rows = static_cast<std::uint32_t>(kRows), .outputs = 1}},
    };
    const pl::PlanOptions opts{
        .staged = std::vector<ir::TensorId>{x0, y0},
        .written = &kg::WrittenBytes,
        .within = &kg::WithinRoot,
        .shape = &shape,
        .root_alignment = [](const ir::Graph& g, ir::TensorId r) -> std::uint64_t {
          return g.node(g.producer(r)).key.op == ir::Op::kWeight ? 256ULL : 0ULL;
        },
        .activation_alignment = 256,
    };
    const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), pl::Policy{}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;

    kn::Addresses addr{};
    addr.activations = 0x10000000ULL;
    addr.activation_bytes = 1ULL << 28U;
    addr.activation_alignment = 256;
    addr.weight = [](const ir::WeightRef& ref, PartRole role) -> std::uint64_t {
      return 0x60000000ULL + (static_cast<std::uint64_t>(ref.component) * 0x10000000ULL) +
             (static_cast<std::uint64_t>(ref.role) * 0x1000000ULL) +
             (static_cast<std::uint64_t>(role) * 0x100000ULL);
    };
    auto lowered = kg::LowerStep({*plan, step, shape, addr}, registry, Device());
    ASSERT_TRUE(lowered) << lowered.error().detail;

    const ggml_tensor* init_blob = nullptr;
    const ggml_tensor* post_blob = nullptr;
    std::size_t mxfp8_gemm_steps = 0;
    std::size_t mxfp8_quantize_nodes = 0;
    for (const auto& s : lowered->plan.steps) {
      if (s.implementation == kg::kSinkhornPreCorridorName) {
        ASSERT_EQ(s.nodes.size(), 1U);
        init_blob = s.nodes[0];
      }
      if (s.implementation == kg::kSinkhornPostPreCorridorName) {
        ASSERT_EQ(s.nodes.size(), 1U);
        post_blob = s.nodes[0];
      }
      if (s.implementation == kg::kMxfp8GemmName) {
        ++mxfp8_gemm_steps;
      }
    }
    for (const ggml_tensor* node : lowered->nodes) {
      if (node->op == GGML_OP_CUSTOM && kg::LlmpOpOf(node) == kg::LlmpOp::kMxfp8Quantize) {
        ++mxfp8_quantize_nodes;
      }
    }
    ASSERT_NE(init_blob, nullptr);
    ASSERT_NE(post_blob, nullptr);

    const std::uint32_t expected_mode = tc == Case::kMxfp8Only ? 1U : 2U;
    EXPECT_EQ(kg::SinkhornCorridorParamsOf(init_blob).mxfp8_normed, expected_mode);
    EXPECT_EQ(kg::SinkhornCorridorParamsOf(post_blob).mxfp8_normed, expected_mode);
    EXPECT_EQ(mxfp8_quantize_nodes, 0U);
    EXPECT_EQ(mxfp8_gemm_steps, 2U);
  }
}

}  // namespace
