// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The GGML lowering (kernels/ggml/lower.h) of Qwen3.8's steps structurally,
// on the CPU: for each import (the ModelOpt one with its experts in the
// CUTLASS layout or in GGML's NVFP4 blocks, and a GGUF quantization's) and
// each shape measured at setup (prefill, decode, its token shape, the widest
// chunk that does not select, a selecting chunk at the context's end,
// state-only prefill, and the boundaries of the fast kernels' row limits),
// plain and with the MTP drafter (each step's streams for the drafter, a
// verify with its saves, the drafter's prefill and draft passes), the step
// planned under the mapping's default policy and lowered launches valid GGML
// nodes under the plan's steps.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "compiler_inventory.h"
#include "components/state_encoding.h"
#include "components/step.h"
#include "engine/component_source.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "families/qwen.h"
#include "format/encoding.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/lower.h"
#include "kernels/common/nvfp4_gemm_band.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/measured_ranks.h"
#include "kernels/ggml/moe_layout.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate_ext.h"
#include "placement_digest.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "planner/step_shape.h"
#include "qwen38_fixture.h"
#include "spec/mapping.h"
#include "spec/mappings/qwen38.h"
#include "state_layouts.h"

namespace {

namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace md = llmp::model;
namespace ex = llmp::execution;
namespace pl = llmp::planner;
namespace co = llmp::components;
namespace ir = llmp::ir;
namespace sp = llmp::spec;
namespace fx = llmp::test_support::qwen38;
namespace fam = llmp::test_support::families;

constexpr std::uint64_t kExtent = 2ULL << 20U;
constexpr std::uint32_t kGb10 = 121;
constexpr std::uint32_t kContext = 8192;
constexpr std::uint32_t kMaxRows = 512;
constexpr std::uint32_t kDraftRows = 2;  // Qwen38Options::draft_rows

ex::Registry PlanningRegistry() {
  std::vector<ex::Implementation> v;
  for (auto d : kg::PlanningImplementations()) {
    v.push_back(std::move(d));
  }
  return std::move(ex::Registry::Create(std::move(v)).value());
}

const pl::DeviceFacts& Gb10() {
  static const pl::DeviceFacts facts{
      .device_class = "sm_121", .arch = kGb10, .features = llmp::execution::FeaturesForArch(kGb10)};
  return facts;
}

// Planning against Gb10() needs this build's sm_121 code: the implementations
// refuse an architecture the build has no SASS for (CompiledFor), the
// block-scaled ones also without its sm_121a units. The GPU-agnostic default
// build has both; a build narrowed by LLMP_CUDA_ARCHITECTURES may not.
bool BuiltForGb10() { return kg::CompiledFor(kGb10) && kg::CompiledForBlockScaledMma(kGb10); }
constexpr std::string_view kNotBuiltForGb10 =
    "plans for sm_121; this build has no sm_121 code (narrow LLMP_CUDA_ARCHITECTURES)";

std::optional<llmp::format::Encoding> EncodingOf(ggml_type type) {
  for (const auto& info : llmp::format::Encodings()) {
    if (info.ggml && info.ggml->type == static_cast<std::uint32_t>(type)) return info.id;
  }
  return std::nullopt;
}

// The GB10's routing as both sides take it (ggml_lower_test's model): MMVQ
// where upstream's ggml_cuda_should_use_mmvq takes a product's columns (an
// expert product's tokens), MMQ otherwise; cuBLAS for float products.
kg::DeviceChoices Device() {
  kg::DeviceChoices d;
  d.mul_mat = [](const ggml_tensor*) -> std::expected<kg::MulMatPath, kg::KernelFailure> {
    return kg::MulMatPath::kCublas;
  };
  d.quant = [](const ggml_tensor* n) -> std::expected<kg::QuantMulMatPath, kg::KernelFailure> {
    const auto e = EncodingOf(n->src[0]->type);
    const auto columns =
        static_cast<std::uint64_t>(n->op == GGML_OP_MUL_MAT_ID ? n->ne[2] : n->src[1]->ne[1]);
    return e && kg::MmvqRouted(*e, kGb10, columns) ? kg::QuantMulMatPath::kVector
                                                   : kg::QuantMulMatPath::kTile;
  };
  return d;
}

// ------------------------------------------------------------ the imports

fam::Qwen38PleHash Hash() {
  std::vector<std::int64_t> offsets;
  std::vector<std::int64_t> vocab;
  for (std::int64_t h = 0; h < 16; ++h) {
    offsets.push_back(h * 20000096);
    vocab.push_back(20000096 - (h * 8));
  }
  return *fam::CheckQwen38PleHash(fam::Qwen38Flash(), std::vector<std::int64_t>{3, 5, 7}, offsets,
                                  vocab, fx::kTableRows);
}

// A fixture's result, or the error it names (and the test aborts).
struct Must {
  explicit Must(int line) : line(line) {}
  int line;
};
template <typename T, typename E>
T operator|(std::expected<T, E> e, Must m) {
  if (!e) {
    std::println(stderr, "the fixture at line {}: {}", m.line, e.error());
    std::abort();
  }
  return std::move(*e);
}

// The CUTLASS layout's arrays packed from each expert group's start, as
// the M3 importer wrote them (each layer's gate-up codes and scales, then
// down's).
void PackCutlassArrays(std::vector<fam::Qwen38Resource>& resources) {
  std::map<std::string, std::uint64_t> at;  // by layer prefix
  for (fam::Qwen38Resource& r : resources) {
    if (!r.expert_array || r.type != "I8") continue;
    const std::string& name = r.roles.front();
    const std::string prefix = name.substr(0, name.find("ffn_"));
    r.group_offset = at[prefix];
    at[prefix] += r.ne[0] * r.ne[1];
  }
}

std::string FormName(fx::Form form) {
  switch (form) {
    case fx::Form::kCutlass:
      return "cutlass";
    case fx::Form::kGgmlExperts:
      return "ggml_experts";
    case fx::Form::kGguf:
      return "gguf";
  }
  return "?";
}

// An import's target and, for the ModelOpt ones, its MTP drafter: the
// specs (the target alone, and with the drafter), the state layouts, the
// policies the mappings give, and the fixture's resources.
struct Import {
  fx::Form form{};
  std::vector<fam::Qwen38Resource> resources;
  std::vector<fam::Qwen38Resource> mtp_resources;
  sp::Source source;
  sp::Source mtp_source;
  std::optional<sp::ModelSpec> spec;                // the target alone
  std::optional<sp::ModelSpec> spec_mtp;            // with the drafter
  std::vector<md::StateLayoutDerived> layouts;      // the target alone's
  std::vector<md::StateLayoutDerived> layouts_mtp;  // by stage
  pl::Policy policy;
  pl::Policy mtp_policy;
  std::uint32_t cells = 8192;
  std::vector<std::uint64_t> stride;  // the CUTLASS slab's, by layer (else none: packed)
  std::uint64_t mtp_stride = 0;
  bool mtp() const { return spec_mtp.has_value(); }
};

const Import& ImportOf(fx::Form form) {
  static std::map<fx::Form, Import> imports;
  if (const auto at = imports.find(form); at != imports.end()) return at->second;
  const auto& p = fam::Qwen38Flash();
  Import im;
  im.form = form;
  const bool gguf = form == fx::Form::kGguf;
  im.resources = fx::Resources(p, form);
  PackCutlassArrays(im.resources);
  im.source = fx::SourceOf("qwen4exp", gguf ? "gguf" : "safetensors", im.resources,
                           gguf ? std::vector<std::string>{} : fx::ModelOptFolds());
  if (!gguf) fx::FixtureNativeTensorNames(im.resources);
  const auto values = fx::TargetValues(p, Hash(), form) | Must(__LINE__);
  im.spec = sp::Synthesize(sp::mappings::Qwen38Mapping(), im.source, values) | Must(__LINE__);
  const sp::Envelope envelope{.context = kContext, .slots = 1};
  im.policy = pl::ParsePolicy(sp::DefaultPolicy(sp::mappings::Qwen38Mapping(), values, envelope,
                                                {.architecture = im.source.architecture,
                                                 .container = im.source.container}) |
                              Must(__LINE__)) |
              Must(__LINE__);
  // Descriptor-only operand controls propose the selected numerical recipe
  // explicitly. They carry no production source receipt or same-quality grant.
  im.policy.numerical_candidates =
      gguf ? std::vector{pl::NumericalChange::kQ8VectorReduction}
           : std::vector{pl::NumericalChange::kBf16HyperConnectionIntermediates,
                         pl::NumericalChange::kBf16ProductInputAndResult,
                         pl::NumericalChange::kMxfp8ProductInput,
                         pl::NumericalChange::kNvfp4ExpertIntermediates};
  pl::Canonicalize(im.policy);
  im.layouts.push_back(co::StageLayoutUniform(*im.spec, 0, kContext, kMaxRows, kExtent) |
                       Must(__LINE__));
  if (form == fx::Form::kCutlass) {
    const kg::moe::ExpertLayout layout{.ffn = p.expert_ffn, .width = p.width};
    im.stride.assign(p.layers, (layout.bytes() + 4095) / 4096 * 4096);
  }
  if (!gguf) {
    im.mtp_resources = fx::MtpResources(p);
    PackCutlassArrays(im.mtp_resources);
    im.mtp_source =
        fx::SourceOf("qwen3_8_flash_next", "safetensors", im.mtp_resources, fx::ModelOptFolds());
    fx::FixtureNativeTensorNames(im.mtp_resources);
    const auto mtp_values = fam::Qwen38MtpValues(p, 0) | Must(__LINE__);
    im.spec_mtp = sp::ComposeDrafter(*im.spec, sp::mappings::Qwen38Mapping(),
                                     sp::mappings::Qwen38MtpMapping(), im.mtp_source, mtp_values) |
                  Must(__LINE__);
    im.mtp_policy =
        pl::ParsePolicy(sp::DefaultPolicy(sp::mappings::Qwen38MtpMapping(), mtp_values, envelope,
                                          {.architecture = im.mtp_source.architecture,
                                           .container = im.mtp_source.container}) |
                        Must(__LINE__)) |
        Must(__LINE__);
    im.mtp_policy.numerical_candidates = im.policy.numerical_candidates;
    pl::Canonicalize(im.mtp_policy);
    for (std::uint16_t s = 0; s < 2; ++s) {
      im.layouts_mtp.push_back(
          co::StageLayoutUniform(*im.spec_mtp, s, kContext, kMaxRows, kExtent) | Must(__LINE__));
    }
    const kg::moe::ExpertLayout layout{.ffn = p.expert_ffn, .width = p.width};
    im.mtp_stride = (layout.bytes() + 4095) / 4096 * 4096;
  }
  return imports.emplace(form, std::move(im)).first->second;
}

// ------------------------------------------------------------ the shapes

enum class Kind : std::uint8_t {
  kHead,
  kToken,
  kStateOnly,
  kStreams,
  kVerify,
  kPrefillPass,
  kDraft
};

struct Case {
  Kind kind = Kind::kHead;
  std::uint32_t past = 0;
  std::uint32_t rows = 0;
  std::string Name() const {
    constexpr std::array kNames{"head",   "token",        "state-only", "streams",
                                "verify", "prefill pass", "draft"};
    return std::format("{} {}@{}", kNames.at(static_cast<std::size_t>(kind)), rows, past);
  }
  bool drafter() const { return kind == Kind::kPrefillPass || kind == Kind::kDraft; }
};

// The runner's measured chunks, and the rows where a fast
// kernel's limit falls (the MXFP8 vector product's 8 columns, the float
// products' 16 rows and the recurrence's lanes, the convolution's
// 32-token windows).
std::vector<Case> Cases(const Import& im) {
  const auto& p = fam::Qwen38Flash();
  const std::uint32_t unselected =
      std::min<std::uint32_t>(kContext, (p.indexer_budget + p.indexer_ratio - 1) / 256U * 256U);
  const std::uint32_t unselected_rows = std::min(kMaxRows, unselected);
  std::vector<Case> out;
  const std::vector<std::pair<std::uint32_t, std::uint32_t>> chunks = {
      {0, kMaxRows},
      {kContext - kMaxRows, kMaxRows},
      {unselected - unselected_rows, unselected_rows},
      {kContext - 1, 1},
      {0, 1},
      {40, 8},
      {40, 9},
      {40, 16},
      {40, 17},
      {3, 33},
      {100, 40}};
  for (const auto& [past, rows] : chunks) {
    out.push_back({.kind = Kind::kHead, .past = past, .rows = rows});
    out.push_back({.kind = Kind::kStateOnly, .past = past, .rows = rows});
    if (rows == 1) out.push_back({.kind = Kind::kToken, .past = past, .rows = rows});
  }
  if (!im.mtp()) return out;
  const std::uint32_t verify = kDraftRows + 1;
  for (const auto& [past, rows] : {std::pair{0U, kMaxRows},
                                   {kContext - kMaxRows, kMaxRows},
                                   {unselected - unselected_rows, unselected_rows},
                                   {40U, 17U}}) {
    out.push_back({.kind = Kind::kStreams, .past = past, .rows = rows});
  }
  for (const std::uint32_t past : {0U, kContext - verify, 40U}) {
    out.push_back({.kind = Kind::kVerify, .past = past, .rows = verify});
  }
  out.push_back({.kind = Kind::kPrefillPass, .past = kContext - kMaxRows - 1, .rows = kMaxRows});
  out.push_back(
      {.kind = Kind::kPrefillPass, .past = unselected - unselected_rows, .rows = unselected_rows});
  out.push_back({.kind = Kind::kDraft, .past = kContext - verify - kDraftRows, .rows = verify});
  out.push_back({.kind = Kind::kDraft, .past = 40, .rows = verify});
  out.push_back({.kind = Kind::kDraft, .past = 40, .rows = 1});
  return out;
}

// ------------------------------------------------------------ the lowering

struct Lowered {
  std::optional<co::StepGraph> step;
  std::optional<pl::StepPlan> plan;
  std::optional<kg::LoweredStep> lowered;
  std::map<const ggml_tensor*, std::string> leaves;
  std::vector<std::string> applied;  // the patterns the plan applied
  std::string refusal;
};

// The step's leaves by what they bind, as the builder's are named.
std::map<const ggml_tensor*, std::string> LeafNames(
    const Import& im, const co::StepGraph& step, const kg::LoweredStep& lowered,
    std::span<const md::StateLayoutDerived> layouts) {
  std::map<std::string, std::uint32_t> target_index;
  for (std::uint32_t i = 0; i < im.resources.size(); ++i) {
    target_index[im.resources[i].roles.front()] = i;
  }
  std::map<std::string, std::uint32_t> mtp_index;
  for (std::uint32_t i = 0; i < im.mtp_resources.size(); ++i) {
    mtp_index[im.mtp_resources[i].roles.front()] = i;
  }
  std::map<std::uint32_t, std::string> by_primitive;
  for (const co::StepInput& in : step.inputs) {
    std::string name = "?";
    switch (in.kind) {
      case co::InputKind::kTokens:
        name = "tokens";
        break;
      case co::InputKind::kPositions:
        name = "positions";
        break;
      case co::InputKind::kOutputRows:
        name = "out_ids";
        break;
      case co::InputKind::kStoreCells:
        name = in.cells.fixed                                        ? "state_row"
               : !in.cells.per_row                                   ? "cells"
               : step.graph.name(in.tensor).starts_with("save_rows") ? "row_ids"
                                                                     : "stream_rows";
        break;
      case co::InputKind::kSideRows:
        name = "ple_rows";
        break;
      case co::InputKind::kFeatures:
        name = "features";
        break;
      case co::InputKind::kCellPositions:
        name = "cell_positions";
        break;
      case co::InputKind::kBlockPositions:
        name = "block_positions";
        break;
      default:
        break;
    }
    by_primitive[in.tensor.v] = name;
  }
  for (const co::StepState& st : step.state) {
    if (st.tap) {
      by_primitive[st.tensor.v] = "streams";
      continue;
    }
    const auto& item = layouts[st.borrowed ? st.source : st.ref.stage].items.at(st.item);
    by_primitive[st.tensor.v] = std::format("{}.{}", item.contract.name, st.ref.layer);
  }
  std::map<std::uint32_t, const co::StepWeight*> weights;
  for (const co::StepWeight& w : step.weights) weights[w.tensor.v] = &w;
  std::map<const ggml_tensor*, std::string> out;
  for (const kg::LoweredLeaf& leaf : lowered.leaves) {
    if (const auto at = weights.find(leaf.primitive.v); at != weights.end()) {
      const co::StepWeight& w = *at->second;
      std::string part = w.parts.front().first;
      if (leaf.part) {
        for (const auto& [name, role] : w.parts) {
          if (role == *leaf.part) part = name;
        }
      }
      const bool target = w.ref.stage == 0;
      const auto& index = target ? target_index : mtp_index;
      const auto found = index.find(part);
      out[leaf.tensor] = found == index.end()
                             ? "w.?" + part
                             : std::format("{}.{}", target ? "w" : "m", found->second);
      continue;
    }
    const auto at = by_primitive.find(leaf.primitive.v);
    out[leaf.tensor] = at == by_primitive.end() ? "?" : at->second;
  }
  for (const kg::SavedLeaf& s : lowered.saves) {
    out[s.tensor] = std::format("save.{}.{}", s.what, s.layer);
  }
  return out;
}

pl::StepShape StepShapeOf(const Import& im, const Case& c) {
  const bool drafter = c.drafter();
  const bool head = c.kind == Kind::kDraft || c.kind == Kind::kHead || c.kind == Kind::kToken ||
                    c.kind == Kind::kStreams || c.kind == Kind::kVerify;
  const std::uint32_t cells = im.cells;
  const std::uint32_t read = std::min<std::uint32_t>((c.past + c.rows + 255) / 256 * 256, cells);
  const std::uint32_t outputs = !head ? 0 : c.kind == Kind::kVerify ? c.rows : 1;
  pl::Phase phase = c.rows == 1 ? pl::Phase::kDecode : pl::Phase::kPrefill;
  if (c.kind == Kind::kVerify) phase = pl::Phase::kVerify;
  if (drafter) phase = pl::Phase::kDraft;
  return {.stage = static_cast<std::uint16_t>(drafter ? 1 : 0),
          .phase = phase,
          .segments = {{.slot = 0,
                        .rows = c.rows,
                        .past = c.past,
                        .read_cells = read,
                        .outputs = outputs,
                        .want_head = head,
                        .greedy = c.kind == Kind::kToken || c.kind == Kind::kDraft ||
                                  c.kind == Kind::kVerify}}};
}

Lowered Lower(const Import& im, const Case& c, const ex::Registry& registry,
              const pl::Policy* policy_override = nullptr,
              const pl::StepShape* shape_override = nullptr,
              const std::function<void(co::StepGraph&)>& mutate = {},
              const std::function<void(co::StepGraph&)>& before_plan = {},
              const kn::Addresses* addresses_override = nullptr) {
  Lowered out;
  const bool with_mtp = c.kind == Kind::kStreams || c.kind == Kind::kVerify || c.drafter();
  const sp::ModelSpec& spec = with_mtp ? *im.spec_mtp : *im.spec;
  const auto& layouts = with_mtp ? im.layouts_mtp : im.layouts;
  std::vector<const md::StateLayoutDerived*> stages;
  for (const auto& l : layouts) stages.push_back(&l);
  std::vector<std::span<const co::BoundTensor>> tables{im.source.tensors};
  if (with_mtp) tables.emplace_back(im.mtp_source.tensors);
  const pl::StepShape shape = shape_override != nullptr ? *shape_override : StepShapeOf(im, c);
  const pl::Policy& policy = policy_override != nullptr ? *policy_override
                             : shape.stage == 0         ? im.policy
                                                        : im.mtp_policy;
  const sp::Stage& s = spec.stages.at(shape.stage);
  auto step = co::BuildStep(spec, shape.stage, shape,
                            {.tensors = tables.at(s.artifact),
                             .state = &layouts.at(shape.stage),
                             .stages = stages,
                             .artifacts = tables},
                            {.narrow = !pl::Disabled(policy, "narrow_final")});
  EXPECT_TRUE(step.has_value()) << step.error();
  if (!step) return out;
  if (before_plan) before_plan(*step);
  std::vector<ir::TensorId> staged;
  for (const co::StepInput& in : step->inputs) {
    if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
  }
  auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), policy,
                       {.capturable = true,
                        .staged = staged,
                        .written = &kg::WrittenBytes,
                        .within = &kg::WithinRoot,
                        .shape = &shape});
  EXPECT_TRUE(plan.has_value()) << (plan ? "" : plan.error().detail);
  if (!plan) return out;
  for (const pl::Applied& a : plan->applied) out.applied.emplace_back(a.pattern);
  // A diagnosis: the planned graph's nodes from LLMP_DUMP_PLAN's first to
  // its last ("first:last").
  if (const char* dump = std::getenv("LLMP_DUMP_PLAN"); dump != nullptr) {
    const std::string range(dump);
    const auto colon = range.find(':');
    const std::size_t first = std::stoul(range.substr(0, colon));
    const std::size_t last =
        colon == std::string::npos ? first + 100 : std::stoul(range.substr(colon + 1));
    const ir::Graph& g = plan->graph;
    for (std::size_t i = first; i < std::min(last, g.nodes().size()); ++i) {
      const ir::Node& n = g.nodes()[i];
      std::string text = std::format("{:5} {:24}", i, ir::OpKeyName(n.key));
      for (const ir::TensorId o : n.outputs()) {
        const ir::TensorDesc& t = g.tensor(o);
        text += std::format(" t{}:{}[{},{},{},{}]", o.v, llmp::format::Info(t.format.encoding).name,
                            t.ne(0), t.ne(1), t.ne(2), t.ne(3));
      }
      text += " <-";
      for (const ir::TensorId from : n.sources()) {
        text += from.valid() ? std::format(" t{}", from.v) : std::string(" -");
      }
      text += std::format("  {}", n.nout > 0 ? g.name(n.out[0]) : "");
      std::println("{}", text);
    }
    std::println("applied:");
    for (const pl::Applied& a : plan->applied) {
      std::string made;
      for (const ir::NodeId m : a.made) made += std::format(" {}", m.v);
      std::println("  {}:{}", a.pattern, made);
    }
  }
  std::map<ir::WeightRef, std::uint64_t> strides;
  for (const co::StepWeight& w : step->weights) {
    if (!w.ref.expert_array) continue;
    if (w.ref.stage == 0) {
      if (w.ref.layer < im.stride.size()) strides[w.ref] = im.stride[w.ref.layer];
    } else {
      strides[w.ref] = im.mtp_stride;
    }
  }
  if (mutate) mutate(*step);
  out.step.emplace(std::move(*step));
  out.plan.emplace(std::move(*plan));
  const kn::Addresses addresses =
      addresses_override != nullptr ? *addresses_override : kn::Addresses{};
  const kn::LowerInput input{*out.plan, *out.step, shape, addresses, kContext};
  auto lowered =
      kg::LowerStep(input, registry, Device(),
                    {.device_masks = true,
                     .frozen_host_masks = true,
                     .expert_stride = [&strides](const ir::WeightRef& ref) -> std::uint64_t {
                       const auto at = strides.find(ref);
                       return at == strides.end() ? 0 : at->second;
                     }});
  if (!mutate && !before_plan)
    EXPECT_TRUE(lowered.has_value()) << (lowered ? "" : lowered.error().detail);
  if (!lowered) {
    out.refusal = lowered.error().detail;
    return out;
  }
  out.leaves = LeafNames(im, *out.step, *lowered, layouts);
  out.lowered.emplace(std::move(*lowered));
  return out;
}

// The lowering appends its save stores after every planned node. The
// staged row indices must still be intact then: no computed allocation
// may reuse their bytes, even when the IR has no ordinary reader of them.
void ExpectSaveRowsLive(const Lowered& l) {
  for (const co::CommitSave& save : l.step->saves) {
    const auto slot = std::ranges::find(l.lowered->inputs, save.rows, &kn::InputSlot::tensor);
    ASSERT_NE(slot, l.lowered->inputs.end());
    const std::uint64_t start = slot->device_address;
    const std::uint64_t end = start + slot->bytes;
    for (const ggml_tensor* n : l.lowered->nodes) {
      if (n->view_src != nullptr || n->op == GGML_OP_NONE) continue;
      const auto at = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(n->data));
      EXPECT_TRUE(at >= end || at + ggml_nbytes(n) <= start)
          << "save rows overlap " << ggml_op_desc(n) << " for " << save.what;
    }
  }
}

// ------------------------------------------------------------ the tests

class GgmlLowerQwen38 : public testing::TestWithParam<fx::Form> {};

// Every case's logical and physical activation layouts, updated for Pre-M4 B6
// BF16 sibling-product fusion and retiled BF16 MMA lowering (PlacementDigest).
std::string_view FrozenPlacements(fx::Form form) {
  switch (form) {
    case fx::Form::kCutlass:
      return "659df744a960c0344d02fe13c31c8fd0ab581c6efa65440f8422483f2beb8775";
    case fx::Form::kGgmlExperts:
      return "3141c5d15598e992a3015b46535ac380981de17578bcddbd55bd38849389755e";
    case fx::Form::kGguf:
      return "e2f0dd41617f23d4ec64d36dc6c46a31273a9ace9f3aac4c0508685b268f6286";
  }
  return "";
}

TEST_P(GgmlLowerQwen38, SetupShapesLowerToTheFastFormsGraphs) {
  // The GGUF form plans without sm_121a block-scaled code; the fast forms need it.
  if (!kg::CompiledFor(kGb10) || (GetParam() != fx::Form::kGguf && !BuiltForGb10()))
    GTEST_SKIP() << kNotBuiltForGb10;
  const Import& im = ImportOf(GetParam());
  const ex::Registry registry = PlanningRegistry();
  std::size_t shapes = 0, launches = 0;
  std::set<std::string> applied;
  llmp::test_support::PlacementDigest placements;
  for (const Case& c : Cases(im)) {
    SCOPED_TRACE(std::format("{} {}", FormName(im.form), c.Name()));
    const Lowered w = Lower(im, c, registry);
    ASSERT_TRUE(w.lowered.has_value());
    placements.Add(c.Name(), *w.plan, *w.lowered);
    ExpectSaveRowsLive(w);
    applied.insert(w.applied.begin(), w.applied.end());
    ASSERT_FALSE(w.lowered->nodes.empty());
    const bool expect_outputs = c.kind != Kind::kStateOnly && c.kind != Kind::kPrefillPass;
    EXPECT_EQ(!w.lowered->outputs.empty(), expect_outputs);
    EXPECT_GT(w.lowered->plan.steps.size(), 0U);
    launches += w.lowered->plan.steps.size();
    ++shapes;
  }
  std::string patterns;
  for (const std::string& p : applied) patterns += " " + p;
  std::println("{}: {} lowered steps, {} launches; patterns:{}", FormName(im.form), shapes,
               launches, patterns);
  EXPECT_GT(shapes, 0U);
  EXPECT_EQ(placements.Hex(), FrozenPlacements(im.form));
}

INSTANTIATE_TEST_SUITE_P(Qwen38, GgmlLowerQwen38,
                         testing::Values(fx::Form::kCutlass, fx::Form::kGgmlExperts,
                                         fx::Form::kGguf),
                         [](const testing::TestParamInfo<fx::Form>& info) {
                           return FormName(info.param);
                         });

// QSA's custom kernels infer positions, pooling cells and selection masks.
// The lowering must prove their typed staging contract; diagnostic leaf names
// alone cannot make arbitrary caller-supplied values satisfy that contract.
TEST(GgmlLowerQwen38Test, QsaProofOnlyMasksDoNotReceivePhysicalBacking) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const Import& im = ImportOf(fx::Form::kCutlass);
  const auto registry = PlanningRegistry();
  const auto lowered = Lower(im, {.kind = Kind::kHead, .past = 7000, .rows = 3}, registry);
  ASSERT_TRUE(lowered.lowered) << lowered.refusal;
  EXPECT_EQ(lowered.lowered->logical_extent, lowered.plan->placement.extent);
  EXPECT_GT(lowered.lowered->unmaterialized_roots, 0U);
  EXPECT_GT(lowered.lowered->unmaterialized_logical_bytes, 0U);
  // Omitted logical sizes overlap in time and space; they are not subtracted
  // from a peak. The program funds its independently placed physical extent.
  EXPECT_GT(lowered.lowered->extent, 0U);
}

TEST(GgmlLowerQwen38Test, QsaRefusesInputsWithoutItsStagingContract) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const Import& im = ImportOf(fx::Form::kCutlass);
  const ex::Registry registry = PlanningRegistry();
  const Case c{.kind = Kind::kHead, .past = 7000, .rows = 3};
  for (std::uint32_t mutation = 0; mutation < 18; ++mutation) {
    SCOPED_TRACE(mutation);
    bool changed = false;
    const auto mutate = [&](co::StepGraph& step) {
      auto at = step.inputs.end();
      if (mutation >= 16) {
        at = std::ranges::find_if(step.inputs, [](const co::StepInput& in) {
          return in.kind == co::InputKind::kPositions && in.sections == 1;
        });
      } else if (mutation < 3) {
        at = std::ranges::find_if(step.inputs, [](const co::StepInput& in) {
          return in.kind == co::InputKind::kPositions && in.sections == 4;
        });
      } else if (mutation < 6) {
        at = std::ranges::find(step.inputs, co::InputKind::kBlockPositions, &co::StepInput::kind);
      } else if (mutation < 10) {
        at = std::ranges::find_if(step.inputs, [](const co::StepInput& in) {
          return in.kind == co::InputKind::kStoreCells && in.cells.block != 0;
        });
      } else {
        // Seen-block bias, per-cell causal scores, and the attention's exact
        // causal mask all obtain their positions from typed cell inputs.
        for (const ir::Node& n : step.graph.nodes()) {
          if (n.key != ir::Primitive(ir::Op::kMaskBuild)) continue;
          const bool exact = n.Params<ir::MaskParams>().exact_rows;
          const bool wanted = mutation < 12 ? !exact : mutation >= 14 ? exact : !exact;
          if (!wanted) continue;
          auto candidate = std::ranges::find(step.inputs, n.src[1], &co::StepInput::tensor);
          if (candidate == step.inputs.end()) continue;
          const bool block = candidate->cells.block != 0;
          if (block != (mutation < 12)) continue;
          at = candidate;
          break;
        }
      }
      ASSERT_NE(at, step.inputs.end());
      const std::string name(step.graph.name(at->tensor));
      switch (mutation) {
        case 0:
          at->sections = 1;
          break;
        case 1:
          at->kind = co::InputKind::kFeatures;
          break;
        case 2:
          at->segment = 0;
          break;
        case 3:
          ++at->cells.block;
          break;
        case 4:
          at->segment = ir::kJoinedSegment;
          break;
        case 5:
          at->sections = 1;
          break;
        case 6:
          ++at->cells.block;
          break;
        case 7:
          at->cells.ring = true;
          break;
        case 8:
          at->segment = ir::kJoinedSegment;
          break;
        case 9:
          --at->cells.capacity;
          break;
        case 10:
          ++at->cells.block;
          break;
        case 11:
          at->kind = co::InputKind::kFeatures;
          break;
        case 12:
          at->cells.frozen = true;
          break;
        case 13:
          at->cells.ring = true;
          break;
        case 14:
          --at->cells.capacity;
          break;
        case 15:
          at->segment = ir::kJoinedSegment;
          break;
        case 16:
          // Two declarations cannot supply conflicting staging contracts for
          // one leaf, even when the duplicated declaration is identical.
          EXPECT_EQ(step.graph.name(at->tensor), name);
          step.inputs.push_back(*at);
          changed = true;
          return;
        case 17:
          // A slot declares a leaf, rather than a derived owner-position view.
          for (const ir::Node& n : step.graph.nodes()) {
            if (n.key == ir::Primitive(ir::Op::kView) && n.src[0] == at->tensor) {
              at->tensor = n.out[0];
              changed = true;
              return;
            }
          }
          FAIL() << "the fixture has no owner-position view";
      }
      EXPECT_EQ(step.graph.name(at->tensor), name);
      changed = true;
    };
    const Lowered out = Lower(im, c, registry, nullptr, nullptr, mutate);
    ASSERT_TRUE(changed);
    ASSERT_TRUE(out.plan.has_value());
    EXPECT_FALSE(out.lowered.has_value());
    EXPECT_FALSE(out.refusal.empty());
  }
}

// A small context does not select QSA attention: its exact causal mask
// remains a primitive and must prove its own position substitution.
TEST(GgmlLowerQwen38Test, UnselectedExactMasksProveTheirPositionSource) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const Import& im = ImportOf(fx::Form::kCutlass);
  const ex::Registry registry = PlanningRegistry();
  const Case c{.kind = Kind::kHead, .past = 100, .rows = 3};
  for (std::uint32_t mutation = 0; mutation < 9; ++mutation) {
    SCOPED_TRACE(mutation);
    bool changed = false;
    const auto mutate = [&](co::StepGraph& step) {
      auto at = step.inputs.end();
      if (mutation < 3) {
        at = std::ranges::find_if(step.inputs, [](const co::StepInput& in) {
          return in.kind == co::InputKind::kPositions && in.sections == 1;
        });
      } else {
        for (const ir::Node& n : step.graph.nodes()) {
          if (n.key == ir::Primitive(ir::Op::kMaskBuild) && n.Params<ir::MaskParams>().exact_rows) {
            at = std::ranges::find(step.inputs, n.src[1], &co::StepInput::tensor);
            break;
          }
        }
      }
      ASSERT_NE(at, step.inputs.end());
      if (mutation == 0) at->kind = co::InputKind::kFeatures;
      if (mutation == 1) at->sections = 2;
      if (mutation == 2) at->segment = 0;
      if (mutation == 3) at->cells.block = 2;
      if (mutation == 4) at->cells.ring = true;
      if (mutation == 5) ++at->read;
      if (mutation == 6) at->cells.capacity = at->read - 1;
      if (mutation == 7) at->segment = ir::kJoinedSegment;
      if (mutation == 8) at->cells.capacity += std::uint64_t{1} << 32;
      changed = true;
    };
    const Lowered out = Lower(im, c, registry, nullptr, nullptr, mutate);
    ASSERT_TRUE(changed);
    ASSERT_TRUE(out.plan.has_value());
    EXPECT_FALSE(out.lowered.has_value());
    EXPECT_NE(out.refusal.find("exact device mask"), std::string::npos) << out.refusal;
  }

  ir::TensorId extra{};
  bool write_mask = false;
  bool oversized_window = false;
  const auto add_unrelated = [&](co::StepGraph& step) {
    // Clone through the public builder without changing existing tensor
    // identities, then append either unrelated positions or a mask write.
    ir::Builder b;
    for (const ir::Node& n : step.graph.nodes()) {
      b.SetComponent(n.component);
      if (n.batch == ir::Batch::kPerOwner)
        b.SetOwner(step.graph.tensor(n.out[0]).segment);
      else
        b.SetJoined();
      std::array<ir::TensorDesc, ir::kMaxOutputs> requested{};
      for (std::size_t i = 0; i < n.nout; ++i) requested[i] = step.graph.tensor(n.out[i]);
      ir::ParamBytes params = n.params;
      if (oversized_window && n.key == ir::Primitive(ir::Op::kMaskBuild) &&
          n.Params<ir::MaskParams>().exact_rows) {
        auto mp = n.Params<ir::MaskParams>();
        mp.kind = ir::MaskKind::kWindow;
        mp.window = std::uint32_t{1} << 31;
        params = ir::ToBytes(mp);
      }
      const auto made = b.Emit(n.key, params, n.sources(), std::span(requested).first(n.nout),
                               step.graph.name(n.out[0]));
      for (std::size_t i = 0; i < n.nout; ++i) ASSERT_EQ(made[i], n.out[i]);
    }
    for (const ir::TensorId t : step.graph.outputs()) b.Output(t);
    for (const ir::TensorId t : step.graph.keep()) b.Keep(t);
    if (write_mask) {
      for (const ir::Node& n : step.graph.nodes()) {
        if (n.key != ir::Primitive(ir::Op::kMaskBuild) || !n.Params<ir::MaskParams>().exact_rows)
          continue;
        b.SetOwner(0);
        const ir::TensorId rows =
            b.Input(ir::Dense(llmp::format::Encoding::kI64, ir::ShapeOf({1})), "mask_write_row");
        step.inputs.push_back({.tensor = rows,
                               .kind = co::InputKind::kStoreCells,
                               .segment = 0,
                               .cells = {.fixed = true}});
        const ir::TensorId zeros =
            b.Fill(ir::ShapeOf({b.tensor(n.out[0]).ne(0), 1}), 0.0F, llmp::format::Encoding::kF16);
        b.Output(b.CacheStore(n.out[0], zeros, rows));
        break;
      }
    } else if (!oversized_window) {
      b.SetJoined();
      extra = b.Input(ir::Dense(llmp::format::Encoding::kI32, ir::ShapeOf({c.rows})),
                      "unrelated_positions");
      step.inputs.push_back({.tensor = extra, .kind = co::InputKind::kPositions, .sections = 2});
    }
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;
    step.graph = std::move(*graph);
  };
  const Lowered fallback = Lower(im, c, registry, nullptr, nullptr, {}, add_unrelated);
  ASSERT_TRUE(fallback.lowered.has_value()) << fallback.refusal;
  EXPECT_TRUE(std::ranges::any_of(fallback.lowered->inputs, [](const kn::InputSlot& in) {
    return in.kind == kn::InputKind::kPositions && in.sections == 1;
  }));
  EXPECT_FALSE(std::ranges::any_of(fallback.lowered->inputs,
                                   [&](const kn::InputSlot& in) { return in.tensor == extra; }));
  write_mask = true;
  const Lowered overwritten = Lower(im, c, registry, nullptr, nullptr, {}, add_unrelated);
  ASSERT_TRUE(overwritten.plan.has_value());
  EXPECT_FALSE(overwritten.lowered.has_value());
  EXPECT_NE(overwritten.refusal.find("exact device mask"), std::string::npos)
      << overwritten.refusal;
  write_mask = false;
  oversized_window = true;
  const Lowered window = Lower(im, c, registry, nullptr, nullptr, {}, add_unrelated);
  ASSERT_TRUE(window.plan.has_value());
  EXPECT_FALSE(window.lowered.has_value());
  EXPECT_NE(window.refusal.find("exact device mask"), std::string::npos) << window.refusal;
}

// Several owners' steps (a wave: joined products, each owner's own
// attention, recurrence and stores) lower under each import's policy:
// decodes and prefill chunks, one owner selecting above the indexer's
// budget beside one that does not, verifies and the drafter's passes;
// each owner's fast kernels its own (a block pool, a recurrence and a
// convolution each).
TEST(GgmlLowerQwen38Test, SeveralOwnersStepsLower) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const ex::Registry registry = PlanningRegistry();
  for (const fx::Form form : {fx::Form::kCutlass, fx::Form::kGgmlExperts, fx::Form::kGguf}) {
    const Import& im = ImportOf(form);
    struct Wave {
      std::vector<std::pair<std::uint32_t, std::uint32_t>> owners;  // (past, rows)
      Kind kind = Kind::kHead;
    };
    std::vector<Wave> waves = {
        {.owners = {{40, 1}, {7000, 1}}},
        {.owners = {{40, 1}, {41, 1}, {42, 1}, {7000, 1}}, .kind = Kind::kToken},
        {.owners = {{1024, 1}, {1025, 1}, {1026, 1}, {1150, 1}}, .kind = Kind::kToken},
        {.owners = {{0, 37}, {100, 37}}},
        {.owners = {{0, 100}, {3000, 5}}},
        {.owners = {{0, 64}, {64, 64}}, .kind = Kind::kStateOnly},
    };
    if (im.mtp()) {
      waves.push_back({.owners = {{40, 3}, {7000, 3}}, .kind = Kind::kVerify});
      waves.push_back({.owners = {{40, 3}, {500, 1}}, .kind = Kind::kDraft});
      waves.push_back({.owners = {{40, 2}, {500, 7}}, .kind = Kind::kPrefillPass});
      waves.push_back({.owners = {{40, 5}, {500, 5}}, .kind = Kind::kStreams});
    }
    for (const Wave& w : waves) {
      Case c{.kind = w.kind, .past = w.owners[0].first, .rows = w.owners[0].second};
      SCOPED_TRACE(std::format("{} {} owners: {}", FormName(form), w.owners.size(), c.Name()));
      pl::StepShape shape = StepShapeOf(im, c);
      shape.segments.clear();
      const std::uint32_t cells = im.cells;
      for (std::size_t s = 0; s < w.owners.size(); ++s) {
        const auto [past, rows] = w.owners[s];
        const bool head = w.kind != Kind::kStateOnly && w.kind != Kind::kPrefillPass;
        shape.segments.push_back(
            {.slot = static_cast<std::uint8_t>(s),
             .rows = rows,
             .past = past,
             .read_cells = std::min<std::uint32_t>((past + rows + 255) / 256 * 256, cells),
             .outputs = !head                     ? 0
                        : w.kind == Kind::kVerify ? rows
                                                  : 1,
             .want_head = head,
             .greedy =
                 w.kind == Kind::kToken || w.kind == Kind::kDraft || w.kind == Kind::kVerify});
      }
      const Lowered l = Lower(im, c, registry, nullptr, &shape);
      ASSERT_TRUE(l.lowered.has_value());
      ExpectSaveRowsLive(l);
      std::map<kg::LlmpOp, std::size_t> ops;
      for (const ggml_tensor* n : l.lowered->nodes) {
        if (n->op == GGML_OP_CUSTOM) ++ops[kg::LlmpOpOf(n)];
      }
      const std::size_t owners = w.owners.size();
      // A step whose owners decode equal rows (within llmp.gdn.step's 16)
      // runs each Gated DeltaNet layer's owners as one cohort (gdn_owners):
      // its convolution and recurrence once for all owners, no per-owner
      // convolution, history or recurrence left; a verify, mixed rows or
      // longer chunks keep the per-owner forms.
      const bool equal = std::ranges::all_of(
          w.owners, [&](const auto& o) { return o.second == w.owners[0].second; });
      const bool cohort = equal && w.owners[0].second == 1 && w.kind != Kind::kVerify;
      // An owner's prefill of at least 64 rows runs its convolution in the
      // chunked recurrence's loads (gdn_chunk): no llmp.gdn.conv of its own.
      std::size_t chunked = 0;
      for (const auto& o : w.owners) {
        chunked += w.kind != Kind::kVerify && o.second >= kg::kGatedDeltaNetChunkedTokens ? 1U : 0U;
      }
      if (!c.drafter()) {
        EXPECT_EQ(ops[kg::LlmpOp::kQsaPool], 12U * owners);
        EXPECT_EQ(ops[kg::LlmpOp::kGdnConv], cohort ? 0U : 36U * (owners - chunked));
        EXPECT_EQ(ops[kg::LlmpOp::kGdnChunk], 36U * chunked);
        EXPECT_EQ(ops[kg::LlmpOp::kGdnOwnersConv], cohort ? 36U : 0U);
        EXPECT_EQ(ops[kg::LlmpOp::kGdnOwnersStep], cohort ? 36U : 0U);
        if (cohort) {
          EXPECT_EQ(ops[kg::LlmpOp::kGdnStep], 0U);
          EXPECT_EQ(ops[kg::LlmpOp::kGdnHistory], 0U);
          EXPECT_TRUE(std::ranges::contains(l.applied, "gdn_owners"));
          std::map<std::string_view, std::size_t> step_counts;
          for (const auto& step : l.lowered->plan.steps) ++step_counts[step.implementation];
          EXPECT_EQ(step_counts[kg::kQsaOwnersPoolStoreName], 12U);
          EXPECT_EQ(step_counts[kg::kQsaPoolName], 0U);
          const bool all_dense_qsa = std::ranges::all_of(shape.segments, [&](const pl::Segment& s) {
            return s.read_cells <=
                   fam::Qwen38Flash().indexer_budget + fam::Qwen38Flash().indexer_ratio - 1;
          });
          if (all_dense_qsa) {
            EXPECT_TRUE(std::ranges::contains(l.applied, "owner_attention"));
            EXPECT_EQ(step_counts["llmp.flash_attn.owner_roots.mma_common"], 12U);
          }
          // Disabled by name, the per-owner forms remain.
          pl::Policy off = im.policy;
          off.disabled.emplace_back("gdn_owners");
          const Lowered per_owner = Lower(im, c, registry, &off, &shape);
          ASSERT_TRUE(per_owner.lowered.has_value());
          std::map<kg::LlmpOp, std::size_t> each;
          for (const ggml_tensor* n : per_owner.lowered->nodes) {
            if (n->op == GGML_OP_CUSTOM) ++each[kg::LlmpOpOf(n)];
          }
          EXPECT_EQ(each[kg::LlmpOp::kGdnConv], 36U * owners);
          EXPECT_EQ(each[kg::LlmpOp::kGdnStep], 36U * owners);
          EXPECT_EQ(each[kg::LlmpOp::kGdnOwnersConv], 0U);
          EXPECT_EQ(each[kg::LlmpOp::kGdnOwnersStep], 0U);
        }
      } else {
        EXPECT_EQ(ops[kg::LlmpOp::kQsaPool], owners);
      }
      const std::size_t outputs =
          w.kind == Kind::kStateOnly || w.kind == Kind::kPrefillPass ? 0 : owners;
      std::set<std::uint8_t> segments;
      for (const kn::OutputSlot& o : l.lowered->outputs) segments.insert(o.segment);
      EXPECT_EQ(segments.size(), outputs);
    }
  }
}

// GDNP3's gated norm in the recurrence (gdn_chunk_gate) fires for every owner
// with at least kGdnChunkGateRows rows (both single-owner and multi-owner
// prefill waves); below the threshold the unfused pair wins. Where every owner
// meets the threshold, the layer has no llmp.gdn.norm_gate of its own and
// gdn_chunk_bf16_out fuses all owners' gated chunks through the dim-1 Concat
// join into the BF16-rounding out_proj.
TEST(GgmlLowerQwen38Test, GatedNormFusesOnlyForOneOwnerAloneWithEnoughRows) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const ex::Registry registry = PlanningRegistry();
  constexpr std::uint32_t kRowsCap = 6144;
  const auto lower = [&](const Import& im, const std::vector<std::uint32_t>& owner_rows,
                         bool fuse) {
    Case c{.kind = Kind::kHead, .past = 0, .rows = owner_rows[0]};
    pl::StepShape shape = StepShapeOf(im, c);
    shape.segments.clear();
    for (std::size_t s = 0; s < owner_rows.size(); ++s) {
      shape.segments.push_back(
          {.slot = static_cast<std::uint8_t>(s),
           .rows = owner_rows[s],
           .past = 0,
           .read_cells = std::min<std::uint32_t>((owner_rows[s] + 255) / 256 * 256, im.cells),
           .outputs = 1,
           .want_head = true,
           .greedy = false});
    }
    pl::Policy policy = im.policy;
    if (!fuse) policy.disabled.emplace_back("gdn_chunk_gate");
    return Lower(im, c, registry, &policy, &shape);
  };
  const auto norm_gates = [](const Lowered& l) {
    std::size_t n = 0;
    for (const ggml_tensor* node : l.lowered->nodes) {
      if (node->op == GGML_OP_CUSTOM && kg::LlmpOpOf(node) == kg::LlmpOp::kGdnNormGate) ++n;
    }
    return n;
  };
  bool fused_anywhere = false;
  bool fused_multi_owner = false;
  for (const fx::Form form : {fx::Form::kCutlass, fx::Form::kGgmlExperts, fx::Form::kGguf}) {
    Import im = ImportOf(form);
    im.layouts.clear();
    im.layouts.push_back(co::StageLayoutUniform(*im.spec, 0, kContext, kRowsCap, kExtent) |
                         Must(__LINE__));
    const std::vector<std::vector<std::uint32_t>> waves = {{1024},
                                                           {2048},
                                                           {1023},
                                                           {1024, 1024},
                                                           {1024, 64},
                                                           {1024, 1024, 1024, 1024},
                                                           {1024, 1024, 1024, 1024, 1024, 1024}};
    for (const auto& owner_rows : waves) {
      SCOPED_TRACE(
          std::format("{} owners {} first {}", FormName(form), owner_rows.size(), owner_rows[0]));
      const Lowered on = lower(im, owner_rows, true);
      const Lowered off = lower(im, owner_rows, false);
      ASSERT_TRUE(on.lowered.has_value());
      ASSERT_TRUE(off.lowered.has_value());
      EXPECT_FALSE(std::ranges::contains(off.applied, "gdn_chunk_gate"));
      const bool any_long =
          std::ranges::any_of(owner_rows, [](std::uint32_t r) { return r >= 1024; });
      const bool all_long =
          std::ranges::all_of(owner_rows, [](std::uint32_t r) { return r >= 1024; });
      const bool applied = std::ranges::contains(on.applied, "gdn_chunk_gate");
      if (!any_long) {
        EXPECT_FALSE(applied);
        EXPECT_EQ(norm_gates(on), norm_gates(off));
        continue;
      }
      if (applied) {
        fused_anywhere = true;
        EXPECT_GT(norm_gates(off), 0U);
        if (all_long) {
          EXPECT_EQ(norm_gates(on), 0U);
          if (owner_rows.size() >= 2) fused_multi_owner = true;
        } else {
          EXPECT_LT(norm_gates(on), norm_gates(off));
          EXPECT_GT(norm_gates(on), 0U);
        }
      } else {
        // A norm that writes MXFP8 rows, or reads through other
        // reshapes, keeps its own kernel.
        EXPECT_EQ(norm_gates(on), norm_gates(off));
      }
    }
  }
  EXPECT_TRUE(fused_anywhere);
  EXPECT_TRUE(fused_multi_owner);
}

// A verify's commit (components/step.h BuildCommit) of k of its rows, one
// owner or two, lowers under the target's policy: each Gated DeltaNet
// layer's recurrence over the kept rows' saves in place (llmp.gdn.step,
// written), its convolution history and the n-gram layer's stored, the
// saves read where the verify stored them (Addresses::save).
TEST(GgmlLowerQwen38Test, CommitsOfKeptRowsLower) {
  for (const fx::Form form : {fx::Form::kCutlass, fx::Form::kGgmlExperts}) {
    const Import& im = ImportOf(form);
    const ex::Registry registry = PlanningRegistry();
    std::vector<const md::StateLayoutDerived*> stages;
    for (const auto& l : im.layouts_mtp) stages.push_back(&l);
    const std::vector<std::span<const co::BoundTensor>> tables{im.source.tensors,
                                                               im.mtp_source.tensors};
    for (const std::uint32_t owners : {1U, 2U}) {
      for (const std::uint32_t keep : {1U, 2U, 3U}) {
        SCOPED_TRACE(std::format("{} {} owners, {} kept", FormName(form), owners, keep));
        pl::StepShape kept;
        kept.phase = pl::Phase::kVerify;
        for (std::uint32_t s = 0; s < owners; ++s) {
          kept.segments.push_back({.slot = static_cast<std::uint8_t>(s),
                                   .rows = keep,
                                   .past = 40 + s,
                                   .read_cells = 256,
                                   .outputs = 0,
                                   .want_head = false});
        }
        auto commit = co::BuildCommit(*im.spec_mtp, 0, kept,
                                      {.tensors = im.source.tensors,
                                       .state = &im.layouts_mtp[0],
                                       .stages = stages,
                                       .artifacts = tables});
        ASSERT_TRUE(commit.has_value()) << commit.error();
        auto plan = pl::Plan(commit->graph.Clone(), registry, Gb10(), im.policy,
                             {.capturable = true,
                              .written = &kg::WrittenBytes,
                              .within = &kg::WithinRoot,
                              .shape = &kept});
        ASSERT_TRUE(plan.has_value()) << plan.error().detail;
        const kn::Addresses addresses{};
        const kn::LowerInput input{*plan, *commit, kept, addresses, kContext};
        auto lowered = kg::LowerStep(input, registry, Device(), {.device_masks = true});
        ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
        std::size_t steps = 0, histories = 0, stores = 0;
        for (const ggml_tensor* n : lowered->nodes) {
          steps += n->op == GGML_OP_CUSTOM && kg::LlmpOpOf(n) == kg::LlmpOp::kGdnStep ? 1 : 0;
          histories +=
              n->op == GGML_OP_CUSTOM && kg::LlmpOpOf(n) == kg::LlmpOp::kGdnHistory ? 1 : 0;
          stores += n->op == GGML_OP_SET_ROWS ? 1 : 0;
        }
        // Derive each history from its original typed state and saved rows,
        // rather than treating a count increase as evidence of the right fusion.
        // PLE stores F32 convolution inputs, not token IDs: its dilated history
        // is nine taps in this fixture and now uses the shared history copy too.
        std::set<ir::StateRef> expected_histories;
        std::size_t gdn_histories = 0, ple_histories = 0;
        for (const auto& state : commit->state) {
          const auto& contract = im.layouts_mtp[state.ref.stage].items[state.item].contract;
          if (contract.kind != md::StateKind::kConvolution) continue;
          ASSERT_TRUE(state.written);
          ASSERT_TRUE(expected_histories.insert(state.ref).second);
          const bool ple = contract.name == "ple_conv";
          EXPECT_EQ(contract.name, ple ? "ple_conv" : "conv");
          ple_histories += ple ? 1U : 0U;
          gdn_histories += ple ? 0U : 1U;
          const auto saved = std::ranges::find_if(commit->inputs, [&](const co::StepInput& in) {
            return in.kind == co::InputKind::kCommitRows && in.layer == state.ref.layer &&
                   in.segment == state.ref.segment && in.what == (ple ? "ple" : "qkv");
          });
          ASSERT_NE(saved, commit->inputs.end());
          const auto& rows = commit->graph.tensor(saved->tensor);
          ASSERT_EQ(rows.format.encoding, llmp::format::Encoding::kF32);
          ASSERT_EQ(contract.encoding, llmp::format::Encoding::kF32);
          ASSERT_GT(rows.ne(0), 0U);
          ASSERT_EQ(contract.cell_bytes % (rows.ne(0) * sizeof(float)), 0U);
          const auto taps = contract.cell_bytes / (rows.ne(0) * sizeof(float));
          EXPECT_EQ(taps, ple ? 9U : 3U);
          EXPECT_EQ(rows.ne(1), keep);
          std::size_t matched_stores = 0;
          for (const auto& original : commit->graph.nodes()) {
            if (original.key != ir::Primitive(ir::Op::kCacheStore) ||
                original.src[0] != state.tensor)
              continue;
            ++matched_stores;
            const auto mapped_store = plan->tensors[original.out[0].v];
            ASSERT_TRUE(mapped_store.valid());
            const auto& store = plan->graph.node(plan->graph.producer(mapped_store));
            ASSERT_EQ(store.key, ir::Primitive(ir::Op::kCacheStore));
            EXPECT_EQ(store.src[0], plan->tensors[state.tensor.v]);
            EXPECT_EQ(store.src[2], plan->tensors[original.src[2].v]);
            const auto history_id = plan->graph.producer(store.src[1]);
            const auto& history = plan->graph.node(history_id);
            ASSERT_EQ(history.key, ir::Fused(ir::FusedKind::kGdnHistory));
            EXPECT_EQ(history.Params<ir::GdnHistoryParams>().taps, taps);
            EXPECT_EQ(plan->graph.tensor(history.out[0]).segment, state.ref.segment);
            EXPECT_EQ(plan->graph.tensor(history.out[0]).format.encoding,
                      llmp::format::Encoding::kF32);
            EXPECT_EQ(history.src[1], keep < taps ? plan->tensors[state.tensor.v] : ir::TensorId{});
            auto source = history.src[0];
            for (std::size_t depth = 0; depth < plan->graph.nodes().size(); ++depth) {
              const auto& node = plan->graph.node(plan->graph.producer(source));
              if (node.key != ir::Primitive(ir::Op::kReshape)) break;
              source = node.src[0];
            }
            EXPECT_EQ(source, plan->tensors[saved->tensor.v]);
            std::size_t selected = 0;
            for (const auto& call : plan->steps) {
              if (!std::ranges::contains(call.nodes, history_id)) continue;
              ++selected;
              EXPECT_EQ(registry.at(call.implementation).name, kg::kGdnHistoryName);
            }
            EXPECT_EQ(selected, 1U);
          }
          EXPECT_EQ(matched_stores, 1U);
        }
        EXPECT_EQ(steps, 36U * owners);
        EXPECT_EQ(gdn_histories, 36U * owners);
        EXPECT_EQ(ple_histories, owners);
        EXPECT_EQ(histories, expected_histories.size());
        EXPECT_EQ(stores, expected_histories.size());
        EXPECT_TRUE(lowered->outputs.empty());
      }
    }
  }
}

// With llmp.gdn.conv explicitly disabled, Gated
// DeltaNet's convolution is GGML's, its input padded to whole 32-token
// windows past 32 tokens (RE-032), as the unfused builder pads it.
TEST(GgmlLowerQwen38Test, GgmlsConvolutionPadsPartialWindows) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const Import& im = ImportOf(fx::Form::kCutlass);
  const ex::Registry registry = PlanningRegistry();
  pl::Policy policy = im.policy;
  std::erase(policy.enabled, std::string("gdn_conv"));
  policy.disabled.emplace_back("gdn_conv");
  pl::Canonicalize(policy);
  ASSERT_TRUE(pl::Disabled(policy, "gdn_conv"));
  for (const std::uint32_t rows : {8U, 32U, 40U, 64U}) {
    SCOPED_TRACE(rows);
    const Case c{.kind = Kind::kHead, .past = 100, .rows = rows};
    const Lowered w = Lower(im, c, registry, &policy);
    ASSERT_TRUE(w.lowered.has_value());
    std::size_t convs = 0;
    for (const ggml_tensor* n : w.lowered->nodes) {
      if (n->op != GGML_OP_SSM_CONV) continue;
      ++convs;
      // The window's taps, then the rows (padded to whole windows past 32).
      const std::int64_t padded = rows > 32 && rows % 32 != 0 ? (rows + 31) / 32 * 32 : rows;
      EXPECT_EQ(n->src[0]->ne[0], 3 + padded);
      if (padded != rows) EXPECT_EQ(n->src[0]->src[1]->op, GGML_OP_CONT);  // the copy
      EXPECT_EQ(n->ne[1], padded);
    }
    EXPECT_EQ(convs, 36U);  // each Gated DeltaNet layer's
  }
}

// The default policies: each import's form, and the drafter's.
TEST(GgmlLowerQwen38Test, DefaultPoliciesFollowTheImportsForm) {
  const Import& cutlass = ImportOf(fx::Form::kCutlass);
  const Import& ggml = ImportOf(fx::Form::kGgmlExperts);
  const Import& gguf = ImportOf(fx::Form::kGguf);
  EXPECT_FALSE(pl::Disabled(cutlass.policy, "moe_experts"));
  EXPECT_FALSE(pl::Disabled(cutlass.policy, "moe_glu"));
  EXPECT_FALSE(pl::Disabled(ggml.policy, "moe_experts"));
  EXPECT_FALSE(pl::Disabled(ggml.policy, "moe_glu"));
  EXPECT_FALSE(pl::Disabled(gguf.policy, "vecq_glu"));
  EXPECT_FALSE(pl::Disabled(gguf.policy, "hc_prep"));
  EXPECT_FALSE(pl::Disabled(gguf.policy, "hc_mix"));
  for (const Import* im : {&cutlass, &ggml, &gguf}) {
    EXPECT_FALSE(pl::Disabled(im->policy, "rms_norm_mul"));
    EXPECT_FALSE(pl::Disabled(im->policy, "owner_attention"));
    EXPECT_FALSE(pl::Disabled(im->policy, "block_sparse_attention"));
    // Production QSA selects its own fused attention, so it never enabled
    // the old generic sparse-attention product bundle. Keep that arithmetic.
    EXPECT_EQ(im->policy.products, pl::ProductPolicy{});
    EXPECT_EQ(im->mtp_policy.products, pl::ProductPolicy{});
  }
  EXPECT_FALSE(pl::Disabled(cutlass.mtp_policy, "bf16_inputs"));
  EXPECT_FALSE(pl::Disabled(cutlass.mtp_policy, "mxfp8_inputs"));
  // No step rules: a solo prompt tail of 9 to 16 rows keeps the GGUF
  // form's vector GLU and inputs (no other model's row gates apply).
  for (const Import* im : {&cutlass, &ggml, &gguf}) EXPECT_TRUE(im->policy.rules.empty());
  for (std::uint64_t rows = 1; rows <= 16; ++rows) {
    for (const std::size_t segments : {std::size_t{1}, std::size_t{2}}) {
      const pl::Policy step = pl::ForStep(gguf.policy, rows, segments).value();
      EXPECT_EQ(step, gguf.policy) << rows << " rows";
      EXPECT_FALSE(pl::Disabled(step, "vecq_glu")) << rows << " rows";
      EXPECT_FALSE(pl::Disabled(step, "vecq_inputs")) << rows << " rows";
      EXPECT_EQ(step.max_decode_rows, 16U);
      EXPECT_EQ(step.vector_rows, 0U);
    }
  }
}

TEST(GgmlLowerQwen38Test, KeptNormResultsAreNotReplacedByPreparedRows) {
  for (const auto fn : {ir::NormGateFn::kSigmoid, ir::NormGateFn::kSilu}) {
    for (const std::uint32_t retained : {0U, 1U, 2U}) {
      SCOPED_TRACE(retained);
      ir::Builder b;
      const ir::TensorId x =
          b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({128, 1, 17, 1})));
      const ir::TensorId norm =
          b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({128})));
      const ir::TensorId gate =
          b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({128, 1, 17, 1})));
      const std::array sources{x, norm, gate};
      const ir::TensorId value =
          b.Fused(ir::FusedKind::kNormGate, sources, ir::NormGateParams{.gate = fn})[0];
      const ir::TensorId flat = b.Reshape(value, ir::ShapeOf({128, 17}));
      const ir::TensorId prepared =
          b.Prepare(flat, llmp::format::Encoding::kMxfp8, llmp::format::Layout::kScaleAtoms);
      b.Output(prepared);
      if (retained == 1) b.Keep(value);
      if (retained == 2) b.Keep(flat);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph.has_value()) << graph.error().detail;
      EXPECT_EQ(kg::WithinRoot(*graph, prepared).valid(), retained == 0);
      co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
      for (const ir::TensorId input : sources) {
        step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
      }
      const ex::Registry registry = PlanningRegistry();
      auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                           {.staged = std::vector<ir::TensorId>(sources.begin(), sources.end()),
                            .written = &kg::WrittenBytes,
                            .within = &kg::WithinRoot});
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;
      const pl::StepShape shape{};
      const kn::Addresses addresses{};
      const kn::LowerInput input{*plan, step, shape, addresses};
      auto lowered = kg::LowerStep(input, registry, Device());
      ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
      std::size_t separate = 0;
      for (const ggml_tensor* node : lowered->nodes) {
        if (node->op == GGML_OP_CUSTOM && kg::LlmpOpOf(node) == kg::LlmpOp::kGdnNormGate)
          EXPECT_EQ(kg::LlmpOpInt(node, 1), static_cast<std::int32_t>(fn));
        if (node->op == GGML_OP_CUSTOM && kg::LlmpOpOf(node) == kg::LlmpOp::kMxfp8Quantize) {
          ++separate;
        }
      }
      EXPECT_EQ(separate, retained == 0 ? 0U : 1U);
    }
  }
}

// F7c: a dense NVFP4 product over the weight's split layout takes the W4A4
// GEMM (llmp.nvfp4.gemm.cutlass) only where the stage's policy names the
// checkpoint's declared W4A4 (product declared_fp4_inputs, which the
// runtime sets from the artifact's declared linears) and from Nvfp4GemmMinRows on;
// never by default, below those rows, over scale atoms, without a tensor
// scale, or on a device without FP4 tensor cores. This registry holds
// only the ggml family, so a W4A16 NVFP4 product has no kernel here;
// which decode kernel takes each row count, with no row left uncovered, is
// DecodeSelectedProducts.Nvfp4PlannerCoversEveryRowAcrossTheBands.
TEST(GgmlLowerQwen38Test, DeclaredW4a4SelectsTheNvfp4GemmOnlyWhereItIsNamed) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const ex::Registry registry = PlanningRegistry();
  const auto chosen = [&](std::uint64_t rows, bool declared, llmp::format::Layout layout,
                          bool tensor_scale, const pl::DeviceFacts& device,
                          bool weight_declared = true, std::uint64_t n = 1024) -> std::string {
    llmp::format::TensorFormat w{.encoding = llmp::format::Encoding::kNvfp4,
                                 .layout = layout,
                                 .shape = {.ne = {5120, n, 1, 1}, .rank = 2}};
    w.params.tensor_scale = tensor_scale;
    w.params.fp4_inputs = weight_declared;
    ir::Builder b;
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({5120, rows})));
    const auto wt = b.Weight(w, ir::WeightRef{});
    b.Output(b.MatMul(wt, x));
    auto g = std::move(b).Finish();
    EXPECT_TRUE(g.has_value());
    if (!g) return "?";
    pl::Policy policy;
    policy.products.declared_fp4_inputs = declared;
    pl::Canonicalize(policy);
    auto plan = pl::Plan(std::move(*g), registry, device, policy);
    if (!plan) return "";
    for (const auto& step : plan->steps)
      for (const auto id : step.nodes)
        if (plan->graph.node(id).key == ir::Primitive(ir::Op::kMatMul))
          return std::string(registry.at(step.implementation).name);
    return "";
  };
  using llmp::format::Layout;
  const std::string gemm(kg::kNvfp4GemmName);
  EXPECT_EQ(chosen(2048, true, Layout::kSplit, true, Gb10()), gemm);
  // N 1024: from 5 rows (llmp::kernels::Nvfp4GemmMinRows).
  EXPECT_EQ(llmp::kernels::Nvfp4GemmMinRows(1024), 5U);
  EXPECT_EQ(chosen(5, true, Layout::kSplit, true, Gb10()), gemm);
  EXPECT_NE(chosen(4, true, Layout::kSplit, true, Gb10()), gemm);
  EXPECT_NE(chosen(2048, false, Layout::kSplit, true, Gb10()), gemm);
  // F7f: a declared matrix whose scales were stored as atoms at import.
  EXPECT_EQ(chosen(2048, true, Layout::kScaleAtoms, true, Gb10()), gemm);
  EXPECT_NE(chosen(2048, true, Layout::kSplit, false, Gb10()), gemm);
  // Per linear: a weight its checkpoint did not declare (a mixed
  // checkpoint's W4A16 linear) keeps the W4A16 products.
  EXPECT_NE(chosen(2048, true, Layout::kSplit, true, Gb10(), false), gemm);
  // From N 5120 the W4A4 GEMM takes a declared weight from 4 rows on (K 5120
  // N 5120), not at 3; stored scale_atoms with K > 8192 and N >= 5120 take
  // W4A8Kernel<kFp4> at 1..4 rows and the CUTLASS W4A4 GEMM from 5 rows so
  // C1..C4 stay on the same W4A4 precision without 128-row TMA padding.
  EXPECT_EQ(llmp::kernels::Nvfp4GemmMinRows(5120), 4U);
  EXPECT_EQ(llmp::kernels::Nvfp4GemmMinRows(5120, Layout::kScaleAtoms, 21504), 5U);
  EXPECT_EQ(llmp::kernels::Nvfp4GemmMinRows(5120, Layout::kScaleAtoms, 5120), 5U);
  EXPECT_EQ(chosen(4, true, Layout::kSplit, true, Gb10(), true, 5120), gemm);
  EXPECT_NE(chosen(3, true, Layout::kSplit, true, Gb10(), true, 5120), gemm);
  pl::DeviceFacts no_fp4 = Gb10();
  no_fp4.features &= ~llmp::execution::kFp4Mma;
  EXPECT_NE(chosen(2048, true, Layout::kSplit, true, no_fp4), gemm);
  // The policy's text round-trips the product (a mapping's canonical rule).
  pl::Policy declared;
  declared.products.declared_fp4_inputs = true;
  pl::Canonicalize(declared);
  const std::string text = pl::ToText(declared);
  EXPECT_NE(text.find("\nproduct declared_fp4_inputs\n"), std::string::npos) << text;
  auto parsed = pl::ParsePolicy(text);
  ASSERT_TRUE(parsed.has_value());
  EXPECT_TRUE(parsed->products.declared_fp4_inputs);
}

// XM8c: the NVFP4 decode products' two policy choices default off and
// round-trip through a policy's text.
TEST(GgmlLowerQwen38Test, Nvfp4Int8AndDeclaredFp4DecodeProductsRoundTrip) {
  pl::Policy defaults;
  EXPECT_FALSE(defaults.products.nvfp4_int8_activations);
  EXPECT_FALSE(defaults.products.declared_fp4_decode);
  pl::Canonicalize(defaults);
  const std::string base = pl::ToText(defaults);
  EXPECT_EQ(base.find("nvfp4_int8_activations"), std::string::npos) << base;
  EXPECT_EQ(base.find("declared_fp4_decode"), std::string::npos) << base;
  pl::Policy on;
  on.products.nvfp4_int8_activations = true;
  on.products.declared_fp4_decode = true;
  pl::Canonicalize(on);
  const std::string text = pl::ToText(on);
  EXPECT_NE(text.find("\nproduct nvfp4_int8_activations\n"), std::string::npos) << text;
  EXPECT_NE(text.find("\nproduct declared_fp4_decode\n"), std::string::npos) << text;
  EXPECT_NE(text, base);
  auto parsed = pl::ParsePolicy(text);
  ASSERT_TRUE(parsed.has_value());
  EXPECT_TRUE(parsed->products.nvfp4_int8_activations);
  EXPECT_TRUE(parsed->products.declared_fp4_decode);
}

// F7c: the grouped NVFP4 GEMM's forms past Qwen3.8's (input-scaled routing,
// an ungated shared expert) quantize activations to FP4, so
// llmp.moe.experts.cutlass takes them only where the stage's policy names
// declared_fp4_inputs AND both expert tables' formats record their
// checkpoint's declaration (fp4_inputs, per linear: a mixed checkpoint's
// W4A16 experts beside W4A4 linears keep the W4A16 products). Qwen3.8's
// form (a gate logit, weighted sum) is unchanged by either.
TEST(GgmlLowerQwen38Test, MoeExpertsTakeTheNewFormsOnlyWhereDeclared) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const ex::Registry registry = PlanningRegistry();
  const auto at = registry.Find("llmp.moe.experts.cutlass");
  ASSERT_TRUE(at.has_value());
  const auto accepts = registry.at(*at).capability->accepts;
  ASSERT_NE(accepts, nullptr);
  const auto query = [&](bool scale_input, bool has_shared, bool gate_logit, bool option,
                         bool gate_up_declared, bool down_declared,
                         ir::GluParams glu = {.kind = ir::GluKind::kSwiGlu}) {
    std::vector<ex::OperandFormat> operands;
    for (std::uint8_t i = 0; i < 10; ++i) {
      if (i == 5 && !has_shared) continue;
      if (i == 6 && !gate_logit) continue;
      ex::OperandFormat o{.operand = i};
      if (i < 2) {
        o.encoding = llmp::format::Encoding::kNvfp4;
        o.layout = llmp::format::Layout::kScaleAtoms;
        o.params.fp4_inputs = i == 0 ? gate_up_declared : down_declared;
      }
      operands.push_back(o);
    }
    const ir::MoeExpertsParams params{.glu = glu, .hidden = 256, .scale_input = scale_input};
    const std::array<std::string_view, 1> named{ex::kDeclaredFp4Inputs};
    ex::CapabilityQuery q{.op = ir::Fused(ir::FusedKind::kMoeExperts),
                          .operands = operands,
                          .arch = Gb10().arch,
                          .features = Gb10().features};
    if (option) q.policy.options = std::span<const std::string_view>(named);
    q.params = std::as_bytes(std::span(&params, 1));
    return accepts(q);
  };
  // Qwen3.8's form: as before, declared or not.
  EXPECT_TRUE(query(false, true, true, false, false, false));
  EXPECT_TRUE(query(false, true, true, true, true, true));
  // Shared-gate without shared expert is always refused.
  EXPECT_FALSE(query(false, false, true, true, true, true));
  for (const auto [scale_input, has_shared, gate_logit] :
       {std::tuple{true, true, true}, std::tuple{false, true, false}, std::tuple{true, true, false},
        std::tuple{false, false, false}, std::tuple{true, false, false}}) {
    EXPECT_TRUE(query(scale_input, has_shared, gate_logit, true, true, true));
    EXPECT_FALSE(query(scale_input, has_shared, gate_logit, false, true, true));
    EXPECT_FALSE(query(scale_input, has_shared, gate_logit, true, false, true));
    EXPECT_FALSE(query(scale_input, has_shared, gate_logit, true, true, false));
    EXPECT_FALSE(query(scale_input, has_shared, gate_logit, false, false, false));
  }
  // Shared-less softcapped SwiGLU and GELU-tanh GLU also obey declared_fp4_inputs + fp4_inputs.
  const ir::GluParams softcap{.kind = ir::GluKind::kSwiGluSoftcap, .limit = 7.0F, .up_limit = 7.0F};
  EXPECT_TRUE(query(false, false, false, true, true, true, softcap));
  EXPECT_FALSE(query(false, false, false, false, true, true, softcap));
  EXPECT_FALSE(query(false, false, false, true, false, true, softcap));
  EXPECT_FALSE(query(false, false, false, true, true, false, softcap));
  const ir::GluParams geglu{.kind = ir::GluKind::kGeGluTanh};
  EXPECT_TRUE(query(false, false, false, true, true, true, geglu));
  EXPECT_FALSE(query(false, false, false, false, true, true, geglu));
  EXPECT_FALSE(query(false, false, false, true, false, true, geglu));
  EXPECT_FALSE(query(false, false, false, true, true, false, geglu));
  // Even with a gated shared expert, kGeGluTanh requires declared_fp4_inputs.
  EXPECT_FALSE(query(false, true, true, false, false, false, geglu));
  EXPECT_TRUE(query(false, true, true, true, true, true, geglu));
}

TEST(GgmlLowerQwen38Test, ConvertCapabilityChecksScalarStridesAndSignedAddressBounds) {
  const auto* cap = kg::CapabilityOf("ggml.convert");
  ASSERT_NE(cap, nullptr);
  for (const auto encoding : {llmp::format::Encoding::kF16, llmp::format::Encoding::kBF16,
                              llmp::format::Encoding::kF32}) {
    const bool narrow = encoding == llmp::format::Encoding::kF32;
    const std::uint64_t in_size = narrow ? 4 : 2, out_size = narrow ? 2 : 4;
    std::array operands{
        ex::OperandFormat{
            .operand = 0,
            .encoding = encoding,
            .layout = llmp::format::Layout::kDense,
            .ne = {8, 3, 2, 1},
            .memory = ex::OperandMemory{.nb = {in_size, 12 * in_size, 48 * in_size, 96 * in_size},
                                        .view_offset = in_size,
                                        .root_alignment = 16}},
        ex::OperandFormat{
            .operand = ex::kOutputOperand,
            .encoding = narrow ? llmp::format::Encoding::kF16 : llmp::format::Encoding::kF32,
            .layout = llmp::format::Layout::kDense,
            .ne = {8, 3, 2, 1},
            .memory =
                ex::OperandMemory{.nb = {out_size, 8 * out_size, 24 * out_size, 48 * out_size},
                                  .root_alignment = 16}}};
    ex::CapabilityQuery query{.operands = operands, .arch = 121};
    ASSERT_TRUE(cap->accepts(query));
    operands[0].memory->root_alignment = operands[1].memory->root_alignment = 0;
    EXPECT_TRUE(cap->accepts(query));  // Unknown alignment is deferred to native Bind.
    operands[0].memory->root_alignment = 1;
    EXPECT_FALSE(cap->accepts(query));
    operands[0].memory->root_alignment = operands[1].memory->root_alignment = 16;
    operands[0].memory->nb[1] += 1;
    EXPECT_FALSE(cap->accepts(query));
    operands[0].memory->nb[1] -= 1;
    operands[0].memory->nb[2] = static_cast<std::uint64_t>(INT64_MAX) - in_size + 1;
    EXPECT_FALSE(cap->accepts(query));
    operands[0].memory->nb[2] = 48 * in_size;
    operands[1].memory->nb[1] += out_size;
    EXPECT_FALSE(cap->accepts(query));
    operands[1].memory->nb[1] -= out_size;
    operands[0].memory->view_offset = 1;
    EXPECT_FALSE(cap->accepts(query));
    operands[0].memory->view_offset = in_size;
    operands[0].ne[3] = operands[1].ne[3] = INT32_MAX;
    EXPECT_FALSE(cap->accepts(query));
  }
  ir::Builder b;
  const auto input = b.Input(ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({8, 3})));
  b.Output(b.Convert(input, llmp::format::Encoding::kF32));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph);
  const auto registry = PlanningRegistry();
  const auto plan = pl::Plan(std::move(*graph), registry, Gb10(), {});
  ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, [](const auto& e) {
                         return e.detail;
                       }).value_or("");
}

TEST(GgmlLowerQwen38Test, Bf16MatrixCapabilityRefusesUnsupportedBatchAndStrideDomains) {
  const auto* cap = kg::CapabilityOf(kg::kGemmBf16Name);
  ASSERT_NE(cap, nullptr);
  const ir::ProductParams params{};
  std::array operands{ex::OperandFormat{.operand = 0,
                                        .encoding = llmp::format::Encoding::kBF16,
                                        .layout = llmp::format::Layout::kDense,
                                        .ne = {32, 19, 1, 1},
                                        .memory = ex::OperandMemory{.nb = {2, 64, 1216, 1216}}},
                      ex::OperandFormat{.operand = 1,
                                        .encoding = llmp::format::Encoding::kBF16,
                                        .layout = llmp::format::Layout::kDense,
                                        .ne = {32, 4, 3, 2},
                                        .memory = ex::OperandMemory{.nb = {2, 64, 256, 768}}},
                      ex::OperandFormat{.operand = ex::kOutputOperand,
                                        .encoding = llmp::format::Encoding::kF32,
                                        .layout = llmp::format::Layout::kDense,
                                        .ne = {19, 4, 3, 2},
                                        .memory = ex::OperandMemory{.nb = {4, 76, 304, 912}}}};
  ex::CapabilityQuery query{
      .operands = operands, .arch = 121, .params = std::as_bytes(std::span(&params, 1))};
  ASSERT_TRUE(cap->accepts(query));
  operands[0].ne[2] = 3;
  EXPECT_FALSE(cap->accepts(query));
  operands[0].ne[2] = 1;
  operands[1].memory->nb[2] += 2;
  EXPECT_FALSE(cap->accepts(query));
  operands[1].memory->nb[2] -= 2;
  operands[1].ne[3] = INT32_MAX;
  operands[2].ne[3] = INT32_MAX;
  EXPECT_FALSE(cap->accepts(query));
  operands[1].ne[3] = operands[2].ne[3] = 2;
  operands[2].ne[2] = 1;
  EXPECT_FALSE(cap->accepts(query));
  operands[2].ne[2] = 3;
  ASSERT_TRUE(cap->accepts(query));
}

TEST(GgmlLowerQwen38Test, Bf16MatrixProductsKeepPackedActivationBatchAxes) {
  constexpr std::uint32_t k = 32, n = 19, heads = 4, rows = 3;
  for (const auto [batches, index_score] : {std::pair{1U, false}, {2U, false}, {1U, true}}) {
    ir::Builder b;
    const auto w =
        b.Input(ir::Dense(llmp::format::Encoding::kBF16,
                          index_score ? ir::ShapeOf({k, 1, n, 1}) : ir::ShapeOf({k, n})));
    const auto x =
        b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({k, heads, rows, batches})));
    if (index_score) {
      b.Output(b.IndexScore(x, w, b.Fill(ir::ShapeOf({heads, rows}), 1.0F),
                            b.Fill(ir::ShapeOf({n, rows}), 0.0F)));
    } else {
      b.Output(b.Unary(b.MatMul(w, x), ir::UnaryFn::kRelu));
    }
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    co::StepGraph step{.graph = std::move(*graph),
                       .inputs = {{.tensor = w, .kind = co::InputKind::kFeatures},
                                  {.tensor = x, .kind = co::InputKind::kFeatures}},
                       .weights = {},
                       .state = {}};
    const std::vector staged{w, x};
    const auto registry = PlanningRegistry();
    auto plan =
        pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                 {.staged = staged, .written = &kg::WrittenBytes, .within = &kg::WithinRoot});
    ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, [](const auto& e) {
                           return e.detail;
                         }).value_or("");
    const pl::StepShape shape{};
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered) << llmp::test_support::Failed(lowered, [](const auto& e) {
                              return e.detail;
                            }).value_or("");
    std::size_t products = 0, relus = 0;
    for (const auto* node : lowered->nodes) {
      if (node->op == GGML_OP_CUSTOM && kg::LlmpOpOf(node) == kg::LlmpOp::kGemmBf16) {
        ++products;
        EXPECT_EQ(node->ne[0], n);
        EXPECT_EQ(node->ne[1], heads * rows * batches);
        EXPECT_EQ(node->src[1]->ne[1], heads * rows * batches);
        EXPECT_EQ(node->src[1]->view_offs, 0U);
      }
      if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_RELU) {
        ++relus;
        for (std::size_t axis = 0; axis < 4; ++axis)
          EXPECT_EQ(node->ne[axis], (std::array<std::uint32_t, 4>{n, heads, rows, batches})[axis]);
      }
    }
    EXPECT_EQ(products, 1U);
    EXPECT_EQ(relus, 1U);
  }
}

TEST(GgmlLowerQwen38Test, FillOwnsOnlyItsActualSourceFreeOutput) {
  for (const auto encoding : {llmp::format::Encoding::kF16, llmp::format::Encoding::kF32}) {
    for (const float value : {0.0F, -std::numeric_limits<float>::infinity(), 1.25F}) {
      ir::Builder b;
      const auto fill = b.Fill(ir::ShapeOf({17, 3, 2}), value, encoding);
      b.Output(fill);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph);
      co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
      const auto registry = PlanningRegistry();
      const auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {});
      ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, [](const auto& e) {
                             return e.detail;
                           }).value_or("");
      const pl::StepShape shape{};
      const kn::Addresses addresses{};
      auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
      ASSERT_TRUE(lowered) << llmp::test_support::Failed(lowered, [](const auto& e) {
                                return e.detail;
                              }).value_or("");
      ASSERT_EQ(lowered->nodes.size(), 1U);
      ASSERT_EQ(lowered->physical_tensors.size(), 1U);  // No unused shape-template allocation.
      ASSERT_EQ(lowered->physical_roots.size(), 1U);
      const auto& physical = lowered->physical_tensors[0];
      const auto* node = physical.descriptor;
      ASSERT_EQ(node, lowered->nodes[0]);
      EXPECT_EQ(node->op, GGML_OP_FILL);
      EXPECT_EQ(node->type,
                encoding == llmp::format::Encoding::kF16 ? GGML_TYPE_F16 : GGML_TYPE_F32);
      EXPECT_TRUE(ggml_is_contiguous(node));
      EXPECT_NE(node->data, nullptr);
      EXPECT_EQ(node->view_src, nullptr);
      for (const auto* source : node->src) EXPECT_EQ(source, nullptr);
      const std::array<std::int64_t, 4> expected_shape{17, 3, 2, 1};
      for (std::size_t d = 0; d < 4; ++d) EXPECT_EQ(node->ne[d], expected_shape[d]);
      EXPECT_EQ(std::memcmp(node->op_params, &value, sizeof(value)), 0);
      for (std::size_t word = 1; word < GGML_MAX_OP_PARAMS / sizeof(std::int32_t); ++word)
        EXPECT_EQ(node->op_params[word], 0);
      EXPECT_EQ(physical.tensor, plan->tensors.at(fill.v));
      EXPECT_EQ(physical.root, plan->graph.root(physical.tensor));
      EXPECT_EQ(lowered->physical_roots[0].backend_tensor, physical.id);
      EXPECT_EQ(lowered->physical_roots[0].root, physical.root);
      EXPECT_TRUE(kg::CheckFill(node));
    }
  }
}

TEST(GgmlLowerQwen38Test, OriginalDeviceMasksKeepTheirDeclaredFloatEncoding) {
  for (const auto encoding : {llmp::format::Encoding::kF16, llmp::format::Encoding::kF32}) {
    for (const std::uint32_t declared_rows : {3U, 32U}) {
      ir::Builder b;
      co::StepContext context(b, {{.rows = 3, .past = 9, .read_cells = 256, .outputs = 3}}, false);
      const auto positions = context.SegmentPositions(0);
      const auto cells = context.HeldPositions(0, {.capacity = 256});
      b.Output(b.MaskBuild(positions, cells, declared_rows, {}, encoding));
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph);
      co::StepGraph step{
          .graph = std::move(*graph), .inputs = context.TakeInputs(), .weights = {}, .state = {}};
      const pl::StepShape shape{
          .segments = {{.rows = 3, .past = 9, .read_cells = 256, .outputs = 3}}};
      std::vector<ir::TensorId> staged;
      for (const auto& in : step.inputs)
        if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
      const auto registry = PlanningRegistry();
      auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                           {.staged = staged,
                            .written = &kg::WrittenBytes,
                            .within = &kg::WithinRoot,
                            .shape = &shape});
      ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, [](const auto& e) {
                             return e.detail;
                           }).value_or("");
      const kn::Addresses addresses{};
      auto lowered = kg::LowerStep({*plan, step, shape, addresses, 256}, registry, Device());
      ASSERT_TRUE(lowered) << llmp::test_support::Failed(lowered, [](const auto& e) {
                                return e.detail;
                              }).value_or("");
      std::size_t masks = 0;
      for (const auto* node : lowered->nodes) {
        if (node->op != GGML_OP_CUSTOM || kg::LlmpOpOf(node) != kg::LlmpOp::kCausalMask) continue;
        ++masks;
        EXPECT_EQ(node->type,
                  encoding == llmp::format::Encoding::kF32 ? GGML_TYPE_F32 : GGML_TYPE_F16);
        EXPECT_EQ(node->ne[0], 256);
        EXPECT_EQ(node->ne[1], declared_rows);
        EXPECT_TRUE(kg::CheckCausalMask(node));
      }
      EXPECT_EQ(masks, 1U);
    }
  }
}

TEST(GgmlLowerQwen38Test, OriginalHostMasksKeepTheirDeclaredFloatEncoding) {
  for (const auto encoding : {llmp::format::Encoding::kF16, llmp::format::Encoding::kF32}) {
    for (const std::uint32_t sections : {1U, 3U}) {
      ir::Builder b;
      co::StepContext context(b, {{.rows = 3, .past = 9, .read_cells = 16, .outputs = 3}}, false);
      const auto joined_positions = context.Positions(static_cast<std::uint8_t>(sections));
      const auto positions =
          b.View(joined_positions, ir::ShapeOf({3}), {4, 12, 12, 12}, 12ULL * (sections - 1));
      const auto cells = context.HeldPositions(0, {.capacity = 16, .block = 4});
      const auto features = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({8, 3})));
      const auto before = b.Unary(features, ir::UnaryFn::kTanh);
      b.Output(before);
      const auto mask = b.MaskBuild(positions, cells, 5, {}, encoding);
      b.Output(mask);
      const auto after = b.Unary(before, ir::UnaryFn::kTanh);
      b.Output(after);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph) << llmp::test_support::Failed(graph, [](const auto& e) {
                              return e.detail;
                            }).value_or("");
      co::StepGraph step{
          .graph = std::move(*graph), .inputs = context.TakeInputs(), .weights = {}, .state = {}};
      step.inputs.push_back({.tensor = features, .kind = co::InputKind::kFeatures});
      const pl::StepShape shape{
          .segments = {{.rows = 3, .past = 9, .read_cells = 16, .outputs = 3}}};
      std::vector<ir::TensorId> staged;
      for (const auto& in : step.inputs)
        if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
      const auto registry = PlanningRegistry();
      auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                           {.staged = staged,
                            .written = &kg::WrittenBytes,
                            .within = &kg::WithinRoot,
                            .shape = &shape});
      ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, [](const auto& e) {
                             return e.detail;
                           }).value_or("");
      const auto step_for = [&](ir::TensorId original) {
        const auto id = plan->graph.producer(plan->tensors.at(original.v));
        for (std::uint32_t i = 0; i < plan->steps.size(); ++i)
          if (std::ranges::contains(plan->steps[i].nodes, id)) return i;
        return UINT32_MAX;
      };
      const auto first = step_for(before), host = step_for(mask), last = step_for(after);
      ASSERT_LT(first, host);
      ASSERT_LT(host, last);
      ASSERT_LT(last, plan->steps.size());
      ASSERT_TRUE(plan->prologue.empty());
      const kn::Addresses addresses{};
      for (const auto region : {pl::Region{first, host}, pl::Region{host, last},
                                pl::Region{first, last}, pl::Region{host, host}}) {
        plan->regions = {region};
        const kn::LowerInput input{*plan, step, shape, addresses};
        auto lowered = kg::LowerStep(input, registry, Device());
        ASSERT_TRUE(lowered) << llmp::test_support::Failed(lowered, [](const auto& e) {
                                  return e.detail;
                                }).value_or("");
        ASSERT_EQ(lowered->plan.steps.size(), 2U);
        if (region.first == host && region.last == host) {
          EXPECT_TRUE(lowered->plan.regions.empty());
        } else {
          ASSERT_EQ(lowered->plan.regions.size(), 1U);
          EXPECT_EQ(lowered->plan.regions[0].first, region.first == host ? 1U : 0U);
          EXPECT_EQ(lowered->plan.regions[0].last, region.last == host ? 0U : 1U);
        }
        const bool f32 = encoding == llmp::format::Encoding::kF32;
        const auto kind = f32 ? kn::InputKind::kMaskF32 : kn::InputKind::kMask;
        const auto found = std::ranges::find(lowered->inputs, kind, &kn::InputSlot::kind);
        ASSERT_NE(found, lowered->inputs.end());
        EXPECT_EQ(found->bytes, found->read * found->mask_rows * (f32 ? 4 : 2));
        EXPECT_EQ(found->mask_rows, 5U);
        EXPECT_EQ(found->cells.block, 4U);
        EXPECT_EQ(step.graph.tensor(found->tensor).format.encoding, encoding);
      }
      plan->regions.clear();
      const auto position_input =
          std::ranges::find(step.inputs, co::InputKind::kPositions, &co::StepInput::kind);
      ASSERT_NE(position_input, step.inputs.end());
      position_input->sections =
          static_cast<std::uint8_t>(sections + 1);  // Inconsistent with the root's shape.
      const kn::LowerInput wrong_generator{*plan, step, shape, addresses};
      EXPECT_FALSE(kg::LowerStep(wrong_generator, registry, Device()));
    }
  }
}

TEST(GgmlLowerQwen38Test, QsaPrepTokenRowsComeFromTheLogicalHeadStrides) {
  constexpr std::uint32_t d = 128, heads = 24, rows = 17;
  for (const bool interleaved : {false, true}) {
    SCOPED_TRACE(interleaved);
    ir::Builder b;
    const auto root_shape =
        interleaved ? ir::ShapeOf({2 * d * heads, rows}) : ir::ShapeOf({d, heads, rows});
    const auto input = b.Input(ir::Dense(llmp::format::Encoding::kF32, root_shape));
    ir::TensorId x = input;
    if (interleaved) {
      const std::uint64_t row = 2ULL * d * heads * sizeof(float);
      x = b.View(input, ir::ShapeOf({d, heads, rows}),
                 {sizeof(float), 2ULL * d * sizeof(float), row, row * rows}, 0);
    }
    const auto norm = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({d})));
    co::StepContext context(b, {{.rows = rows, .past = 7000, .read_cells = 7168, .outputs = rows}},
                            false);
    const auto positions = context.Positions(4);
    ir::NormRopeParams params{.eps = 1e-6f};
    params.rope.mode = ir::RopeMode::kInterleavedMulti;
    params.rope.dims = 64;
    params.rope.sections = {16, 16, 16, 16};
    const std::array sources{x, norm, positions};
    b.Output(b.Fused(ir::FusedKind::kRmsNormMulRope, sources, params)[0]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << llmp::test_support::Failed(graph, [](const auto& error) {
                            return error.detail;
                          }).value_or("");
    co::StepGraph step{
        .graph = std::move(*graph), .inputs = context.TakeInputs(), .weights = {}, .state = {}};
    step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
    step.inputs.push_back({.tensor = norm, .kind = co::InputKind::kFeatures});
    const pl::StepShape shape{
        .segments = {{.rows = rows, .past = 7000, .read_cells = 7168, .outputs = rows}}};
    std::vector<ir::TensorId> staged;
    for (const auto& in : step.inputs) staged.push_back(in.tensor);
    const auto registry = PlanningRegistry();
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                         {.staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, [](const auto& error) {
                           return error.detail;
                         }).value_or("");
    const kn::Addresses addresses{};
    const kn::LowerInput lower_input{*plan, step, shape, addresses};
    auto lowered = kg::LowerStep(lower_input, registry, Device());
    ASSERT_TRUE(lowered) << llmp::test_support::Failed(lowered, [](const auto& error) {
                              return error.detail;
                            }).value_or("");
    std::size_t found = 0;
    for (const auto* node : lowered->nodes) {
      if (node->op != GGML_OP_CUSTOM || kg::LlmpOpOf(node) != kg::LlmpOp::kQsaPrep) continue;
      ++found;
      EXPECT_EQ(kg::LlmpOpInt(node, 3), rows);
      EXPECT_EQ(node->ne[2], rows);
      EXPECT_EQ(node->src[0]->ne[1], rows);
      EXPECT_EQ(node->src[0]->nb[1], std::uint64_t{interleaved ? 2U : 1U} * d * heads * 4);
      EXPECT_EQ(node->src[2]->ne[0], 4 * rows);
    }
    EXPECT_EQ(found, 1U);
  }
}

TEST(GgmlLowerQwen38Test, ScaledSiluLoweringRetainsTheOriginalScale) {
  for (const float scale : {0.3F, -1.0F, 0.0F, -0.0F, 1.0F / 17.0F}) {
    ir::Builder b;
    const auto x = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({13, 7})));
    const std::array sources{x};
    const std::array encodings{llmp::format::Encoding::kBF16};
    b.Output(b.Fused(ir::FusedKind::kScaledUnary, sources, ir::ScaledUnaryParams{.scale = scale},
                     encodings)[0]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    co::StepGraph step{.graph = std::move(*graph),
                       .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures}},
                       .weights = {},
                       .state = {}};
    const pl::StepShape shape{.segments = {{.rows = 7, .outputs = 7}}};
    const auto registry = PlanningRegistry();
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                         {.staged = std::vector<ir::TensorId>{x},
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, [](const auto& e) {
                           return e.detail;
                         }).value_or("");
    const kn::Addresses addresses{};
    const kn::LowerInput input{*plan, step, shape, addresses};
    auto lowered = kg::LowerStep(input, registry, Device());
    ASSERT_TRUE(lowered) << llmp::test_support::Failed(lowered, [](const auto& e) {
                              return e.detail;
                            }).value_or("");
    std::size_t found = 0;
    for (const auto* node : lowered->nodes) {
      if (kg::LlmpOpOf(node) != kg::LlmpOp::kHcLo) continue;
      ++found;
      EXPECT_EQ(std::bit_cast<std::uint32_t>(kg::LlmpOpEps(node)),
                std::bit_cast<std::uint32_t>(scale));
    }
    EXPECT_EQ(found, 1U);
  }
}

TEST(GgmlLowerQwen38Test, HcFoldCapabilitiesUseVectorAndStorageBounds) {
  const auto* fold = kg::CapabilityOf(kg::kHcMixBf16Name);
  ASSERT_NE(fold, nullptr);
  ir::HcFoldParams p{.streams = 9};
  std::array inputs{
      ex::OperandFormat{
          .operand = 0, .encoding = llmp::format::Encoding::kBF16, .ne = {384 * 9, 21, 1, 1}},
      ex::OperandFormat{
          .operand = 1, .encoding = llmp::format::Encoding::kBF16, .ne = {384 * 9, 21, 1, 1}}};
  ex::CapabilityQuery q{.operands = inputs, .arch = 121, .params = std::as_bytes(std::span(&p, 1))};
  EXPECT_TRUE(fold->accepts(q));
  inputs[0].encoding = inputs[1].encoding = llmp::format::Encoding::kF16;
  EXPECT_TRUE(fold->accepts(q));
  inputs[1].encoding = llmp::format::Encoding::kBF16;
  EXPECT_FALSE(fold->accepts(q));
  inputs[0].encoding = llmp::format::Encoding::kBF16;
  p.prepared = true;
  p.rounded = true;
  EXPECT_TRUE(fold->accepts(q));
  p.prepared = false;
  p.rounded = true;
  EXPECT_TRUE(fold->accepts(q));
  p.prepared = true;
  p.rounded = true;
  inputs[0].ne[0] = inputs[1].ne[0] = ((1U << 20) + 128U) * 9ULL;
  EXPECT_FALSE(fold->accepts(q));
  p.prepared = false;
  p.rounded = false;
  EXPECT_TRUE(fold->accepts(q));
  p.rounded = true;
  EXPECT_TRUE(fold->accepts(q));
  p.prepared = true;
  p.rounded = true;
  inputs[0].ne[0] = inputs[1].ne[0] = 384 * 9;
  inputs[0].ne[0] += 1;
  EXPECT_FALSE(fold->accepts(q));
  inputs[0].ne[0] = UINT64_MAX;
  EXPECT_FALSE(fold->accepts(q));
  inputs[0].ne[0] = 384 * 9;
  inputs[0].ne[1] = UINT64_MAX;
  EXPECT_FALSE(fold->accepts(q));
}

TEST(GgmlLowerQwen38Test, NamedInvariantBf16RecipeLowersToTheConcreteVectorSchedule) {
  ir::Builder b;
  const ir::WeightRef ref{.role = 1};
  const auto weight =
      b.Weight(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({1152, 16})), ref);
  const auto input = b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({1152, 2})));
  b.Output(b.MatMul(weight, input));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph);
  co::StepGraph step{.graph = std::move(*graph),
                     .inputs = {{.tensor = input, .kind = co::InputKind::kFeatures}},
                     .weights = {{.tensor = weight,
                                  .ref = ref,
                                  .parts = {{"weight", llmp::format::PartRole::kData}}}},
                     .state = {}};
  const auto registry = PlanningRegistry();
  const pl::Policy policy{.row_invariant = true};
  auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                       {.staged = std::vector{input}, .written = &kg::WrittenBytes});
  ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, &pl::PlanFailure::detail).value_or("");
  const pl::StepShape shape{};
  const kn::Addresses addresses{};
  auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
  ASSERT_TRUE(lowered)
      << llmp::test_support::Failed(lowered, &kg::KernelFailure::detail).value_or("");
  const auto selected = std::ranges::find(lowered->plan.steps, kg::kGemvBf16InvariantName,
                                          &kg::PlanStep::implementation);
  ASSERT_NE(selected, lowered->plan.steps.end());
  ASSERT_EQ(selected->nodes.size(), 1U);
  const auto* product = selected->nodes[0];
  EXPECT_TRUE(kg::CheckGemvBf16Vector(product));
  EXPECT_TRUE(kg::GemvBf16Wide(product));
  EXPECT_TRUE(kg::UsesGemvBf16Vector(product));
  auto weight_view = *product->src[0];
  auto forged = *product;
  forged.src[0] = &weight_view;
  weight_view.view_src = product->src[0];
  EXPECT_FALSE(kg::CheckGemvBf16Vector(&forged));
  weight_view.view_src = nullptr;
  weight_view.op = GGML_OP_RESHAPE;
  EXPECT_FALSE(kg::CheckGemvBf16Vector(&forged));
}

TEST(GgmlLowerQwen38Test, InvariantBf16CompanionRejectsWholeWeightReshapes) {
  for (const bool reshape : {false, true}) {
    ir::Builder b;
    const auto leaf =
        b.Weight(ir::Dense(llmp::format::Encoding::kBF16,
                           reshape ? ir::ShapeOf({576, 32}) : ir::ShapeOf({1152, 16})),
                 {.role = 1});
    const auto weight = reshape ? b.Reshape(leaf, ir::ShapeOf({1152, 16})) : leaf;
    const auto input = b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({1152, 2})));
    const auto output = b.MatMul(weight, input);
    b.Output(output);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    const auto binding = pl::BindingOf(*graph, weight);
    ASSERT_EQ(binding.source, ex::OperandSource::kWholeWeight);
    ASSERT_EQ(graph->tensor(weight).is_view(), reshape);
    const auto registry = PlanningRegistry();
    const auto device = Gb10();
    const pl::Policy policy{};
    const pl::SelectionView selection(registry, device, policy, false, false);
    const std::array sources{&graph->tensor(weight), &graph->tensor(input)};
    const std::array outputs{&graph->tensor(output)};
    const std::array bindings{binding, ex::OperandBinding{}};
    const ir::ProductParams params{};
    EXPECT_EQ(selection.HasRowInvariantCandidate(ir::Primitive(ir::Op::kMatMul), sources, outputs,
                                                 std::as_bytes(std::span(&params, 1)), bindings),
              !reshape);
  }
}

TEST(GgmlLowerQwen38Test, ScalarPreparationFundsInverseScalesAndAllOutputViews) {
  for (const bool combine : {false, true}) {
    constexpr std::int64_t width = 31, streams = 9, rows = 3;
    ir::Builder b;
    const auto x =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, streams, rows})));
    const auto norm =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width * streams})));
    const auto inject =
        b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({width * streams, streams})));
    const auto prior =
        combine ? b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, rows})))
                : ir::TensorId{};
    const auto logits =
        combine ? b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({streams, rows})))
                : ir::TensorId{};
    const std::array sources{x, norm, inject, prior, logits};
    const std::array encodings{llmp::format::Encoding::kBF16, llmp::format::Encoding::kF32,
                               llmp::format::Encoding::kF32};
    const auto outputs = b.Fused(ir::FusedKind::kHcPrep, sources,
                                 ir::HcNormPostParams{.eps = 0.03F, .streams = streams},
                                 std::span(encodings).first(combine ? 3 : 2));
    for (std::size_t i = 0; i < outputs.n; ++i) b.Output(outputs[i]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
    std::vector<ir::TensorId> staged;
    for (const auto input : sources) {
      if (!input.valid()) continue;
      staged.push_back(input);
      step.inputs.push_back({.tensor = input, .kind = co::InputKind::kFeatures});
    }
    const auto registry = PlanningRegistry();
    const pl::StepShape shape{.segments = {{.rows = rows, .outputs = rows}}};
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), {},
                         {.staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, &pl::PlanFailure::detail).value_or("");
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered)
        << llmp::test_support::Failed(lowered, &kg::KernelFailure::detail).value_or("");
    const kg::HcPrepLayout layout{
        .width = width, .hc = streams, .t = rows, .combine = combine, .inject = true};
    EXPECT_EQ(layout.bytes(), layout.inverse() + streams * rows * sizeof(float));
    std::size_t found = 0;
    for (const auto& physical : lowered->physical_roots) {
      if (physical.operation != ir::Fused(ir::FusedKind::kHcPrep)) continue;
      ++found;
      EXPECT_EQ(physical.bytes, layout.bytes());
      EXPECT_LE(physical.offset + physical.bytes, lowered->extent);
      EXPECT_EQ(kg::WrittenBytes(plan->graph, physical.root), layout.bytes());
    }
    EXPECT_EQ(found, 1U);
    const auto selected = std::ranges::find(lowered->plan.steps, kg::kHcPrepScalarName,
                                            &kg::PlanStep::implementation);
    ASSERT_NE(selected, lowered->plan.steps.end());
    ASSERT_EQ(selected->nodes.size(), 1U);
    const auto* blob = selected->nodes[0];
    EXPECT_EQ(ggml_nbytes(blob), layout.bytes());
    EXPECT_TRUE(kg::CheckHcPrepSchedule(blob, false));
    for (const auto* output : lowered->keep) {
      if (output->view_src != blob) continue;
      EXPECT_LE(output->view_offs + ggml_nbytes(output), layout.inverse());
    }
  }
}

TEST(GgmlLowerQwen38Test, HcPreparationUsesStorageAndScheduleBounds) {
  for (const auto [width, hc, rows] :
       std::array<std::array<std::uint64_t, 3>, 7>{{{2560, 4, 1},
                                                    {4, 1, 3},
                                                    {31, 9, 3},
                                                    {4097, 17, 2},
                                                    {1, 1, 65537},
                                                    {std::uint64_t{INT32_MAX} + 1, 1, 1},
                                                    {1, 1, std::uint64_t{INT32_MAX} + 1}}}) {
    for (const bool combine : {false, true}) {
      for (const bool inject : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << width << "/" << hc << "/" << rows << "/" << combine << "/" << inject);
        const bool vector = kg::HcPrepVectorExtents(width, hc, rows);
        const auto* capability = kg::CapabilityOf(vector ? kg::kHcPrepName : kg::kHcPrepScalarName);
        const auto* other = kg::CapabilityOf(vector ? kg::kHcPrepScalarName : kg::kHcPrepName);
        ASSERT_NE(capability, nullptr);
        ASSERT_NE(other, nullptr);
        ir::HcNormPostParams params{.eps = 0.0F, .streams = static_cast<std::uint32_t>(hc)};
        std::vector inputs{ex::OperandFormat{.operand = 0, .ne = {width, hc, rows, 1}},
                           ex::OperandFormat{.operand = 1, .ne = {width * hc, 1, 1, 1}}};
        if (inject)
          inputs.push_back({.operand = 2,
                            .encoding = llmp::format::Encoding::kBF16,
                            .ne = {width * hc, hc, 1, 1}});
        if (combine) {
          inputs.push_back({.operand = 3, .ne = {width, rows, 1, 1}});
          inputs.push_back({.operand = 4, .ne = {hc, rows, 1, 1}});
        }
        inputs.push_back({.operand = ex::kOutputOperand,
                          .encoding = llmp::format::Encoding::kBF16,
                          .ne = {width * hc, rows, 1, 1}});
        std::uint8_t output = ex::kOutputOperand + 1;
        if (inject) inputs.push_back({.operand = output++, .ne = {hc, rows, 1, 1}});
        if (combine) inputs.push_back({.operand = output, .ne = {width, hc, rows, 1}});
        const ex::CapabilityQuery q{
            .operands = inputs, .arch = 121, .params = std::as_bytes(std::span(&params, 1))};
        EXPECT_TRUE(capability->accepts(q));
        EXPECT_FALSE(other->accepts(q));
        for (auto& input : inputs) {
          const auto element = input.encoding == llmp::format::Encoding::kBF16 ? 2U : 4U;
          input.memory = ex::OperandMemory{.root_alignment = 256};
          std::uint64_t stride = element;
          for (std::size_t axis = 0; axis < 4; ++axis) {
            input.memory->nb[axis] = stride;
            stride *= input.ne[axis];
          }
        }
        EXPECT_TRUE(capability->accepts(q));
        for (auto& input : inputs) {
          const auto saved = input;
          for (const auto axis : {1U, 3U}) {
            input.memory->nb[axis] += 4;
            EXPECT_FALSE(capability->accepts(q));
            input = saved;
          }
          input.memory->view_offset = 1;
          EXPECT_FALSE(capability->accepts(q));
          input = saved;
          input.ne[0] += 1;
          EXPECT_FALSE(capability->accepts(q));
          input = saved;
          input.encoding = llmp::format::Encoding::kI32;
          EXPECT_FALSE(capability->accepts(q));
          input = saved;
        }
        for (const float eps : {-1.0F, std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()}) {
          params.eps = eps;
          EXPECT_FALSE(capability->accepts(q));
        }
        params.eps = 0;
        ++params.streams;
        EXPECT_FALSE(capability->accepts(q));
      }
    }
  }
  EXPECT_FALSE(kg::HcPrepExtents(0, 1, 1, false, false));
  EXPECT_FALSE(kg::HcPrepExtents(1, 0, 1, false, false));
  EXPECT_FALSE(kg::HcPrepExtents(1, 1, 0, false, false));
  EXPECT_FALSE(kg::HcPrepExtents(UINT64_MAX, 1, 1, false, false));
  EXPECT_FALSE(kg::HcPrepExtents(INT64_MAX / 4, 1, 1, true, false));
  EXPECT_FALSE(kg::HcPrepExtents(1, std::uint64_t{1} << 32, 1, false, true));
  EXPECT_EQ((kg::HcPrepLayout{.width = INT64_MAX, .hc = 2, .t = 1}).bytes(), UINT64_MAX);
}

TEST(GgmlLowerQwen38Test, HcF32CapabilitiesUseStorageAndParameterBounds) {
  const auto* norm = kg::CapabilityOf(kg::kHcNormName);
  const auto* mix = kg::CapabilityOf(kg::kHcMixName);
  ASSERT_NE(norm, nullptr);
  ASSERT_NE(mix, nullptr);
  constexpr std::array<std::array<std::uint64_t, 3>, 5> shapes{
      {{1, 1, 1},
       {257, 17, 3},
       {4097, 9, 65536},
       {1, 65536, 1},
       {std::uint64_t{INT32_MAX} + 1, 9, 1}}};
  for (const auto [width, streams, rows] : shapes) {
    std::array inputs{ex::OperandFormat{.operand = 0, .ne = {width, streams, rows, 1}},
                      ex::OperandFormat{.operand = 1, .ne = {width * streams, 1, 1, 1}},
                      ex::OperandFormat{.operand = 2, .ne = {width * streams, rows, 1, 1}}};
    ir::NormParams np{.eps = 0.03F};
    ex::CapabilityQuery q{.operands = std::span(inputs).first(2),
                          .arch = 121,
                          .params = std::as_bytes(std::span(&np, 1))};
    EXPECT_TRUE(norm->accepts(q));
    for (float eps :
         {-1.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
      np.eps = eps;
      EXPECT_FALSE(norm->accepts(q));
    }
    ir::HcFoldParams mp{.streams = static_cast<std::uint32_t>(streams), .eps = 0.03F};
    q.operands = inputs;
    q.params = std::as_bytes(std::span(&mp, 1));
    EXPECT_TRUE(mix->accepts(q));
    mp.eps = -1;
    EXPECT_FALSE(mix->accepts(q));
    mp.eps = 0;
    mp.prepared = true;
    EXPECT_FALSE(mix->accepts(q));
    mp.prepared = false;
    inputs[2].ne[0] -= 1;
    EXPECT_FALSE(mix->accepts(q));
  }
  EXPECT_FALSE(kg::HcNormExtents(0, 2, 1));
  EXPECT_FALSE(kg::HcNormExtents(1, 0, 1));
  EXPECT_FALSE(kg::HcNormExtents(1, 1, 0));
  EXPECT_FALSE(kg::HcNormExtents(UINT64_MAX, 2, 1));
  EXPECT_FALSE(kg::HcNormExtents(INT64_MAX / 4, 2, 1));
  EXPECT_TRUE(kg::HcNormExtents(INT64_MAX / 4, 1, 1));
  EXPECT_FALSE(kg::HcNormExtents(INT64_MAX / 4, 1, 2));
}

TEST(GgmlLowerQwen38Test, HcF32CapabilitiesMatchKnownPhysicalStorage) {
  for (const int kind : {0, 1, 2}) {
    SCOPED_TRACE(kind);
    const bool fold = kind == 2;
    const auto* capability = kg::CapabilityOf(fold ? kg::kHcMixName : kg::kHcNormName);
    ASSERT_NE(capability, nullptr);
    std::vector inputs{ex::OperandFormat{.operand = 0, .ne = {257, 9, 3, 1}},
                       ex::OperandFormat{.operand = 1, .ne = {257 * 9, 1, 1, 1}}};
    if (fold) inputs.push_back({.operand = 2, .ne = {257 * 9, 3, 1, 1}});
    inputs.push_back(
        {.operand = ex::kOutputOperand,
         .encoding = kind == 1 ? llmp::format::Encoding::kBF16 : llmp::format::Encoding::kF32,
         .ne = {fold ? 257U : 257U * 9, 3, 1, 1}});
    const ir::NormParams np{.eps = 0.03F};
    const ir::HcFoldParams fp{.streams = 9, .eps = 0.03F};
    const ex::CapabilityQuery q{
        .operands = inputs,
        .arch = 121,
        .params = fold ? std::as_bytes(std::span(&fp, 1)) : std::as_bytes(std::span(&np, 1))};
    EXPECT_TRUE(capability->accepts(q));  // Unknown descriptors remain hypothetical.
    for (auto& input : inputs) {
      const std::uint64_t bytes = input.encoding == llmp::format::Encoding::kBF16 ? 2 : 4;
      input.memory = ex::OperandMemory{.root_alignment = 256};
      std::uint64_t stride = bytes;
      for (std::size_t axis = 0; axis < 4; ++axis) {
        input.memory->nb[axis] = stride;
        stride *= input.ne[axis];
      }
    }
    EXPECT_TRUE(capability->accepts(q));
    for (auto& input : inputs) {
      SCOPED_TRACE(input.operand);
      const auto saved = input;
      // A padded live axis and a noncanonical singleton/dead axis.
      for (const std::size_t axis : {std::size_t{1}, std::size_t{3}}) {
        input.memory->nb[axis] += 4;
        EXPECT_FALSE(capability->accepts(q));
        input = saved;
      }
      input.memory->view_offset = 1;
      EXPECT_FALSE(capability->accepts(q));
      input = saved;
      input.memory->root_alignment = 1;
      EXPECT_FALSE(capability->accepts(q));
      input = saved;
      input.layout = llmp::format::Layout::kGgmlBlocks;
      EXPECT_FALSE(capability->accepts(q));
      input = saved;
      input.memory->is_view = true;
      input.memory->view_offset = input.encoding == llmp::format::Encoding::kBF16 ? 2 : 4;
      EXPECT_TRUE(capability->accepts(q));  // Packed aligned subviews need no copy.
      input = saved;
    }
  }
}

TEST(GgmlLowerQwen38Test, QsaIndexerCapabilityChecksShapesStorageAndScratchBounds) {
  const auto* capability = kg::CapabilityOf("llmp.qsa.topk_attn");
  ASSERT_NE(capability, nullptr);
  ir::BlockSparseAttnParams params{.width = 7, .ratio = 4};
  for (const auto [d, heads] :
       {std::pair{1U, 1U}, {33U, 3U}, {96U, 7U}, {128U, 4U}, {513U, 2U}, {640U, 5U}}) {
    std::array operands{
        ex::OperandFormat{.operand = 0, .ne = {256, 4, 17, 1}},
        ex::OperandFormat{
            .operand = 1, .encoding = llmp::format::Encoding::kF16, .ne = {256, 128, 2, 1}},
        ex::OperandFormat{
            .operand = 2, .encoding = llmp::format::Encoding::kF16, .ne = {256, 128, 2, 1}},
        ex::OperandFormat{.operand = 3, .ne = {d, heads, 17, 1}},
        ex::OperandFormat{
            .operand = 4, .encoding = llmp::format::Encoding::kBF16, .ne = {d, 32, 1, 1}},
        ex::OperandFormat{.operand = 8, .ne = {1024, 17, 1, 1}}};
    const ex::CapabilityQuery query{
        .operands = operands, .arch = 121, .params = std::as_bytes(std::span(&params, 1))};
    ASSERT_TRUE(capability->accepts(query));
    for (const std::size_t index : {3U, 4U}) {
      auto& operand = operands[index];
      const auto saved = operand;
      operand.memory = ex::OperandMemory{.root_alignment = 256};
      std::uint64_t stride = index == 3 ? 4 : 2;
      for (std::size_t axis = 0; axis < 4; ++axis) {
        operand.memory->nb[axis] = stride;
        stride *= operand.ne[axis];
      }
      EXPECT_TRUE(capability->accepts(query));
      for (std::size_t axis = 0; axis < 4; ++axis) {
        operand.memory->nb[axis] += 4;
        EXPECT_FALSE(capability->accepts(query));
        operand.memory->nb[axis] -= 4;
      }
      operand.memory->is_view = true;
      operand.memory->view_offset = 16;
      EXPECT_TRUE(capability->accepts(query));
      operand.memory->view_offset = 2;
      EXPECT_FALSE(capability->accepts(query));
      operand = saved;
      operand.ne[0] = 0;
      EXPECT_FALSE(capability->accepts(query));
      operand = saved;
      operand.ne[3] = 2;
      EXPECT_FALSE(capability->accepts(query));
      operand = saved;
    }
    operands[3].ne[1] = std::uint64_t{INT32_MAX} + 1;
    EXPECT_FALSE(capability->accepts(query));
    operands[3].ne[1] = heads;
    operands[3].ne[2]++;
    EXPECT_FALSE(capability->accepts(query));
  }
  kg::QsaTopKLayout layout{.t = 17, .n_blocks = 8193, .width = 7, .ratio = 4, .d = 513, .heads = 5};
  ASSERT_TRUE(layout.valid());
  EXPECT_EQ(layout.pairs() - layout.query(), kg::QsaTopKLayout::Align(17ULL * 513 * 5 * 2));
  for (const auto [d, heads] : {std::pair<std::int64_t, std::int64_t>{0, 1},
                                {-1, 1},
                                {1, 0},
                                {INT32_MAX, INT32_MAX},
                                {INT64_MAX, 1}}) {
    layout.d = d;
    layout.heads = heads;
    EXPECT_FALSE(layout.valid());
  }
}

TEST(GgmlLowerQwen38Test, QsaAttentionAcceptsGeneralHeadSizesAndRatios) {
  const auto* capability = kg::CapabilityOf("llmp.qsa.topk_attn");
  ASSERT_NE(capability, nullptr);
  ir::BlockSparseAttnParams params{.width = 7, .ratio = 4};

  for (const std::uint64_t d : {64ULL, 128ULL, 192ULL}) {
    constexpr std::uint64_t heads = 24ULL;
    constexpr std::uint64_t kv = 1ULL;  // heads / kv = 24 > 16
    constexpr std::uint64_t t = 17ULL;
    std::array operands{
        ex::OperandFormat{.operand = 0, .ne = {d, heads, t, 1}},
        ex::OperandFormat{
            .operand = 1, .encoding = llmp::format::Encoding::kF16, .ne = {d, 128, kv, 1}},
        ex::OperandFormat{
            .operand = 2, .encoding = llmp::format::Encoding::kF16, .ne = {d, 128, kv, 1}},
        ex::OperandFormat{.operand = 3, .ne = {128, 4, t, 1}},
        ex::OperandFormat{
            .operand = 4, .encoding = llmp::format::Encoding::kBF16, .ne = {128, 32, 1, 1}},
        ex::OperandFormat{.operand = 8, .ne = {d * heads, t, 1, 1}}};
    const ex::CapabilityQuery query{
        .operands = operands, .arch = 121, .params = std::as_bytes(std::span(&params, 1))};
    EXPECT_TRUE(capability->accepts(query));

    // Q8_0 KV cache
    operands[1].encoding = llmp::format::Encoding::kQ8_0;
    operands[1].layout = llmp::format::Layout::kGgmlBlocks;
    operands[2].encoding = llmp::format::Encoding::kQ8_0;
    operands[2].layout = llmp::format::Layout::kGgmlBlocks;
    EXPECT_TRUE(capability->accepts(query));
  }

  // Q8_0 rejects d % 32 != 0
  {
    constexpr std::uint64_t d = 48ULL;
    constexpr std::uint64_t heads = 2ULL;
    constexpr std::uint64_t kv = 1ULL;
    constexpr std::uint64_t t = 17ULL;
    std::array operands{
        ex::OperandFormat{.operand = 0, .ne = {d, heads, t, 1}},
        ex::OperandFormat{.operand = 1,
                          .encoding = llmp::format::Encoding::kQ8_0,
                          .layout = llmp::format::Layout::kGgmlBlocks,
                          .ne = {d, 128, kv, 1}},
        ex::OperandFormat{.operand = 2,
                          .encoding = llmp::format::Encoding::kQ8_0,
                          .layout = llmp::format::Layout::kGgmlBlocks,
                          .ne = {d, 128, kv, 1}},
        ex::OperandFormat{.operand = 3, .ne = {128, 4, t, 1}},
        ex::OperandFormat{
            .operand = 4, .encoding = llmp::format::Encoding::kBF16, .ne = {128, 32, 1, 1}},
        ex::OperandFormat{.operand = 8, .ne = {d * heads, t, 1, 1}}};
    const ex::CapabilityQuery query{
        .operands = operands, .arch = 121, .params = std::as_bytes(std::span(&params, 1))};
    EXPECT_FALSE(capability->accepts(query));

    // But F16 accepts d = 48
    operands[1].encoding = llmp::format::Encoding::kF16;
    operands[1].layout = llmp::format::Layout::kDense;
    operands[2].encoding = llmp::format::Encoding::kF16;
    operands[2].layout = llmp::format::Layout::kDense;
    EXPECT_TRUE(capability->accepts(query));

    std::vector<ex::OperandFormat> operands_with_out(operands.begin(), operands.end());
    operands_with_out.push_back(
        ex::OperandFormat{.operand = ex::kOutputOperand, .ne = {d * heads, t, 1, 1}});
    const ex::CapabilityQuery query_with_out{
        .operands = operands_with_out, .arch = 121, .params = std::as_bytes(std::span(&params, 1))};
    EXPECT_TRUE(capability->accepts(query_with_out));

    operands_with_out.back().ne[0] += 1;
    const ex::CapabilityQuery query_bad_out{
        .operands = operands_with_out, .arch = 121, .params = std::as_bytes(std::span(&params, 1))};
    EXPECT_FALSE(capability->accepts(query_bad_out));

    // Rejects non-finite scale and softcap, accepts sparse_any
    auto bad_params = params;
    bad_params.attn.scale = std::numeric_limits<float>::infinity();
    EXPECT_FALSE(capability->accepts(ex::CapabilityQuery{
        .operands = operands, .arch = 121, .params = std::as_bytes(std::span(&bad_params, 1))}));
    bad_params = params;
    bad_params.attn.softcap = 1.0F;
    EXPECT_FALSE(capability->accepts(ex::CapabilityQuery{
        .operands = operands, .arch = 121, .params = std::as_bytes(std::span(&bad_params, 1))}));
    bad_params = params;
    bad_params.attn.sparse_any = true;
    EXPECT_TRUE(capability->accepts(ex::CapabilityQuery{
        .operands = operands, .arch = 121, .params = std::as_bytes(std::span(&bad_params, 1))}));

    // Rejects cells != n_blocks * ratio
    operands[1].ne[1] = 124;
    operands[2].ne[1] = 124;
    EXPECT_FALSE(capability->accepts(query));
    operands[1].ne[1] = 128;
    operands[2].ne[1] = 128;

    // Rejects mismatched K/V cache row strides or unaligned cache rows
    operands[1].memory =
        ex::OperandMemory{.nb = {2, d * kv * 2, d * 2, d * kv * 2 * 128}, .root_alignment = 256};
    operands[2].memory = operands[1].memory;
    EXPECT_TRUE(capability->accepts(query));
    operands[2].memory->nb[1] += 2;
    EXPECT_FALSE(capability->accepts(query));
    operands[2].memory = operands[1].memory;
    operands[1].memory->view_offset = 2;
    EXPECT_FALSE(capability->accepts(query));
  }
}

TEST(GgmlLowerQwen38Test, QsaStreamingRefusesMalformedPhysicalNodesAndAliases) {
  auto arena = kg::TensorArena::Create(64);
  ASSERT_TRUE(arena);
  auto* c = arena->context();
  std::uint64_t address = 1ULL << 40;
  const auto bind = [&](ggml_tensor* node) {
    address += 1ULL << 30;
    kg::TensorArena::Bind(node, address);
    return node;
  };
  constexpr std::int64_t d = 513, heads = 3, rows = 7, ratio = 37;
  auto* x = bind(ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * d * heads, rows));
  auto* weight = bind(ggml_new_tensor_1d(c, GGML_TYPE_F32, d));
  auto* positions = bind(ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * rows));
  kg::QsaStreamingParams params{
      .eps = 1e-6F, .theta_scale = 0.9F, .dims = 128, .offset = 4, .step = 2 * d};
  auto* prep = bind(kg::QsaPrepStreaming(c, x, weight, positions, d, heads, params));
  ASSERT_TRUE(kg::CheckQsaPrepSchedule(prep, true));
  EXPECT_FALSE(kg::CheckQsaPrepSchedule(prep, false));
  const auto saved = *prep;
  prep->data = x->data;
  EXPECT_FALSE(kg::CheckQsaPrep(prep));
  *prep = saved;
  prep->ne[1] = INT64_MAX;
  EXPECT_FALSE(kg::CheckQsaPrep(prep));
  *prep = saved;
  prep->ne[2] = INT32_MAX;
  EXPECT_FALSE(kg::CheckQsaPrep(prep));
  *prep = saved;
  const auto saved_x = *x;
  x->nb[1] = UINT64_MAX;
  EXPECT_FALSE(kg::CheckQsaPrep(prep));
  *x = saved_x;
  // A current pointer alone does not prove a view is within its parent.
  auto* parent =
      bind(ggml_new_tensor_1d(c, GGML_TYPE_I8, static_cast<std::int64_t>(ggml_nbytes(x))));
  x->view_src = parent;
  x->view_offs = 0;
  x->data = parent->data;
  ASSERT_TRUE(kg::CheckQsaPrep(prep));
  --parent->ne[0];
  EXPECT_FALSE(kg::CheckQsaPrep(prep));
  ++parent->ne[0];
  x->data = static_cast<char*>(parent->data) + 4;
  EXPECT_FALSE(kg::CheckQsaPrep(prep));
  *x = saved_x;
  auto* raw = bind(ggml_new_tensor_2d(c, GGML_TYPE_F32, d, 5 * ratio));
  auto* blocks = bind(ggml_new_tensor_2d(c, GGML_TYPE_BF16, d, 5));
  auto* logical_positions = bind(ggml_new_tensor_1d(c, GGML_TYPE_I32, rows));
  auto* block_positions = bind(ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * 5));
  params.step = ratio;
  auto* pool = bind(
      kg::QsaPoolStreaming(c, raw, blocks, weight, logical_positions, block_positions, params));
  ASSERT_TRUE(kg::CheckQsaPoolSchedule(pool, true));
  EXPECT_FALSE(kg::CheckQsaPoolSchedule(pool, false));
  const auto saved_weight = *weight;
  // The pool reads weight[i], so a measurable vector is insufficient:
  // a zero stride declares only one float, while a padded stride skips values.
  for (const std::size_t stride : {0U, 8U}) {
    weight->nb[0] = stride;
    EXPECT_FALSE(kg::CheckQsaPool(pool));
  }
  *weight = saved_weight;
  auto* weight_parent = bind(ggml_new_tensor_1d(c, GGML_TYPE_I8, 4));
  weight->view_src = weight_parent;
  weight->view_offs = 0;
  weight->data = weight_parent->data;
  weight->nb[0] = 0;
  EXPECT_FALSE(kg::CheckQsaPool(pool));
  weight->nb[0] = sizeof(float);
  weight_parent->ne[0] = d * 4;
  ASSERT_TRUE(kg::CheckQsaPool(pool));
  --weight_parent->ne[0];
  EXPECT_FALSE(kg::CheckQsaPool(pool));
  *weight = saved_weight;
  const auto saved_blocks = *blocks;
  for (const auto* operand : {raw, weight, logical_positions, block_positions, pool}) {
    blocks->data = operand->data;
    EXPECT_FALSE(kg::CheckQsaPool(pool));
  }
  *blocks = saved_blocks;
  raw->ne[1] = INT64_MAX;
  EXPECT_FALSE(kg::CheckQsaPool(pool));
  raw->ne[1] = 5 * ratio;
  auto* block_parent =
      bind(ggml_new_tensor_1d(c, GGML_TYPE_I8, static_cast<std::int64_t>(ggml_nbytes(blocks))));
  blocks->view_src = block_parent;
  blocks->data = block_parent->data;
  ASSERT_TRUE(kg::CheckQsaPool(pool));
  --block_parent->ne[0];
  EXPECT_FALSE(kg::CheckQsaPool(pool));
  for (const auto step : {0U, std::uint32_t{INT32_MAX} + 1}) {
    params.step = step;
    EXPECT_FALSE(kg::QsaStreamingScalars(params, d));
  }
  params.step = ratio;
  params.offset = UINT32_MAX;
  EXPECT_FALSE(kg::QsaStreamingScalars(params, d));
}

TEST(GgmlLowerQwen38Test, QsaStreamingCapabilitiesKeepActualRotationAndStorageBounds) {
  const auto* prep = kg::CapabilityOf(kg::kQsaPrepStreamingName);
  const auto* pool = kg::CapabilityOf(kg::kQsaPoolStreamingName);
  ASSERT_NE(prep, nullptr);
  ASSERT_NE(pool, nullptr);
  ir::NormRopeParams norm{.eps = 1e-6F};
  norm.rope.mode = ir::RopeMode::kInterleavedMulti;
  norm.rope.dims = 128;
  norm.rope.sections = {3, 5, 7, 11};
  std::array operands{
      ex::OperandFormat{.operand = 0, .ne = {513, 3, 7, 1}},
      ex::OperandFormat{.operand = 1, .ne = {513, 1, 1, 1}},
      ex::OperandFormat{
          .operand = 2, .encoding = llmp::format::Encoding::kI32, .ne = {28, 1, 1, 1}}};
  ex::CapabilityQuery query{
      .operands = operands, .arch = 121, .params = std::as_bytes(std::span(&norm, 1))};
  ASSERT_TRUE(prep->accepts(query));
  const auto original = norm;
  for (int mutation = 0; mutation < 8; ++mutation) {
    norm = original;
    if (mutation == 0) norm.rope.dims = 514;
    if (mutation == 1) norm.rope.offset = UINT32_MAX;
    if (mutation == 2) norm.rope.inverse = true;
    if (mutation == 3) norm.rope.table = true;
    if (mutation == 4) norm.rope.rotated_dims = 64;
    if (mutation == 5) norm.rope.ext_factor = 1.0F;
    if (mutation == 6) norm.rope.base = std::numeric_limits<float>::infinity();
    if (mutation == 7) norm.eps = -1.0F;
    EXPECT_FALSE(prep->accepts(query));
  }
  norm = original;
  operands[0].ne[1] = INT64_MAX;
  EXPECT_FALSE(prep->accepts(query));
  operands[0].ne = {513, 3, 7, 1};
  operands[0].memory = ex::OperandMemory{.nb = {4, 2052, 6156, 43092}, .view_offset = 4};
  EXPECT_FALSE(prep->accepts(query));
  ir::BlockPoolParams pooled{.eps = 1e-6F, .ratio = 37, .rope = original.rope};
  const std::array pool_operands{
      ex::OperandFormat{.operand = 0, .ne = {513, 185, 1, 1}},
      ex::OperandFormat{
          .operand = 1, .encoding = llmp::format::Encoding::kBF16, .ne = {513, 5, 1, 1}},
      ex::OperandFormat{.operand = 2, .ne = {513, 1, 1, 1}},
      ex::OperandFormat{
          .operand = 5, .encoding = llmp::format::Encoding::kI32, .ne = {28, 1, 1, 1}}};
  query.operands = pool_operands;
  query.params = std::as_bytes(std::span(&pooled, 1));
  EXPECT_TRUE(pool->accepts(query));
  for (const auto ratio : {0U, 36U, UINT32_MAX}) {
    pooled.ratio = ratio;
    EXPECT_FALSE(pool->accepts(query));
  }
}

TEST(GgmlLowerQwen38Test, FastCapabilitiesPreserveTheOperationsParameters) {
  const ex::Capability* lo = kg::CapabilityOf(kg::kHcLoName);
  ASSERT_NE(lo, nullptr);
  ASSERT_NE(lo->accepts, nullptr);
  ir::ScaledUnaryParams unary;
  const std::array lo_inputs{ex::OperandFormat{.operand = 0, .ne = {13, 7, 1, 1}}};
  ex::CapabilityQuery q{
      .operands = lo_inputs, .arch = 121, .params = std::as_bytes(std::span(&unary, 1))};
  for (const std::uint32_t streams : {1U, 2U, 3U, 4U, 8U, 9U, 17U}) {
    unary.scale = 1.0F / static_cast<float>(streams);
    EXPECT_TRUE(lo->accepts(q));
  }
  for (const float scale : {0.3F, 0.0F, -1.0F, 1.0F / 9.0F}) {
    unary.scale = scale;
    EXPECT_TRUE(lo->accepts(q));
  }
  for (const float scale :
       {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    unary.scale = scale;
    EXPECT_FALSE(lo->accepts(q));
  }

  const ex::Capability* prep = kg::CapabilityOf(kg::kQsaPrepName);
  const ex::Capability* pool = kg::CapabilityOf(kg::kQsaPoolName);
  ASSERT_NE(prep, nullptr);
  ASSERT_NE(pool, nullptr);
  ir::NormRopeParams norm;
  norm.rope.mode = ir::RopeMode::kInterleavedMulti;
  norm.rope.dims = 64;
  const std::array operands{ex::OperandFormat{.operand = 0, .ne = {128, 4, 3, 1}},
                            ex::OperandFormat{.operand = 2}, ex::OperandFormat{.operand = 5}};
  q.operands = operands;
  q.params = std::as_bytes(std::span(&norm, 1));
  EXPECT_TRUE(prep->accepts(q));
  ir::BlockPoolParams pooled{.ratio = 16, .rope = norm.rope};
  q.params = std::as_bytes(std::span(&pooled, 1));
  EXPECT_TRUE(pool->accepts(q));
  const ir::RopeParams plain = norm.rope;
  for (std::uint32_t change = 0; change < 6; ++change) {
    norm.rope = plain;
    switch (change) {
      case 0:
        norm.rope.inverse = true;
        break;
      case 1:
        norm.rope.table = true;
        break;
      case 2:
        norm.rope.offset = 2;
        break;
      case 3:
        norm.rope.scale = 0.5F;
        break;
      case 4:
        norm.rope.ext_factor = 1.0F;
        break;
      case 5:
        norm.rope.attn_factor = 2.0F;
        break;
    }
    q.params = std::as_bytes(std::span(&norm, 1));
    EXPECT_FALSE(prep->accepts(q));
    pooled.rope = norm.rope;
    q.params = std::as_bytes(std::span(&pooled, 1));
    EXPECT_FALSE(pool->accepts(q));
  }
}

// The validator sees the actual unchanged lower result in both address modes.
// A refusal destroys an unsubmitted program; it never provides a replacement.
class ValidationProgram final : public kn::StepProgram {
 public:
  ValidationProgram(std::uint32_t& destroyed, std::uint32_t& positioned)
      : destroyed_(destroyed), positioned_(positioned) {}
  ~ValidationProgram() override { ++destroyed_; }
  std::uint64_t scratch_bytes() const override { return 0; }
  std::uint64_t host_bytes() const override { return sizeof(*this); }
  std::uint64_t launches() const override { return 0; }
  std::span<const kn::InputSlot> inputs() const override { return {}; }
  std::span<const kn::OutputSlot> outputs() const override { return {}; }
  std::span<const kn::TensorUse> tensors() const override { return {}; }
  std::expected<void, kn::StepFailure> Bind(kn::StepLaunch&) override { return {}; }
  std::expected<void, kn::StepFailure> Position(std::span<const std::uint32_t>) override {
    ++positioned_;
    return {};
  }
  std::expected<void, kn::StepFailure> Run(kn::StepLaunch&,
                                           llmp::providers::NativeStream) const override {
    return std::unexpected(kn::StepFailure{.detail = "validation control never executes"});
  }

 private:
  std::uint32_t& destroyed_;
  std::uint32_t& positioned_;
};

struct ValidationFunding {
  std::uint64_t control_bytes = 0, capacity = 0, used = 0;
  std::uint32_t charges = 0, releases = 0;
  bool Charge(std::uint64_t bytes) {
    if (used > capacity || bytes > capacity - used) return false;
    used += bytes;
    ++charges;
    return true;
  }
  void Release(std::uint64_t bytes) {
    EXPECT_LE(control_bytes, used);
    if (used < control_bytes) return;
    EXPECT_LE(bytes, used - control_bytes);
    if (bytes <= used - control_bytes) used -= bytes;
    ++releases;
  }
};

TEST(GgmlLowerQwen38Test, ReadOnlyValidationSeesRealProgramAndRefusesBothAddressModes) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const auto& im = ImportOf(fx::Form::kCutlass);
  auto registry = PlanningRegistry();
  std::uint32_t lowers = 0, validations = 0, destroyed = 0, positioned = 0;
  bool refuse = false, lower_refuses = false;
  const kn::StepProgram* produced = nullptr;
  // This fake lowerer allocates no native arena. Its real report loan borrows
  // the reviewed compiler inventory for the actual planned graph; the payer
  // and its shared control blocks have their own explicit fixture payment.
  constexpr auto control_bytes =
      sizeof(ValidationFunding) + sizeof(kn::ConstructionFunder) + 2 * 64;
  static_assert(llmp::test_support::compiler_inventory::GraphBytes(
                    ir::Graph::kMaxNodes, ir::Graph::kMaxTensors) <= UINT64_MAX - control_bytes);
  auto funding = std::make_shared<ValidationFunding>();
  funding->control_bytes = funding->capacity = funding->used = control_bytes;
  auto payer = std::make_shared<kn::ConstructionFunder>(kn::ConstructionFunder{
      .charge = [funding](std::uint64_t bytes) { return funding->Charge(bytes); },
      .release = [funding](std::uint64_t bytes) { funding->Release(bytes); }});
  kn::Addresses addresses{};
  pl::StepShape shape{.phase = pl::Phase::kScore,
                      .segments = {{.rows = 2, .read_cells = 256, .outputs = 2}}};
  auto source = llmp::engine::ComponentStepSource::Create(
      {.spec = &*im.spec,
       .bindings = {.tensors = im.source.tensors, .state = &im.layouts.front()},
       .slots = 1,
       .policy = im.policy,
       .backend = {.registry = &registry,
                   .device = Gb10(),
                   .written = kg::WrittenBytes,
                   .lower = [&](const kn::LowerInput& input)
                       -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> {
                     ++lowers;
                     if (lower_refuses) return std::unexpected("real lower refused");
                     funding->capacity =
                         control_bytes +
                         llmp::test_support::compiler_inventory::GraphBytes(
                             input.plan.graph.nodes().size(), input.plan.graph.tensor_count());
                     auto result = std::make_unique<ValidationProgram>(destroyed, positioned);
                     produced = result.get();
                     return result;
                   },
                   .construction_funder = payer},
       .validate_program = [&](const kn::LowerInput& input,
                               const kn::StepProgram& program) -> std::expected<void, std::string> {
         ++validations;
         EXPECT_EQ(&program, produced);
         EXPECT_EQ(input.addresses.activations, addresses.activations);
         EXPECT_EQ(input.token->shape, shape);
         EXPECT_EQ(input.token->step.graph.tensor(input.token->step.logits).shape().ne[0],
                   fam::Qwen38Flash().vocab);
         if (refuse) return std::unexpected("full-head observer refused");
         return {};
       }});
  ASSERT_TRUE(source) << (source ? "" : source.error());
  for (const auto base : {std::uint64_t{0}, std::uint64_t{1} << 42U}) {
    addresses.activations = base;
    refuse = false;
    {
      auto accepted = (*source)->Build(shape, addresses);
      ASSERT_TRUE(accepted) << (accepted ? "" : accepted.error());
      EXPECT_GT(funding->used, control_bytes);
      EXPECT_LE(funding->used, funding->capacity);
      // The paid report decorator forwards to that same validated program.
      EXPECT_TRUE((*accepted)->Position({}));
      EXPECT_GT((*accepted)->host_bytes(), produced->host_bytes());
      EXPECT_EQ(destroyed, validations - 1);
    }
    EXPECT_EQ(funding->used, control_bytes);
    refuse = true;
    auto rejected = (*source)->Build(shape, addresses);
    ASSERT_FALSE(rejected);
    EXPECT_EQ(rejected.error(), "full-head observer refused");
    EXPECT_EQ(funding->used, control_bytes);
  }
  EXPECT_EQ(lowers, 4U);
  EXPECT_EQ(validations, 4U);
  EXPECT_EQ(destroyed, 4U);
  EXPECT_EQ(positioned, 2U);
  lower_refuses = true;
  auto rejected = (*source)->Build(shape, addresses);
  ASSERT_FALSE(rejected);
  EXPECT_EQ(rejected.error(), "real lower refused");
  EXPECT_EQ(validations, 4U);
  EXPECT_EQ(funding->used, control_bytes);
  EXPECT_EQ(funding->charges, 2U);
  EXPECT_EQ(funding->releases, funding->charges);
}

// Actual component emission and selection, with synthetic reserved addresses:
// no model payload, device allocation or dispatch is needed to prove eligibility.
TEST(GgmlLowerQwen38Test, ReservedWeightFactsSelectTypedProductsAndRejectBrokenPromises) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const auto& im = ImportOf(fx::Form::kCutlass);
  auto spec = *im.spec;
  spec.stages.front().layers.resize(fam::Qwen38Flash().ple_layer + 1);
  auto layout = co::StageLayoutUniform(spec, 0, kContext, kMaxRows, kExtent);
  ASSERT_TRUE(layout) << layout.error();
  auto policy = im.policy;
  ASSERT_EQ(std::erase(policy.enabled, "owner_row_invariant"), 1U);
  policy.disabled.emplace_back("owner_row_invariant");
  pl::Canonicalize(policy);
  auto device = Gb10();
  for (const auto n : {512U, 2560U, 10240U})
    device.tuned.push_back({.implementation = kg::kMulMatVecFRows,
                            .rows = 8,
                            .k = 2560,
                            .n = n,
                            .output_encoding = llmp::format::Encoding::kF32});
  const auto registry = PlanningRegistry();
  pl::StepShape shape{.phase = pl::Phase::kScore, .segments = {}, .read_align = 256};
  for (std::uint8_t owner = 0; owner < 4; ++owner)
    shape.segments.push_back({.slot = owner, .rows = 2, .read_cells = 256, .outputs = 2});
  // Positive measuring/bound; unknown; malformed; broken binding; unrelated
  // WeightRef; wrong PartRole; zero actual address in either mode; and valid
  // facts without tuning or with a mismatched output-typed tuning record.
  // No negative changes the selection predicate.
  for (int mode = 0; mode < 11; ++mode) {
    SCOPED_TRACE(mode);
    auto selected_device = device;
    if (mode == 9) selected_device.tuned.clear();
    if (mode == 10)
      for (auto& tune : selected_device.tuned) tune.output_encoding = llmp::format::Encoding::kF16;
    bool lowered = false;
    std::map<std::pair<ir::WeightRef, llmp::format::PartRole>, std::uint64_t> bases;
    kn::Addresses addresses{};
    addresses.activation_alignment = kExtent;
    addresses.weight = [&](const ir::WeightRef& ref, llmp::format::PartRole part) {
      if (mode == 7 || mode == 8) return std::uint64_t{0};
      const auto key = std::pair{ref, part};
      auto [at, inserted] = bases.emplace(key, 0);
      if (inserted) at->second = (std::uint64_t{1} << 45) + bases.size() * (std::uint64_t{1} << 32);
      return at->second + (mode == 4 ? 2U : 0U);
    };
    if (mode != 2) {
      addresses.weight_alignment = [&](const ir::WeightRef& ref, llmp::format::PartRole part) {
        if (mode == 5 && ref.stage != 99) return std::uint64_t{0};
        if (mode == 6 && part != llmp::format::PartRole::kBlockScales) return std::uint64_t{0};
        return mode == 3 ? std::uint64_t{3} : kExtent;
      };
    }
    addresses.state = [](const ir::StateRef& ref) {
      return (std::uint64_t{1} << 52) + std::uint64_t{ref.segment} * (std::uint64_t{1} << 38) +
             std::uint64_t{ref.layer} * (std::uint64_t{1} << 32) +
             std::uint64_t{ref.tensor} * (std::uint64_t{1} << 26);
    };
    if (mode == 1 || mode == 8) {
      addresses.activations = std::uint64_t{1} << 58;
      addresses.activation_bytes = std::uint64_t{1} << 32;
    }
    auto source = llmp::engine::ComponentStepSource::Create(
        {.spec = &spec,
         .bindings = {.tensors = im.source.tensors, .state = &*layout},
         .slots = 4,
         .policy = policy,
         .backend = {
             .registry = &registry,
             .device = selected_device,
             .written = kg::WrittenBytes,
             .within = kg::WithinRoot,
             .lower = [&](const kn::LowerInput& input)
                 -> std::expected<std::unique_ptr<kn::StepProgram>, std::string> {
               lowered = true;
               std::set<std::uint64_t> selected_widths;
               for (const auto& selected : input.plan.steps) {
                 if (registry.at(selected.implementation).name != kg::kMulMatVecFRows) continue;
                 for (const auto id : selected.nodes) {
                   const auto& node = input.plan.graph.node(id);
                   EXPECT_EQ(node.key, ir::Primitive(ir::Op::kMatMul));
                   const auto& weight = input.plan.graph.tensor(node.src[0]);
                   const auto& x = input.plan.graph.tensor(node.src[1]);
                   const auto& y = input.plan.graph.tensor(node.out[0]);
                   EXPECT_EQ(weight.format.encoding, llmp::format::Encoding::kBF16);
                   EXPECT_EQ(x.format.encoding, llmp::format::Encoding::kF32);
                   EXPECT_EQ(y.format.encoding, llmp::format::Encoding::kF32);
                   EXPECT_EQ(x.ne(1), 8U);
                   EXPECT_EQ(weight.ne(0), 2560U);
                   EXPECT_EQ(node.Params<ir::ProductParams>().accumulate, ir::Accumulate::kDefault);
                   selected_widths.insert(weight.ne(1));
                 }
               }
               const std::set<std::uint64_t> expected =
                   mode < 2 ? std::set<std::uint64_t>{512, 2560, 10240} : std::set<std::uint64_t>{};
               EXPECT_EQ(selected_widths, expected);
               auto physical = kg::LowerStep(
                   input, registry, Device(),
                   {.expert_stride = [&](const ir::WeightRef& ref) -> std::uint64_t {
                     return ref.stage == 0 && ref.expert_array && ref.layer < im.stride.size()
                                ? im.stride[ref.layer]
                                : 0;
                   }});
               EXPECT_TRUE(physical) << (physical ? "" : physical.error().detail);
               if (physical) {
                 const auto count = std::ranges::count_if(
                     physical->plan.steps,
                     [](const auto& step) { return step.implementation == kg::kMulMatVecFRows; });
                 EXPECT_EQ(count, mode < 2 ? fam::Qwen38Flash().ple_layer + 3 : 0);
               }
               return std::unexpected("observed reserved-weight selection");
             }}});
    ASSERT_TRUE(source) << source.error();
    auto result = (*source)->Build(shape, addresses);
    ASSERT_FALSE(result);
    EXPECT_EQ(lowered, mode != 3 && mode != 4 && mode != 7 && mode != 8);
    if (mode == 3 || mode == 4 || mode == 7 || mode == 8)
      EXPECT_NE(result.error().find("alignment"), std::string::npos);
    else
      EXPECT_EQ(result.error(), "observed reserved-weight selection");
  }
}

// J1c: what a lowering binds and launches, descriptor by descriptor (each
// one's operation, type, shape, strides, parameters, sources and address),
// with its plan's steps, tensor uses, inputs and outputs.
struct Binding {
  std::vector<std::string> descriptors;
  std::vector<std::string> steps;
  std::vector<std::string> uses;
  bool operator==(const Binding&) const = default;
};
Binding BindingOf(const kg::LoweredStep& step) {
  Binding out;
  std::vector<const kg::PhysicalTensor*> order;
  for (const auto& p : step.physical_tensors) order.push_back(&p);
  std::ranges::sort(order, {}, &kg::PhysicalTensor::id);
  const auto id = [&step](const ggml_tensor* t) -> std::int64_t {
    if (t == nullptr) return -1;
    const auto* p = kg::PhysicalTensorOf(step, t);
    return p != nullptr ? static_cast<std::int64_t>(p->id) : -2;
  };
  for (const auto* p : order) {
    const ggml_tensor* t = p->descriptor;
    std::string text =
        std::format("{} {} [{},{},{},{}] [{},{},{},{}] view {}+{} @{:#x} (",
                    static_cast<int>(t->op), static_cast<int>(t->type), t->ne[0], t->ne[1],
                    t->ne[2], t->ne[3], t->nb[0], t->nb[1], t->nb[2], t->nb[3], id(t->view_src),
                    t->view_offs, reinterpret_cast<std::uintptr_t>(t->data));
    for (const ggml_tensor* src : t->src) text += std::format(" {}", id(src));
    text += " )";
    for (const auto v : t->op_params) text += std::format(" {}", v);
    out.descriptors.push_back(std::move(text));
  }
  for (const auto& s : step.plan.steps) {
    std::string text = std::format("{} {}:", s.implementation, s.lane);
    for (const ggml_tensor* n : s.nodes) text += std::format(" {}", id(n));
    out.steps.push_back(std::move(text));
  }
  for (const auto& u : step.tensors)
    out.uses.push_back(
        std::format("use {:#x} {} {}", u.address, u.bytes, static_cast<int>(u.role)));
  for (const auto& in : step.inputs)
    out.uses.push_back(std::format("in {:#x} {}", in.device_address, in.bytes));
  for (const auto* list : {&step.outputs, &step.retained})
    for (const auto& o : *list)
      out.uses.push_back(std::format("out {:#x} {} {}", o.device_address, o.bytes, o.segment));
  for (const auto& save : step.saves)
    out.uses.push_back(std::format("save {} {} {} {}", save.what, save.layer, save.scratch_offset,
                                   save.scratch_bytes));
  return out;
}

}  // namespace

// J1c (kernels/common/step_program.h Rebind): Qwen3.8's steps with the MTP
// drafter, lowered for one slot assignment and rebound to another, bind
// exactly what lowering them for that assignment binds: a verify's saves
// (Addresses::save, an owner's rows of each commit buffer), a commit's
// saved rows (its external leaves), the drafter's borrowed target state and
// the state the target writes for the drafter, alone and joined; rebound
// back, what they first bound. ComponentsQwen2 covers the dense case.
TEST(GgmlLowerQwen38Test, RebindBindsWhatLoweringForTheOtherSlotsBinds) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  const Import& im = ImportOf(fx::Form::kCutlass);
  ASSERT_TRUE(im.mtp());
  const ex::Registry registry = PlanningRegistry();
  const auto& layouts = im.layouts_mtp;
  // Synthetic, nonoverlapping addresses (never accessed), reservation aligned.
  constexpr std::uint64_t kWeights = 1ULL << 45, kActivations = 1ULL << 42;
  constexpr std::uint64_t kState = 1ULL << 50, kSlotStride = 1ULL << 42, kStageStride = 1ULL << 40;
  constexpr std::uint64_t kSaves = 1ULL << 54, kBufferStride = 1ULL << 40;
  constexpr std::uint64_t kOwnerStride = 1ULL << 34;
  constexpr std::uint32_t kSlots = 4;
  std::map<std::pair<ir::WeightRef, llmp::format::PartRole>, std::uint64_t> weights;
  std::map<std::tuple<std::uint32_t, std::uint16_t, std::string>, std::uint64_t> buffers;
  const auto addresses_for = [&](const pl::StepShape& shape) {
    std::vector<std::uint8_t> owners;
    for (const auto& s : shape.segments) owners.push_back(s.slot);
    kn::Addresses a;
    a.weight = [&weights](const ir::WeightRef& ref, llmp::format::PartRole part) {
      const auto at = weights.try_emplace({ref, part}, kWeights + (weights.size() << 32U)).first;
      return at->second;
    };
    a.state = [&layouts, owners](const ir::StateRef& ref) -> std::uint64_t {
      if (ref.segment >= owners.size() || ref.stage >= layouts.size()) return 0;
      const std::uint64_t slot = kState + (owners[ref.segment] * kSlotStride);
      for (const auto& item : layouts[ref.stage].items)
        if (item.layer == ref.layer && item.tensor == ref.tensor)
          return slot + (ref.stage * kStageStride) + item.offset;
      for (const auto& borrowed : layouts[ref.stage].borrowed) {
        if (borrowed.layer != ref.layer || borrowed.tensor != ref.tensor) continue;
        const auto* item = md::BorrowedItem(layouts[0], borrowed);
        return item != nullptr ? slot + item->offset : 0;
      }
      return 0;
    };
    a.save_rows = std::uint64_t{kDraftRows + 1} * kSlots;
    a.save = [&buffers, owners](std::uint32_t layer, std::uint16_t component, std::string_view what,
                                std::uint8_t segment) -> std::uint64_t {
      if (segment != ir::kJoinedSegment && segment >= owners.size()) return 0;
      const auto at =
          buffers.try_emplace({layer, component, std::string(what)}, buffers.size()).first;
      const std::uint64_t owner = segment == ir::kJoinedSegment ? 0 : owners[segment];
      return kSaves + (at->second * kBufferStride) + (owner * kOwnerStride);
    };
    a.activations = kActivations;
    a.activation_bytes = 1ULL << 36;
    a.activation_alignment = kExtent;
    return a;
  };
  const auto with_slots = [](pl::StepShape shape, const std::vector<std::uint8_t>& slots) {
    std::size_t i = 0;
    for (const auto slot : slots) shape.segments.at(i++).slot = slot;
    return shape;
  };
  // A step of `owners` (past, rows), as SeveralOwnersStepsLower makes them.
  const auto wave = [&](Kind kind, std::vector<std::pair<std::uint32_t, std::uint32_t>> owners) {
    const Case c{.kind = kind, .past = owners[0].first, .rows = owners[0].second};
    pl::StepShape shape = StepShapeOf(im, c);
    shape.segments.clear();
    for (std::size_t s = 0; s < owners.size(); ++s) {
      const auto [past, rows] = owners[s];
      const bool head = kind != Kind::kPrefillPass;
      shape.segments.push_back(
          {.slot = static_cast<std::uint8_t>(s),
           .rows = rows,
           .past = past,
           .read_cells = std::min<std::uint32_t>((past + rows + 255) / 256 * 256, im.cells),
           .outputs = !head                   ? 0
                      : kind == Kind::kVerify ? rows
                                              : 1,
           .want_head = head,
           .greedy = kind == Kind::kDraft || kind == Kind::kVerify});
    }
    return std::pair{c, shape};
  };
  struct Commit {
    std::optional<co::StepGraph> step;
    std::optional<pl::StepPlan> plan;
    std::optional<kg::LoweredStep> lowered;
  };
  const auto commit = [&](const pl::StepShape& kept) -> Commit {
    std::vector<const md::StateLayoutDerived*> stages;
    for (const auto& l : layouts) stages.push_back(&l);
    const std::vector<std::span<const co::BoundTensor>> tables{im.source.tensors,
                                                               im.mtp_source.tensors};
    Commit out;
    auto step = co::BuildCommit(*im.spec_mtp, 0, kept,
                                {.tensors = im.source.tensors,
                                 .state = &layouts[0],
                                 .stages = stages,
                                 .artifacts = tables});
    EXPECT_TRUE(step.has_value()) << step.error();
    if (!step) return out;
    out.step.emplace(std::move(*step));
    auto plan = pl::Plan(out.step->graph.Clone(), registry, Gb10(), im.policy,
                         {.capturable = true,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &kept});
    EXPECT_TRUE(plan.has_value()) << (plan ? "" : plan.error().detail);
    if (!plan) return out;
    out.plan.emplace(std::move(*plan));
    const auto addresses = addresses_for(kept);
    const kn::LowerInput input{*out.plan, *out.step, kept, addresses, kContext};
    auto lowered = kg::LowerStep(input, registry, Device(), {.device_masks = true});
    EXPECT_TRUE(lowered.has_value()) << (lowered ? "" : lowered.error().detail);
    if (lowered) out.lowered.emplace(std::move(*lowered));
    return out;
  };
  // Each case's step lowered for `from` and for `to`, the first rebound to
  // `to` and back.
  const auto check = [&](kg::LoweredStep& step, const kg::LoweredStep& fresh,
                         const pl::StepShape& from, const pl::StepShape& to, bool saves) {
    ASSERT_TRUE(step.rebinding.complete);
    ASSERT_FALSE(step.rebinding.leaves.empty());
    if (saves) EXPECT_TRUE(std::ranges::any_of(step.rebinding.leaves, &kg::RebindLeaf::save));
    const Binding original = BindingOf(step), expected = BindingOf(fresh);
    ASSERT_NE(original, expected);
    ASSERT_EQ(original.descriptors.size(), expected.descriptors.size());
    ASSERT_EQ(original.steps, expected.steps);  // the slots change no decision
    const auto table = kg::RebindTable(step, addresses_for(to));
    ASSERT_TRUE(table) << table.error().detail;
    const auto moved = kg::Rebind(step, *table);
    ASSERT_TRUE(moved) << moved.error().detail;
    const Binding rebound = BindingOf(step);
    EXPECT_EQ(rebound.uses, expected.uses);
    for (std::size_t i = 0; i < rebound.descriptors.size(); ++i)
      ASSERT_EQ(rebound.descriptors[i], expected.descriptors[i]) << "descriptor " << i;
    const auto back = kg::RebindTable(step, addresses_for(from));
    ASSERT_TRUE(back) << back.error().detail;
    ASSERT_TRUE(kg::Rebind(step, *back));
    EXPECT_EQ(BindingOf(step), original);
  };
  struct StepCase {
    Kind kind;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> owners;
    std::vector<std::uint8_t> to;
  };
  const std::vector<StepCase> cases{
      {Kind::kVerify, {{40, kDraftRows + 1}}, {3}},
      {Kind::kVerify, {{40, kDraftRows + 1}, {700, kDraftRows + 1}}, {2, 0}},
      {Kind::kStreams, {{40, 5}, {500, 5}}, {1, 3}},
      {Kind::kDraft, {{40, kDraftRows + 1}}, {2}},
      {Kind::kDraft, {{40, kDraftRows + 1}, {500, 1}}, {3, 1}},
      {Kind::kPrefillPass, {{40, 2}, {500, 7}}, {2, 3}},
  };
  for (const StepCase& sc : cases) {
    const auto [c, from] = wave(sc.kind, sc.owners);
    const auto to = with_slots(from, sc.to);
    SCOPED_TRACE(std::format("{}, {} owners", c.Name(), from.segments.size()));
    const auto from_addresses = addresses_for(from), to_addresses = addresses_for(to);
    Lowered first = Lower(im, c, registry, nullptr, &from, {}, {}, &from_addresses);
    ASSERT_TRUE(first.lowered.has_value()) << first.refusal;
    const Lowered fresh = Lower(im, c, registry, nullptr, &to, {}, {}, &to_addresses);
    ASSERT_TRUE(fresh.lowered.has_value()) << fresh.refusal;
    check(*first.lowered, *fresh.lowered, from, to, sc.kind == Kind::kVerify);
  }
  for (const std::uint32_t owners : {1U, 2U}) {
    SCOPED_TRACE(std::format("commit, {} owners", owners));
    pl::StepShape kept;
    kept.phase = pl::Phase::kVerify;
    for (std::uint32_t s = 0; s < owners; ++s)
      kept.segments.push_back({.slot = static_cast<std::uint8_t>(s),
                               .rows = 2,
                               .past = 40 + s,
                               .read_cells = 256,
                               .outputs = 0,
                               .want_head = false});
    const auto to = owners == 1 ? with_slots(kept, {2}) : with_slots(kept, {3, 1});
    Commit first = commit(kept);
    ASSERT_TRUE(first.lowered.has_value());
    const Commit fresh = commit(to);
    ASSERT_TRUE(fresh.lowered.has_value());
    check(*first.lowered, *fresh.lowered, kept, to, true);
  }
}

TEST(GgmlLowerQwen38Test, GdnGatesCapabilityUsesRepresentableShapes) {
  using llmp::format::Encoding;
  const ex::Capability* cap = kg::CapabilityOf(kg::kGdnGatesName);
  ASSERT_NE(cap, nullptr);
  ASSERT_NE(cap->accepts, nullptr);
  constexpr std::array<std::array<std::uint64_t, 2>, 5> shapes = {
      {{48, 1}, {1, 17}, {37, 19}, {257, 17}, {513, 1}}};
  for (const auto& [heads, rows] : shapes) {
    SCOPED_TRACE(std::format("heads={} rows={}", heads, rows));
    std::array operands{ex::OperandFormat{.operand = 0,
                                          .encoding = Encoding::kF32,
                                          .layout = llmp::format::Layout::kDense,
                                          .ne = {heads, rows, 1, 1}},
                        ex::OperandFormat{.operand = 1,
                                          .encoding = Encoding::kF32,
                                          .layout = llmp::format::Layout::kDense,
                                          .ne = {heads, rows, 1, 1}},
                        ex::OperandFormat{.operand = 2,
                                          .encoding = Encoding::kF32,
                                          .layout = llmp::format::Layout::kDense,
                                          .ne = {heads, 1, 1, 1}},
                        ex::OperandFormat{.operand = 3,
                                          .encoding = Encoding::kF32,
                                          .layout = llmp::format::Layout::kDense,
                                          .ne = {heads, 1, 1, 1}},
                        ex::OperandFormat{.operand = ex::kOutputOperand,
                                          .encoding = Encoding::kF32,
                                          .layout = llmp::format::Layout::kDense,
                                          .ne = {1, heads, rows, 1}},
                        ex::OperandFormat{.operand = ex::kOutputOperand + 1,
                                          .encoding = Encoding::kF32,
                                          .layout = llmp::format::Layout::kDense,
                                          .ne = {1, heads, rows, 1}}};
    ex::CapabilityQuery q{.op = cap->op, .operands = operands, .arch = 121};
    EXPECT_TRUE(cap->accepts(q));
    for (auto& operand : operands) {
      const auto saved = operand;
      for (std::size_t dim = 0; dim < 4; ++dim) {
        for (const auto bad : {std::uint64_t{0}, std::numeric_limits<std::uint64_t>::max()}) {
          operand.ne[dim] = bad;
          EXPECT_FALSE(cap->accepts(q));
          operand = saved;
        }
      }
      operand.encoding = Encoding::kBF16;
      EXPECT_FALSE(cap->accepts(q));
      operand = saved;
      operand.ne[0] += 1;
      EXPECT_FALSE(cap->accepts(q));
      operand = saved;
    }
    q.operands = std::span(operands).first(5);
    EXPECT_FALSE(cap->accepts(q));
  }
  constexpr auto max_values =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / (2 * sizeof(float));
  EXPECT_TRUE(kg::GdnGatesShapeFits(1, max_values));
  EXPECT_FALSE(kg::GdnGatesShapeFits(1, max_values + 1));
  EXPECT_FALSE(kg::GdnGatesShapeFits(max_values, 2));
}

// GDNP3: llmp.gdn.gate_products is a speed-only fusion: GB10 (arch 121) takes
// 1..16 rows (decode_vec, exact F32 x) for F16, BF16, and F32 weights, and from
// kGdnGateProductsRows rows (tiled MMA prefill) for F16 weights only (BF16
// prefill failed prereg-4's FP8 depth cell; F32 has no tiled MMA kernel);
// sm_86 takes from kGdnGateProductsSm86Rows over F16 weights only. Both
// products must share one weight type.
TEST(GgmlLowerQwen38Test, GdnGateProductsCapabilitySelectsOnlyWhereItWon) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const ex::Capability* cap = kg::CapabilityOf(kg::kGdnGateProductsName);
  ASSERT_NE(cap, nullptr);
  ASSERT_NE(cap->accepts, nullptr);
  const auto operand = [](std::uint8_t at, Encoding encoding, std::array<std::uint64_t, 4> ne) {
    return ex::OperandFormat{
        .operand = at, .encoding = encoding, .layout = Layout::kDense, .ne = ne};
  };
  const auto accepts = [&](std::uint32_t arch, Encoding weights, std::uint64_t rows,
                           std::optional<Encoding> second = std::nullopt) {
    constexpr std::uint64_t k = 5120, heads = 48;
    const Encoding other = second.value_or(weights);
    const std::array operands{operand(0, Encoding::kF32, {k, rows, 1, 1}),
                              operand(1, weights, {k, heads, 1, 1}),
                              operand(2, other, {k, heads, 1, 1}),
                              operand(3, Encoding::kF32, {heads, 1, 1, 1}),
                              operand(4, Encoding::kF32, {heads, 1, 1, 1}),
                              operand(ex::kOutputOperand, Encoding::kF32, {1, heads, rows, 1}),
                              operand(ex::kOutputOperand + 1, Encoding::kF32, {1, heads, rows, 1})};
    return cap->accepts(ex::CapabilityQuery{
        .op = cap->op, .operands = operands, .arch = arch, .features = ex::FeaturesForArch(arch)});
  };
  EXPECT_TRUE(accepts(121, Encoding::kF16, 1024));
  EXPECT_TRUE(accepts(121, Encoding::kF16, 8192));
  // The row threshold: 1..16 take the fused decode vector path on kHwFp8 devices
  // (e.g. GB10, Ada) for F16, BF16, and F32 weights; 17..1,023 lose to unfused.
  for (const Encoding w : {Encoding::kF16, Encoding::kBF16, Encoding::kF32}) {
    EXPECT_TRUE(accepts(121, w, 1));
    EXPECT_TRUE(accepts(121, w, 4));
    EXPECT_TRUE(accepts(121, w, 16));
    EXPECT_FALSE(accepts(121, w, 17));
    EXPECT_FALSE(accepts(121, w, 1023));
  }
  // sm_86 (GDN86): from kGdnGateProductsSm86Rows, F16 weights only.
  // (Only where the build carries sm_86 SASS: the native one, not spark-native.)
  EXPECT_EQ(accepts(86, Encoding::kF16, 2048), kg::CompiledFor(86));
  EXPECT_EQ(accepts(86, Encoding::kF16, 8192), kg::CompiledFor(86));
  EXPECT_FALSE(accepts(86, Encoding::kF16, 2047));
  EXPECT_FALSE(accepts(86, Encoding::kF16, 1024));
  EXPECT_FALSE(accepts(86, Encoding::kBF16, 1));
  EXPECT_FALSE(accepts(86, Encoding::kBF16, 4096));
  EXPECT_FALSE(accepts(86, Encoding::kF32, 1));
  EXPECT_FALSE(accepts(86, Encoding::kF32, 4096));
  // Ada (sm_89, kF16Mma | kHwFp8) and Ampere (sm_80, kF16Mma) inherit capability-gated
  // fast paths whenever SASS is compiled for them; Turing (sm_75, no kF16Mma) is declined.
  EXPECT_EQ(accepts(89, Encoding::kF16, 1024), kg::CompiledFor(89));
  EXPECT_EQ(accepts(89, Encoding::kBF16, 1), kg::CompiledFor(89));
  EXPECT_EQ(accepts(80, Encoding::kF16, 4096), kg::CompiledFor(80));
  EXPECT_FALSE(accepts(75, Encoding::kF16, 4096));
  // BF16 and F32 prefill (t > 16) are declined by default.
  EXPECT_FALSE(accepts(121, Encoding::kBF16, 1024));
  EXPECT_FALSE(accepts(121, Encoding::kBF16, 4096));
  EXPECT_FALSE(accepts(121, Encoding::kF32, 1024));
  EXPECT_FALSE(accepts(121, Encoding::kF32, 4096));
  // Mixed weight types are refused.
  EXPECT_FALSE(accepts(121, Encoding::kF16, 4096, Encoding::kBF16));
  EXPECT_FALSE(accepts(121, Encoding::kBF16, 4, Encoding::kF32));
  EXPECT_FALSE(accepts(121, Encoding::kF16, 4, Encoding::kF32));
}

// GDNP3: the gated norm in llmp.gdn.chunk (params.gate) needs z of the
// attention's shape (F32 or BF16) and an F32 weight of 128, from
// kGdnChunkGateRows rows; an ungated chunk takes neither.
TEST(GgmlLowerQwen38Test, GdnChunkGateCapabilityRequiresItsOperands) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  const ex::Capability* cap = kg::CapabilityOf(kg::kGdnChunkName);
  ASSERT_NE(cap, nullptr);
  ASSERT_NE(cap->accepts, nullptr);
  constexpr std::uint64_t kHk = 2, kHeads = 4, kChannels = ((2 * kHk) + kHeads) * 128;
  const auto operand = [](std::uint8_t at, Encoding encoding, std::array<std::uint64_t, 4> ne) {
    return ex::OperandFormat{
        .operand = at, .encoding = encoding, .layout = Layout::kDense, .ne = ne};
  };
  struct Variant {
    std::uint64_t rows = 1024;
    std::uint8_t gate = 1;
    Encoding z = Encoding::kF32;
    Encoding weight = Encoding::kF32;
    std::array<std::uint64_t, 4> z_ne{128, kHeads, 1024, 1};
    std::array<std::uint64_t, 4> weight_ne{128, 1, 1, 1};
    bool with_gate_operands = true;
    std::uint32_t arch = 121;
    Encoding x = Encoding::kF32;
  };
  const auto accepts = [&](const Variant& v) {
    const ir::GdnChunkParams params{
        .conv = {.eps = 1e-6F, .scale = 0.088F, .qk_channels = 256 * kHk, .head = 128},
        .gate = v.gate,
        .norm_eps = 1e-6F};
    const auto bytes = ir::ToBytes(params);
    std::vector operands{operand(0, v.x, {kChannels, v.rows, 1, 1}),
                         operand(1, Encoding::kF32, {3 * kChannels, 1, 1, 1}),
                         operand(2, Encoding::kF32, {4, kChannels, 1, 1}),
                         operand(3, Encoding::kF32, {1, kHeads, v.rows, 1}),
                         operand(4, Encoding::kF32, {1, kHeads, v.rows, 1}),
                         operand(5, Encoding::kF32, {128, 128, kHeads, 1})};
    if (v.with_gate_operands) {
      operands.push_back(operand(6, v.z, v.z_ne));
      operands.push_back(operand(7, v.weight, v.weight_ne));
    }
    operands.push_back(operand(ex::kOutputOperand, Encoding::kF32, {128, kHeads, v.rows, 1}));
    operands.push_back(operand(ex::kOutputOperand + 1, Encoding::kF32, {128, 128, kHeads, 1}));
    return cap->accepts(ex::CapabilityQuery{.op = cap->op,
                                            .operands = operands,
                                            .arch = v.arch,
                                            .features = ex::FeaturesForArch(v.arch),
                                            .params = bytes});
  };
  EXPECT_TRUE(accepts({}));
  EXPECT_TRUE(accepts({.z = Encoding::kBF16}));
  EXPECT_TRUE(accepts({.rows = 4096, .z_ne = {128, kHeads, 4096, 1}}));
  // z must be F32 or BF16; the weight F32.
  EXPECT_FALSE(accepts({.z = Encoding::kF16}));
  EXPECT_FALSE(accepts({.weight = Encoding::kBF16}));
  EXPECT_FALSE(accepts({.weight = Encoding::kF16}));
  // The weight is 128 values, z is [128, heads, rows].
  EXPECT_FALSE(accepts({.weight_ne = {64, 1, 1, 1}}));
  EXPECT_FALSE(accepts({.weight_ne = {256, 1, 1, 1}}));
  EXPECT_FALSE(accepts({.z_ne = {128, kHeads + 1, 1024, 1}}));
  EXPECT_FALSE(accepts({.z_ne = {128, kHeads, 1023, 1}}));
  EXPECT_FALSE(accepts({.z_ne = {64, kHeads, 1024, 1}}));
  // The gate's operands go with params.gate and each other.
  EXPECT_FALSE(accepts({.with_gate_operands = false}));
  EXPECT_FALSE(accepts({.gate = 3}));
  // Below kGdnChunkGateRows the gate is not selected; the ungated chunk is.
  EXPECT_FALSE(accepts({.rows = 512, .z_ne = {128, kHeads, 512, 1}}));
  EXPECT_TRUE(accepts({.rows = 512, .gate = 0, .with_gate_operands = false}));
  EXPECT_FALSE(accepts({.gate = 0}));
  // sm_86 (GDN86): the ungated form over F32 rows from kGdnChunkSm86Rows;
  // BF16 rows and the gated norm lost its screen, other archs are unscreened.
  const auto sm86 = [](std::uint64_t rows) {
    return Variant{.rows = rows, .gate = 0, .with_gate_operands = false, .arch = 86};
  };
  // (Accepted only where the build carries sm_86 SASS: native, not spark-native.)
  EXPECT_EQ(accepts(sm86(2048)), kg::CompiledFor(86));
  EXPECT_EQ(accepts(sm86(8192)), kg::CompiledFor(86));
  EXPECT_FALSE(accepts(sm86(2047)));
  EXPECT_FALSE(accepts(sm86(1024)));
  auto bf16_rows = sm86(4096);
  bf16_rows.x = Encoding::kBF16;
  EXPECT_FALSE(accepts(bf16_rows));
  EXPECT_FALSE(accepts({.rows = 4096, .z_ne = {128, kHeads, 4096, 1}, .arch = 86}));
  EXPECT_FALSE(
      accepts({.rows = 4096, .z = Encoding::kBF16, .z_ne = {128, kHeads, 4096, 1}, .arch = 86}));
  auto ada = Variant{.rows = 4096, .z_ne = {128, kHeads, 4096, 1}, .arch = 89};
  EXPECT_EQ(accepts(ada), kg::CompiledFor(89));
  auto turing = sm86(4096);
  turing.arch = 75;
  EXPECT_FALSE(accepts(turing));
}

TEST(GgmlLowerQwen38Test, GdnHistoryCapabilityUsesCheckedGeometry) {
  using llmp::format::Encoding;
  const auto* cap = kg::CapabilityOf(kg::kGdnHistoryName);
  ASSERT_NE(cap, nullptr);
  for (const auto taps : {3U, 9U, 14U}) {
    for (const std::uint64_t rows : {1U, taps, taps + 3U}) {
      for (const auto encoding : {Encoding::kF32, Encoding::kBF16}) {
        constexpr std::uint64_t channels = 37;
        const auto params = ir::ToBytes(ir::GdnHistoryParams{.taps = taps});
        std::array operands{ex::OperandFormat{.operand = 0,
                                              .encoding = encoding,
                                              .layout = llmp::format::Layout::kDense,
                                              .ne = {channels, rows, 1, 1}},
                            ex::OperandFormat{.operand = ex::kOutputOperand,
                                              .encoding = Encoding::kF32,
                                              .layout = llmp::format::Layout::kDense,
                                              .ne = {channels * taps, 1, 1, 1}},
                            ex::OperandFormat{.operand = 1,
                                              .encoding = Encoding::kF32,
                                              .layout = llmp::format::Layout::kDense,
                                              .ne = {taps, channels, 1, 1}}};
        ex::CapabilityQuery q{.op = cap->op, .operands = operands, .arch = 121, .params = params};
        EXPECT_TRUE(cap->accepts(q));
        q.operands = std::span(operands).first(2);
        EXPECT_EQ(cap->accepts(q), rows >= taps);
        q.operands = operands;
        for (auto& operand : operands) {
          const auto saved = operand;
          operand.ne[0] = 0;
          EXPECT_FALSE(cap->accepts(q));
          operand = saved;
          operand.ne[0] = UINT64_MAX;
          EXPECT_FALSE(cap->accepts(q));
          operand = saved;
          operand.encoding = Encoding::kI32;
          EXPECT_FALSE(cap->accepts(q));
          operand = saved;
        }
      }
    }
  }
  constexpr auto max = static_cast<std::uint64_t>(INT64_MAX);
  EXPECT_TRUE(kg::GdnHistoryShapeFits(1, max / 2, UINT32_MAX, 2, true));
  EXPECT_FALSE(kg::GdnHistoryShapeFits(1, max / 2 + 1, 1, 2, true));
  EXPECT_TRUE(kg::GdnHistoryShapeFits(max / 4 / 14, 1, 14, 4, true));
  EXPECT_FALSE(kg::GdnHistoryShapeFits(max / 4 / 14 + 1, 1, 14, 4, true));
  EXPECT_FALSE(kg::GdnHistoryShapeFits(1, 1, std::uint64_t{UINT32_MAX} + 1, 4, true));
  EXPECT_FALSE(kg::GdnHistoryShapeFits(1, 1, 0, 4, true));
  EXPECT_FALSE(kg::GdnHistoryShapeFits(1, 1, 1, 1, true));
  EXPECT_TRUE(kg::GdnHistoryNarrowIndices(INT32_MAX - 255U, INT32_MAX - 13U, 14));
  EXPECT_FALSE(kg::GdnHistoryNarrowIndices(INT32_MAX - 254U, 1, 14));
  EXPECT_FALSE(kg::GdnHistoryNarrowIndices(1, INT32_MAX - 12U, 14));
  // Typed owners cannot borrow another owner's old history, including a view.
  for (const bool through_view : {false, true}) {
    ir::Builder b;
    b.SetOwner(0);
    auto history = b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({37 * 14, 1})), {.segment = 0});
    if (through_view) history = b.Reshape(history, ir::ShapeOf({14, 37}));
    b.SetOwner(1);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({37, 1})));
    const auto result = b.Fused(ir::FusedKind::kGdnHistory, std::array{x, history},
                                ir::GdnHistoryParams{.taps = 14})[0];
    b.Output(result);
    EXPECT_FALSE(std::move(b).Finish());
  }
}

TEST(GgmlLowerQwen38Test, GdnHistoryWideLoweringAuthenticatesTheSelectedClosure) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  constexpr std::uint32_t rows = std::uint32_t{INT32_MAX} + 1;
  for (const bool commit : {false, true}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto state = b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({9, 1})), {.segment = 0});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, rows, 1})));
    const auto index = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
    ir::TensorId history;
    if (commit) {
      const auto cat =
          b.Concat(b.Reshape(state, ir::ShapeOf({9, 1, 1})), b.Cont(b.Transpose(x)), 0);
      const std::uint64_t stride = (std::uint64_t{rows} + 9) * 4;
      const auto tail =
          b.View(cat, ir::ShapeOf({9, 1, 1}), {4, stride, stride, stride}, std::uint64_t{rows} * 4);
      history = b.Reshape(b.Cont(tail), ir::ShapeOf({9, 1}));
    } else {
      history = b.Fused(ir::FusedKind::kGdnHistory, std::array{x, ir::TensorId{}},
                        ir::GdnHistoryParams{.taps = 9})[0];
    }
    b.CacheStore(state, history, index);
    b.Output(x);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    co::StepGraph step{
        .graph = std::move(*graph),
        .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures, .segment = 0},
                   {.tensor = index,
                    .kind = co::InputKind::kStoreCells,
                    .segment = 0,
                    .cells = {.capacity = 1, .fixed = true}}},
        .weights = {},
        .state = {{.tensor = state, .ref = {.segment = 0}, .read = commit, .written = true}}};
    const pl::StepShape shape{.segments = {{.rows = rows, .outputs = 0, .want_head = false}}};
    pl::Policy policy{.enabled = {"gdn_conv"}};
    pl::Canonicalize(policy);
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                         {.written = &kg::WrittenBytes, .within = &kg::WithinRoot});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    EXPECT_FALSE(kg::CheckIrIndexBounds(step.graph));
    const kn::Addresses addresses{};  // Metadata measurement, no payload allocation or execution.
    const kn::LowerInput input{*plan, step, shape, addresses};
    ASSERT_TRUE(kg::CheckSelectedIrIndexBounds(input, registry));
    auto lowered = kg::LowerStep(input, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    EXPECT_TRUE(lowered->measuring);
    EXPECT_GT(lowered->extent, std::uint64_t{INT32_MAX});
    // A malformed original-to-planned leaf map, or its provenance, cannot grant a waiver.
    const auto mapped = plan->tensors[x.v];
    plan->tensors[x.v] = {};
    EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
    plan->tensors[x.v] = mapped;
    const auto producer = plan->graph.producer(mapped);
    const auto from = plan->from[producer.v];
    plan->from[producer.v] = {};
    EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
    plan->from[producer.v] = from;
    // Original and materialized strides, owner and current view extent stay authenticated.
    for (auto* d : {&const_cast<ir::TensorDesc&>(step.graph.tensor(x)),
                    &const_cast<ir::TensorDesc&>(plan->graph.tensor(mapped))}) {
      const auto saved = *d;
      d->nb[2] = UINT64_MAX;
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      *d = saved;
      d->segment = 1;
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      *d = saved;
    }
    if (commit) {
      auto& tail = const_cast<ir::TensorDesc&>(
          step.graph.tensor(step.graph.node(step.graph.producer(history)).src[0]));
      // The Cont output no longer has its inferred shape/extent.
      const auto saved = tail;
      tail.format.shape.ne[0] += 1;
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      tail = saved;
    }
    const auto selected = std::ranges::find_if(plan->steps, [&](const auto& s) {
      return registry.at(s.implementation).name == kg::kGdnHistoryName;
    });
    ASSERT_NE(selected, plan->steps.end());
    const auto implementation = selected->implementation;
    selected->implementation = registry.size();
    EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
    selected->implementation = implementation;
  }
  // Membership in the history closure does not widen another real consumer,
  // including a state writer whose output looks like an ordinary history.
  for (const bool store_wide : {false, true}) {
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, rows})));
    const auto history = b.Fused(ir::FusedKind::kGdnHistory, std::array{x, ir::TensorId{}},
                                 ir::GdnHistoryParams{.taps = 9})[0];
    b.Output(history);
    if (store_wide) {
      const auto state = b.State(ir::Dense(Encoding::kF32, ir::ShapeOf({1, rows})), {.segment = 0});
      const auto ids = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({rows})));
      b.CacheStore(state, x, ids);
    } else {
      b.Output(b.Unary(x, ir::UnaryFn::kRelu));
    }
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
    const kn::Addresses addresses{};
    EXPECT_FALSE(kg::CheckSelectedIrIndexBounds({*plan, io, addresses}, registry));
  }
}

TEST(GgmlLowerQwen38Test, GdnHistoryWideAncestryAuthenticatesEveryViewAndRoot) {
  using llmp::format::Encoding;
  const auto registry = PlanningRegistry();
  // Direct long rows, direct long rows with old history, direct short rows
  // with a wide old history, and the actual standalone Commit rewrite.
  for (const unsigned mode : {0U, 1U, 2U, 3U}) {
    SCOPED_TRACE(mode);
    const bool commit = mode == 3;
    const bool old_history = mode == 1 || mode == 2;
    const std::uint32_t rows = mode == 2 ? 1 : std::uint32_t{INT32_MAX} + 1;
    const std::uint32_t taps = mode == 2 ? std::uint32_t{INT32_MAX} + 1 : 9;
    ir::Builder b;
    b.SetOwner(0);
    const auto nested = [&](ir::TensorId root, std::uint64_t count, bool column) {
      const auto first =
          b.View(root, ir::ShapeOf({count}), {4, count * 4, count * 4, count * 4}, 4);
      const auto reshaped = b.Reshape(first, ir::ShapeOf({1, count}));
      const auto second =
          b.View(reshaped, ir::ShapeOf({1, count}), {4, 4, count * 4, count * 4}, 0);
      const auto last =
          b.Reshape(second, column ? ir::ShapeOf({count, 1}) : ir::ShapeOf({1, count}));
      return std::vector{root, first, reshaped, second, last};
    };
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, std::uint64_t{rows} + 1})));
    const auto row_chain = nested(x, rows, false);
    ir::TensorId state{}, index{}, old{};
    std::vector<ir::TensorId> old_chain;
    if (old_history || commit) {
      state = b.State(
          ir::Dense(Encoding::kF32, ir::ShapeOf({std::uint64_t{taps} + (commit ? 0U : 1U), 1})),
          {.segment = 0});
      if (old_history) {
        old_chain = nested(state, taps, true);
        old = old_chain.back();
      }
    }
    ir::TensorId history;
    if (commit) {
      index = b.Input(ir::Dense(Encoding::kI64, ir::ShapeOf({1})));
      const auto cat = b.Concat(b.Reshape(state, ir::ShapeOf({taps, 1, 1})),
                                b.Cont(b.Transpose(row_chain.back())), 0);
      const std::uint64_t stride = (std::uint64_t{rows} + taps) * 4;
      const auto tail = b.View(cat, ir::ShapeOf({taps, 1, 1}), {4, stride, stride, stride},
                               std::uint64_t{rows} * 4);
      history = b.Reshape(b.Cont(tail), ir::ShapeOf({taps, 1}));
      b.CacheStore(state, history, index);
      b.Output(x);
    } else {
      history = b.Fused(ir::FusedKind::kGdnHistory, std::array{row_chain.back(), old},
                        ir::GdnHistoryParams{.taps = taps})[0];
      b.Output(history);
    }
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph) << (graph ? "" : graph.error().detail);
    co::StepGraph step{.graph = std::move(*graph),
                       .inputs = {{.tensor = x, .kind = co::InputKind::kFeatures, .segment = 0}},
                       .weights = {},
                       .state = {}};
    if (state.valid())
      step.state.push_back(
          {.tensor = state, .ref = {.segment = 0}, .read = true, .written = commit});
    if (index.valid())
      step.inputs.push_back({.tensor = index,
                             .kind = co::InputKind::kStoreCells,
                             .segment = 0,
                             .cells = {.capacity = 1, .fixed = true}});
    const pl::StepShape shape{.segments = {{.rows = rows + 1, .outputs = 0, .want_head = false}}};
    pl::Policy policy{.enabled = {"gdn_conv"}};
    pl::Canonicalize(policy);
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                         {.written = &kg::WrittenBytes, .within = &kg::WithinRoot});
    ASSERT_TRUE(plan) << (plan ? "" : plan.error().detail);
    const kn::Addresses addresses{};
    const kn::LowerInput input{*plan, step, shape, addresses};
    ASSERT_TRUE(kg::CheckSelectedIrIndexBounds(input, registry));
    auto lowered = kg::LowerStep(input, registry, Device());
    ASSERT_TRUE(lowered) << (lowered ? "" : lowered.error().detail);
    EXPECT_TRUE(lowered->measuring);
    // Every paired structural edge, not just the directly named operand, has
    // to retain its own tensor map and node provenance. In particular these
    // checks reproduce the review's missing-root-from bypass under nested views.
    auto ancestry = row_chain;
    ancestry.insert(ancestry.end(), old_chain.begin(), old_chain.end());
    if (commit) ancestry.push_back(state);
    for (const auto original : ancestry) {
      SCOPED_TRACE(original.v);
      const auto mapped = plan->tensors[original.v];
      ASSERT_TRUE(mapped.valid());
      const auto producer = plan->graph.producer(mapped);
      const auto from = plan->from[producer.v];
      plan->from[producer.v] = {};
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      plan->from[producer.v] = plan->graph.producer(
          plan->tensors[history.v].valid() ? plan->tensors[history.v] : plan->tensors[x.v]);
      if (plan->from[producer.v] != from)
        EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      plan->from[producer.v] = from;
      plan->tensors[original.v] = {};
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      plan->tensors[original.v] = mapped;
      auto& node = const_cast<ir::Node&>(plan->graph.node(producer));
      const auto params = node.params;
      node.params[0] ^= std::byte{1};
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      node.params = params;
    }
    // Root bindings and physical descriptors remain authenticated even when
    // all immediate view descriptors and their root IDs still agree.
    for (const auto root : {x, state}) {
      if (!root.valid()) continue;
      const auto mapped = plan->tensors[root.v];
      auto& d = const_cast<ir::TensorDesc&>(plan->graph.tensor(mapped));
      const auto saved = d;
      d.segment = 1;
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      d = saved;
      d.format.encoding = Encoding::kBF16;
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      d = saved;
      d.nb[2] += 4;
      EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      d = saved;
      if (root == state) {
        auto changed = std::get<ir::StateRef>(d.binding);
        ++changed.tensor;
        d.binding = changed;
        ASSERT_TRUE(ir::Verify(plan->graph));  // Valid graph, wrong leaf identity for this map.
        EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
        d = saved;
      }
      plan->tensors[root.v] = plan->tensors[row_chain.back().v];
      if (plan->tensors[root.v] != mapped)
        EXPECT_FALSE(kg::CheckSelectedIrIndexBounds(input, registry));
      plan->tensors[root.v] = mapped;
    }
    EXPECT_TRUE(kg::CheckSelectedIrIndexBounds(input, registry));
  }
}

TEST(GgmlLowerQwen38Test, WideF16GdnHistoryAuthenticatesAndRejectsForgedAncestry) {
  const ex::Registry registry = PlanningRegistry();
  std::uint32_t hist_impl = UINT32_MAX;
  for (std::uint32_t i = 0; i < registry.size(); ++i) {
    if (registry.at(i).name == kg::kGdnHistoryName) {
      hist_impl = i;
      break;
    }
  }
  ASSERT_LT(hist_impl, registry.size());

  constexpr std::uint64_t kChannels = 24576;
  constexpr std::uint64_t kRows = 44000;  // 24576 * 44000 * 2 = 2,162,688,000 > INT32_MAX
  constexpr std::uint32_t kTaps = 3;

  const auto build_direct = [&](bool unauthenticated_source) {
    ir::Builder b;
    const auto f16_desc =
        ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({kChannels, kRows, 2}));
    const ir::TensorId x = b.Input(f16_desc);
    const ir::TensorId src = unauthenticated_source ? b.Add(x, x) : x;
    const ir::TensorId view =
        b.View(src, ir::ShapeOf({kChannels, kRows, 1}),
               {2, kChannels * 2, kChannels * kRows * 2, kChannels * kRows * 4}, 0);
    const ir::TensorId rows = b.Reshape(view, ir::ShapeOf({kChannels, kRows}));
    const ir::TensorId state =
        b.State(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kTaps * kChannels, 1})),
                ir::StateRef{.tensor = 0});
    const ir::TensorId idx = b.Input(ir::Dense(llmp::format::Encoding::kI64, ir::ShapeOf({1})));
    const ir::TensorId hist = b.Fused(ir::FusedKind::kGdnHistory, std::array{rows},
                                      ir::GdnHistoryParams{.taps = kTaps})[0];
    b.CacheStore(state, hist, idx);
    return std::tuple{std::move(b).Finish().value(), x, view, rows, state, idx, hist};
  };

  auto [orig, ox, oview, orows, ostate, oidx, ohist] = build_direct(false);
  auto [plan_g, px, pview, prows, pstate, pidx, phist] = build_direct(false);
  ASSERT_TRUE(ir::Verify(orig));
  ASSERT_TRUE(ir::Verify(plan_g));

  const ir::NodeId hist_node = plan_g.producer(phist);
  pl::StepPlan plan{
      .graph = std::move(plan_g),
      .steps = {pl::Selected{.nodes = {hist_node}, .implementation = hist_impl}},
      .regions = {},
      .placement = {},
      .applied = {},
      .from = {},
      .tensors = {},
      .decomposed = {},
  };
  plan.from.resize(plan.graph.nodes().size(), ir::NodeId{0});
  for (std::uint32_t i = 0; i < plan.graph.nodes().size(); ++i) {
    if (i < orig.nodes().size()) plan.from[i] = ir::NodeId{i};
  }
  plan.tensors.assign(orig.tensor_count(), ir::TensorId{});
  plan.tensors[ox.v] = px;
  plan.tensors[oview.v] = pview;
  plan.tensors[orows.v] = prows;
  plan.tensors[ostate.v] = pstate;
  plan.tensors[oidx.v] = pidx;
  plan.tensors[ohist.v] = phist;

  const pl::StepShape shape{
      .stage = 0, .phase = pl::Phase::kPrefill, .segments = {{.rows = kRows, .read_cells = 1}}};
  const co::StepGraph step{.graph = std::move(orig), .inputs = {}, .weights = {}, .state = {}};
  const kn::LowerInput input{plan, step, shape, {}, 262144};
  EXPECT_TRUE(kg::CheckSelectedIrIndexBounds(input, registry))
      << "wide F16 kGdnHistory direct closure should authenticate cleanly";

  // An unauthenticated Add in the planned graph breaks the wide F16 closure.
  auto [bad_g, bx, bview, brows, bstate, bidx, bhist] = build_direct(true);
  ASSERT_TRUE(ir::Verify(bad_g));
  const ir::NodeId bad_hist = bad_g.producer(bhist);
  pl::StepPlan bad_plan{
      .graph = std::move(bad_g),
      .steps = {pl::Selected{.nodes = {bad_hist}, .implementation = hist_impl}},
      .regions = {},
      .placement = {},
      .applied = {},
      .from = {},
      .tensors = {},
      .decomposed = {},
  };
  bad_plan.from.resize(bad_plan.graph.nodes().size(), ir::NodeId{0});
  bad_plan.from[bad_hist.v] = step.graph.producer(ohist);
  bad_plan.tensors.assign(step.graph.tensor_count(), ir::TensorId{});
  bad_plan.tensors[ox.v] = bx;
  bad_plan.tensors[oview.v] = bview;
  bad_plan.tensors[orows.v] = brows;
  bad_plan.tensors[ostate.v] = bstate;
  bad_plan.tensors[oidx.v] = bidx;
  bad_plan.tensors[ohist.v] = bhist;
  const kn::LowerInput bad_input{bad_plan, step, shape, {}, 262144};
  const auto forged = kg::CheckSelectedIrIndexBounds(bad_input, registry);
  EXPECT_FALSE(forged.has_value());
}

TEST(GgmlLowerQwen38Test, NarrowGdnHistorySurfacesUnrelatedWideNonHistoryBoundsError) {
  const ex::Registry registry = PlanningRegistry();
  std::uint32_t hist_impl = UINT32_MAX;
  for (std::uint32_t i = 0; i < registry.size(); ++i) {
    if (registry.at(i).name == kg::kGdnHistoryName) {
      hist_impl = i;
      break;
    }
  }
  ASSERT_LT(hist_impl, registry.size());

  constexpr std::uint64_t kSmallCh = 128;
  constexpr std::uint64_t kSmallRows = 4;
  constexpr std::uint32_t kTaps = 3;
  // Unrelated wide tensor (> INT32_MAX bytes) in the same graph (e.g. MLA F16 tensor on GLM-5.3).
  constexpr std::uint64_t kWideCols = 32768;
  constexpr std::uint64_t kWideRows = 32769;

  const auto build = [&] {
    ir::Builder b;
    const ir::TensorId w = b.Weight(
        ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({64, kSmallCh})), ir::WeightRef{});
    const ir::TensorId x =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({64, kSmallRows})));
    const ir::TensorId mm = b.MatMul(w, x);
    const ir::TensorId rows = b.Reshape(mm, ir::ShapeOf({kSmallCh, kSmallRows}));
    const ir::TensorId state =
        b.State(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({kTaps * kSmallCh, 1})),
                ir::StateRef{.tensor = 0});
    const ir::TensorId idx = b.Input(ir::Dense(llmp::format::Encoding::kI64, ir::ShapeOf({1})));
    const ir::TensorId hist = b.Fused(ir::FusedKind::kGdnHistory, std::array{rows},
                                      ir::GdnHistoryParams{.taps = kTaps})[0];
    b.CacheStore(state, hist, idx);

    const ir::TensorId a =
        b.Input(ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({kWideCols, kWideRows, 2})));
    const ir::TensorId c =
        b.Input(ir::Dense(llmp::format::Encoding::kF16, ir::ShapeOf({kWideCols, kWideRows, 2})));
    b.Output(b.Add(a, c));
    return std::tuple{std::move(b).Finish().value(), hist};
  };

  auto [orig, ohist] = build();
  auto [plan_g, phist] = build();
  ASSERT_TRUE(ir::Verify(orig));
  ASSERT_TRUE(ir::Verify(plan_g));

  const ir::NodeId hist_node = plan_g.producer(phist);
  pl::StepPlan plan{
      .graph = std::move(plan_g),
      .steps = {pl::Selected{.nodes = {hist_node}, .implementation = hist_impl}},
      .regions = {},
      .placement = {},
      .applied = {},
      .from = {},
      .tensors = {},
      .decomposed = {},
  };
  plan.from.resize(plan.graph.nodes().size(), ir::NodeId{0});
  for (std::uint32_t i = 0; i < plan.graph.nodes().size(); ++i) plan.from[i] = ir::NodeId{i};
  plan.tensors.resize(orig.tensor_count());
  for (std::uint32_t i = 0; i < orig.tensor_count(); ++i) plan.tensors[i] = ir::TensorId{i};

  const pl::StepShape shape{.stage = 0,
                            .phase = pl::Phase::kPrefill,
                            .segments = {{.rows = kSmallRows, .read_cells = 1}}};
  const co::StepGraph step{.graph = std::move(orig), .inputs = {}, .weights = {}, .state = {}};
  const kn::LowerInput input{plan, step, shape, {}, 262144};
  const auto res = kg::CheckSelectedIrIndexBounds(input, registry);
  ASSERT_FALSE(res.has_value());
  EXPECT_EQ(res.error().detail.find("wide history lacks an authenticated"), std::string::npos)
      << res.error().detail;
  EXPECT_NE(res.error().detail.find("exceeds int32 indexing"), std::string::npos)
      << res.error().detail;
}

TEST(GgmlLowerQwen38Test, Mxfp8GridBoundsFollowTheConcreteSchedule) {
  using Schedule = kg::Mxfp8VecSchedule;
  struct Case {
    Schedule schedule;
    std::string_view name;
    std::uint64_t columns;
    std::uint64_t padding;
  };
  const std::array cases{Case{Schedule::kDefault, kg::kMxfp8MulMatVecName, 1, 3},
                         Case{Schedule::kDefault, kg::kMxfp8MulMatVecName, 2, 15},
                         Case{Schedule::kDefault, kg::kMxfp8MulMatVecName, 4, 15},
                         Case{Schedule::kDefault, kg::kMxfp8MulMatVecName, 5, 7},
                         Case{Schedule::kDefault, kg::kMxfp8MulMatVecName, 8, 7},
                         Case{Schedule::kDefault, kg::kMxfp8MulMatVecName, 9, 31},
                         Case{Schedule::kDefault, kg::kMxfp8MulMatVecName, 16, 31},
                         Case{Schedule::kRows1Warps4, kg::kMxfp8VecR1W4Name, 1, 3},
                         Case{Schedule::kRows1Warps4, kg::kMxfp8VecR1W4Name, 8, 3},
                         Case{Schedule::kRows2Warps4, kg::kMxfp8VecR2W4Name, 1, 7},
                         Case{Schedule::kRows2Warps4, kg::kMxfp8VecR2W4Name, 8, 7},
                         Case{Schedule::kRows4Warps4, kg::kMxfp8VecR4W4Name, 1, 15},
                         Case{Schedule::kRows4Warps4, kg::kMxfp8VecR4W4Name, 8, 15}};
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  for (const auto& test : cases) {
    SCOPED_TRACE(test.name);
    SCOPED_TRACE(test.columns);
    const auto* cap = kg::CapabilityOf(test.name);
    ASSERT_NE(cap, nullptr);
    ASSERT_NE(cap->accepts, nullptr);
    for (const bool overflow : {false, true}) {
      const auto n = max - test.padding + static_cast<std::uint64_t>(overflow);
      SCOPED_TRACE(n);
      EXPECT_EQ(kg::Mxfp8VecGridPadding(test.schedule, test.columns, n), test.padding);
      const std::array operands{ex::OperandFormat{.operand = 0,
                                                  .encoding = llmp::format::Encoding::kMxfp8,
                                                  .layout = llmp::format::Layout::kSplit,
                                                  .ne = {32, n, 1, 1}},
                                ex::OperandFormat{.operand = 1,
                                                  .encoding = llmp::format::Encoding::kF32,
                                                  .layout = llmp::format::Layout::kDense,
                                                  .ne = {32, test.columns, 1, 1}},
                                ex::OperandFormat{.operand = ex::kOutputOperand,
                                                  .encoding = llmp::format::Encoding::kF32,
                                                  .layout = llmp::format::Layout::kDense,
                                                  .ne = {n, test.columns, 1, 1}}};
      const ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kMatMul),
                                      .operands = operands,
                                      .rows = test.columns,
                                      .k = 32,
                                      .n = n,
                                      .arch = kGb10};
      EXPECT_EQ(cap->accepts(query), !overflow);

      // Metadata only: no tensor storage allocation or device launch. These
      // distinct synthetic ranges fit even the largest descriptor's extent.
      auto arena = kg::TensorArena::Create(4);
      ASSERT_TRUE(arena.has_value());
      auto* context = arena->context();
      const auto tensor_n = static_cast<std::int64_t>(n);
      auto* codes = ggml_new_tensor_2d(context, GGML_TYPE_I8, 32, tensor_n);
      auto* scales = ggml_new_tensor_2d(context, GGML_TYPE_I8, 1, tensor_n);
      auto* x =
          ggml_new_tensor_2d(context, GGML_TYPE_F32, 32, static_cast<std::int64_t>(test.columns));
      auto* output = kg::Mxfp8MulMatVec(context, codes, scales, x);
      kg::TensorArena::Bind(codes, 1ULL << 40);
      kg::TensorArena::Bind(scales, 2ULL << 40);
      kg::TensorArena::Bind(x, 3ULL << 40);
      kg::TensorArena::Bind(output, 4ULL << 40);
      EXPECT_EQ(kg::CheckMxfp8MulMatVec(output, test.schedule).has_value(), !overflow);
    }
  }
  // Both wide middle classes cover 16 rows despite different row/warp counts.
  for (const auto columns : {9U, 16U}) {
    EXPECT_EQ(kg::Mxfp8VecGridPadding(Schedule::kDefault, columns, 255), 3U);
    EXPECT_EQ(kg::Mxfp8VecGridPadding(Schedule::kDefault, columns, 256), 15U);
    EXPECT_EQ(kg::Mxfp8VecGridPadding(Schedule::kDefault, columns, 2047), 15U);
    EXPECT_EQ(kg::Mxfp8VecGridPadding(Schedule::kDefault, columns, 2048), 15U);
    EXPECT_EQ(kg::Mxfp8VecGridPadding(Schedule::kDefault, columns, 4095), 15U);
    EXPECT_EQ(kg::Mxfp8VecGridPadding(Schedule::kDefault, columns, 4096), 31U);
  }
}

TEST(GgmlLowerQwen38Test, GatedDeltaNetCapabilitiesSelectLanesColumnsUpstreamOrDecompose) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  EXPECT_TRUE(kg::CapabilityOf(kg::kGatedDeltaNetName)->group.empty());
  EXPECT_TRUE(kg::CapabilityOf(kg::kGatedDeltaNetColumnsName)->group.empty());
  EXPECT_TRUE(kg::CapabilityOf(kg::kGatedDeltaNetLanesName)->group.empty());

  const auto registry = PlanningRegistry();
  const pl::StepShape shape{};
  const kn::Addresses addresses{};

  auto build_graph = [](std::uint64_t s, std::uint64_t tokens, std::uint64_t heads,
                        std::uint64_t gate_dim) {
    ir::Builder b;
    b.SetOwner(0);
    const auto q = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({s, heads, tokens, 1})));
    const auto k = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({s, heads, tokens, 1})));
    const auto v = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({s, heads, tokens, 1})));
    const auto g = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({gate_dim, heads, tokens, 1})));
    const auto beta = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, heads, tokens, 1})));
    const auto state = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({s, s, heads, 1})));
    const auto outputs = b.GatedDeltaNet(q, k, v, g, beta, state);
    b.Output(outputs[0]);
    b.Output(outputs[1]);
    return std::pair{std::move(b).Finish().value(), q};
  };

  // 1. s = 128, tokens = 24, scalar gate -> selects lanes directly
  {
    auto [graph, q] = build_graph(128, 24, 4, 1);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetLanesName);
    EXPECT_TRUE(plan->steps[0].group.empty());
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_FALSE(lowered->plan.steps.empty());
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kGatedDeltaNetLanesName);
  }

  // 1b. From 64 tokens the chunked kernel; at 63 still lanes.
  for (const auto [tokens, want] :
       {std::pair<std::uint64_t, std::string_view>{64, kg::kGatedDeltaNetChunkedName},
        {63, kg::kGatedDeltaNetLanesName}}) {
    auto [graph, q] = build_graph(128, tokens, 4, 1);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, want) << tokens;
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_FALSE(lowered->plan.steps.empty());
    EXPECT_EQ(lowered->plan.steps[0].implementation, want) << tokens;
  }

  // 2. s = 128, tokens = 8, scalar gate -> selects columns directly
  {
    auto [graph, q] = build_graph(128, 8, 4, 1);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetColumnsName);
    EXPECT_TRUE(plan->steps[0].group.empty());
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_FALSE(lowered->plan.steps.empty());
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kGatedDeltaNetColumnsName);
  }

  // 3. s = 128, tokens = 24, scalar gate with root_alignment = 4 -> lanes rejects, selects columns
  {
    auto [graph, q] = build_graph(128, 24, 4, 1);
    pl::PlanOptions opts;
    const std::array facts{pl::RootAlignmentFact{q, 4}};
    opts.root_alignment = pl::GraphRootAlignments(graph, facts);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {}, opts);
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetColumnsName);
    EXPECT_TRUE(plan->steps[0].group.empty());
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_FALSE(lowered->plan.steps.empty());
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kGatedDeltaNetColumnsName);
  }

  // 4. s = 64, tokens = 24, scalar gate -> lanes and columns reject, selects upstream
  // ggml.gated_delta_net
  {
    auto [graph, q] = build_graph(64, 24, 4, 1);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetName);
    EXPECT_TRUE(plan->steps[0].group.empty());
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_FALSE(lowered->plan.steps.empty());
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kGatedDeltaNetName);
  }

  // 5. s = 128, tokens = 24, vector gate [128, heads, tokens, 1] -> selects llmp.kda.step
  {
    auto [graph, q] = build_graph(128, 24, 4, 128);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kKdaStepName);
    EXPECT_TRUE(plan->steps[0].group.empty());
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_FALSE(lowered->plan.steps.empty());
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kKdaStepName);
  }

  // 5b. s = 128, tokens = 32, vector gate [128, heads, tokens, 1] -> selects llmp.kda.chunk
  {
    auto [graph, q] = build_graph(128, 32, 4, 128);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kKdaChunkName);
    EXPECT_TRUE(plan->steps[0].group.empty());
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_FALSE(lowered->plan.steps.empty());
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kKdaChunkName);
  }

  // 5c. s = 16, tokens = 24, vector gate [16, heads, tokens, 1] -> selects upstream
  // ggml.gated_delta_net
  {
    auto [graph, q] = build_graph(16, 24, 4, 16);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetName);
    EXPECT_TRUE(plan->steps[0].group.empty());
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_FALSE(lowered->plan.steps.empty());
    EXPECT_EQ(lowered->plan.steps[0].implementation, kg::kGatedDeltaNetName);
  }

  // 6. s = 96, tokens = 4, scalar gate -> all reject, decomposes via
  // DecomposePrimitiveGatedDeltaNet
  {
    auto [graph, q] = build_graph(96, 4, 4, 1);
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_NE(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetLanesName);
    EXPECT_NE(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetColumnsName);
    EXPECT_NE(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetName);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
  }

  // 7. Verify strict AcceptsGatedDelta checks:
  {
    const auto* cap = kg::CapabilityOf(kg::kGatedDeltaNetName);
    ASSERT_NE(cap, nullptr);
    const std::array valid_ops{
        ex::OperandFormat{.operand = 0,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 4, 8, 1},
                          .memory = ex::OperandMemory{.nb = {4, 512, 2048, 16384}}},
        ex::OperandFormat{.operand = 1,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 4, 8, 1},
                          .memory = ex::OperandMemory{.nb = {4, 512, 2048, 16384}}},
        ex::OperandFormat{.operand = 2,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 4, 8, 1},
                          .memory = ex::OperandMemory{.nb = {4, 512, 2048, 16384}}},
        ex::OperandFormat{.operand = 3,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {1, 4, 8, 1},
                          .memory = ex::OperandMemory{.nb = {4, 4, 16, 128}}},
        ex::OperandFormat{.operand = 4,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {1, 4, 8, 1},
                          .memory = ex::OperandMemory{.nb = {4, 4, 16, 128}}},
        ex::OperandFormat{.operand = 5,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 128, 4, 1},
                          .memory = ex::OperandMemory{.nb = {4, 512, 65536, 262144}}},
        ex::OperandFormat{.operand = ex::kOutputOperand,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 4, 8, 1},
                          .memory = ex::OperandMemory{.nb = {4, 512, 2048, 16384}}},
        ex::OperandFormat{.operand = ex::kOutputOperand + 1,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 128, 4, 1},
                          .memory = ex::OperandMemory{.nb = {4, 512, 65536, 262144}}}};
    EXPECT_TRUE(cap->accepts(ex::CapabilityQuery{
        .op = ir::Primitive(ir::Op::kGatedDeltaNet), .operands = valid_ops, .arch = kGb10}));

    // Beta broadcast is rejected:
    auto bcast_ops = valid_ops;
    bcast_ops[4].ne = {1, 1, 8, 1};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{
        .op = ir::Primitive(ir::Op::kGatedDeltaNet), .operands = bcast_ops, .arch = kGb10}));

    // 1D state is rejected:
    auto flat_state_ops = valid_ops;
    flat_state_ops[5].ne = {128 * 128 * 4, 1, 1, 1};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{
        .op = ir::Primitive(ir::Op::kGatedDeltaNet), .operands = flat_state_ops, .arch = kGb10}));

    // q and k stride mismatch is rejected:
    auto stride_mismatch_ops = valid_ops;
    stride_mismatch_ops[1].memory->nb[1] = 1024;
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{.op = ir::Primitive(ir::Op::kGatedDeltaNet),
                                                  .operands = stride_mismatch_ops,
                                                  .arch = kGb10}));

    // Strided byte span overflow is rejected:
    auto overflow_ops = valid_ops;
    overflow_ops[0].memory->nb[3] =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - 10;
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{
        .op = ir::Primitive(ir::Op::kGatedDeltaNet), .operands = overflow_ops, .arch = kGb10}));
  }
}

TEST(GgmlLowerQwen38Test, GdnConvSsmConvStepAndNormGateCapabilitiesAndFallbacks) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  using llmp::ir::FusedKind;
  using llmp::ir::Op;

  const auto registry = PlanningRegistry();
  const pl::StepShape shape{};
  const kn::Addresses addresses{};

  // 1. SsmConv:
  {
    const auto* cap = kg::CapabilityOf(kg::kSsmConvName);
    ASSERT_NE(cap, nullptr);
    const std::array valid_ops{ex::OperandFormat{.operand = 0,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {11, 128, 1, 1}},
                               ex::OperandFormat{.operand = 1,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {4, 128, 1, 1}},
                               ex::OperandFormat{.operand = ex::kOutputOperand,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {128, 8, 1, 1}}};
    EXPECT_TRUE(cap->accepts(ex::CapabilityQuery{
        .op = ir::Primitive(Op::kSsmConv), .operands = valid_ops, .arch = kGb10}));

    // conv = 6 (not in {3,4,5,9,15}):
    auto conv6_ops = valid_ops;
    conv6_ops[1].ne = {6, 128, 1, 1};
    conv6_ops[0].ne = {13, 128, 1, 1};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{
        .op = ir::Primitive(Op::kSsmConv), .operands = conv6_ops, .arch = kGb10}));

    // channels = 64 (not a multiple of 128):
    auto chan64_ops = valid_ops;
    chan64_ops[0].ne = {11, 64, 1, 1};
    chan64_ops[1].ne = {4, 64, 1, 1};
    chan64_ops[2].ne = {64, 8, 1, 1};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{
        .op = ir::Primitive(Op::kSsmConv), .operands = chan64_ops, .arch = kGb10}));

    // Non-packed output:
    auto nonpacked_out_ops = valid_ops;
    nonpacked_out_ops[2].memory =
        ex::OperandMemory{.nb = {sizeof(float), 256 * sizeof(float), 256 * 8 * sizeof(float),
                                 256 * 8 * sizeof(float)}};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{
        .op = ir::Primitive(Op::kSsmConv), .operands = nonpacked_out_ops, .arch = kGb10}));

    // Decomposes and lowers:
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({13, 128, 1, 1})));
    const auto w = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({6, 128, 1, 1})));
    b.Output(b.SsmConv(x, w));
    auto graph = std::move(b).Finish().value();
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_NE(registry.at(plan->steps[0].implementation).name, kg::kSsmConvName);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
  }

  // 2. GdnConv:
  {
    const auto* cap = kg::CapabilityOf(kg::kGdnConvName);
    ASSERT_NE(cap, nullptr);
    const ir::GdnConvParams valid_p{.eps = 1e-5F, .scale = 1.0F, .qk_channels = 128, .head = 128};
    const auto valid_p_bytes = ir::ToBytes(valid_p);
    const std::array valid_ops{ex::OperandFormat{.operand = 0,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {128, 8, 1, 1}},
                               ex::OperandFormat{.operand = 1,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {3 * 128, 1, 1, 1}},
                               ex::OperandFormat{.operand = 2,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {4, 128, 1, 1}},
                               ex::OperandFormat{.operand = ex::kOutputOperand,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {128, 8, 1, 1}}};
    EXPECT_TRUE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kGdnConv),
                                                 .operands = valid_ops,
                                                 .arch = kGb10,
                                                 .params = valid_p_bytes}));

    // head = 64:
    const ir::GdnConvParams head64_p{.eps = 1e-5F, .scale = 1.0F, .qk_channels = 64, .head = 64};
    const auto head64_bytes = ir::ToBytes(head64_p);
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kGdnConv),
                                                  .operands = valid_ops,
                                                  .arch = kGb10,
                                                  .params = head64_bytes}));

    // Decomposes and lowers:
    ir::Builder b;
    b.SetOwner(0);
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 8, 1, 1})));
    const auto hist = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({3 * 128, 1, 1, 1})));
    const auto w = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({4, 128, 1, 1})));
    b.Output(b.Fused(FusedKind::kGdnConv, std::array{x, hist, w}, head64_p)[0]);
    auto graph = std::move(b).Finish().value();
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_NE(registry.at(plan->steps[0].implementation).name, kg::kGdnConvName);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
  }

  // 3. GdnStep:
  {
    const auto* cap = kg::CapabilityOf(kg::kGdnStepName);
    ASSERT_NE(cap, nullptr);
    const ir::GdnStepParams valid_p{.write = false};
    const auto valid_p_bytes = ir::ToBytes(valid_p);
    const std::array valid_ops{
        ex::OperandFormat{.operand = 0,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 4, 8, 1}},
        ex::OperandFormat{.operand = 1,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 4, 8, 1}},
        ex::OperandFormat{.operand = 2,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 4, 8, 1}},
        ex::OperandFormat{
            .operand = 3, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {1, 4, 8, 1}},
        ex::OperandFormat{
            .operand = 4, .encoding = Encoding::kF32, .layout = Layout::kDense, .ne = {1, 4, 8, 1}},
        ex::OperandFormat{.operand = 5,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 128, 4, 1}},
        ex::OperandFormat{.operand = ex::kOutputOperand,
                          .encoding = Encoding::kF32,
                          .layout = Layout::kDense,
                          .ne = {128, 4, 8, 1}}};
    EXPECT_TRUE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kGdnStep),
                                                 .operands = valid_ops,
                                                 .arch = kGb10,
                                                 .params = valid_p_bytes}));

    // s = 64:
    auto s64_ops = valid_ops;
    s64_ops[0].ne = {64, 4, 8, 1};
    s64_ops[1].ne = {64, 4, 8, 1};
    s64_ops[2].ne = {64, 4, 8, 1};
    s64_ops[5].ne = {64, 64, 4, 1};
    s64_ops[6].ne = {64, 4, 8, 1};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kGdnStep),
                                                  .operands = s64_ops,
                                                  .arch = kGb10,
                                                  .params = valid_p_bytes}));

    // State elements != 128 * 128 * heads:
    auto bad_st_ops = valid_ops;
    bad_st_ops[5].ne = {128, 128, 2, 1};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kGdnStep),
                                                  .operands = bad_st_ops,
                                                  .arch = kGb10,
                                                  .params = valid_p_bytes}));

    // Non-packed state:
    auto nonpacked_st_ops = valid_ops;
    nonpacked_st_ops[5].memory =
        ex::OperandMemory{.nb = {sizeof(float), 256 * sizeof(float), 256 * 128 * sizeof(float),
                                 256 * 128 * 4 * sizeof(float)}};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kGdnStep),
                                                  .operands = nonpacked_st_ops,
                                                  .arch = kGb10,
                                                  .params = valid_p_bytes}));

    // q and k stride mismatch:
    auto qk_mismatch = valid_ops;
    qk_mismatch[0].memory =
        ex::OperandMemory{.nb = {sizeof(float), 128 * sizeof(float), 128 * 4 * sizeof(float),
                                 128 * 4 * 8 * sizeof(float)}};
    qk_mismatch[1].memory =
        ex::OperandMemory{.nb = {sizeof(float), 256 * sizeof(float), 256 * 4 * sizeof(float),
                                 256 * 4 * 8 * sizeof(float)}};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kGdnStep),
                                                  .operands = qk_mismatch,
                                                  .arch = kGb10,
                                                  .params = valid_p_bytes}));

    // Stateless lowering refuses GdnStep when write == true:
    {
      const ir::GdnStepParams write_p{.write = true};
      ir::Builder wb;
      wb.SetOwner(0);
      const auto wq = wb.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 4, 8, 1})));
      const auto wk = wb.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 4, 8, 1})));
      const auto wv = wb.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 4, 8, 1})));
      const auto wg = wb.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 4, 8, 1})));
      const auto wbeta = wb.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 4, 8, 1})));
      const auto wstate = wb.State(ir::Dense(Encoding::kF32, ir::ShapeOf({128 * 128 * 4, 1, 1, 1})),
                                   ir::StateRef{.tensor = 0});
      const auto widx = wb.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({1, 1, 1, 1})));
      const auto wouts =
          wb.Fused(FusedKind::kGdnStep, std::array{wq, wk, wv, wg, wbeta, wstate, widx}, write_p);
      wb.Output(wouts[0]);
      wb.Output(wouts[1]);
      auto wgraph = std::move(wb).Finish();
      ASSERT_TRUE(wgraph.has_value()) << wgraph.error().detail;
      const co::GraphBuildIO wio{*wgraph, wgraph->inputs(), wgraph->outputs(), {}};
      const auto wplan = pl::Plan(wgraph->Clone(), registry, Gb10(), {});
      ASSERT_TRUE(wplan) << wplan.error().detail;
      auto wlowered = kg::LowerStep({*wplan, wio, addresses}, registry, Device());
      EXPECT_FALSE(wlowered.has_value());
    }

    // Decomposes via DecomposeGdnStep to Op::kGatedDeltaNet (ggml.gated_delta_net):
    ir::Builder b;
    b.SetOwner(0);
    const auto q = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 4, 8, 1})));
    const auto k = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 4, 8, 1})));
    const auto v = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 4, 8, 1})));
    const auto g = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 4, 8, 1})));
    const auto beta = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({1, 4, 8, 1})));
    const auto state = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 64, 4, 1})));
    b.Output(b.Fused(FusedKind::kGdnStep, std::array{q, k, v, g, beta, state}, valid_p)[0]);
    auto graph = std::move(b).Finish().value();
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    ASSERT_GE(plan->steps.size(), 1U);
    EXPECT_EQ(registry.at(plan->steps[0].implementation).name, kg::kGatedDeltaNetName);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
  }

  // 4. NormGate:
  {
    const auto* cap = kg::CapabilityOf(kg::kGdnNormGateName);
    ASSERT_NE(cap, nullptr);
    const ir::NormGateParams valid_p{.eps = 1e-5F, .gate = ir::NormGateFn::kSilu};
    const auto valid_p_bytes = ir::ToBytes(valid_p);
    const std::array valid_ops{ex::OperandFormat{.operand = 0,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {128, 4, 8, 1}},
                               ex::OperandFormat{.operand = 1,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {128, 1, 1, 1}},
                               ex::OperandFormat{.operand = 2,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {128, 4, 8, 1}},
                               ex::OperandFormat{.operand = ex::kOutputOperand,
                                                 .encoding = Encoding::kF32,
                                                 .layout = Layout::kDense,
                                                 .ne = {128, 4, 8, 1}}};
    EXPECT_TRUE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kNormGate),
                                                 .operands = valid_ops,
                                                 .arch = kGb10,
                                                 .params = valid_p_bytes}));

    // d = 64:
    auto d64_ops = valid_ops;
    d64_ops[0].ne = {64, 4, 8, 1};
    d64_ops[1].ne = {64, 1, 1, 1};
    d64_ops[2].ne = {64, 4, 8, 1};
    d64_ops[3].ne = {64, 4, 8, 1};
    EXPECT_FALSE(cap->accepts(ex::CapabilityQuery{.op = ir::Fused(FusedKind::kNormGate),
                                                  .operands = d64_ops,
                                                  .arch = kGb10,
                                                  .params = valid_p_bytes}));

    // Decomposes and lowers:
    ir::Builder b;
    b.SetOwner(0);
    const auto o = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 4, 8, 1})));
    const auto weight = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 1, 1, 1})));
    const auto z = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({64, 4, 8, 1})));
    b.Output(b.Fused(FusedKind::kNormGate, std::array{o, weight, z}, valid_p)[0]);
    auto graph = std::move(b).Finish().value();
    const co::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
    const auto plan = pl::Plan(graph.Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan) << plan.error().detail;
    EXPECT_NE(registry.at(plan->steps[0].implementation).name, kg::kGdnNormGateName);
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
  }
}

TEST(GgmlLowerQwen38Test, Mxfp8ExpertsRequireMxfp8F32AndDeclaredFp8InputsAndExactWrittenBytes) {
  if (!BuiltForGb10()) GTEST_SKIP() << kNotBuiltForGb10;
  using llmp::format::Encoding;
  using llmp::format::Layout;

  const auto* cap = kg::CapabilityOf("llmp.mxfp8.matmul_id.cutlass");
  ASSERT_NE(cap, nullptr);

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 128;
  constexpr std::uint64_t kExperts = 4;
  constexpr std::uint64_t kUsed = 2;
  constexpr std::uint64_t kTokens = 32;

  std::array ops{
      ex::OperandFormat{.operand = 0,
                        .encoding = Encoding::kMxfp8,
                        .layout = Layout::kSplit,
                        .binding = ex::OperandBinding{.source = ex::OperandSource::kWholeWeight,
                                                      .stored = {.expert_array = true}},
                        .ne = {kK, kN, kExperts, 1}},
      ex::OperandFormat{.operand = 1,
                        .encoding = Encoding::kF32,
                        .layout = Layout::kDense,
                        .ne = {kK, 1, kTokens, 1}},
      ex::OperandFormat{.operand = 2,
                        .encoding = Encoding::kI32,
                        .layout = Layout::kDense,
                        .ne = {kUsed, kTokens, 1, 1}},
      ex::OperandFormat{.operand = ex::kOutputOperand,
                        .encoding = Encoding::kF32,
                        .layout = Layout::kDense,
                        .ne = {kN, kUsed, kTokens, 1}}};

  const std::vector<std::string_view> declared_fp8{ex::kDeclaredFp8Inputs};
  const std::vector<std::string_view> no_options{};
  const auto mxfp8_params =
      ir::ToBytes(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kMxfp8F32});
  const auto default_params =
      ir::ToBytes(ir::ProductParams{.arithmetic = ir::ProductArithmetic::kImplementation});
  const auto features = ex::kFp8Mma | ex::kBlockScaledMma;

  // Admitted on GB10 with ProductArithmetic::kMxfp8F32 and declared_fp8_inputs.
  const ex::CapabilityQuery admitted_q{.op = ir::Primitive(ir::Op::kMatMulId),
                                       .operands = ops,
                                       .arch = kGb10,
                                       .features = features,
                                       .policy = ex::SelectionPolicy{.options = declared_fp8},
                                       .params = mxfp8_params};
  ASSERT_NE(cap->product_arithmetic, nullptr);
  EXPECT_EQ(cap->product_arithmetic(admitted_q), ir::ProductArithmetic::kMxfp8F32);
  EXPECT_TRUE(cap->accepts(admitted_q));

  // Refused without ProductArithmetic::kMxfp8F32 (unqualified D-126 path).
  EXPECT_FALSE(
      cap->accepts(ex::CapabilityQuery{.op = ir::Primitive(ir::Op::kMatMulId),
                                       .operands = ops,
                                       .arch = kGb10,
                                       .features = features,
                                       .policy = ex::SelectionPolicy{.options = declared_fp8},
                                       .params = default_params}));

  // Refused when fp8_activation_encoding = "bf16" omits declared_fp8_inputs.
  EXPECT_FALSE(
      cap->accepts(ex::CapabilityQuery{.op = ir::Primitive(ir::Op::kMatMulId),
                                       .operands = ops,
                                       .arch = kGb10,
                                       .features = features,
                                       .policy = ex::SelectionPolicy{.options = no_options},
                                       .params = mxfp8_params}));

  // Refused on sm_86 even with kMxfp8F32 and declared_fp8_inputs.
  EXPECT_FALSE(
      cap->accepts(ex::CapabilityQuery{.op = ir::Primitive(ir::Op::kMatMulId),
                                       .operands = ops,
                                       .arch = 86,
                                       .features = features,
                                       .policy = ex::SelectionPolicy{.options = declared_fp8},
                                       .params = mxfp8_params}));

  // Refused when the weight is not an expert array.
  auto non_expert_ops = ops;
  non_expert_ops[0].binding.stored.expert_array = false;
  EXPECT_FALSE(
      cap->accepts(ex::CapabilityQuery{.op = ir::Primitive(ir::Op::kMatMulId),
                                       .operands = non_expert_ops,
                                       .arch = kGb10,
                                       .features = features,
                                       .policy = ex::SelectionPolicy{.options = declared_fp8},
                                       .params = mxfp8_params}));

  // llmp.mxfp8.moe.gemv: admitted for tokens <= 16 on both kSplit and kScaleAtoms,
  // exact F32 (kImplementation, no declared_fp8_inputs needed), on both sm_86 and sm_121.
  const auto* gemv_cap = kg::CapabilityOf("llmp.mxfp8.moe.gemv");
  ASSERT_NE(gemv_cap, nullptr);
  EXPECT_TRUE(gemv_cap->row_invariant);
  for (const auto layout : {Layout::kSplit, Layout::kScaleAtoms}) {
    for (const std::uint64_t tokens : {1ULL, 2ULL, 4ULL, 8ULL, 16ULL}) {
      auto gemv_ops = ops;
      gemv_ops[0].layout = layout;
      gemv_ops[1].ne = {kK, 1, tokens, 1};
      gemv_ops[2].ne = {kUsed, tokens, 1, 1};
      gemv_ops[3].ne = {kN, kUsed, tokens, 1};
      for (const std::uint32_t arch : {std::uint32_t{86}, kGb10}) {
        EXPECT_EQ(gemv_cap->accepts(
                      ex::CapabilityQuery{.op = ir::Primitive(ir::Op::kMatMulId),
                                          .operands = gemv_ops,
                                          .arch = arch,
                                          .policy = ex::SelectionPolicy{.options = no_options},
                                          .params = default_params}),
                  kg::CompiledFor(arch));
      }
      // Refused for kMxfp8F32 (W8A8).
      EXPECT_FALSE(gemv_cap->accepts(
          ex::CapabilityQuery{.op = ir::Primitive(ir::Op::kMatMulId),
                              .operands = gemv_ops,
                              .arch = kGb10,
                              .policy = ex::SelectionPolicy{.options = declared_fp8},
                              .params = mxfp8_params}));
    }
    // Refused past 16 tokens.
    auto gemv_ops17 = ops;
    gemv_ops17[0].layout = layout;
    gemv_ops17[1].ne = {kK, 1, 17, 1};
    gemv_ops17[2].ne = {kUsed, 17, 1, 1};
    gemv_ops17[3].ne = {kN, kUsed, 17, 1};
    EXPECT_FALSE(
        gemv_cap->accepts(ex::CapabilityQuery{.op = ir::Primitive(ir::Op::kMatMulId),
                                              .operands = gemv_ops17,
                                              .arch = kGb10,
                                              .policy = ex::SelectionPolicy{.options = no_options},
                                              .params = default_params}));
  }

  // WrittenBytes returns CUTLASS workspace bytes only for kMxfp8F32, and 0
  // (so scratch sizing uses normal output bytes) for fallback kImplementation.
  const auto build_mxfp8_matmul_id = [&](ir::ProductArithmetic arithmetic) {
    ir::Builder b;
    b.SetOwner(0);
    llmp::format::TensorFormat wf{.encoding = Encoding::kMxfp8,
                                  .layout = Layout::kSplit,
                                  .shape = ir::ShapeOf({kK, kN, kExperts, 1})};
    const auto w = b.Weight(wf, ir::WeightRef{.role = 0, .expert_array = true});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({kK, 1, kTokens, 1})));
    const auto ids = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({kUsed, kTokens, 1, 1})));
    const auto out = b.MatMulId(w, x, ids, ir::ProductParams{.arithmetic = arithmetic});
    b.Output(out);
    auto g = std::move(b).Finish();
    EXPECT_TRUE(g.has_value()) << g.error().detail;
    return std::pair{std::move(*g), out};
  };

  const auto [fallback_graph, fallback_out] =
      build_mxfp8_matmul_id(ir::ProductArithmetic::kImplementation);
  EXPECT_EQ(kg::WrittenBytes(fallback_graph, fallback_out), 0U);

  const auto [cutlass_graph, cutlass_out] = build_mxfp8_matmul_id(ir::ProductArithmetic::kMxfp8F32);
  const std::uint64_t out_bytes = kN * kUsed * kTokens * sizeof(float);
  EXPECT_GT(kg::WrittenBytes(cutlass_graph, cutlass_out), out_bytes);
}

TEST(GgmlLowerQwen38Test, Bf16LoweringFusionsRespectKeepAndViews) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();
  const kn::Addresses addresses{};

  for (const int mode : {0, 1, 2, 3}) {
    SCOPED_TRACE(mode);
    ir::Builder b;
    b.SetOwner(0);
    const ir::TensorId x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128, 16})));
    const ir::TensorId w = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({128})));
    const ir::TensorId normed = b.Mul(b.RmsNorm(x, 1e-6F), w);
    const ir::TensorId bf16 = b.Convert(normed, Encoding::kBF16);
    b.Output(bf16);
    if (mode == 1) {
      b.Keep(normed);
    } else if (mode == 2) {
      b.Keep(b.Reshape(normed, ir::ShapeOf({64, 32})));
    } else if (mode == 3) {
      const ir::TensorId view = b.Reshape(normed, ir::ShapeOf({64, 32}));
      b.Output(b.Scale(view, 2.0F));
    }
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;
    const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
    auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    auto lowered = kg::LowerStep({*plan, io, addresses}, registry, Device());
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;

    std::size_t elide_bf16 = 0;
    std::size_t write_bf16 = 0;
    std::size_t separate_bf16 = 0;
    for (const auto& step : lowered->plan.steps) {
      const std::string_view name = step.implementation;
      if (name == kg::kRmsNormMulBf16ElideName) ++elide_bf16;
      if (name == kg::kRmsNormMulBf16Name) ++write_bf16;
      if (name == kg::kBf16Name) ++separate_bf16;
    }
    if (mode == 0) {
      EXPECT_EQ(elide_bf16, 1U);
      EXPECT_EQ(write_bf16, 0U);
      EXPECT_EQ(separate_bf16, 0U);
    } else {
      EXPECT_EQ(elide_bf16, 0U);
      EXPECT_EQ(write_bf16, 1U);
      EXPECT_EQ(separate_bf16, 0U);
    }
  }
}

TEST(GgmlLowerQwen38Test, D256Gqa2SingleRowLowersToVec256ForF32QParity) {
  using llmp::format::Encoding;
  const ex::Registry registry = PlanningRegistry();
  const kn::Addresses addresses{};
  ir::Builder b;
  b.SetOwner(0);
  const ir::TensorId q = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({256, 1, 16, 1})));
  const ir::TensorId k = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({256, 1024, 8, 1})));
  const ir::TensorId v = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({256, 1024, 8, 1})));
  const ir::TensorId mask = b.Input(ir::Dense(Encoding::kF16, ir::ShapeOf({1024, 32, 1, 1})));
  b.Output(b.Attention(q, k, v, mask, {}, {.scale = 1.0F}));
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  const co::GraphBuildIO io{*graph, graph->inputs(), graph->outputs(), {}};
  auto plan = pl::Plan(graph->Clone(), registry, Gb10(), {});
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  kg::DeviceChoices dev = Device();
  dev.flash_attn_vec256 = [](const ggml_tensor*) { return true; };
  auto lowered = kg::LowerStep({*plan, io, addresses}, registry, dev);
  ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
  bool found_vec_d256 = false;
  for (const auto& step : lowered->plan.steps) {
    if (step.operation == ir::Primitive(ir::Op::kAttention)) {
      EXPECT_EQ(step.implementation, kg::kFlashAttnVec256Name);
      found_vec_d256 = true;
    }
  }
  EXPECT_TRUE(found_vec_d256);
}

TEST(GgmlLowerQwen38Test, WideQ6KAt2To16RowsSelectsVecQDenseOverMmvq) {
  using llmp::format::Encoding;
  using llmp::format::Layout;
  std::vector<ex::Implementation> impls = kg::PlanningImplementations();
  const auto reg = ex::Registry::Create(std::move(impls), kg::MeasuredRanks());
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;

  pl::DeviceFacts gb10 = Gb10();
  gb10.device_model = "NVIDIA GB10";
  gb10.multiprocessors = 48;

  const auto planned_matmul = [&](std::uint64_t k, std::uint64_t n, std::uint64_t rows,
                                  const pl::Policy& policy) {
    ir::Builder b;
    b.SetOwner(0);
    const llmp::format::TensorFormat w_fmt{
        .encoding = Encoding::kQ6_K, .layout = Layout::kGgmlBlocks, .shape = ir::ShapeOf({k, n})};
    const auto w = b.Weight(w_fmt, {.role = 0, .layer = 0});
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({k, rows})));
    b.Output(b.MatMul(w, x));
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph.has_value());
    auto plan = pl::Plan(graph->Clone(), *reg, gb10, policy);
    EXPECT_TRUE(plan.has_value()) << plan.error().detail;
    if (!plan.has_value()) return std::string{};
    for (const auto& step : plan->steps) {
      if (!step.nodes.empty() &&
          plan->graph.node(step.nodes.front()).key == ir::Primitive(ir::Op::kMatMul)) {
        return reg->at(step.implementation).name;
      }
    }
    return std::string{};
  };

  pl::Policy vecq_policy{};
  vecq_policy.numerical_candidates.push_back(pl::NumericalChange::kQ8VectorReduction);
  for (const std::uint64_t rows : {7ULL, 8ULL}) {
    SCOPED_TRACE(std::format("rows={}", rows));
    EXPECT_EQ(planned_matmul(5120, 248320, rows, vecq_policy), "llmp.vecq.dense");
    EXPECT_EQ(planned_matmul(5120, 5120, rows, vecq_policy), "llmp.mmvq.prepared");
    EXPECT_EQ(planned_matmul(5120, 248320, rows, pl::Policy{}), "ggml.mul_mat.mmvq");
    EXPECT_EQ(planned_matmul(5120, 5120, rows, pl::Policy{}), "llmp.mmvq.prepared");
  }
}

TEST(GgmlLowerQwen38Test, MoeWithSharedExpertAssignsDualStreamRegionAtSmallRows) {
  const ex::Registry registry = PlanningRegistry();
  const Import& im = ImportOf(fx::Form::kGguf);
  const sp::ModelSpec& spec = *im.spec;
  const std::vector<std::span<const co::BoundTensor>> tables{im.source.tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&im.layouts.front()};
  const std::uint32_t stage = 0;

  for (const std::uint32_t rows : {1U, 4U, 32U}) {
    SCOPED_TRACE(std::format("rows={}", rows));
    const pl::StepShape shape{
        .stage = stage,
        .phase = rows == 1 ? pl::Phase::kDecode : pl::Phase::kVerify,
        .segments = {{.slot = 0,
                      .rows = rows,
                      .past = 16,
                      .read_cells = 256,
                      .outputs = rows,
                      .want_head = true}},
    };
    auto step = co::BuildStep(spec, stage, shape,
                              {.tensors = tables.at(0),
                               .state = &im.layouts.front(),
                               .stages = stages,
                               .artifacts = tables},
                              {.narrow = !pl::Disabled(im.policy, "narrow_final")});
    ASSERT_TRUE(step.has_value()) << step.error();

    // Verify IR branch tags exist on ffn.moe routed (branch 1) and shared (branch 2).
    bool saw_branch1 = false;
    bool saw_branch2 = false;
    pl::LaneTags tags;
    std::uint32_t region = 0;
    bool in_branch = false;
    std::uint16_t last_comp = co::kFrameworkComponent;
    for (std::uint32_t i = 0; i < step->graph.nodes().size(); ++i) {
      const auto& node = step->graph.nodes()[i];
      if (node.branch == 1) saw_branch1 = true;
      if (node.branch == 2) saw_branch2 = true;
      if (rows <= 16 && node.component != co::kFrameworkComponent &&
          node.batch == ir::Batch::kJoined && node.branch != 0) {
        if (!in_branch || node.component != last_comp) {
          ++region;
          in_branch = true;
          last_comp = node.component;
        }
        tags.emplace_back(ir::NodeId{i},
                          pl::LaneTag{.lane = node.branch == 1 ? std::uint8_t{0} : std::uint8_t{1},
                                      .region = region});
      } else if (!ir::IsLeaf(node.key.op) && node.batch == ir::Batch::kJoined && node.branch == 0) {
        in_branch = false;
      }
    }
    EXPECT_TRUE(saw_branch1);
    EXPECT_TRUE(saw_branch2);

    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) {
      if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
    }
    pl::PlanOptions opts{.capturable = true,
                         .staged = staged,
                         .lanes = std::move(tags),
                         .written = &kg::WrittenBytes,
                         .within = &kg::WithinRoot,
                         .shape = &shape};
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), im.policy, std::move(opts));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;

    if (rows > 16) {
      EXPECT_TRUE(plan->regions.empty());
      continue;
    }
    ASSERT_FALSE(plan->regions.empty());
    // Every MoE region must contain lane 0 (routed) and lane 1 (shared) steps,
    // and the branch join (Add(reduced, shared), possibly fused into hc_combine)
    // must sit after r.last on lane 0 and consume a lane-1 output.
    bool saw_region_with_both_lanes = false;
    bool saw_join_after_region = false;
    for (const pl::Region& r : plan->regions) {
      bool has_lane0 = false;
      bool has_lane1 = false;
      std::set<ir::TensorId> lane1_outputs;
      for (std::uint32_t s = r.first; s <= r.last; ++s) {
        if (plan->steps[s].lane == 0) has_lane0 = true;
        if (plan->steps[s].lane == 1) {
          has_lane1 = true;
          for (const ir::NodeId nid : plan->steps[s].nodes) {
            for (const ir::TensorId out : plan->graph.node(nid).outputs()) {
              lane1_outputs.insert(plan->graph.root(out));
            }
          }
        }
      }
      if (has_lane0 && has_lane1) {
        saw_region_with_both_lanes = true;
        for (std::size_t after_idx = r.last + 1; after_idx < plan->steps.size(); ++after_idx) {
          const auto& after = plan->steps[after_idx];
          bool reads_lane1 = false;
          for (const ir::NodeId nid : after.nodes) {
            for (const ir::TensorId src : plan->graph.node(nid).sources()) {
              if (src.valid() && lane1_outputs.contains(plan->graph.root(src))) {
                reads_lane1 = true;
              }
            }
          }
          if (reads_lane1) {
            EXPECT_EQ(after.lane, 0U);
            saw_join_after_region = true;
            break;
          }
        }
      }
    }
    EXPECT_TRUE(saw_region_with_both_lanes);
    EXPECT_TRUE(saw_join_after_region);
  }
}

TEST(GgmlLowerQwen38Test, AssignLanesPrunesDegenerateSingleLaneRegions) {
  const ex::Registry registry = PlanningRegistry();
  const Import& im = ImportOf(fx::Form::kGguf);
  const sp::ModelSpec& spec = *im.spec;
  const std::vector<std::span<const co::BoundTensor>> tables{im.source.tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&im.layouts.front()};
  const pl::StepShape shape{
      .stage = 0,
      .phase = pl::Phase::kDecode,
      .segments =
          {{.slot = 0, .rows = 1, .past = 16, .read_cells = 256, .outputs = 1, .want_head = true}},
  };
  auto step = co::BuildStep(spec, 0, shape,
                            {.tensors = tables.at(0),
                             .state = &im.layouts.front(),
                             .stages = stages,
                             .artifacts = tables},
                            {.narrow = !pl::Disabled(im.policy, "narrow_final")});
  ASSERT_TRUE(step.has_value()) << step.error();

  pl::LaneTags tags;
  std::uint32_t region = 0;
  bool in_branch = false;
  std::uint16_t last_comp = co::kFrameworkComponent;
  for (std::uint32_t i = 0; i < step->graph.nodes().size(); ++i) {
    const auto& node = step->graph.nodes()[i];
    if (node.component != co::kFrameworkComponent && node.batch == ir::Batch::kJoined &&
        node.branch != 0) {
      if (!in_branch || node.component != last_comp) {
        ++region;
        in_branch = true;
        last_comp = node.component;
      }
      tags.emplace_back(ir::NodeId{i},
                        pl::LaneTag{.lane = node.branch == 1 ? std::uint8_t{0} : std::uint8_t{1},
                                    .region = region});
    } else if (!ir::IsLeaf(node.key.op) && node.batch == ir::Batch::kJoined && node.branch == 0) {
      in_branch = false;
    }
  }
  ASSERT_FALSE(tags.empty());
  std::vector<ir::TensorId> staged;
  for (const co::StepInput& in : step->inputs) {
    if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
  }
  // Force every implementation onto stream 0: AssignLanes must prune all
  // degenerate single-lane regions instead of emitting empty fork/join spans.
  pl::PlanOptions opts{.capturable = true,
                       .staged = staged,
                       .lanes = std::move(tags),
                       .on_stream = [](std::string_view) { return true; },
                       .written = &kg::WrittenBytes,
                       .within = &kg::WithinRoot,
                       .shape = &shape};
  auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), im.policy, std::move(opts));
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  EXPECT_TRUE(plan->regions.empty());
  for (const auto& s : plan->steps) {
    EXPECT_EQ(s.lane, 0U);
  }
}

// ComponentStepSource gates branch overlap to decode/verify/draft with rows <= 16
// (kMaxBranchOverlapRows). This test verifies that AssignLanes + LaneSafe GEMM
// templates can still form a dual-stream region when explicitly tagged at rows = 32.
TEST(GgmlLowerQwen38Test, AssignLanesSupportsDualStreamRegionWhenExplicitlyTagged) {
  const ex::Registry registry = PlanningRegistry();
  const Import& im = ImportOf(fx::Form::kGguf);
  const sp::ModelSpec& spec = *im.spec;
  const std::vector<std::span<const co::BoundTensor>> tables{im.source.tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&im.layouts.front()};
  const pl::StepShape shape{
      .stage = 0,
      .phase = pl::Phase::kPrefill,
      .segments =
          {{.slot = 0, .rows = 32, .past = 0, .read_cells = 256, .outputs = 1, .want_head = true}},
  };
  auto step = co::BuildStep(spec, 0, shape,
                            {.tensors = tables.at(0),
                             .state = &im.layouts.front(),
                             .stages = stages,
                             .artifacts = tables},
                            {.narrow = !pl::Disabled(im.policy, "narrow_final")});
  ASSERT_TRUE(step.has_value()) << step.error();

  pl::LaneTags tags;
  std::uint32_t region = 0;
  bool in_branch = false;
  std::uint16_t last_comp = co::kFrameworkComponent;
  for (std::uint32_t i = 0; i < step->graph.nodes().size(); ++i) {
    const auto& node = step->graph.nodes()[i];
    if (node.component != co::kFrameworkComponent &&
        (node.batch == ir::Batch::kJoined || shape.segments.size() == 1) && node.branch != 0) {
      if (!in_branch || node.component != last_comp) {
        ++region;
        in_branch = true;
        last_comp = node.component;
      }
      tags.emplace_back(ir::NodeId{i},
                        pl::LaneTag{.lane = node.branch == 1 ? std::uint8_t{0} : std::uint8_t{1},
                                    .region = region});
    } else if (!ir::IsLeaf(node.key.op) &&
               (node.batch == ir::Batch::kJoined || shape.segments.size() == 1) &&
               node.branch == 0) {
      in_branch = false;
    }
  }
  ASSERT_FALSE(tags.empty());
  std::vector<ir::TensorId> staged;
  for (const co::StepInput& in : step->inputs) {
    if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
  }
  pl::PlanOptions opts{.capturable = true,
                       .staged = staged,
                       .lanes = std::move(tags),
                       .written = &kg::WrittenBytes,
                       .within = &kg::WithinRoot,
                       .shape = &shape};
  auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), im.policy, std::move(opts));
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  ASSERT_FALSE(plan->regions.empty());
  bool saw_dual = false;
  for (const pl::Region& r : plan->regions) {
    bool has0 = false;
    bool has1 = false;
    for (std::uint32_t s = r.first; s <= r.last; ++s) {
      if (plan->steps[s].lane == 0) has0 = true;
      if (plan->steps[s].lane == 1) has1 = true;
    }
    if (has0 && has1) saw_dual = true;
  }
  EXPECT_TRUE(saw_dual);
}

TEST(GgmlLowerQwen38Test, QsaFp8KvLowersDenseAndSparseSteps) {
  const ex::Registry registry = PlanningRegistry();
  const Import& im = ImportOf(fx::Form::kGguf);
  sp::ModelSpec fp8_spec = *im.spec;
  const auto budget = co::KvCacheEncodingBytes(fp8_spec, llmp::format::Encoding::kF8E4M3);
  ASSERT_TRUE(budget.has_value()) << budget.error();
  const auto applied = co::ApplyKvCacheEncoding(fp8_spec, llmp::format::Encoding::kF8E4M3, *budget);
  ASSERT_TRUE(applied.has_value()) << applied.error();

  // Verify -50% KV cache cell footprint on QSA layers compared to F16 default.
  const auto f16_layout = co::StageLayoutUniform(*im.spec, 0, kContext, kMaxRows, kExtent);
  const auto fp8_layout = co::StageLayoutUniform(fp8_spec, 0, kContext, kMaxRows, kExtent);
  ASSERT_TRUE(f16_layout.has_value()) << f16_layout.error();
  ASSERT_TRUE(fp8_layout.has_value()) << fp8_layout.error();
  ASSERT_EQ(f16_layout->items.size(), fp8_layout->items.size());
  bool saw_kv = false;
  for (std::size_t i = 0; i < f16_layout->items.size(); ++i) {
    const auto& f16_c = f16_layout->items[i].contract;
    const auto& fp8_c = fp8_layout->items[i].contract;
    if (f16_c.kind == md::StateKind::kKv) {
      saw_kv = true;
      EXPECT_EQ(fp8_c.encoding, llmp::format::Encoding::kF8E4M3);
      EXPECT_EQ(fp8_c.cell_bytes * 2, f16_c.cell_bytes);
    }
  }
  ASSERT_TRUE(saw_kv);

  const std::vector<std::span<const co::BoundTensor>> tables{im.source.tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&*fp8_layout};
  const auto plan_and_check = [&](const pl::StepShape& shape, bool want_vec_fp8,
                                  bool want_kv_decode, bool want_qsa_attn) {
    auto step = co::BuildStep(
        fp8_spec, 0, shape,
        {.tensors = tables.at(0), .state = &*fp8_layout, .stages = stages, .artifacts = tables},
        {.narrow = !pl::Disabled(im.policy, "narrow_final")});
    ASSERT_TRUE(step.has_value()) << step.error();
    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) staged.push_back(in.tensor);
    pl::PlanOptions opts{.capturable = true,
                         .staged = staged,
                         .written = &kg::WrittenBytes,
                         .within = &kg::WithinRoot,
                         .shape = &shape};
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), im.policy, std::move(opts));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    bool has_set_fp8 = false;
    bool has_vec_fp8 = false;
    bool has_kv_decode = false;
    bool has_qsa_attn = false;
    for (const auto& s : plan->steps) {
      const std::string_view name = registry.at(s.implementation).name;
      if (name == "llmp.set_rows.fp8") has_set_fp8 = true;
      if (name == "llmp.flash_attn_ext.vec_fp8") has_vec_fp8 = true;
      if (name == "llmp.kv_decode.fp8_f16") has_kv_decode = true;
      if (name == "llmp.qsa.topk_attn") has_qsa_attn = true;
    }
    EXPECT_TRUE(has_set_fp8);
    EXPECT_EQ(has_vec_fp8, want_vec_fp8);
    EXPECT_EQ(has_kv_decode, want_kv_decode);
    EXPECT_EQ(has_qsa_attn, want_qsa_attn);
  };

  // Non-selecting decode (read_cells <= budget + ratio - 1): direct FP8 vector attention.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kDecode,
                  .segments = {{.slot = 0,
                                .rows = 1,
                                .past = 16,
                                .read_cells = 256,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_vec_fp8=*/true, /*want_kv_decode=*/false, /*want_qsa_attn=*/false);
  // Non-selecting prefill (rows > 1): transient FP8 -> F16 decode for Tensor-Core FA2.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kPrefill,
                  .segments = {{.slot = 0,
                                .rows = 32,
                                .past = 0,
                                .read_cells = 256,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_vec_fp8=*/false, /*want_kv_decode=*/true, /*want_qsa_attn=*/false);
  // Selecting decode (read_cells > budget + ratio - 1): direct FP8 llmp.qsa.attn.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kDecode,
                  .segments = {{.slot = 0,
                                .rows = 1,
                                .past = 4095,
                                .read_cells = 4096,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_vec_fp8=*/false, /*want_kv_decode=*/false, /*want_qsa_attn=*/true);
}

TEST(GgmlLowerQwen38Test, MlaFp8KvLowersDecodeAndPrefillSteps) {
  const ex::Registry registry = PlanningRegistry();
  // Synthetic 1-layer GLM-4.7-Flash-shaped attention.mla spec (D=576/512, H=20, split_kv_b).
  constexpr std::uint64_t kWidth = 512;
  constexpr std::uint64_t kVocab = 128;
  constexpr std::uint64_t kHeads = 20;
  constexpr std::uint64_t kQLora = 256;
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kNope = 192;
  constexpr std::uint64_t kRope = 64;
  constexpr std::uint64_t kVDim = 256;
  constexpr std::uint64_t kQkDim = kNope + kRope;

  sp::ModelSpec spec;
  spec.version = 1;
  spec.pipeline = sp::PipelineKind::kLlm;
  sp::Stage stage;
  stage.role = sp::StageRole::kTarget;
  stage.context = kContext;
  stage.stream.width = kWidth;
  stage.embedding = sp::ComponentRef{
      .kind = "embedding.token", .version = 1, .weights = {{.role = "table", .tensor = "emb"}}};
  stage.heads.final_norm =
      sp::ComponentRef{.kind = "norm.rms",
                       .version = 1,
                       .params = {{.name = "eps", .value = 1e-6}},
                       .weights = {{.role = "weight", .tensor = "final_norm"}}};
  stage.heads.output = sp::ComponentRef{
      .kind = "head.linear", .version = 1, .weights = {{.role = "weight", .tensor = "lm_head"}}};
  stage.layers
      .push_back(
          sp::Layer{
              .components =
                  {
                      sp::ComponentRef{
                          .kind = "attention.mla",
                          .version = 1,
                          .params =
                              {
                                  {.name = "eps", .value = 1e-6},
                                  {.name = "heads", .value = static_cast<std::int64_t>(kHeads)},
                                  {.name = "kv_lora_rank",
                                   .value = static_cast<std::int64_t>(kKvLora)},
                                  {.name = "placement", .value = std::string("pre")},
                                  {.name = "q_lora_rank",
                                   .value =
                                       static_cast<std::int64_t>(kQLora)},
                                  {.name = "qk_nope_dim",
                                   .value =
                                       static_cast<std::int64_t>(kNope)},
                                  {.name = "qk_rope_dim",
                                   .value =
                                       static_cast<std::int64_t>(kRope)},
                                  {.name = "rope_base", .value = 1000000.0},
                                  {.name = "rope_style", .value = std::string("norm")},
                                  {.name = "split_kv_b", .value = true},
                                  {.name = "v_dim", .value = static_cast<std::int64_t>(kVDim)},
                              },
                          .weights =
                              {
                                  {.role = "k_b", .tensor = "l0.k_b"},
                                  {.role = "kv_a", .tensor = "l0.kv_a"},
                                  {.role = "kv_a_norm", .tensor = "l0.kv_a_norm"},
                                  {.role = "norm", .tensor = "l0.norm"},
                                  {.role = "output", .tensor = "l0.out"},
                                  {.role = "q_a", .tensor = "l0.q_a"},
                                  {.role = "q_a_norm", .tensor = "l0.q_a_norm"},
                                  {.role = "q_b", .tensor = "l0.q_b"},
                                  {.role = "v_b", .tensor = "l0.v_b"},
                              },
                      }}});
  spec.stages.push_back(std::move(stage));

  const auto make_t = [](std::string name, llmp::format::Encoding enc,
                         std::initializer_list<std::uint64_t> dims) {
    return co::BoundTensor{.name = std::move(name), .format = ir::Dense(enc, ir::ShapeOf(dims))};
  };
  const std::vector<co::BoundTensor> tensors = {
      make_t("emb", llmp::format::Encoding::kF16, {kWidth, kVocab}),
      make_t("final_norm", llmp::format::Encoding::kF32, {kWidth}),
      make_t("lm_head", llmp::format::Encoding::kF16, {kWidth, kVocab}),
      make_t("l0.norm", llmp::format::Encoding::kF32, {kWidth}),
      make_t("l0.q_a", llmp::format::Encoding::kF16, {kWidth, kQLora}),
      make_t("l0.q_a_norm", llmp::format::Encoding::kF32, {kQLora}),
      make_t("l0.q_b", llmp::format::Encoding::kF16, {kQLora, kHeads * kQkDim}),
      make_t("l0.kv_a", llmp::format::Encoding::kF16, {kWidth, kKvLora + kRope}),
      make_t("l0.kv_a_norm", llmp::format::Encoding::kF32, {kKvLora}),
      make_t("l0.k_b", llmp::format::Encoding::kF16, {kNope, kKvLora, kHeads}),
      make_t("l0.v_b", llmp::format::Encoding::kF16, {kKvLora, kVDim, kHeads}),
      make_t("l0.out", llmp::format::Encoding::kF16, {kHeads * kVDim, kWidth}),
  };

  sp::ModelSpec fp8_spec = spec;
  const auto budget = co::KvCacheEncodingBytes(fp8_spec, llmp::format::Encoding::kF8E4M3);
  ASSERT_TRUE(budget.has_value()) << budget.error();
  const auto applied = co::ApplyKvCacheEncoding(fp8_spec, llmp::format::Encoding::kF8E4M3, *budget);
  ASSERT_TRUE(applied.has_value()) << applied.error();

  // Verify -43.1% KV cache cell footprint (656 B vs 1,152 B for D=576/512).
  const auto f16_layout = co::StageLayoutUniform(spec, 0, kContext, kMaxRows, kExtent);
  const auto fp8_layout = co::StageLayoutUniform(fp8_spec, 0, kContext, kMaxRows, kExtent);
  ASSERT_TRUE(f16_layout.has_value()) << f16_layout.error();
  ASSERT_TRUE(fp8_layout.has_value()) << fp8_layout.error();
  ASSERT_EQ(f16_layout->items.size(), 1U);
  ASSERT_EQ(fp8_layout->items.size(), 1U);
  EXPECT_EQ(fp8_layout->items[0].contract.encoding, llmp::format::Encoding::kF8E4M3);
  EXPECT_EQ(f16_layout->items[0].contract.cell_bytes, 1152U);
  EXPECT_EQ(fp8_layout->items[0].contract.cell_bytes, 656U);

  const std::vector<std::span<const co::BoundTensor>> tables{tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&*fp8_layout};
  const auto plan_and_check = [&](const pl::StepShape& shape, bool want_mla_fp8,
                                  bool want_kv_decode, bool want_mma_mla) {
    auto step = co::BuildStep(
        fp8_spec, 0, shape,
        {.tensors = tables.at(0), .state = &*fp8_layout, .stages = stages, .artifacts = tables},
        {.mla_prefill = co::MlaPrefill::kMeasured, .device_arch = 121});
    ASSERT_TRUE(step.has_value()) << step.error();
    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) staged.push_back(in.tensor);
    pl::PlanOptions opts{.capturable = true,
                         .staged = staged,
                         .written = &kg::WrittenBytes,
                         .within = &kg::WithinRoot,
                         .shape = &shape};
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), {}, std::move(opts));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    bool has_mla_prep = false;
    bool has_mla_fp8 = false;
    bool has_kv_decode = false;
    bool has_raw_fp8_decode = false;
    bool has_mma_mla = false;
    for (const auto& s : plan->steps) {
      const std::string_view name = registry.at(s.implementation).name;
      if (name == "llmp.mla.kv_prep") has_mla_prep = true;
      if (name == "llmp.flash_attn_ext.mla_fp8") has_mla_fp8 = true;
      if (name == "llmp.mla.kv_decode_fp8_f16") has_kv_decode = true;
      if (name == "llmp.kv_decode.fp8_f16") has_raw_fp8_decode = true;
      if (name == "ggml.flash_attn_ext.mma_mla") has_mma_mla = true;
    }
    EXPECT_TRUE(has_mla_prep);
    EXPECT_EQ(has_mla_fp8, want_mla_fp8);
    EXPECT_EQ(has_kv_decode, want_kv_decode);
    EXPECT_FALSE(has_raw_fp8_decode);
    EXPECT_EQ(has_mma_mla, want_mma_mla);
  };

  // Absorbed decode (R=1): direct FP8 split-KV TC kernel, no F16 decode buffer.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kDecode,
                  .segments = {{.slot = 0,
                                .rows = 1,
                                .past = 1024,
                                .read_cells = 1280,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/true, /*want_kv_decode=*/false, /*want_mma_mla=*/false);
  // Absorbed multi-row decode (R=4): still direct FP8 split-KV TC kernel.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kDecode,
                  .segments = {{.slot = 0,
                                .rows = 4,
                                .past = 1024,
                                .read_cells = 1280,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/true, /*want_kv_decode=*/false, /*want_mma_mla=*/false);
  // Absorbed multi-row verify/prefill (R=32 <= 64): direct FP8 split-KV TC kernel.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kPrefill,
                  .segments = {{.slot = 0,
                                .rows = 32,
                                .past = 0,
                                .read_cells = 256,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/true, /*want_kv_decode=*/false, /*want_mma_mla=*/false);
  // Absorbed prefill above 64 rows (R=128): transient FP8 -> F16 decode + mma_mla.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kPrefill,
                  .segments = {{.slot = 0,
                                .rows = 128,
                                .past = 0,
                                .read_cells = 256,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/false, /*want_kv_decode=*/true, /*want_mma_mla=*/true);
  // Expanded prefill (R=512 on GB10): transient FP8 -> F16 decode + expanded MHA (not mma_mla).
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kPrefill,
                  .segments = {{.slot = 0,
                                .rows = 512,
                                .past = 0,
                                .read_cells = 512,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/false, /*want_kv_decode=*/true, /*want_mma_mla=*/false);
}

TEST(GgmlLowerQwen38Test, Nope512Fp8IndexerAndMultiSlotLowerDirectly) {
  const ex::Registry registry = PlanningRegistry();
  // Synthetic 1-layer GLM-5.3-Flash-shaped NoPE attention.mla spec (D=512/512, H=64, DSA kpool=4).
  constexpr std::uint64_t kWidth = 512;
  constexpr std::uint64_t kVocab = 128;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kQLora = 256;
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kNope = 192;
  constexpr std::uint64_t kVDim = 256;
  constexpr std::uint64_t kIdxHeads = 32;
  constexpr std::uint64_t kIdxDim = 128;
  constexpr std::uint64_t kIdxTopK = 2048;
  constexpr std::uint64_t kIdxKPool = 4;

  sp::ModelSpec spec;
  spec.version = 1;
  spec.pipeline = sp::PipelineKind::kLlm;
  sp::Stage stage;
  stage.role = sp::StageRole::kTarget;
  stage.context = kContext;
  stage.stream.width = kWidth;
  stage.embedding = sp::ComponentRef{
      .kind = "embedding.token", .version = 1, .weights = {{.role = "table", .tensor = "emb"}}};
  stage.heads.final_norm =
      sp::ComponentRef{.kind = "norm.rms",
                       .version = 1,
                       .params = {{.name = "eps", .value = 1e-6}},
                       .weights = {{.role = "weight", .tensor = "final_norm"}}};
  stage.heads.output = sp::ComponentRef{
      .kind = "head.linear", .version = 1, .weights = {{.role = "weight", .tensor = "lm_head"}}};
  stage.layers
      .push_back(
          sp::Layer{
              .components =
                  {
                      sp::ComponentRef{
                          .kind = "attention.mla",
                          .version = 1,
                          .params =
                              {
                                  {.name = "eps", .value = 1e-6},
                                  {.name = "heads", .value = static_cast<std::int64_t>(kHeads)},
                                  {.name = "index_dim",
                                   .value = static_cast<std::int64_t>(kIdxDim)},
                                  {.name = "index_heads",
                                   .value =
                                       static_cast<std::int64_t>(kIdxHeads)},
                                  {.name = "index_kpool",
                                   .value =
                                       static_cast<std::int64_t>(kIdxKPool)},
                                  {.name = "index_select_tail", .value = true},
                                  {.name = "index_topk",
                                   .value =
                                       static_cast<std::int64_t>(kIdxTopK)},
                                  {.name = "indexer", .value = true},
                                  {.name = "kv_lora_rank",
                                   .value =
                                       static_cast<std::int64_t>(kKvLora)},
                                  {.name = "placement", .value = std::string("pre")},
                                  {.name = "q_lora_rank",
                                   .value =
                                       static_cast<std::int64_t>(kQLora)},
                                  {.name = "qk_nope_dim",
                                   .value =
                                       static_cast<std::int64_t>(kNope)},
                                  {.name = "qk_rope_dim", .value = std::int64_t{0}},
                                  {.name = "split_kv_b", .value = true},
                                  {.name = "v_dim", .value = static_cast<std::int64_t>(kVDim)},
                              },
                          .weights =
                              {
                                  {.role = "idx_ape", .tensor = "l0.idx_ape"},
                                  {.role = "idx_gate", .tensor = "l0.idx_gate"},
                                  {.role = "idx_k", .tensor = "l0.idx_k"},
                                  {.role = "idx_k_norm", .tensor = "l0.idx_kn"},
                                  {.role = "idx_k_norm_bias", .tensor = "l0.idx_knb"},
                                  {.role = "idx_q", .tensor = "l0.idx_q"},
                                  {.role = "idx_weights", .tensor = "l0.idx_w"},
                                  {.role = "k_b", .tensor = "l0.k_b"},
                                  {.role = "kv_a", .tensor = "l0.kv_a"},
                                  {.role = "kv_a_norm", .tensor = "l0.kv_a_norm"},
                                  {.role = "norm", .tensor = "l0.norm"},
                                  {.role = "output", .tensor = "l0.out"},
                                  {.role = "q_a", .tensor = "l0.q_a"},
                                  {.role = "q_a_norm", .tensor = "l0.q_a_norm"},
                                  {.role = "q_b", .tensor = "l0.q_b"},
                                  {.role = "v_b", .tensor = "l0.v_b"},
                              },
                      }}});
  spec.stages.push_back(std::move(stage));

  const auto make_t = [](std::string name, llmp::format::Encoding enc,
                         std::initializer_list<std::uint64_t> dims) {
    return co::BoundTensor{.name = std::move(name), .format = ir::Dense(enc, ir::ShapeOf(dims))};
  };
  const std::vector<co::BoundTensor> tensors = {
      make_t("emb", llmp::format::Encoding::kF16, {kWidth, kVocab}),
      make_t("final_norm", llmp::format::Encoding::kF32, {kWidth}),
      make_t("lm_head", llmp::format::Encoding::kF16, {kWidth, kVocab}),
      make_t("l0.norm", llmp::format::Encoding::kF32, {kWidth}),
      make_t("l0.q_a", llmp::format::Encoding::kF16, {kWidth, kQLora}),
      make_t("l0.q_a_norm", llmp::format::Encoding::kF32, {kQLora}),
      make_t("l0.q_b", llmp::format::Encoding::kF16, {kQLora, kHeads * kNope}),
      make_t("l0.kv_a", llmp::format::Encoding::kF16, {kWidth, kKvLora}),
      make_t("l0.kv_a_norm", llmp::format::Encoding::kF32, {kKvLora}),
      make_t("l0.k_b", llmp::format::Encoding::kF16, {kNope, kKvLora, kHeads}),
      make_t("l0.v_b", llmp::format::Encoding::kF16, {kKvLora, kVDim, kHeads}),
      make_t("l0.out", llmp::format::Encoding::kF16, {kHeads * kVDim, kWidth}),
      make_t("l0.idx_q", llmp::format::Encoding::kF16, {kQLora, kIdxHeads * kIdxDim}),
      make_t("l0.idx_k", llmp::format::Encoding::kF16, {kWidth, kIdxDim}),
      make_t("l0.idx_kn", llmp::format::Encoding::kF32, {kIdxDim}),
      make_t("l0.idx_knb", llmp::format::Encoding::kF32, {kIdxDim}),
      make_t("l0.idx_w", llmp::format::Encoding::kF16, {kWidth, kIdxHeads}),
      make_t("l0.idx_gate", llmp::format::Encoding::kF16, {kWidth, kIdxDim}),
      make_t("l0.idx_ape", llmp::format::Encoding::kF32, {kIdxDim, kIdxKPool}),
  };

  sp::ModelSpec fp8_spec = spec;
  const auto budget = co::KvCacheEncodingBytes(fp8_spec, llmp::format::Encoding::kF8E4M3);
  ASSERT_TRUE(budget.has_value()) << budget.error();
  const auto applied = co::ApplyKvCacheEncoding(fp8_spec, llmp::format::Encoding::kF8E4M3, *budget);
  ASSERT_TRUE(applied.has_value()) << applied.error();

  const auto fp8_layout = co::StageLayoutUniform(fp8_spec, 0, kContext, kMaxRows, kExtent);
  ASSERT_TRUE(fp8_layout.has_value()) << fp8_layout.error();
  EXPECT_EQ(fp8_layout->items[0].contract.cell_bytes, 528U);

  const std::vector<std::span<const co::BoundTensor>> tables{tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&*fp8_layout};
  const auto plan_and_check = [&](const pl::StepShape& shape, bool want_mla_fp8,
                                  bool want_kv_decode, bool want_indexer) {
    auto step = co::BuildStep(
        fp8_spec, 0, shape,
        {.tensors = tables.at(0), .state = &*fp8_layout, .stages = stages, .artifacts = tables},
        {.mla_prefill = co::MlaPrefill::kMeasured, .device_arch = 121});
    ASSERT_TRUE(step.has_value()) << step.error();
    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) staged.push_back(in.tensor);
    pl::PlanOptions opts{.capturable = true,
                         .staged = staged,
                         .written = &kg::WrittenBytes,
                         .within = &kg::WithinRoot,
                         .shape = &shape};
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), {}, std::move(opts));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    bool has_mla_fp8 = false;
    bool has_kv_decode = false;
    bool has_indexer = false;
    for (const auto& s : plan->steps) {
      const std::string_view name = registry.at(s.implementation).name;
      if (name == "llmp.flash_attn_ext.mla_fp8") has_mla_fp8 = true;
      if (name == "llmp.mla.kv_decode_fp8_f16") has_kv_decode = true;
      if (name == kg::kLightningIndexerName || name == kg::kRoundedIndexScoreName) {
        has_indexer = true;
      }
    }
    EXPECT_EQ(has_mla_fp8, want_mla_fp8);
    EXPECT_EQ(has_kv_decode, want_kv_decode);
    EXPECT_EQ(has_indexer, want_indexer);
  };

  // 1. seq <= 2048 short-circuit (dense mask, direct FP8 MLA).
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kDecode,
                  .segments = {{.slot = 0,
                                .rows = 1,
                                .past = 1024,
                                .read_cells = 1280,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/true, /*want_kv_decode=*/false, /*want_indexer=*/false);
  // 2. seq > 2048 sparse DSA kpool=4 (R=1 and R=32 absorbed prefill: direct FP8 MLA).
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kDecode,
                  .segments = {{.slot = 0,
                                .rows = 1,
                                .past = 3000,
                                .read_cells = 3072,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/true, /*want_kv_decode=*/false, /*want_indexer=*/true);
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kPrefill,
                  .segments = {{.slot = 0,
                                .rows = 32,
                                .past = 3000,
                                .read_cells = 3072,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/true, /*want_kv_decode=*/false, /*want_indexer=*/true);
  // 3. Multi-slot B=2 with uneven contexts (slot 0 <= 2048 short-circuit, slot 1 > 2048 sparse).
  plan_and_check(
      {.stage = 0,
       .phase = pl::Phase::kDecode,
       .segments =
           {{.slot = 0, .rows = 1, .past = 200, .read_cells = 256, .outputs = 1, .want_head = true},
            {.slot = 1,
             .rows = 1,
             .past = 2500,
             .read_cells = 2560,
             .outputs = 1,
             .want_head = true}}},
      /*want_mla_fp8=*/true, /*want_kv_decode=*/false, /*want_indexer=*/true);
  // 4. ExpandedPrefillEligible transition (R=512: transient FP8 -> F16 decode + expanded MHA).
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kPrefill,
                  .segments = {{.slot = 0,
                                .rows = 512,
                                .past = 0,
                                .read_cells = 512,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mla_fp8=*/false, /*want_kv_decode=*/true, /*want_indexer=*/false);
}

TEST(GgmlLowerQwen38Test, SparseDsaD576RoutesToAbsorbedMmaMla) {
  const ex::Registry registry = PlanningRegistry();
  // Synthetic 1-layer GLM-5 / DeepSeek-V3.2-shaped D=576/512 attention.mla spec
  // (qk_rope_dim=64, kv_lora_rank=512, H=64, DSA index_topk=2048, index_kpool=4).
  constexpr std::uint64_t kWidth = 512;
  constexpr std::uint64_t kVocab = 128;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kQLora = 256;
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kNope = 192;
  constexpr std::uint64_t kRope = 64;
  constexpr std::uint64_t kVDim = 256;
  constexpr std::uint64_t kIdxHeads = 32;
  constexpr std::uint64_t kIdxDim = 128;
  constexpr std::uint64_t kIdxTopK = 2048;
  constexpr std::uint64_t kIdxKPool = 4;
  constexpr std::uint32_t kSparseContext = 16384;
  constexpr std::uint32_t kSparseMaxRows = 4096;

  sp::ModelSpec spec;
  spec.version = 1;
  spec.pipeline = sp::PipelineKind::kLlm;
  sp::Stage stage;
  stage.role = sp::StageRole::kTarget;
  stage.context = kSparseContext;
  stage.stream.width = kWidth;
  stage.embedding = sp::ComponentRef{
      .kind = "embedding.token", .version = 1, .weights = {{.role = "table", .tensor = "emb"}}};
  stage.heads.final_norm =
      sp::ComponentRef{.kind = "norm.rms",
                       .version = 1,
                       .params = {{.name = "eps", .value = 1e-6}},
                       .weights = {{.role = "weight", .tensor = "final_norm"}}};
  stage.heads.output = sp::ComponentRef{
      .kind = "head.linear", .version = 1, .weights = {{.role = "weight", .tensor = "lm_head"}}};
  stage.layers
      .push_back(
          sp::Layer{
              .components =
                  {
                      sp::ComponentRef{
                          .kind = "attention.mla",
                          .version = 1,
                          .params =
                              {
                                  {.name = "eps", .value = 1e-6},
                                  {.name = "heads", .value = static_cast<std::int64_t>(kHeads)},
                                  {.name = "index_dim",
                                   .value = static_cast<std::int64_t>(kIdxDim)},
                                  {.name = "index_heads",
                                   .value =
                                       static_cast<std::int64_t>(kIdxHeads)},
                                  {.name = "index_kpool",
                                   .value =
                                       static_cast<std::int64_t>(kIdxKPool)},
                                  {.name = "index_select_tail", .value = true},
                                  {.name = "index_topk",
                                   .value =
                                       static_cast<std::int64_t>(kIdxTopK)},
                                  {.name = "indexer", .value = true},
                                  {.name = "kv_lora_rank",
                                   .value =
                                       static_cast<std::int64_t>(kKvLora)},
                                  {.name = "placement", .value = std::string("pre")},
                                  {.name = "q_lora_rank",
                                   .value =
                                       static_cast<std::int64_t>(kQLora)},
                                  {.name = "qk_nope_dim",
                                   .value =
                                       static_cast<std::int64_t>(kNope)},
                                  {.name = "qk_rope_dim",
                                   .value =
                                       static_cast<std::int64_t>(kRope)},
                                  {.name = "rope_base", .value = 1000000.0},
                                  {.name = "split_kv_b", .value = true},
                                  {.name = "v_dim", .value = static_cast<std::int64_t>(kVDim)},
                              },
                          .weights =
                              {
                                  {.role = "idx_ape", .tensor = "l0.idx_ape"},
                                  {.role = "idx_gate", .tensor = "l0.idx_gate"},
                                  {.role = "idx_k", .tensor = "l0.idx_k"},
                                  {.role = "idx_k_norm", .tensor = "l0.idx_kn"},
                                  {.role = "idx_k_norm_bias", .tensor = "l0.idx_knb"},
                                  {.role = "idx_q", .tensor = "l0.idx_q"},
                                  {.role = "idx_weights", .tensor = "l0.idx_w"},
                                  {.role = "k_b", .tensor = "l0.k_b"},
                                  {.role = "kv_a", .tensor = "l0.kv_a"},
                                  {.role = "kv_a_norm", .tensor = "l0.kv_a_norm"},
                                  {.role = "norm", .tensor = "l0.norm"},
                                  {.role = "output", .tensor = "l0.out"},
                                  {.role = "q_a", .tensor = "l0.q_a"},
                                  {.role = "q_a_norm", .tensor = "l0.q_a_norm"},
                                  {.role = "q_b", .tensor = "l0.q_b"},
                                  {.role = "v_b", .tensor = "l0.v_b"},
                              },
                      }}});
  spec.stages.push_back(std::move(stage));

  const auto make_t = [](std::string name, llmp::format::Encoding enc,
                         std::initializer_list<std::uint64_t> dims) {
    return co::BoundTensor{.name = std::move(name), .format = ir::Dense(enc, ir::ShapeOf(dims))};
  };
  const std::vector<co::BoundTensor> tensors = {
      make_t("emb", llmp::format::Encoding::kF16, {kWidth, kVocab}),
      make_t("final_norm", llmp::format::Encoding::kF32, {kWidth}),
      make_t("lm_head", llmp::format::Encoding::kF16, {kWidth, kVocab}),
      make_t("l0.norm", llmp::format::Encoding::kF32, {kWidth}),
      make_t("l0.q_a", llmp::format::Encoding::kF16, {kWidth, kQLora}),
      make_t("l0.q_a_norm", llmp::format::Encoding::kF32, {kQLora}),
      make_t("l0.q_b", llmp::format::Encoding::kF16, {kQLora, kHeads * (kNope + kRope)}),
      make_t("l0.kv_a", llmp::format::Encoding::kF16, {kWidth, kKvLora + kRope}),
      make_t("l0.kv_a_norm", llmp::format::Encoding::kF32, {kKvLora}),
      make_t("l0.k_b", llmp::format::Encoding::kF16, {kNope, kKvLora, kHeads}),
      make_t("l0.v_b", llmp::format::Encoding::kF16, {kKvLora, kVDim, kHeads}),
      make_t("l0.out", llmp::format::Encoding::kF16, {kHeads * kVDim, kWidth}),
      make_t("l0.idx_q", llmp::format::Encoding::kF16, {kQLora, kIdxHeads * kIdxDim}),
      make_t("l0.idx_k", llmp::format::Encoding::kF16, {kWidth, kIdxDim}),
      make_t("l0.idx_kn", llmp::format::Encoding::kF32, {kIdxDim}),
      make_t("l0.idx_knb", llmp::format::Encoding::kF32, {kIdxDim}),
      make_t("l0.idx_w", llmp::format::Encoding::kF16, {kWidth, kIdxHeads}),
      make_t("l0.idx_gate", llmp::format::Encoding::kF16, {kWidth, kIdxDim}),
      make_t("l0.idx_ape", llmp::format::Encoding::kF32, {kIdxDim, kIdxKPool}),
  };

  sp::ModelSpec fp8_spec = spec;
  const auto budget = co::KvCacheEncodingBytes(fp8_spec, llmp::format::Encoding::kF8E4M3);
  ASSERT_TRUE(budget.has_value()) << budget.error();
  const auto applied = co::ApplyKvCacheEncoding(fp8_spec, llmp::format::Encoding::kF8E4M3, *budget);
  ASSERT_TRUE(applied.has_value()) << applied.error();

  const auto fp8_layout =
      co::StageLayoutUniform(fp8_spec, 0, kSparseContext, kSparseMaxRows, kExtent);
  ASSERT_TRUE(fp8_layout.has_value()) << fp8_layout.error();
  EXPECT_EQ(fp8_layout->items[0].contract.cell_bytes, 656U);

  const std::vector<std::span<const co::BoundTensor>> tables{tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&*fp8_layout};
  const auto plan_and_check = [&](const pl::StepShape& shape, bool want_mma_mla,
                                  bool want_mla_fp8) {
    auto step = co::BuildStep(
        fp8_spec, 0, shape,
        {.tensors = tables.at(0), .state = &*fp8_layout, .stages = stages, .artifacts = tables},
        {.mla_prefill = co::MlaPrefill::kMeasured, .device_arch = 121});
    ASSERT_TRUE(step.has_value()) << step.error();
    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) staged.push_back(in.tensor);
    pl::PlanOptions opts{.capturable = true,
                         .staged = staged,
                         .written = &kg::WrittenBytes,
                         .within = &kg::WithinRoot,
                         .shape = &shape};
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), {}, std::move(opts));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    bool has_mma_mla = false;
    bool has_mla_fp8 = false;
    for (const auto& s : plan->steps) {
      const std::string_view name = registry.at(s.implementation).name;
      if (name == "ggml.flash_attn_ext.mma_mla") has_mma_mla = true;
      if (name == "llmp.flash_attn_ext.mla_fp8") has_mla_fp8 = true;
    }
    EXPECT_EQ(has_mma_mla, want_mma_mla);
    EXPECT_EQ(has_mla_fp8, want_mla_fp8);
  };

  // Sparse DSA prefill above index_topk (past=8192, rows=3495, read=11776):
  // routes to absorbed ggml.flash_attn_ext.mma_mla instead of ExpandedPrefill.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kPrefill,
                  .segments = {{.slot = 0,
                                .rows = 3495,
                                .past = 8192,
                                .read_cells = 11776,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mma_mla=*/true, /*want_mla_fp8=*/false);
  // Dense prefill below index_topk (past=0, rows=512, read=512): stays ExpandedPrefill.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kPrefill,
                  .segments = {{.slot = 0,
                                .rows = 512,
                                .past = 0,
                                .read_cells = 512,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mma_mla=*/false, /*want_mla_fp8=*/false);
  // Multi-row sparse verify (past=8192, rows=16, read=8448): direct llmp.flash_attn_ext.mla_fp8.
  plan_and_check({.stage = 0,
                  .phase = pl::Phase::kVerify,
                  .segments = {{.slot = 0,
                                .rows = 16,
                                .past = 8192,
                                .read_cells = 8448,
                                .outputs = 1,
                                .want_head = true}}},
                 /*want_mma_mla=*/false, /*want_mla_fp8=*/true);
}

TEST(GgmlLowerQwen38Test, HcBf16ResidualCompactionGatedAndRespectsBoundaries) {
  constexpr std::int64_t width = 64;
  constexpr std::int64_t hc = 4;
  constexpr std::int64_t rows = 8;
  const auto registry = PlanningRegistry();
  const pl::StepShape shape{.segments = {{.rows = rows, .outputs = rows}}};

  enum class Mode { kInternal, kKeptStreams, kPartialView, kNonHcConsumer };
  const auto lower_chain = [&](bool grant_bf16, Mode mode) {
    ir::Builder b;
    const auto x0 =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, hc, rows})));
    const auto norm = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width * hc})));
    const auto inject =
        b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({width * hc, hc})));
    const auto out0 = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, rows})));
    const auto out1 = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, rows})));
    const auto log0 = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({hc, rows})));
    const std::array enc3{llmp::format::Encoding::kBF16, llmp::format::Encoding::kF32,
                          llmp::format::Encoding::kF32};
    const ir::HcNormPostParams hp{.eps = 1e-6F, .streams = hc};
    const auto p0 =
        b.Fused(ir::FusedKind::kHcPrep, std::array{x0, norm, inject, out0, log0}, hp, enc3);
    const auto p1 =
        b.Fused(ir::FusedKind::kHcPrep, std::array{p0[2], norm, inject, out1, p0[1]}, hp, enc3);
    b.Output(p1[0]);
    b.Output(p1[1]);
    b.Output(p1[2]);
    if (mode == Mode::kKeptStreams) {
      b.Output(p0[2]);
    } else if (mode == Mode::kPartialView) {
      const auto nb = ir::NaturalStrides(
          ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, hc, rows})));
      const ir::TensorId slice =
          b.View(p0[2], ir::ShapeOf({width, 1, rows}), {nb[0], nb[1], nb[2], 0}, nb[1]);
      b.Output(slice);
    } else if (mode == Mode::kNonHcConsumer) {
      b.Output(b.Unary(p0[2], ir::UnaryFn::kSilu));
    }
    auto graph = std::move(b).Finish();
    EXPECT_TRUE(graph);
    co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
    std::vector<ir::TensorId> staged{x0, norm, inject, out0, out1, log0};
    for (const auto t : staged)
      step.inputs.push_back({.tensor = t, .kind = co::InputKind::kFeatures});
    pl::Policy policy{};
    if (grant_bf16) {
      policy.numerical_candidates = {pl::NumericalChange::kBf16ResidualCarry};
      pl::Canonicalize(policy);
    }
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                         {.staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    EXPECT_TRUE(plan) << llmp::test_support::Failed(plan, &pl::PlanFailure::detail).value_or("");
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
    EXPECT_TRUE(lowered)
        << llmp::test_support::Failed(lowered, &kg::KernelFailure::detail).value_or("");
    std::vector<std::string_view> impls;
    for (const auto& st : lowered->plan.steps) impls.push_back(st.implementation);
    return impls;
  };

  // Qualified internal edge: p0 -> bf16_out, p1 -> bf16_in (p1[2] is a graph output so stays F32).
  {
    const auto impls = lower_chain(/*grant_bf16=*/true, Mode::kInternal);
    EXPECT_TRUE(std::ranges::contains(impls, kg::kHcPrepBf16OutName));
    EXPECT_TRUE(std::ranges::contains(impls, kg::kHcPrepBf16InName));
  }
  // Unqualified (no D-126 grant): no compact BF16 HC residual recipes emitted.
  {
    const auto impls = lower_chain(/*grant_bf16=*/false, Mode::kInternal);
    EXPECT_FALSE(std::ranges::contains(impls, kg::kHcPrepBf16OutName));
    EXPECT_FALSE(std::ranges::contains(impls, kg::kHcPrepBf16Name));
    EXPECT_FALSE(std::ranges::contains(impls, kg::kHcPrepBf16InName));
  }
  // Negative cases: kept streams output, partial view into streams, or non-HC consumer.
  for (const Mode neg : {Mode::kKeptStreams, Mode::kPartialView, Mode::kNonHcConsumer}) {
    const auto impls = lower_chain(/*grant_bf16=*/true, neg);
    EXPECT_FALSE(std::ranges::contains(impls, kg::kHcPrepBf16OutName));
    EXPECT_FALSE(std::ranges::contains(impls, kg::kHcPrepBf16Name));
    EXPECT_FALSE(std::ranges::contains(impls, kg::kHcPrepBf16InName));
  }

  // Per-site scoping: two independent eligible HC chains in one graph, where only the first
  // carries a qualified hc_bf16_residual Applied entry; the second must remain F32.
  {
    ir::Builder b;
    const auto x0a =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, hc, rows})));
    const auto x0b =
        b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, hc, rows})));
    const auto norm = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width * hc})));
    const auto inject =
        b.Input(ir::Dense(llmp::format::Encoding::kBF16, ir::ShapeOf({width * hc, hc})));
    const auto out0 = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, rows})));
    const auto out1 = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, rows})));
    const auto log0 = b.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({hc, rows})));
    const std::array enc3{llmp::format::Encoding::kBF16, llmp::format::Encoding::kF32,
                          llmp::format::Encoding::kF32};
    const ir::HcNormPostParams hp{.eps = 1e-6F, .streams = hc};
    const auto p0a =
        b.Fused(ir::FusedKind::kHcPrep, std::array{x0a, norm, inject, out0, log0}, hp, enc3);
    const auto p1a =
        b.Fused(ir::FusedKind::kHcPrep, std::array{p0a[2], norm, inject, out1, p0a[1]}, hp, enc3);
    const auto p0b =
        b.Fused(ir::FusedKind::kHcPrep, std::array{x0b, norm, inject, out0, log0}, hp, enc3);
    const auto p1b =
        b.Fused(ir::FusedKind::kHcPrep, std::array{p0b[2], norm, inject, out1, p0b[1]}, hp, enc3);
    b.Output(p1a[0]);
    b.Output(p1a[1]);
    b.Output(p1a[2]);
    b.Output(p1b[0]);
    b.Output(p1b[1]);
    b.Output(p1b[2]);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
    std::vector<ir::TensorId> staged{x0a, x0b, norm, inject, out0, out1, log0};
    for (const auto t : staged)
      step.inputs.push_back({.tensor = t, .kind = co::InputKind::kFeatures});
    pl::Policy policy{};
    policy.numerical_candidates = {pl::NumericalChange::kBf16ResidualCarry};
    pl::Canonicalize(policy);
    auto plan = pl::Plan(step.graph.Clone(), registry, Gb10(), policy,
                         {.staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, &pl::PlanFailure::detail).value_or("");

    // Keep only the first hc_bf16_residual Applied entry; drop the second.
    int seen_hc_applied = 0;
    std::erase_if(plan->applied, [&](const pl::Applied& a) {
      if (a.pattern == "hc_bf16_residual") {
        return (++seen_hc_applied) > 1;
      }
      return false;
    });
    ASSERT_EQ(seen_hc_applied, 2);

    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered)
        << llmp::test_support::Failed(lowered, &kg::KernelFailure::detail).value_or("");
    int bf16_out = 0;
    int bf16_in = 0;
    int plain_f32 = 0;
    for (const auto& st : lowered->plan.steps) {
      if (st.implementation == kg::kHcPrepBf16OutName) ++bf16_out;
      if (st.implementation == kg::kHcPrepBf16InName) ++bf16_in;
      if (st.implementation == kg::kHcPrepName) ++plain_f32;
    }
    EXPECT_EQ(bf16_out, 1);
    EXPECT_EQ(bf16_in, 1);
    EXPECT_EQ(plain_f32, 2);
  }
}

TEST(GgmlLowerQwen38Test, FusedQsaAcceptsLargeAndNonPowerOfTwoPoolingRatios) {
  const auto registry = PlanningRegistry();
  const Import& imp = ImportOf(fx::Form::kGguf);
  const std::array<std::span<const co::BoundTensor>, 1> artifacts{imp.source.tensors};
  struct Case {
    std::int64_t ratio;
    std::int64_t budget;
    std::uint32_t context;
    std::uint32_t rows;
    std::uint32_t past;
    std::uint32_t read;
  };
  for (const Case c :
       {Case{.ratio = 512, .budget = 1024, .context = 4096, .rows = 1, .past = 2047, .read = 4096},
        Case{.ratio = 384, .budget = 256, .context = 750, .rows = 750, .past = 0, .read = 750}}) {
    SCOPED_TRACE(std::format("ratio={} budget={} context={}", c.ratio, c.budget, c.context));
    sp::ModelSpec spec = *imp.spec;
    for (auto& layer : spec.stages[0].layers) {
      for (auto& comp : layer.components) {
        if (comp.kind == "attention.qsa") {
          for (auto& p : comp.params) {
            if (p.name == "ratio") p.value = sp::ParamValue(c.ratio);
            if (p.name == "budget") p.value = sp::ParamValue(c.budget);
          }
        }
      }
    }
    auto layout = co::StageLayout(spec, 0, c.context, c.rows);
    ASSERT_TRUE(layout) << layout.error();
    const pl::StepShape shape{
        .segments = {
            {.slot = 0, .rows = c.rows, .past = c.past, .read_cells = c.read, .outputs = 1}}};
    const co::Bindings bindings{
        .tensors = imp.source.tensors, .state = &*layout, .artifacts = artifacts};
    auto step = co::BuildStep(spec, 0, shape, bindings);
    ASSERT_TRUE(step) << step.error();
    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) {
      if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
    }
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), imp.policy,
                         {.staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, &pl::PlanFailure::detail).value_or("");
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, *step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered)
        << llmp::test_support::Failed(lowered, &kg::KernelFailure::detail).value_or("");
    const bool has_pool = std::ranges::any_of(lowered->plan.steps, [](const kg::PlanStep& s) {
      return s.implementation == kg::kQsaPoolStreamingName;
    });
    EXPECT_TRUE(has_pool);
  }
}

TEST(GgmlLowerQwen38Test, FusedQsaBlockPositionsWindowStaysOChunkAt256KContext) {
  const auto registry = PlanningRegistry();
  const Import& imp = ImportOf(fx::Form::kGguf);
  const std::array<std::span<const co::BoundTensor>, 1> artifacts{imp.source.tensors};
  constexpr std::uint32_t kLongContext = 262144;
  constexpr std::uint32_t kRatio = 4;
  struct Case {
    std::uint32_t rows;
    std::uint32_t past;
    std::uint64_t expected_blocks;
    std::uint64_t expected_bytes;
  };
  for (const Case c : {Case{.rows = 1, .past = 200000, .expected_blocks = 1, .expected_bytes = 16},
                       Case{.rows = 512,
                            .past = 196608,
                            .expected_blocks = 512 / kRatio,
                            .expected_bytes = 4ULL * (512 / kRatio) * sizeof(std::int32_t)}}) {
    SCOPED_TRACE(std::format("rows={} past={}", c.rows, c.past));
    auto layout = co::StageLayout(*imp.spec, 0, kLongContext, c.rows);
    ASSERT_TRUE(layout) << layout.error();
    const pl::StepShape shape{
        .segments = {
            {.slot = 0, .rows = c.rows, .past = c.past, .read_cells = kLongContext, .outputs = 1}}};
    const co::Bindings bindings{
        .tensors = imp.source.tensors, .state = &*layout, .artifacts = artifacts};
    auto step = co::BuildStep(*imp.spec, 0, shape, bindings);
    ASSERT_TRUE(step) << step.error();
    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) {
      if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
    }
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), imp.policy,
                         {.staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape});
    ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, &pl::PlanFailure::detail).value_or("");
    const kn::Addresses addresses{};
    auto lowered = kg::LowerStep({*plan, *step, shape, addresses}, registry, Device());
    ASSERT_TRUE(lowered)
        << llmp::test_support::Failed(lowered, &kg::KernelFailure::detail).value_or("");
    std::size_t bp_slots = 0;
    for (const kn::InputSlot& slot : lowered->inputs) {
      if (slot.kind != kn::InputKind::kBlockPositions) continue;
      ++bp_slots;
      EXPECT_TRUE(slot.step_window);
      EXPECT_EQ(slot.sections, 4U);
      EXPECT_EQ(slot.read, c.expected_blocks);
      EXPECT_EQ(slot.bytes, c.expected_bytes);
    }
    EXPECT_EQ(bp_slots, 1U);
  }
}

TEST(GgmlLowerQwen38Test, MixedFusedAndUnfusedQsaBlockPositionsLowersCleanly) {
  const auto registry = PlanningRegistry();
  const Import& imp = ImportOf(fx::Form::kGguf);
  const std::array<std::span<const co::BoundTensor>, 1> artifacts{imp.source.tensors};
  constexpr std::uint32_t kTestContext = 256;
  constexpr std::uint32_t kRatio = 4;
  auto layout = co::StageLayout(*imp.spec, 0, kTestContext, 1);
  ASSERT_TRUE(layout) << layout.error();
  const pl::StepShape shape{
      .segments = {{.slot = 0, .rows = 1, .past = 15, .read_cells = kTestContext, .outputs = 1}}};
  const co::Bindings bindings{
      .tensors = imp.source.tensors, .state = &*layout, .artifacts = artifacts};
  auto step = co::BuildStep(*imp.spec, 0, shape, bindings);
  ASSERT_TRUE(step) << step.error();

  // Add a non-fused consumer of the shared kBlockPositions leaf (mirroring a
  // model with both fused kMeanPoolNormRopeStore and unfused QSA layers).
  std::optional<ir::TensorId> bp_leaf;
  for (const co::StepInput& in : step->inputs) {
    if (in.kind == co::InputKind::kBlockPositions) {
      bp_leaf = in.tensor;
      break;
    }
  }
  ASSERT_TRUE(bp_leaf.has_value());
  ir::Builder b;
  for (const ir::Node& n : step->graph.nodes()) {
    b.SetComponent(n.component);
    if (n.batch == ir::Batch::kPerOwner)
      b.SetOwner(step->graph.tensor(n.out[0]).segment);
    else
      b.SetJoined();
    std::array<ir::TensorDesc, ir::kMaxOutputs> requested{};
    for (std::size_t i = 0; i < n.nout; ++i) requested[i] = step->graph.tensor(n.out[i]);
    const auto made = b.Emit(n.key, n.params, n.sources(), std::span(requested).first(n.nout),
                             step->graph.name(n.out[0]));
    for (std::size_t i = 0; i < n.nout; ++i) ASSERT_EQ(made[i], n.out[i]);
  }
  for (const ir::TensorId t : step->graph.outputs()) b.Output(t);
  for (const ir::TensorId t : step->graph.keep()) b.Keep(t);
  b.SetOwner(0);
  const ir::TensorId unfused_read = b.Cont(*bp_leaf);
  b.Keep(unfused_read);
  auto mixed = std::move(b).Finish();
  ASSERT_TRUE(mixed.has_value()) << mixed.error().detail;
  step->graph = std::move(*mixed);

  std::vector<ir::TensorId> staged;
  for (const co::StepInput& in : step->inputs) {
    if (in.kind != co::InputKind::kCellPositions) staged.push_back(in.tensor);
  }
  auto plan = pl::Plan(
      step->graph.Clone(), registry, Gb10(), imp.policy,
      {.staged = staged, .written = &kg::WrittenBytes, .within = &kg::WithinRoot, .shape = &shape});
  ASSERT_TRUE(plan) << llmp::test_support::Failed(plan, &pl::PlanFailure::detail).value_or("");
  const kn::Addresses addresses{};
  auto lowered = kg::LowerStep({*plan, *step, shape, addresses}, registry, Device());
  ASSERT_TRUE(lowered)
      << llmp::test_support::Failed(lowered, &kg::KernelFailure::detail).value_or("");

  // Shared kBlockPositions leaf stays full [4 * total_blocks] (step_window = false).
  std::size_t bp_slots = 0;
  for (const kn::InputSlot& slot : lowered->inputs) {
    if (slot.kind != kn::InputKind::kBlockPositions) continue;
    ++bp_slots;
    EXPECT_FALSE(slot.step_window);
    EXPECT_EQ(slot.sections, 4U);
    EXPECT_EQ(slot.read, kTestContext / kRatio);
    EXPECT_EQ(slot.bytes, 4ULL * (kTestContext / kRatio) * sizeof(std::int32_t));
  }
  EXPECT_EQ(bp_slots, 1U);

  // Every lowered fused QsaPool node marks block_positions_windowed = false.
  std::size_t pool_nodes = 0;
  for (const kg::PlanStep& s : lowered->plan.steps) {
    if (s.implementation != kg::kQsaPoolName && s.implementation != kg::kQsaPoolStreamingName) {
      continue;
    }
    ASSERT_EQ(s.nodes.size(), 1U);
    ++pool_nodes;
    EXPECT_FALSE(kg::QsaPoolBlockPositionsWindowed(s.nodes[0]));
  }
  EXPECT_GT(pool_nodes, 0U);
}

TEST(GgmlLowerQwen38Test, KdaPipelineFusionsConvSiblingsDirectStateAndNormGate) {
  const ex::Registry registry = PlanningRegistry();
  constexpr std::uint64_t kWidth = 256;
  constexpr std::uint64_t kVocab = 128;
  constexpr std::uint64_t kHeads = 32;
  constexpr std::uint64_t kHeadDim = 128;
  constexpr std::uint64_t kHd = kHeads * kHeadDim;
  constexpr std::uint64_t kFRank = 128;
  constexpr std::uint64_t kGRank = 128;
  constexpr std::uint64_t kConv = 4;

  const auto make_t = [](std::string name, llmp::format::Encoding enc,
                         std::initializer_list<std::uint64_t> dims) {
    const auto layout =
        (enc == llmp::format::Encoding::kF32 || enc == llmp::format::Encoding::kF16 ||
         enc == llmp::format::Encoding::kBF16)
            ? llmp::format::Layout::kDense
            : llmp::format::Layout::kGgmlBlocks;
    return co::BoundTensor{.name = std::move(name),
                           .format = llmp::format::TensorFormat{
                               .encoding = enc, .layout = layout, .shape = ir::ShapeOf(dims)}};
  };

  for (const bool fused_qkv : {true, false}) {
    SCOPED_TRACE(fused_qkv ? "fused_qkv=true" : "fused_qkv=false");
    sp::ModelSpec spec;
    spec.version = 1;
    spec.pipeline = sp::PipelineKind::kLlm;
    sp::Stage stage;
    stage.role = sp::StageRole::kTarget;
    stage.context = kContext;
    stage.stream.width = kWidth;
    stage.folds = {"ssm.a_neg_exp"};
    stage.embedding = sp::ComponentRef{
        .kind = "embedding.token", .version = 1, .weights = {{.role = "table", .tensor = "emb"}}};
    stage.heads.final_norm =
        sp::ComponentRef{.kind = "norm.rms",
                         .version = 1,
                         .params = {{.name = "eps", .value = 1e-5}},
                         .weights = {{.role = "weight", .tensor = "final_norm"}}};
    stage.heads.output = sp::ComponentRef{
        .kind = "head.linear", .version = 1, .weights = {{.role = "weight", .tensor = "lm_head"}}};
    std::vector<sp::WeightBinding> weights{
        {.role = "input_norm", .tensor = "l0.input_norm"},
        {.role = "f_a", .tensor = "l0.f_a"},
        {.role = "f_b", .tensor = "l0.f_b"},
        {.role = "dt_bias", .tensor = "l0.dt_bias"},
        {.role = "a", .tensor = "l0.a"},
        {.role = "beta", .tensor = "l0.beta"},
        {.role = "g_a", .tensor = "l0.g_a"},
        {.role = "g_b", .tensor = "l0.g_b"},
        {.role = "norm", .tensor = "l0.norm"},
        {.role = "output", .tensor = "l0.out"},
    };
    std::vector<co::BoundTensor> tensors{
        make_t("emb", llmp::format::Encoding::kF16, {kWidth, kVocab}),
        make_t("final_norm", llmp::format::Encoding::kF32, {kWidth}),
        make_t("lm_head", llmp::format::Encoding::kF16, {kWidth, kVocab}),
        make_t("l0.input_norm", llmp::format::Encoding::kF32, {kWidth}),
        make_t("l0.f_a", llmp::format::Encoding::kF16, {kWidth, kFRank}),
        make_t("l0.f_b", llmp::format::Encoding::kF16, {kFRank, kHd}),
        make_t("l0.dt_bias", llmp::format::Encoding::kF32, {kHd}),
        make_t("l0.a", llmp::format::Encoding::kF32, {kHeads}),
        make_t("l0.beta", llmp::format::Encoding::kF16, {kWidth, kHeads}),
        make_t("l0.g_a", llmp::format::Encoding::kF16, {kWidth, kGRank}),
        make_t("l0.g_b", llmp::format::Encoding::kF16, {kGRank, kHd}),
        make_t("l0.norm", llmp::format::Encoding::kF32, {kHeadDim}),
        make_t("l0.out", llmp::format::Encoding::kQ4_K, {kHd, kWidth}),
    };
    if (fused_qkv) {
      weights.push_back({.role = "qkv", .tensor = "l0.qkv"});
      weights.push_back({.role = "conv", .tensor = "l0.conv"});
      tensors.push_back(make_t("l0.qkv", llmp::format::Encoding::kQ4_K, {kWidth, 3 * kHd}));
      tensors.push_back(make_t("l0.conv", llmp::format::Encoding::kF32, {kConv, 3 * kHd}));
    } else {
      weights.push_back({.role = "q", .tensor = "l0.q"});
      weights.push_back({.role = "k", .tensor = "l0.k"});
      weights.push_back({.role = "v", .tensor = "l0.v"});
      weights.push_back({.role = "q_conv", .tensor = "l0.q_conv"});
      weights.push_back({.role = "k_conv", .tensor = "l0.k_conv"});
      weights.push_back({.role = "v_conv", .tensor = "l0.v_conv"});
      tensors.push_back(make_t("l0.q", llmp::format::Encoding::kQ4_K, {kWidth, kHd}));
      tensors.push_back(make_t("l0.k", llmp::format::Encoding::kQ4_K, {kWidth, kHd}));
      tensors.push_back(make_t("l0.v", llmp::format::Encoding::kQ4_K, {kWidth, kHd}));
      tensors.push_back(make_t("l0.q_conv", llmp::format::Encoding::kF32, {kConv, kHd}));
      tensors.push_back(make_t("l0.k_conv", llmp::format::Encoding::kF32, {kConv, kHd}));
      tensors.push_back(make_t("l0.v_conv", llmp::format::Encoding::kF32, {kConv, kHd}));
    }
    stage.layers
        .push_back(
            sp::Layer{
                .components =
                    {
                        sp::ComponentRef{
                            .kind = "attention.kda",
                            .version = 1,
                            .params =
                                {
                                    {.name = "placement", .value = std::string("pre")},
                                    {.name = "output_gate", .value = std::string("sigmoid")},
                                    {.name = "eps", .value = 1e-5},
                                    {.name = "qk_eps", .value = 1e-6},
                                    {.name = "heads", .value = static_cast<std::int64_t>(kHeads)},
                                    {.name = "head_dim",
                                     .value =
                                         static_cast<std::int64_t>(kHeadDim)},
                                    {.name = "conv", .value = static_cast<std::int64_t>(kConv)},
                                    {.name = "f_rank", .value = static_cast<std::int64_t>(kFRank)},
                                    {.name = "g_rank", .value = static_cast<std::int64_t>(kGRank)},
                                    {.name = "a_log", .value = false},
                                    {.name = "fused_qkv", .value = fused_qkv},
                                    {.name = "gate_lower_bound", .value = -5.0},
                                },
                            .weights = std::move(weights),
                        }}});
    spec.stages.push_back(std::move(stage));

    const auto layout = co::StageLayoutUniform(spec, 0, kContext, kMaxRows, kExtent);
    ASSERT_TRUE(layout.has_value()) << layout.error();
    const std::vector<std::span<const co::BoundTensor>> tables{tensors};
    const std::vector<const md::StateLayoutDerived*> stages{&*layout};
    const co::Bindings bindings{
        .tensors = tables.at(0), .state = &*layout, .stages = stages, .artifacts = tables};

    struct Counts {
      std::size_t kda_step = 0;
      std::size_t kda_owners_step_fused = 0;
      std::size_t kda_chunk_norm_gate = 0;
      std::size_t kda_decay_chunk_norm_gate = 0;
      std::size_t kda_conv_decay_chunk_norm_gate = 0;
      std::size_t gdn_conv = 0;
      std::size_t gdn_owners_conv = 0;
      std::size_t gdn_history = 0;
      std::size_t gdn_norm_gate = 0;
      std::size_t bf16_siblings = 0;
      std::size_t bf16_sibling_outputs = 0;
      std::size_t set_rows = 0;
      std::size_t recurrent_state_set_rows = 0;
      std::size_t ssm_conv = 0;
      std::int32_t kda_write_flag = -1;
      std::int32_t kda_state_only_flag = -1;
    };

    const auto lower_and_count = [&](const co::StepGraph& built, const pl::StepShape& shape) {
      Counts c;
      std::vector<ir::TensorId> staged;
      for (const co::StepInput& in : built.inputs) staged.push_back(in.tensor);
      auto plan = pl::Plan(built.graph.Clone(), registry, Gb10(), {},
                           {.capturable = true,
                            .staged = staged,
                            .written = &kg::WrittenBytes,
                            .within = &kg::WithinRoot,
                            .shape = &shape});
      EXPECT_TRUE(plan.has_value()) << (plan ? "" : plan.error().detail);
      if (!plan) return c;
      for (const auto& ps : plan->steps) {
        if (registry.at(ps.implementation).name == kg::kMulMatBf16Siblings && !ps.nodes.empty()) {
          c.bf16_sibling_outputs += plan->graph.node(ps.nodes[0]).nout;
        }
      }
      const kn::Addresses addresses{};
      auto lowered = kg::LowerStep({*plan, built, shape, addresses}, registry, Device());
      EXPECT_TRUE(lowered.has_value()) << (lowered ? "" : lowered.error().detail);
      if (!lowered) return c;
      for (const ggml_tensor* n : lowered->nodes) {
        if (n->op == GGML_OP_SET_ROWS) {
          ++c.set_rows;
          const std::size_t recurrent_bytes = kHeads * kHeadDim * kHeadDim * sizeof(float);
          if (ggml_nbytes(n) >= recurrent_bytes ||
              (n->src[0] != nullptr && ggml_nbytes(n->src[0]) >= recurrent_bytes)) {
            ++c.recurrent_state_set_rows;
          }
        }
        if (n->op == GGML_OP_SSM_CONV) ++c.ssm_conv;
      }
      for (const kg::PlanStep& ls : lowered->plan.steps) {
        const std::string_view name = ls.implementation;
        if (name == kg::kKdaFusedStepName) {
          ++c.kda_step;
          if (!ls.nodes.empty()) {
            c.kda_write_flag = kg::LlmpOpInt(ls.nodes[0], 0);
            c.kda_state_only_flag = kg::LlmpOpInt(ls.nodes[0], 1);
          }
        } else if (name == kg::kKdaOwnersStepFusedName) {
          ++c.kda_owners_step_fused;
        } else if (name == kg::kKdaChunkNormGateName) {
          ++c.kda_chunk_norm_gate;
          if (!ls.nodes.empty()) {
            c.kda_write_flag = kg::LlmpOpInt(ls.nodes[0], 0);
            c.kda_state_only_flag = kg::LlmpOpInt(ls.nodes[0], 1);
          }
        } else if (name == kg::kKdaDecayChunkNormGateName) {
          ++c.kda_decay_chunk_norm_gate;
          if (ls.nodes.size() >= 2U) {
            c.kda_write_flag = kg::LlmpOpInt(ls.nodes[1], 0);
            c.kda_state_only_flag = kg::LlmpOpInt(ls.nodes[1], 1);
          }
        } else if (name == kg::kKdaConvDecayChunkNormGateName) {
          ++c.kda_conv_decay_chunk_norm_gate;
          if (ls.nodes.size() >= 3U) {
            const ggml_tensor* chunk = ls.nodes[ls.nodes.size() - 2U];
            c.kda_write_flag = kg::LlmpOpInt(chunk, 0);
            c.kda_state_only_flag = kg::LlmpOpInt(chunk, 1);
          }
        } else if (name == kg::kGdnConvName) {
          ++c.gdn_conv;
        } else if (name == kg::kGdnOwnersConvName) {
          ++c.gdn_owners_conv;
        } else if (name == kg::kGdnHistoryName) {
          ++c.gdn_history;
        } else if (name == kg::kGdnNormGateName) {
          ++c.gdn_norm_gate;
        } else if (name == kg::kMulMatBf16Siblings) {
          ++c.bf16_siblings;
        }
      }
      return c;
    };

    // 1. Decode (T=1): fused_qkv uses owners_conv (in-place conv state, 0 set_rows) +
    //    kda.owners_step_fused; unfused QKV uses direct fused_step + 1 set_rows. Both keep
    //    [f_a | beta | g_a] siblings and norm_gate.
    {
      const pl::StepShape decode_shape{
          .stage = 0,
          .phase = pl::Phase::kDecode,
          .segments = {{.slot = 0, .rows = 1, .past = 40, .outputs = 1, .want_head = true}}};
      auto step = co::BuildStep(spec, 0, decode_shape, bindings);
      ASSERT_TRUE(step.has_value()) << step.error();
      const Counts c = lower_and_count(*step, decode_shape);
      EXPECT_EQ(c.gdn_norm_gate, 1U);
      EXPECT_EQ(c.bf16_siblings, 1U);
      EXPECT_EQ(c.bf16_sibling_outputs, 3U);
      EXPECT_EQ(c.recurrent_state_set_rows, 0U);
      if (fused_qkv) {
        EXPECT_EQ(c.kda_owners_step_fused, 1U);
        EXPECT_EQ(c.kda_step, 0U);
        EXPECT_EQ(c.gdn_owners_conv, 1U);
        EXPECT_EQ(c.gdn_conv, 0U);
        EXPECT_EQ(c.set_rows, 0U);
        EXPECT_EQ(c.ssm_conv, 0U);
      } else {
        EXPECT_EQ(c.kda_step, 1U);
        EXPECT_EQ(c.kda_write_flag, 0);
        EXPECT_EQ(c.kda_state_only_flag, 0);
        EXPECT_EQ(c.set_rows, 1U);
      }
    }

    // 2. Prefill (T=64): fused_qkv lowers gdn.conv + kda.decay_gate + chunk + norm_gate into
    //    llmp.kda.conv_decay_chunk_norm_gate; unfused QKV uses llmp.kda.decay_chunk_norm_gate.
    {
      const pl::StepShape prefill_shape{
          .stage = 0,
          .phase = pl::Phase::kPrefill,
          .segments = {{.slot = 0, .rows = 64, .past = 0, .outputs = 64, .want_head = true}}};
      auto step = co::BuildStep(spec, 0, prefill_shape, bindings);
      ASSERT_TRUE(step.has_value()) << step.error();
      const Counts c = lower_and_count(*step, prefill_shape);
      EXPECT_EQ(c.kda_write_flag, 0);
      EXPECT_EQ(c.kda_state_only_flag, 0);
      EXPECT_EQ(c.gdn_norm_gate, 0U);
      EXPECT_EQ(c.recurrent_state_set_rows, 0U);
      EXPECT_EQ(c.set_rows, 1U);
      if (fused_qkv) {
        EXPECT_EQ(c.kda_conv_decay_chunk_norm_gate, 1U);
        EXPECT_EQ(c.kda_decay_chunk_norm_gate, 0U);
        EXPECT_EQ(c.kda_chunk_norm_gate, 0U);
        EXPECT_EQ(c.gdn_conv, 0U);
        EXPECT_EQ(c.ssm_conv, 0U);
      } else {
        EXPECT_EQ(c.kda_decay_chunk_norm_gate, 1U);
        EXPECT_EQ(c.kda_conv_decay_chunk_norm_gate, 0U);
        EXPECT_EQ(c.kda_chunk_norm_gate, 0U);
      }
    }

    // 3. Speculative Verify (T=4): read-only fused_step (write_flag=1), no gdn.history.
    {
      const pl::StepShape verify_shape{
          .stage = 0,
          .phase = pl::Phase::kVerify,
          .segments = {{.slot = 0, .rows = 4, .past = 40, .outputs = 4, .want_head = true}}};
      auto step = co::BuildStep(spec, 0, verify_shape, bindings);
      ASSERT_TRUE(step.has_value()) << step.error();
      const Counts c = lower_and_count(*step, verify_shape);
      EXPECT_EQ(c.kda_step, 1U);
      EXPECT_EQ(c.kda_write_flag, 1);
      EXPECT_EQ(c.kda_state_only_flag, 0);
      EXPECT_EQ(c.gdn_norm_gate, 1U);
      EXPECT_EQ(c.bf16_siblings, 1U);
      EXPECT_EQ(c.bf16_sibling_outputs, 3U);
      EXPECT_EQ(c.gdn_history, 0U);
      EXPECT_EQ(c.recurrent_state_set_rows, 0U);
      EXPECT_EQ(c.set_rows, 4U);
      if (fused_qkv) {
        EXPECT_EQ(c.gdn_conv, 1U);
        EXPECT_EQ(c.ssm_conv, 0U);
      }
    }

    // 4. Post-Verify Commit (T=2 kept): gdn.history + state_only fused_step, zero recurrent
    //    set_rows (one set_rows remains for the conv history state store).
    {
      const pl::StepShape commit_shape{
          .stage = 0,
          .phase = pl::Phase::kVerify,
          .segments = {{.slot = 0, .rows = 2, .past = 40, .outputs = 0, .want_head = false}}};
      auto commit = co::BuildCommit(spec, 0, commit_shape, bindings);
      ASSERT_TRUE(commit.has_value()) << commit.error();
      const Counts c = lower_and_count(*commit, commit_shape);
      EXPECT_EQ(c.kda_step, 1U);
      EXPECT_EQ(c.kda_write_flag, 0);
      EXPECT_EQ(c.kda_state_only_flag, 1);
      EXPECT_EQ(c.recurrent_state_set_rows, 0U);
      EXPECT_EQ(c.set_rows, 1U);
      if (fused_qkv) {
        EXPECT_EQ(c.gdn_history, 1U);
        EXPECT_EQ(c.ssm_conv, 0U);
      }
    }
  }
}

TEST(GgmlLowerQwen38Test, KdaFusedStepCapabilityParityRejectsGroupedAndBadStateOnlyAndOverflow) {
  const ex::Registry registry = PlanningRegistry();
  const auto has_candidate = [&](const ir::GdnStepParams& params, std::uint64_t qk_heads,
                                 std::uint64_t heads, std::uint64_t tokens,
                                 std::uint64_t q_tok_stride_bytes, std::string_view target) {
    constexpr std::uint64_t kD = 128;
    std::vector<ex::OperandFormat> ops;
    const auto add_dense = [&](std::uint8_t slot, std::array<std::uint64_t, 4> ne,
                               ex::OperandMemory mem = {}) {
      ex::OperandFormat op{};
      op.operand = slot;
      op.encoding = llmp::format::Encoding::kF32;
      op.layout = llmp::format::Layout::kDense;
      op.ne = ne;
      if (mem.nb[0] != 0) {
        op.memory = mem;
      } else {
        op.memory = ex::OperandMemory{
            .nb = {4, ne[0] * 4, ne[0] * ne[1] * 4, ne[0] * ne[1] * ne[2] * 4},
            .root_alignment = 256,
        };
      }
      ops.push_back(op);
    };
    const ex::OperandMemory q_mem{
        .nb = {4, kD * 4, q_tok_stride_bytes, q_tok_stride_bytes * tokens},
        .root_alignment = 256,
    };
    add_dense(0, {kD, qk_heads, tokens, 1}, q_mem);
    add_dense(1, {kD, qk_heads, tokens, 1}, q_mem);
    add_dense(2, {kD, heads, tokens, 1});
    add_dense(3, {kD, heads, tokens, 1});  // vector gate -> KDA only
    add_dense(4, {1, heads, tokens, 1});
    add_dense(5, {kD, kD, heads, 1});
    if (params.write) {
      ex::OperandFormat idx{};
      idx.operand = 6;
      idx.encoding = llmp::format::Encoding::kI64;
      idx.layout = llmp::format::Layout::kDense;
      idx.ne = {1, 1, 1, 1};
      idx.memory = ex::OperandMemory{.nb = {8, 8, 8, 8}, .root_alignment = 256};
      ops.push_back(idx);
    }
    add_dense(ex::kOutputOperand, {kD, heads, tokens, 1});
    if (params.write) {
      add_dense(ex::kOutputOperand + 1, {kD, kD, heads, 1});
    }

    ex::CapabilityQuery q{};
    q.op = ir::Fused(ir::FusedKind::kGdnStep);
    q.arch = 121;
    q.features = ex::kBf16Mma;
    q.params = std::as_bytes(std::span(&params, 1));
    q.operands = ops;
    const auto matches = ex::Candidates(registry, q);
    return std::ranges::any_of(matches,
                               [&](std::size_t c) { return registry.at(c).name == target; });
  };

  // Modulo GQA (grouped=false) and matched heads (grouped=true, qk==heads) are valid.
  EXPECT_TRUE(has_candidate({.write = true, .state_only = false, .grouped = false}, 4, 8, 1,
                            128 * 4 * 4, kg::kKdaFusedStepName));
  EXPECT_TRUE(has_candidate({.write = true, .state_only = false, .grouped = true}, 8, 8, 1,
                            128 * 8 * 4, kg::kKdaFusedStepName));
  EXPECT_TRUE(has_candidate({.write = true, .state_only = false, .grouped = true}, 8, 8, 32,
                            128 * 8 * 4, kg::kKdaFusedChunkName));

  // grouped=true with qk_heads != heads requires contiguous head repetition (not KDA's h % qk).
  EXPECT_FALSE(has_candidate({.write = true, .state_only = false, .grouped = true}, 4, 8, 1,
                             128 * 4 * 4, kg::kKdaFusedStepName));
  EXPECT_FALSE(has_candidate({.write = true, .state_only = false, .grouped = true}, 4, 8, 32,
                             128 * 4 * 4, kg::kKdaFusedChunkName));

  // state_only=true without write=true is rejected.
  EXPECT_FALSE(has_candidate({.write = false, .state_only = true, .grouped = false}, 8, 8, 1,
                             128 * 8 * 4, kg::kKdaFusedStepName));
  EXPECT_FALSE(has_candidate({.write = false, .state_only = true, .grouped = false}, 8, 8, 32,
                             128 * 8 * 4, kg::kKdaFusedChunkName));

  // Extent exceeding INT64_MAX (CheckKdaFusedStep AllSane parity) is rejected even when
  // nb[2]/4 <= INT32_MAX and tokens <= INT32_MAX.
  const std::uint64_t max_i32_floats = static_cast<std::uint64_t>(INT32_MAX) * 4ULL;
  const std::uint64_t big_tokens = (std::uint64_t{1} << 30U) + 1000U;
  EXPECT_FALSE(has_candidate({.write = true, .state_only = false, .grouped = false}, 8, 8,
                             big_tokens, max_i32_floats, kg::kKdaFusedStepName));
}

TEST(GgmlLowerQwen38Test, Wave7CMlaF16OutAndF16GemmRouting) {
  const ex::Registry registry = PlanningRegistry();

  // 1. KDA g_b ([128, 4096] F16 at M=6) -> llmp.mul_mat.mmvf_rows (exact F32 activation
  //    precision; no F32->F16 truncation via cuBLAS).
  // 2. Strided-batched F16 W_vb ([512, 128, 64] F16 at M=16): F16 activations ->
  //    ggml.mul_mat.cublas; F32 activations with no Permute+Cont to fold keep the
  //    device's MMF selection up to its 16 columns, which measured faster than cuBLAS
  //    plus the activations' F16 conversion on GB10 (RE-100).
  const auto lower_matmul_impl =
      [&](llmp::format::Shape w_shape, llmp::format::Shape x_shape, kg::MulMatPath fake_path,
          llmp::format::Encoding x_encoding = llmp::format::Encoding::kF32) -> std::string {
    ir::Builder b;
    const auto w = b.Weight(ir::Dense(llmp::format::Encoding::kF16, w_shape), ir::WeightRef{}, "w");
    const auto x = b.Input(ir::Dense(x_encoding, x_shape), "x");
    b.Output(b.MatMul(w, x));
    auto g = std::move(b).Finish();
    EXPECT_TRUE(g.has_value()) << g.error().detail;
    pl::PlanOptions opts{.written = &kg::WrittenBytes, .within = &kg::WithinRoot};
    auto plan = pl::Plan(g->Clone(), registry, Gb10(), {}, std::move(opts));
    EXPECT_TRUE(plan.has_value()) << plan.error().detail;
    kg::DeviceChoices dev = Device();
    dev.mul_mat =
        [fake_path](const ggml_tensor*) -> std::expected<kg::MulMatPath, kg::KernelFailure> {
      return fake_path;
    };
    co::StepGraph step{
        std::move(*g),
        {co::StepInput{.tensor = x}},
        {co::StepWeight{
            .tensor = w, .ref = ir::WeightRef{}, .parts = {{"w", llmp::format::PartRole::kData}}}},
        {}};
    const pl::StepShape shape{};
    const kn::Addresses addresses{};
    const kn::LowerInput input{*plan, step, shape, addresses, kContext};
    auto lowered = kg::LowerStep(input, registry, dev);
    EXPECT_TRUE(lowered.has_value()) << (lowered ? "" : lowered.error().detail);
    if (!lowered) return {};
    for (const auto& s : lowered->plan.steps) {
      if (s.operation == ir::Primitive(ir::Op::kMatMul)) {
        return std::string(s.implementation);
      }
    }
    return {};
  };
  EXPECT_EQ(
      lower_matmul_impl(ir::ShapeOf({128, 4096}), ir::ShapeOf({128, 6}), kg::MulMatPath::kVector),
      "llmp.mul_mat.mmvf_rows");
  EXPECT_EQ(lower_matmul_impl(ir::ShapeOf({512, 128, 64}), ir::ShapeOf({512, 16, 64}),
                              kg::MulMatPath::kTensorCore, llmp::format::Encoding::kF16),
            "ggml.mul_mat.cublas");
  EXPECT_EQ(lower_matmul_impl(ir::ShapeOf({512, 128, 64}), ir::ShapeOf({512, 16, 64}),
                              kg::MulMatPath::kTensorCore),
            "ggml.mul_mat.mmf");

  // 3. Absorbed NoPE D=512/512 split-prefix prefill (rows=4096, index_topk=2048):
  //    both Op::kAttention emit Encoding::kF16, join in F16 before ONE w_vb MatMul,
  //    and C1 decode fuses idx_k + idx_gate into llmp.mul_mat.bf16_siblings.
  constexpr std::uint64_t kMlaContext = 8192;
  constexpr std::uint64_t kMlaMaxRows = 4096;
  constexpr std::uint64_t kMlaExtent = 256;
  constexpr std::uint64_t kWidth = 4096;
  constexpr std::uint64_t kVocab = 256;
  constexpr std::uint64_t kHeads = 64;
  constexpr std::uint64_t kQLora = 256;
  constexpr std::uint64_t kKvLora = 512;
  constexpr std::uint64_t kNope = 128;
  constexpr std::uint64_t kVDim = 128;
  constexpr std::uint64_t kIdxHeads = 32;
  constexpr std::uint64_t kIdxDim = 128;
  constexpr std::uint64_t kIdxTopK = 2048;
  constexpr std::uint64_t kIdxKPool = 4;

  sp::ModelSpec spec;
  spec.version = 1;
  spec.pipeline = sp::PipelineKind::kLlm;
  sp::Stage stage;
  stage.role = sp::StageRole::kTarget;
  stage.context = kMlaContext;
  stage.stream.width = kWidth;
  stage.embedding = sp::ComponentRef{
      .kind = "embedding.token", .version = 1, .weights = {{.role = "table", .tensor = "emb"}}};
  stage.heads.final_norm =
      sp::ComponentRef{.kind = "norm.rms",
                       .version = 1,
                       .params = {{.name = "eps", .value = 1e-6}},
                       .weights = {{.role = "weight", .tensor = "final_norm"}}};
  stage.heads.output = sp::ComponentRef{
      .kind = "head.linear", .version = 1, .weights = {{.role = "weight", .tensor = "lm_head"}}};
  stage.layers
      .push_back(
          sp::Layer{
              .components =
                  {
                      sp::ComponentRef{
                          .kind = "attention.mla",
                          .version = 1,
                          .params =
                              {
                                  {.name = "eps", .value = 1e-6},
                                  {.name = "heads", .value = static_cast<std::int64_t>(kHeads)},
                                  {.name = "index_dim",
                                   .value = static_cast<std::int64_t>(kIdxDim)},
                                  {.name = "index_heads",
                                   .value =
                                       static_cast<std::int64_t>(kIdxHeads)},
                                  {.name = "index_kpool",
                                   .value =
                                       static_cast<std::int64_t>(kIdxKPool)},
                                  {.name = "index_select_tail", .value = true},
                                  {.name = "index_topk",
                                   .value =
                                       static_cast<std::int64_t>(kIdxTopK)},
                                  {.name = "indexer", .value = true},
                                  {.name = "kv_lora_rank",
                                   .value =
                                       static_cast<std::int64_t>(kKvLora)},
                                  {.name = "placement", .value = std::string("pre")},
                                  {.name = "q_lora_rank",
                                   .value =
                                       static_cast<std::int64_t>(kQLora)},
                                  {.name = "qk_nope_dim",
                                   .value =
                                       static_cast<std::int64_t>(kNope)},
                                  {.name = "qk_rope_dim", .value = std::int64_t{0}},
                                  {.name = "split_kv_b", .value = true},
                                  {.name = "v_dim", .value = static_cast<std::int64_t>(kVDim)},
                              },
                          .weights =
                              {
                                  {.role = "idx_ape", .tensor = "l0.idx_ape"},
                                  {.role = "idx_gate", .tensor = "l0.idx_gate"},
                                  {.role = "idx_k", .tensor = "l0.idx_k"},
                                  {.role = "idx_k_norm", .tensor = "l0.idx_kn"},
                                  {.role = "idx_k_norm_bias", .tensor = "l0.idx_knb"},
                                  {.role = "idx_q", .tensor = "l0.idx_q"},
                                  {.role = "idx_weights", .tensor = "l0.idx_w"},
                                  {.role = "k_b", .tensor = "l0.k_b"},
                                  {.role = "kv_a", .tensor = "l0.kv_a"},
                                  {.role = "kv_a_norm", .tensor = "l0.kv_a_norm"},
                                  {.role = "norm", .tensor = "l0.norm"},
                                  {.role = "output", .tensor = "l0.out"},
                                  {.role = "q_a", .tensor = "l0.q_a"},
                                  {.role = "q_a_norm", .tensor = "l0.q_a_norm"},
                                  {.role = "q_b", .tensor = "l0.q_b"},
                                  {.role = "v_b", .tensor = "l0.v_b"},
                              },
                      }}});
  spec.stages.push_back(std::move(stage));

  const auto make_t = [](std::string name, llmp::format::Encoding enc,
                         std::initializer_list<std::uint64_t> dims) {
    return co::BoundTensor{.name = std::move(name), .format = ir::Dense(enc, ir::ShapeOf(dims))};
  };
  const std::vector<co::BoundTensor> tensors = {
      make_t("emb", llmp::format::Encoding::kF16, {kWidth, kVocab}),
      make_t("final_norm", llmp::format::Encoding::kF32, {kWidth}),
      make_t("lm_head", llmp::format::Encoding::kF16, {kWidth, kVocab}),
      make_t("l0.norm", llmp::format::Encoding::kF32, {kWidth}),
      make_t("l0.q_a", llmp::format::Encoding::kF16, {kWidth, kQLora}),
      make_t("l0.q_a_norm", llmp::format::Encoding::kF32, {kQLora}),
      make_t("l0.q_b", llmp::format::Encoding::kF16, {kQLora, kHeads * kNope}),
      make_t("l0.kv_a", llmp::format::Encoding::kF16, {kWidth, kKvLora}),
      make_t("l0.kv_a_norm", llmp::format::Encoding::kF32, {kKvLora}),
      make_t("l0.k_b", llmp::format::Encoding::kF16, {kNope, kKvLora, kHeads}),
      make_t("l0.v_b", llmp::format::Encoding::kF16, {kKvLora, kVDim, kHeads}),
      make_t("l0.out", llmp::format::Encoding::kF16, {kHeads * kVDim, kWidth}),
      make_t("l0.idx_q", llmp::format::Encoding::kF16, {kQLora, kIdxHeads * kIdxDim}),
      make_t("l0.idx_k", llmp::format::Encoding::kF16, {kWidth, kIdxDim}),
      make_t("l0.idx_kn", llmp::format::Encoding::kF32, {kIdxDim}),
      make_t("l0.idx_knb", llmp::format::Encoding::kF32, {kIdxDim}),
      make_t("l0.idx_w", llmp::format::Encoding::kF16, {kWidth, kIdxHeads}),
      make_t("l0.idx_gate", llmp::format::Encoding::kF16, {kWidth, kIdxDim}),
      make_t("l0.idx_ape", llmp::format::Encoding::kF32, {kIdxDim, kIdxKPool}),
  };
  const auto layout = co::StageLayoutUniform(spec, 0, kMlaContext, kMlaMaxRows, kMlaExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const std::vector<std::span<const co::BoundTensor>> tables{tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&*layout};

  // 3a. Absorbed split-prefix prefill (R=4096, index_topk=2048): 2 F16-output Attention nodes,
  //     1 F16 Concat, and 1 w_vb MatMul (no F32->F16 Convert on attention output).
  {
    const pl::StepShape shape{.stage = 0,
                              .phase = pl::Phase::kPrefill,
                              .segments = {{.slot = 0,
                                            .rows = 4096,
                                            .past = 0,
                                            .read_cells = 4096,
                                            .outputs = 1,
                                            .want_head = true}}};
    auto step = co::BuildStep(
        spec, 0, shape,
        {.tensors = tables.at(0), .state = &*layout, .stages = stages, .artifacts = tables},
        {.mla_prefill = co::MlaPrefill::kAbsorbed, .device_arch = 121});
    ASSERT_TRUE(step.has_value()) << step.error();
    int f16_attn_count = 0;
    int vb_matmul_count = 0;
    for (const ir::Node& n : step->graph.nodes()) {
      if (n.key == ir::Primitive(ir::Op::kAttention)) {
        EXPECT_EQ(step->graph.tensor(n.out[0]).format.encoding, llmp::format::Encoding::kF16);
        ++f16_attn_count;
      }
      if (n.key == ir::Primitive(ir::Op::kMatMul)) {
        const auto& wt = step->graph.tensor(n.src[0]);
        const auto& xt = step->graph.tensor(n.src[1]);
        if (wt.ne(0) == kKvLora && wt.ne(1) == kVDim && wt.ne(2) == kHeads) {
          EXPECT_EQ(xt.format.encoding, llmp::format::Encoding::kF16);
          ++vb_matmul_count;
        }
      }
    }
    EXPECT_EQ(f16_attn_count, 2);
    EXPECT_EQ(vb_matmul_count, 1);

    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) staged.push_back(in.tensor);
    pl::PlanOptions opts{.capturable = true,
                         .staged = staged,
                         .written = &kg::WrittenBytes,
                         .within = &kg::WithinRoot,
                         .shape = &shape};
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), {}, std::move(opts));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  }

  // 3b. C1 decode: idx_k + idx_gate fuse into llmp.mul_mat.bf16_siblings.
  {
    const pl::StepShape shape{.stage = 0,
                              .phase = pl::Phase::kDecode,
                              .segments = {{.slot = 0,
                                            .rows = 1,
                                            .past = 256,
                                            .read_cells = 512,
                                            .outputs = 1,
                                            .want_head = true}}};
    auto step = co::BuildStep(
        spec, 0, shape,
        {.tensors = tables.at(0), .state = &*layout, .stages = stages, .artifacts = tables},
        {.mla_prefill = co::MlaPrefill::kMeasured, .device_arch = 121});
    ASSERT_TRUE(step.has_value()) << step.error();
    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step->inputs) staged.push_back(in.tensor);
    pl::PlanOptions opts{.capturable = true,
                         .staged = staged,
                         .written = &kg::WrittenBytes,
                         .within = &kg::WithinRoot,
                         .shape = &shape};
    auto plan = pl::Plan(step->graph.Clone(), registry, Gb10(), {}, std::move(opts));
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    int siblings_count = 0;
    for (const auto& s : plan->steps) {
      if (registry.at(s.implementation).name == kg::kMulMatBf16Siblings) ++siblings_count;
    }
    EXPECT_GE(siblings_count, 2);  // kv_a+q_a and idx_k+idx_gate
  }
}
