// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The one model runner (engine/model_runner.h) over the component step
// source (engine/component_source.h) and the GGML module's lowering
// (kernels/ggml/step_program.h), on the published v1 Qwen3.8 artifacts
// (label `models`, one model at a time): the native ModelOpt import and a
// GGUF quantization, each under its approved policy (as serving selects
// it), in its fast form (the default: fused,
// not exact, device masks and tokens). Two owners run one script: prompt
// chunks of the chunk bound, a ragged chunk and short ones (the fast
// kernels' row limits: 8 and 16 rows, the convolution's 32-token windows),
// a state-only chunk, one owner's prompt past the indexer's budget (its
// steps then select their cells), joined one-row decodes returning logits
// and device-chosen tokens (one owner selecting beside one that does not),
// repeated so that they are captured and replayed (D-090). Each owner's
// outputs are checked for finiteness and repeat bit for bit across runs, and
// at the end each owner's state tensor by tensor (each cache through its
// positions, the block keys through its complete blocks, the recurrent and
// convolution state whole).
//
// The n-gram rows each row reads (the step's side rows, components/
// component.h side_rows) are the test's: the hash of the token history
// (tests/support/families/qwen.h Qwen38PleRows, with the hash constants
// the stored spec's side.ngram component carries), read on demand into
// bounded row slots. (The v0 GGML-experts ModelOpt import, 67617f87, has no
// v1 counterpart but the native one.)
// Speculation (a verify's saves and its commit) runs through the engine in
// G3c; its steps' lowering is validated on the CPU (ggml_lower_qwen38_test).
//
// Loading an artifact's weights is most of a script's time, so the cases
// share one loaded runner per artifact, each script starting from cleared
// owners, and CTest runs each artifact's cases in one process
// (ComponentRunnerQwen38Gpu below; tests/unit/CMakeLists.txt GROUPS).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/artifact.h"
#include "base/bytes.h"
#include "components/step.h"
#include "engine/component_source.h"
#include "engine/decoding.h"
#include "engine/execution_contract.h"
#include "engine/expert_slab.h"
#include "engine/live_state.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/paged_weights.h"
#include "engine/support.h"
#include "families/qwen.h"
#include "format/encoding.h"
#include "model/state_contract.h"
#include "planner/policy.h"
#include "planner/step_shape.h"
#include "platform/host_probe.h"
#include "providers/device_runtime.h"
#include "runner_kernels.h"
#include "runtime/component_admission.h"
#include "spec/mapping.h"
#include "spec/mappings/qwen38.h"
#include "spec/spec.h"
#include "spec/stored.h"
#include "v1_frozen.h"

namespace {

namespace co = llmp::components;
namespace en = llmp::engine;
namespace ar = llmp::artifact;
namespace kn = llmp::kernels;
namespace fm = llmp::test_support::families;
namespace md = llmp::model;
namespace pl = llmp::planner;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;
namespace fs = std::filesystem;

constexpr std::uint32_t kContext = 8192;
constexpr std::uint32_t kMaxRows = 512;
constexpr std::uint32_t kOwners = 2;
// The slabs' offset in their first page.
constexpr std::uint64_t kSlabAlignment = 16;

struct Case {
  std::string name;
  std::string_view v1_name;  // the store's name (v1_frozen.h V1IdNamed)
};

// ------------------------------------------------------------ the script

enum class Head : std::uint8_t { kLogits, kGreedy, kNone };
struct Unit {
  std::uint32_t slot = 0;
  std::uint32_t rows = 0;
  std::uint32_t keep = 0;  // nonzero: verify, then accept only this prefix
  bool discard = false;
};
struct Wave {
  std::vector<Unit> units;
  Head head = Head::kLogits;
};
struct Planned {
  Wave wave;
  std::vector<std::uint32_t> past;
};

std::int32_t TokenAt(std::uint32_t slot, std::uint32_t position) {
  return static_cast<std::int32_t>(100 + (((position * 7919U) + (slot * 104729U) + 13U) % 150000U));
}

// Each owner's tokens from position 0 through `end`.
std::vector<std::int32_t> History(std::uint32_t slot, std::uint32_t end) {
  std::vector<std::int32_t> out;
  for (std::uint32_t p = 0; p < end; ++p) out.push_back(TokenAt(slot, p));
  return out;
}

std::vector<Planned> PlanWaves(std::vector<Wave> waves);

std::vector<Planned> Script(bool verify = false) {
  // Each owner's prompt, its short chunks and lone decodes first, then
  // joined decodes.
  std::vector<Wave> waves = {
      {.units = {{0, kMaxRows}}},
      {.units = {{1, 300}}},
      {.units = {{1, 37}}},
      {.units = {{1, 8}}},
      {.units = {{1, 9}}},
      {.units = {{1, 16}}},
      {.units = {{1, 17}}},
      {.units = {{0, 1}}},
      {.units = {{1, 1}}},
      {.units = {{0, 1}, {1, 1}}},
      {.units = {{0, 1}, {1, 1}}, .head = Head::kGreedy},
      {.units = {{0, kMaxRows}}, .head = Head::kNone},
  };
  // Owner 0 past the indexer's budget (2,048 kept cells), a chunk at a time.
  std::uint32_t past0 = 0;
  for (const Wave& w : waves) {
    for (const Unit& u : w.units) past0 += u.slot == 0 ? u.rows : 0;
  }
  while (past0 + kMaxRows <= 2600) {
    waves.push_back({.units = {{0, kMaxRows}}});
    past0 += kMaxRows;
  }
  waves.push_back({.units = {{0, 100}}});
  // Its selecting decode alone, then beside owner 1's, each head's shape
  // three times: captured beside its second run, replayed on its third.
  waves.push_back({.units = {{0, 1}}});
  for (const Head head : {Head::kLogits, Head::kGreedy}) {
    for (int i = 0; i < 3; ++i) waves.push_back({.units = {{0, 1}, {1, 1}}, .head = head});
  }
  waves.push_back({.units = {{1, 33}}});
  if (verify) {
    std::erase_if(waves, [](const Wave& w) { return w.head == Head::kGreedy; });
    // One owner leaves a commit pending while another verifies. Joined
    // saves must retain each owner's rows even when later waves regroup.
    waves.push_back({.units = {{0, 3, 1}}});
    waves.push_back({.units = {{1, 3, 2}}});
    waves.push_back({.units = {{0, 1}, {1, 1}}});
    for (std::uint32_t keep = 1; keep <= 3; ++keep) {
      for (int repeat = 0; repeat < 3; ++repeat) {
        waves.push_back({.units = {{0, 3, keep}, {1, 3, 4 - keep}}});
      }
    }
    waves.push_back({.units = {{0, 1}, {1, 1}}});
  }
  return PlanWaves(std::move(waves));
}

std::vector<Planned> PlanWaves(std::vector<Wave> waves) {
  std::vector<Planned> out;
  std::array<std::uint32_t, kOwners> past{};
  for (const Wave& w : waves) {
    Planned p{.wave = w, .past = {}};
    for (const Unit& u : w.units) {
      p.past.push_back(past.at(u.slot));
      past.at(u.slot) += u.discard ? 0 : (u.keep == 0 ? u.rows : u.keep);
    }
    out.push_back(std::move(p));
  }
  return out;
}

std::uint32_t ReadOf(std::uint32_t end) { return std::min(kContext, (end + 255) / 256 * 256); }

pl::StepShape ShapeOf(const Planned& p) {
  pl::StepShape shape;
  shape.phase = pl::Phase::kDecode;
  shape.read_align = 256;
  for (std::size_t i = 0; i < p.wave.units.size(); ++i) {
    const Unit& u = p.wave.units[i];
    if (u.rows > 1) shape.phase = pl::Phase::kPrefill;
    if (u.keep != 0 || u.discard) shape.phase = pl::Phase::kVerify;
    shape.segments.push_back({.slot = static_cast<std::uint8_t>(u.slot),
                              .rows = u.rows,
                              .past = p.past[i],
                              .read_cells = ReadOf(p.past[i] + u.rows),
                              .outputs = p.wave.head == Head::kNone ? 0U
                                         : u.keep != 0              ? u.rows
                                                                    : 1U,
                              .group = 0,
                              .want_head = p.wave.head != Head::kNone,
                              .greedy = p.wave.head == Head::kGreedy});
  }
  return shape;
}

// Each wave's outputs by unit (a logits row's or a token's bytes), and at
// the end each owner's state tensors by name and layer.
using Outputs = std::vector<std::vector<std::vector<std::byte>>>;
struct StateBlob {
  std::vector<std::byte> bytes;
  llmp::format::Encoding encoding = llmp::format::Encoding::kF32;
};
using States = std::vector<std::map<std::string, StateBlob>>;

template <typename T>
std::vector<std::byte> Bytes(std::span<const T> values) {
  const auto bytes = std::as_bytes(values);
  return {bytes.begin(), bytes.end()};
}

// ------------------------------------------------------------ the artifact

struct Target {
  fs::path root;
  ar::Artifact artifact;
  fm::Qwen38PleHash hash;
  std::uint32_t table = 0;  // the n-gram table's resource
  sp::Source source;
  sp::ModelSpec spec;
  std::optional<pl::Policy> policy;  // the approved one, as serving selects it
};

std::vector<std::uint64_t> Unsigned(const sp::ComponentRef& c, std::string_view name) {
  const sp::Param* param = c.Find(name);
  EXPECT_NE(param, nullptr) << name;
  if (param == nullptr) return {};
  const auto* list = std::get_if<std::vector<std::int64_t>>(&param->value);
  EXPECT_NE(list, nullptr) << name;
  if (list == nullptr) return {};
  return {list->begin(), list->end()};
}

// The v1 artifact the store names `name`, its stored spec and source as the
// runtime reads them (spec/stored.h), its n-gram hash as its side.ngram
// component carries it, and its approved policy; nullopt when absent.
std::optional<Target> Open(std::string_view name) {
  const auto id = llmp::test_support::V1IdNamed(name);
  if (!id) return std::nullopt;
  const fs::path root = fs::path(llmp::test_support::V1Store()) / *id;
  auto artifact = ar::Artifact::Open(root, {.expected_id = *id});
  EXPECT_TRUE(artifact.has_value());
  if (!artifact) return std::nullopt;
  auto spec = sp::StoredSpec(*artifact);
  EXPECT_TRUE(spec.has_value()) << (spec ? "" : spec.error());
  auto source = sp::SourceOf(*artifact);
  EXPECT_TRUE(source.has_value()) << (source ? "" : source.error());
  if (!source || !spec) return std::nullopt;
  const auto side = std::ranges::find(spec->stages.front().side, std::string("side.ngram"),
                                      [](const sp::SideInput& in) { return in.source.kind; });
  EXPECT_NE(side, spec->stages.front().side.end());
  if (side == spec->stages.front().side.end()) return std::nullopt;
  fm::Qwen38PleHash hash{.multipliers = Unsigned(side->source, "multipliers"),
                         .offsets = Unsigned(side->source, "offsets"),
                         .vocab = Unsigned(side->source, "vocab")};
  const auto& p = fm::Qwen38Flash();
  EXPECT_EQ(hash.multipliers.size(), p.ngram);
  EXPECT_EQ(hash.offsets.size(), p.ple_heads());
  EXPECT_EQ(hash.vocab.size(), p.ple_heads());
  std::optional<std::uint32_t> table;
  for (const sp::WeightBinding& w : side->source.weights) {
    if (w.role == "table" && w.part == llmp::format::PartRole::kData)
      table = artifact->FindResource(w.tensor);
  }
  EXPECT_TRUE(table.has_value()) << "no n-gram table resource";
  if (!table) return std::nullopt;
  auto rule = rt::ComponentAdmissionPolicy(*spec, *source, artifact->sources(),
                                           {.context = kContext, .slots = kOwners});
  EXPECT_TRUE(rule.has_value()) << (rule ? "" : rule.error());
  if (!rule) return std::nullopt;
  std::optional<pl::Policy> policy;
  if (!rule->text.empty()) {
    auto parsed = pl::ParsePolicy(rule->text);
    EXPECT_TRUE(parsed.has_value()) << (parsed ? "" : parsed.error());
    if (!parsed) return std::nullopt;
    policy = std::move(*parsed);
  }
  return Target{.root = root,
                .artifact = std::move(*artifact),
                .hash = std::move(hash),
                .table = *table,
                .source = std::move(*source),
                .spec = std::move(*spec),
                .policy = std::move(policy)};
}

// The bytes of a tensor the owner's positions have written: a cache's
// cells through them, the block keys' complete blocks, the rest whole.
std::uint64_t UsedBytes(std::string_view name, std::uint64_t cell_bytes, std::uint64_t whole,
                        std::uint32_t positions) {
  const auto& p = fm::Qwen38Flash();
  if (name == "k" || name == "v" || name == "indexer_k") return positions * cell_bytes;
  if (name == "indexer_blocks") return (positions / p.indexer_ratio) * cell_bytes;
  return whole;
}

// ------------------------------------------------------------ the components

// The runner's device backend, made as serving makes it: the runner maps
// its kernel memory and binds and releases its workspaces
// (RunnerKernelConfig); the backend goes at the node's teardown, after the
// runner's release.
class KernelSource final : public en::PagedModel {
 public:
  explicit KernelSource(en::PagedNode& node) : kernels(node, 0, 0) {}
  std::uint32_t stream() const override { return 0; }
  const llmp::catalog::Closure& fence_closure() const override { return nothing_; }
  std::vector<llmp::catalog::ExtentId> managed_extents() const override { return {}; }
  en::Status Release() override {
    std::vector<std::string> problems;
    kernels.Release(problems);
    return en::support::Joined(problems);
  }
  llmp::test_support::RunnerKernels kernels;

 private:
  llmp::catalog::Closure nothing_;
};

// The model's weight places (engine/expert_slab.h ExpertSlabsOf, as
// serving places them): every dense group on the device except the
// row-paged n-gram table, each layer's expert arrays in one slab.
std::expected<en::LayerSlabs, std::string> PlacesOf(const Target& t) {
  auto out = en::ExpertSlabsOf(t.artifact, kSlabAlignment);
  if (!out) return out;
  out->places.at(t.artifact.resources()[t.table].group) = en::GroupPlace::kNone;
  return out;
}

// The n-gram table's rows a step's rows read, in order.
std::vector<std::int32_t> SideRows(const Target& t, const Planned& p) {
  const auto& prof = fm::Qwen38Flash();
  std::vector<std::int32_t> out;
  for (std::size_t i = 0; i < p.wave.units.size(); ++i) {
    const Unit& u = p.wave.units[i];
    const std::vector<std::int32_t> history = History(u.slot, p.past[i] + u.rows);
    for (std::uint32_t r = 0; r < u.rows; ++r) {
      const auto rows = fm::Qwen38PleRows(prof, t.hash, history, p.past[i] + r);
      out.insert(out.end(), rows.begin(), rows.end());
    }
  }
  return out;
}

struct Component {
  Outputs outputs;
  States states;
  std::uint64_t replayed = 0;
  std::uint64_t checked_commits = 0;
};

// Each weight part's place: a resource or an expert array.
struct Place {
  bool array = false;
  std::uint32_t index = 0;
};

// One artifact's lowered runner: its node, kernels and runner, set up for
// `shapes` (the widest a step here takes, measured at Setup), its weights
// loaded and its owners selected. Loading is most of a script's time (the
// weights are read whole), so the suite's cases share one per artifact
// (Shared below); FastFormStepsAreFiniteAndRepeatBitForBit also builds a
// fresh one, alone: the shared one is retired first and loaded again after.
struct Loaded {
  // The artifact, spec and source the step source and weights refer to
  // (engine/component_source.h binds the spec by address): owned here and
  // declared first, so they outlive the node and runner, never a case's.
  std::optional<Target> target;
  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::unique_ptr<KernelSource> source = std::make_unique<KernelSource>(node);
  std::unique_ptr<en::ModelRunner> runner;
  std::vector<en::PagedModel*> entered;
  std::map<std::pair<llmp::ir::WeightRef, llmp::format::PartRole>, Place> place;
  std::map<llmp::ir::WeightRef, std::uint64_t> pitch_of;
  std::optional<md::StateLayoutDerived> layout;
  std::uint32_t scripts = 0;  // the scripts run on it so far
};

// Every shape a script here takes: the shared runners' setup shapes.
std::vector<pl::StepShape> ShapesOf(std::span<const std::vector<Planned>> scripts) {
  std::vector<pl::StepShape> shapes;
  for (const auto& script : scripts) {
    for (const Planned& planned : script) {
      const pl::StepShape shape = ShapeOf(planned);
      if (std::ranges::find(shapes, shape) == shapes.end()) shapes.push_back(shape);
    }
  }
  return shapes;
}

// Gives back the node and its runner; false (and the memory left as it is)
// when the node cannot prove its work retired.
bool Retire(std::unique_ptr<Loaded> l) {
  if (!l) return true;
  if (l->runner) {
    EXPECT_EQ(l->runner->coverage().violations, 0U) << l->runner->coverage().first_violation;
  }
  const auto retired = l->node.TearDown(l->entered);
  EXPECT_TRUE(retired) << (retired ? "" : retired.error());
  if (!retired) {
    std::ignore = l.release();  // its memory may still be in use
    return false;
  }
  l->runner.reset();
  l->source.reset();
  return true;
}

// A runner that never opened its node: nothing to retire.
std::unique_ptr<Loaded> Discard(std::unique_ptr<Loaded> l) {
  l.reset();
  return nullptr;
}

std::unique_ptr<Loaded> Load(Target target, const fs::path& scratch,
                             const std::vector<pl::StepShape>& shapes) {
  // The node exists from here on, so every path retires it.
  auto out = std::make_unique<Loaded>();
  Loaded& l = *out;
  l.target = std::move(target);
  const Target& t = *l.target;
  const auto& mapping = sp::mappings::Qwen38Mapping();
  auto layout = co::StageLayout(t.spec, 0, kContext, kMaxRows);
  EXPECT_TRUE(layout.has_value()) << layout.error();
  if (!layout) return Discard(std::move(out));
  std::map<std::pair<llmp::ir::WeightRef, llmp::format::PartRole>, Place> place;
  std::map<llmp::ir::WeightRef, std::uint64_t> pitch_of;
  std::optional<en::RunnerConfig::RowTable> table;
  auto places = PlacesOf(t);
  EXPECT_TRUE(places.has_value()) << (places ? "" : places.error());
  if (!places) return Discard(std::move(out));
  for (const pl::StepShape& shape : shapes) {
    auto step = co::BuildStep(t.spec, 0, shape, {.tensors = t.source.tensors, .state = &*layout});
    EXPECT_TRUE(step.has_value()) << step.error();
    if (!step) return Discard(std::move(out));
    for (const co::StepWeight& w : step->weights) {
      for (const auto& [name, role] : w.parts) {
        if (w.ref.expert_array) {
          const auto found = t.artifact.FindExpertArray(name);
          EXPECT_TRUE(found.has_value()) << name;
          if (!found) continue;
          place[{w.ref, role}] = {.array = true, .index = *found};
          pitch_of[w.ref] = places->pitch.at(*found);
          continue;
        }
        const auto found = t.artifact.FindResource(name);
        EXPECT_TRUE(found.has_value()) << name;
        if (!found) continue;
        place[{w.ref, role}] = {.array = false, .index = *found};
        if (*found == t.table) {
          table = {.weight = w.ref,
                   .resource = *found,
                   .format = step->graph.tensor(w.tensor).format,
                   .part = role,
                   .rows_per_token = fm::Qwen38Flash().ple_heads()};
        }
      }
    }
  }
  l.layout = std::move(*layout);
  l.place = std::move(place);
  l.pitch_of = std::move(pitch_of);
  const auto started = [&]() -> en::Status {
    if (auto x = l.node.Open(); !x) return x;
    const auto stride = [&l](const llmp::ir::WeightRef& ref) -> std::uint64_t {
      const auto at = l.pitch_of.find(ref);
      return at == l.pitch_of.end() ? 0 : at->second;
    };
    if (auto x = l.source->kernels.Create({.lower = {.expert_stride = stride}}); !x) return x;
    // Native construction has a separate finite fixture allowance. Retained
    // plans still acquire the runner's ordinary paid ownership before transfer.
    const auto available = llmp::platform::AvailableMemoryBytes();
    if (!available) return std::unexpected("native construction physical headroom is unknown");
    auto paid = en::ExecutionMetadataAllowance::Admit(l.node.catalog(), l.node.domain(),
                                                      128ULL << 20U, *available, 6ULL << 30U);
    if (!paid) return std::unexpected(paid.error());
    if (auto funded = l.source->kernels->FundConstruction(
            [paid = *paid](std::uint64_t n) { return paid->Charge(n); },
            [paid = *paid](std::uint64_t n) { paid->Release(n); });
        !funded)
      return std::unexpected(funded.error());
    auto weights = std::make_unique<en::PagedWeights>();
    if (auto x = weights->Open(t.root); !x) return x;
    en::PagedWeights* tw = weights.get();
    auto stage0 = en::ComponentStepSource::Create(
        {.spec = &t.spec,
         .stage = 0,
         .bindings = {.tensors = t.source.tensors, .state = &*l.layout},
         .bound_digest = t.spec.Digest(),
         .mapping = &mapping,
         .values = {},
         .slots = kOwners,
         .policy = t.policy,
         .backend = l.source->kernels->Backend()});
    if (!stage0) return std::unexpected(stage0.error());
    en::RunnerConfig config;
    config.slots = {.model = "lowered",
                    .slots = kOwners,
                    .stages = {{.name = "target", .layout = *l.layout}},
                    .spec = t.spec.Digest(),
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    config.split_expert_parts = true;
    config.weights.push_back(
        {.weights = std::move(weights), .places = places->places, .slabs = places->slabs});
    config.setup_shapes = shapes;
    config.max_verify_rows = 3;
    if (!table) return en::support::Error("the n-gram table was not bound");
    config.row_tables.push_back(*table);
    // Prompt chunks captured on their second run, as decodes (D-090).
    config.capture_phases = 0x1F;
    config.launch = [&l](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return l.source->kernels->Launch(
          {.base = l.node.pool().base, .size = llmp::base::Bytes(l.node.pool().bytes)});
    };
    llmp::test_support::RunnerKernelConfig(config, l.source->kernels.backend(), "lowered");
    config.weight_address = [&l, tw](const llmp::ir::WeightRef& ref,
                                     llmp::format::PartRole role) -> std::uint64_t {
      const auto at = l.place.find({ref, role});
      if (at == l.place.end()) return 0;
      return at->second.array ? tw->array_address(at->second.index)
                              : tw->resource_address(at->second.index);
    };
    auto created = en::ModelRunner::Create(l.node, std::move(config), std::move(*stage0), 0, 0);
    if (!created) return std::unexpected(created.error());
    l.runner = std::move(*created);
    l.entered.push_back(l.runner.get());
    l.entered.push_back(l.source.get());  // released after the runner
    if (auto x = l.runner->Setup(); !x) return x;
    if (auto x =
            l.node.MapWorkspace(l.runner->activations_needed(),
                                std::max<std::uint64_t>(l.runner->pool_needed(), en::kPagedExtent));
        !x)
      return x;
    if (auto x = l.node.Start(llmp::base::Bytes(std::uint64_t{110} << 30U)); !x) return x;
    if (auto x = l.runner->Register(); !x) return x;
    if (auto x = l.runner->Bind(); !x) return x;
    l.node.Run();
    std::vector<en::LoadStats> loads;
    if (auto x = l.node.Load(l.runner->weights(), "lowered weights", loads); !x) return x;
    std::vector<std::uint32_t> slots;
    for (std::uint32_t i = 0; i < kOwners; ++i) slots.push_back(i);
    return l.runner->slots().SelectSlots(slots);
  }();
  EXPECT_TRUE(started) << (started ? "" : started.error());
  if (!started) {
    // What was built is still retired, never left to a destructor.
    std::ignore = Retire(std::move(out));
    return nullptr;
  }
  return out;
}

// Runs `script` from empty owners: each owner's state is cleared first, so
// a shared runner starts every script as a fresh one does.
Component RunScript(Loaded& l, std::span<const Planned> script) {
  const Target& t = *l.target;
  Component out;
  std::vector<std::vector<std::int32_t>> side;
  for (const Planned& planned : script) side.push_back(SideRows(t, planned));
  en::ModelRunner& runner = *l.runner;
  const auto ran_all =
      l.node.WithRequest(0, runner.slots().execution(), "lowered steps", [&]() -> en::Status {
        if (l.scripts != 0) {
          for (std::uint32_t s = 0; s < kOwners; ++s) {
            if (auto x = runner.slots().Clear(s); !x) return x;
            if (runner.slots().positions(s) != 0)
              return en::support::Error("a cleared owner kept its positions");
          }
        }
        ++l.scripts;
        std::array<std::uint32_t, kOwners> past{};
        for (std::size_t w = 0; w < script.size(); ++w) {
          const Planned& planned = script[w];
          auto& row = out.outputs.emplace_back();
          const pl::StepShape shape = ShapeOf(planned);
          std::vector<std::vector<std::int32_t>> tokens, histories;
          for (std::size_t i = 0; i < planned.wave.units.size(); ++i) {
            const Unit& u = planned.wave.units[i];
            const auto& history = histories.emplace_back(History(u.slot, planned.past[i] + u.rows));
            tokens.emplace_back(history.end() - u.rows, history.end());
            past.at(u.slot) = planned.past[i] + (u.discard ? 0 : (u.keep == 0 ? u.rows : u.keep));
          }
          std::vector<en::SegmentWork> work;
          for (const auto& ids : tokens) work.push_back({.tokens = ids, .bytes = {}});
          if (w == 0) {
            // Missing or partial side-table indices must refuse before any
            // model work. Zero-filling them would silently read wrong rows.
            const auto initialized = runner.slots().live(0, 0).used_bytes();
            const auto positions = runner.slots().positions(0);
            for (const std::size_t count : {std::size_t{0}, side[w].size() - 1}) {
              auto refused = runner.RunStep({.shape = shape,
                                             .work = work,
                                             .side_rows = std::span(side[w]).first(count),
                                             .ahead = {}});
              if (refused || !refused.error().clean ||
                  runner.slots().live(0, 0).used_bytes() != initialized ||
                  runner.slots().positions(0) != positions) {
                return en::support::Error(
                    std::format("incomplete side rows were not cleanly refused: {}",
                                refused ? "accepted" : refused.error().what));
              }
            }
            auto invalid_rows = side[w];
            invalid_rows.back() = -1;
            const auto invalid = runner.RunStep(
                {.shape = shape, .work = work, .side_rows = invalid_rows, .ahead = {}});
            if (invalid || !invalid.error().clean ||
                runner.slots().live(0, 0).used_bytes() != initialized ||
                runner.slots().positions(0) != positions)
              return en::support::Error("an invalid side row changed initialized state");
          }
          for (std::size_t i = 0; i < work.size(); ++i) work[i].history = histories[i];
          // Alternate caller-supplied indices with the component callback.
          // Both must preserve the same exact outputs and state on every form.
          auto ran =
              runner.RunStep({.shape = shape,
                              .work = work,
                              .step_bytes = {},
                              .side_rows = w % 2 == 0 ? std::span<const std::int32_t>(side[w])
                                                      : std::span<const std::int32_t>{},
                              .advance = shape.phase != pl::Phase::kVerify,
                              .ahead = {}});
          if (!ran) return std::unexpected(std::format("wave {}: {}", w, ran.error().what));
          for (const Unit& u : planned.wave.units) {
            if (u.keep != 0 || u.discard) {
              EXPECT_FALSE(runner.slots().Accept(u.slot, 0));
              EXPECT_FALSE(runner.slots().Accept(u.slot, u.rows + 1));
              EXPECT_FALSE(runner.slots().Accept(u.slot + 99, 1));
              if (u.discard) {
                if (auto x = runner.slots().DiscardVerify(u.slot); !x) return x;
              } else {
                if (auto x = runner.slots().Accept(u.slot, u.keep); !x) return x;
                if (auto x = runner.slots().Settle(u.slot); !x) return x;
              }
              ++out.checked_commits;
            }
          }
          if (ran->path == en::RunPath::kReplayed) ++out.replayed;
          if (planned.wave.head == Head::kNone) continue;
          for (const auto& bytes : ran->outputs) row.emplace_back(bytes.begin(), bytes.end());
        }
        // Each owner's state, by tensor.
        for (std::uint32_t s = 0; s < kOwners; ++s) {
          if (past.at(s) == 0) continue;
          std::vector<en::LiveState::Range> ranges;
          std::vector<std::tuple<std::string, std::uint64_t, llmp::format::Encoding>> names;
          std::uint64_t total = 0;
          for (const auto& item : l.layout->items) {
            const std::string name = std::format("{}.{}", item.contract.name, item.layer);
            const std::uint64_t used =
                UsedBytes(item.contract.name, item.contract.cell_bytes, item.bytes, past.at(s));
            ranges.push_back({.region = 0, .offset = item.offset, .bytes = used});
            names.emplace_back(name, used, item.contract.encoding);
            total += used;
          }
          std::vector<llmp::catalog::ExtentId> host_staging;
          auto host = l.node.Pinned(std::max<std::uint64_t>(total, 4096), 0, host_staging);
          if (!host) return std::unexpected(host.error());
          if (auto x = runner.slots().CopyState(s, *host, ranges, true); !x) return x;
          auto& state = out.states.emplace_back();
          const auto* bytes = static_cast<const std::byte*>(*host);
          for (const auto& [name, used, enc] : names) {
            state[name] = {.bytes = {bytes, bytes + used}, .encoding = enc};
            bytes += used;
          }
          if (auto x = l.node.FreePinned(*host); !x) return x;
        }
        return {};
      });
  EXPECT_TRUE(ran_all) << (ran_all ? "" : ran_all.error());
  EXPECT_EQ(runner.coverage().violations, 0U) << runner.coverage().first_violation;
  return out;
}

void CompareStates(const States& got, const States& want) {
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t owner = 0; owner < want.size(); ++owner) {
    ASSERT_EQ(got[owner].size(), want[owner].size());
    for (const auto& [name, blob] : want[owner]) {
      const auto found = got[owner].find(name);
      ASSERT_NE(found, got[owner].end());
      ASSERT_EQ(found->second.encoding, blob.encoding);
      ASSERT_EQ(found->second.bytes.size(), blob.bytes.size());
      const auto mismatch =
          std::memcmp(found->second.bytes.data(), blob.bytes.data(), blob.bytes.size());
      EXPECT_EQ(mismatch, 0) << "owner " << owner << " state " << name;
    }
  }
}

// Fast 3-row verify uses multi-row kernels and llmp.gdn.gates, which are not
// row-invariant (not a D-092 row-invariant plan): its rows differ in their
// rounding from 1-row decode steps. The n-gram PLE history and the
// pre-verify KV prefix must match bit for bit; every committed conv and
// recurrent tensor must differ from the kept-whole 3-row state, and lie as
// close to the k single-row steps' as the multi-row arithmetic itself does
// over the same three tokens: within kAcceptSpread of the kept-whole verify's
// distance from three single-row steps (D3a,
// docs/experiments/m35-d3a-ggml-v090/prereg-d3a-accept.json; where that
// arithmetic is bit-exact, so must the accepted state be).
constexpr double kAcceptSpread = 2.0;

std::vector<float> DecodeStateValues(const StateBlob& blob) {
  std::vector<float> out;
  if (blob.encoding == llmp::format::Encoding::kQ16_0) {
    constexpr std::size_t kBlockElements = 128;
    constexpr std::size_t kBlockBytes = sizeof(float) + (kBlockElements * sizeof(std::int16_t));
    EXPECT_EQ(blob.bytes.size() % kBlockBytes, 0U);
    const std::size_t blocks = blob.bytes.size() / kBlockBytes;
    out.reserve(blocks * kBlockElements);
    for (std::size_t b = 0; b < blocks; ++b) {
      const std::byte* p = blob.bytes.data() + (b * kBlockBytes);
      float scale = 0.0F;
      std::memcpy(&scale, p, sizeof(float));
      EXPECT_TRUE(std::isfinite(scale)) << "Q16_0 block " << b << " scale";
      for (std::size_t i = 0; i < kBlockElements; ++i) {
        std::int16_t q = 0;
        std::memcpy(&q, p + sizeof(float) + (i * sizeof(std::int16_t)), sizeof(std::int16_t));
        out.push_back(scale * static_cast<float>(q));
      }
    }
  } else if (blob.encoding == llmp::format::Encoding::kF16) {
    EXPECT_EQ(blob.bytes.size() % sizeof(_Float16), 0U);
    const std::size_t count = blob.bytes.size() / sizeof(_Float16);
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      _Float16 h{};
      std::memcpy(&h, blob.bytes.data() + (i * sizeof(_Float16)), sizeof(_Float16));
      out.push_back(static_cast<float>(h));
    }
  } else {
    EXPECT_EQ(blob.bytes.size() % sizeof(float), 0U);
    const std::size_t count = blob.bytes.size() / sizeof(float);
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      float v = 0.0F;
      std::memcpy(&v, blob.bytes.data() + (i * sizeof(float)), sizeof(float));
      out.push_back(v);
    }
  }
  return out;
}

double SquaredDistance(const StateBlob& a, const StateBlob& b, double* norm_sq = nullptr) {
  EXPECT_EQ(a.encoding, b.encoding);
  const std::vector<float> va = DecodeStateValues(a);
  const std::vector<float> vb = DecodeStateValues(b);
  EXPECT_EQ(va.size(), vb.size());
  double err_sq = 0.0;
  double ref_sq = 0.0;
  const std::size_t count = std::min(va.size(), vb.size());
  for (std::size_t i = 0; i < count; ++i) {
    const float x = va[i];
    const float y = vb[i];
    EXPECT_TRUE(std::isfinite(x) && std::isfinite(y)) << "[" << i << "]";
    const double diff = static_cast<double>(x) - static_cast<double>(y);
    err_sq += diff * diff;
    ref_sq += static_cast<double>(y) * static_cast<double>(y);
  }
  if (norm_sq != nullptr) *norm_sq = ref_sq;
  return err_sq;
}

void CompareAcceptedStates(const States& got, const States& want, const States& full_three,
                           const States& single_three, std::uint32_t prompt_positions,
                           std::uint32_t total_positions) {
  ASSERT_EQ(got.size(), want.size());
  ASSERT_EQ(got.size(), full_three.size());
  ASSERT_EQ(got.size(), single_three.size());
  for (std::size_t owner = 0; owner < want.size(); ++owner) {
    ASSERT_EQ(got[owner].size(), want[owner].size());
    for (const auto& [name, blob] : want[owner]) {
      const auto found = got[owner].find(name);
      ASSERT_NE(found, got[owner].end()) << name;
      ASSERT_EQ(found->second.bytes.size(), blob.bytes.size()) << name;
      const auto full = full_three[owner].find(name);
      ASSERT_NE(full, full_three[owner].end()) << name;
      if (name == "ple_conv.2") {
        EXPECT_EQ(std::memcmp(found->second.bytes.data(), blob.bytes.data(), blob.bytes.size()), 0)
            << "owner " << owner << " exact state " << name;
      }
      if (name.starts_with("k.") || name.starts_with("v.") || name.starts_with("indexer_k.")) {
        EXPECT_LT(found->second.bytes.size(), full->second.bytes.size()) << name;
        const std::size_t cell_bytes = blob.bytes.size() / total_positions;
        const std::size_t prefix_bytes = cell_bytes * prompt_positions;
        EXPECT_EQ(std::memcmp(found->second.bytes.data(), blob.bytes.data(), prefix_bytes), 0)
            << "owner " << owner << " prompt prefix " << name;
      }
      if (name.starts_with("conv.") || name.starts_with("recurrent.") || name == "ple_conv.2") {
        ASSERT_EQ(full->second.bytes.size(), blob.bytes.size()) << name;
        EXPECT_NE(std::memcmp(found->second.bytes.data(), full->second.bytes.data(),
                              blob.bytes.size()),
                  0)
            << "owner " << owner << " state " << name << " did not roll back unaccepted rows";
      }
      if (name.starts_with("conv.") || name.starts_with("recurrent.")) {
        const auto single = single_three[owner].find(name);
        ASSERT_NE(single, single_three[owner].end()) << name;
        ASSERT_EQ(single->second.bytes.size(), blob.bytes.size()) << name;
        double ref_sq = 0.0;
        const double err_sq = SquaredDistance(found->second, blob, &ref_sq);
        const double spread_sq = SquaredDistance(full->second, single->second);
        std::printf(
            "owner %zu %s: accepted against single-row %.6g, verify-three against "
            "three single-row %.6g (relative %.6g; 2.5e-2 before D3a)\n",
            owner, name.c_str(), err_sq, spread_sq, ref_sq > 0.0 ? err_sq / ref_sq : 0.0);
        EXPECT_LE(err_sq, kAcceptSpread * kAcceptSpread * spread_sq)
            << "owner " << owner << " state " << name;
      }
    }
  }
}

// Three single-row steps after the 10-row prompt: the same tokens a kept-whole
// three-row verify takes (the spread's other arm).
std::vector<Wave> DecodeThree() {
  return {{.units = {{0, 10}}}, {.units = {{0, 1}}}, {.units = {{0, 1}}}, {.units = {{0, 1}}}};
}

// The 10-row prompt, then one wave of three rows: verified keeping `keep`
// rows (0 with discard: discarded), or kept whole as a prefill (keep 3).
std::vector<Wave> PromptThen(Unit next) { return {{.units = {{0, 10}}}, {.units = {next}}}; }
std::vector<Wave> PromptOnly() { return {{.units = {{0, 10}}}}; }
std::vector<Wave> DecodeOne() { return PromptThen({0, 1}); }
std::vector<Wave> DecodeTwo() {
  return {{.units = {{0, 10}}}, {.units = {{0, 1}}}, {.units = {{0, 1}}}};
}

// Every script the cases run: the shared runners' setup shapes cover them all.
const std::vector<pl::StepShape>& AllShapes() {
  static const std::vector<pl::StepShape> shapes = [] {
    const std::vector<std::vector<Planned>> scripts = {Script(),
                                                       Script(true),
                                                       PlanWaves(PromptOnly()),
                                                       PlanWaves(PromptThen({0, 3, 0, true})),
                                                       PlanWaves(PromptThen({0, 3, 1})),
                                                       PlanWaves(PromptThen({0, 3, 2})),
                                                       PlanWaves(PromptThen({0, 3, 3})),
                                                       PlanWaves(DecodeOne()),
                                                       PlanWaves(DecodeTwo()),
                                                       PlanWaves(DecodeThree())};
    return ShapesOf(scripts);
  }();
  return shapes;
}

fs::path Scratch(std::string_view leaf) {
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  fs::path out = fs::path(scratch != nullptr ? scratch : testing::TempDir()) / leaf;
  fs::create_directories(out);
  return out;
}

// The suite's cases share one loaded runner per artifact (Loaded, which
// owns its Target, since the step source refers to the spec): each
// script clears its owners first, and a case that failed on it retires it,
// so the next case loads afresh rather than inherit its state. One runner
// is held at a time (each artifact's weights take most of the node), and
// CTest runs each parameter in a process of its own (the GROUPS in
// tests/unit/CMakeLists.txt), so each process loads its artifact once.
class ComponentRunnerQwen38Gpu : public testing::TestWithParam<Case> {
 public:
  static void TearDownTestSuite() { DropShared(); }

 protected:
  void SetUp() override {
    if (!llmp::test_support::V1IdNamed(GetParam().v1_name))
      GTEST_FAIL() << "no Qwen3.8 v1 artifact " << GetParam().v1_name << " in "
                   << llmp::test_support::V1Store();
    LLMP_SKIP_UNLESS_PUBLISHED(GetParam().v1_name);
  }
  void TearDown() override {
    if (HasFailure()) DropShared();
  }

  // `script` on the shared runner of this case's artifact.
  Component Shared(std::span<const Planned> script) {
    const std::string name(GetParam().v1_name);
    if (shared_name_ != name) DropShared();
    if (!shared_) {
      const auto began = std::chrono::steady_clock::now();
      auto target = Open(GetParam().v1_name);
      if (!target) return {};
      shared_ = Load(std::move(*target), Scratch("lowered38-shared"), AllShapes());
      if (!shared_) return {};
      shared_name_ = name;
      std::printf("%s: shared runner loaded in %.1f s\n", GetParam().name.c_str(),
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
    }
    return RunScript(*shared_, script);
  }
  // `script` on a runner of its own, built, run and retired here.
  Component Fresh(std::span<const Planned> script) {
    DropShared();  // never two artifacts' weights at once
    auto target = Open(GetParam().v1_name);
    if (!target) return {};
    auto loaded = Load(std::move(*target), Scratch("lowered38"), AllShapes());
    if (!loaded) return {};
    Component out = RunScript(*loaded, script);
    Retire(std::move(loaded));
    return out;
  }

 private:
  static void DropShared() {
    Retire(std::move(shared_));
    shared_name_.clear();
  }
  static inline std::unique_ptr<Loaded> shared_;
  static inline std::string shared_name_;
};

// A fresh runner and the shared one (after whatever scripts it ran, its
// owners cleared) give the same outputs and states bit for bit.
TEST_P(ComponentRunnerQwen38Gpu, FastFormStepsAreFiniteAndRepeatBitForBit) {
  const Case& c = GetParam();
  const std::vector<Planned> script = Script();
  const Component first = Fresh(script);
  ASSERT_EQ(first.outputs.size(), script.size());
  // The shared runner runs another script first, so its run crosses a reset.
  std::ignore = Shared(PlanWaves(DecodeThree()));
  const Component second = Shared(script);
  ASSERT_EQ(second.outputs.size(), script.size());
  EXPECT_GE(first.replayed, 2U);
  EXPECT_GE(second.replayed, 2U);
  std::size_t compared = 0;
  for (std::size_t w = 0; w < script.size(); ++w) {
    ASSERT_EQ(first.outputs[w].size(), second.outputs[w].size()) << "wave " << w;
    for (std::size_t u = 0; u < first.outputs[w].size(); ++u) {
      const auto& a = first.outputs[w][u];
      const auto& b = second.outputs[w][u];
      ASSERT_EQ(a.size(), b.size()) << "wave " << w << " owner " << u;
      EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size()), 0)
          << "wave " << w << " owner " << u << ": output mismatch";
      if (script[w].wave.head == Head::kLogits) {
        for (std::size_t j = 0; j < a.size() / sizeof(float); ++j) {
          float v = 0;
          std::memcpy(&v, a.data() + (j * sizeof(float)), sizeof(float));
          EXPECT_TRUE(std::isfinite(v))
              << "wave " << w << " owner " << u << " logit " << j << " is not finite";
        }
      }
      ++compared;
    }
  }
  CompareStates(second.states, first.states);
  std::printf("%s: %zu waves, %zu owner outputs and states compared, %llu replayed\n",
              c.name.c_str(), script.size(), compared,
              static_cast<unsigned long long>(first.replayed));
}

// Every format's saved inputs drive an independent legacy commit oracle.
// This is exact against the verify's recurrence, without pretending the
// fast verify has the arithmetic of a shorter plain target step.
TEST_P(ComponentRunnerQwen38Gpu, VerifiedPrefixesMatchTheSavedRecurrence) {
  const auto script = Script(true);
  const auto lowered = Shared(script);
  ASSERT_EQ(lowered.outputs.size(), script.size());
  EXPECT_EQ(lowered.checked_commits, 20U);
  EXPECT_GE(lowered.replayed, 2U);
}

TEST_P(ComponentRunnerQwen38Gpu, AcceptZeroRestoresSnapshotAndTouchesNoDeviceMemory) {
  const auto got = Shared(PlanWaves(PromptThen({0, 3, 0, true})));
  const auto want = Shared(PlanWaves(PromptOnly()));
  CompareStates(got.states, want.states);
}

TEST_P(ComponentRunnerQwen38Gpu, AcceptOneMatchesVerifyRowOne) {
  const auto got = Shared(PlanWaves(PromptThen({0, 3, 1})));
  const auto want = Shared(PlanWaves(DecodeOne()));
  const auto full_three = Shared(PlanWaves(PromptThen({0, 3, 3})));
  const auto single_three = Shared(PlanWaves(DecodeThree()));
  CompareAcceptedStates(got.states, want.states, full_three.states, single_three.states, 10, 11);
}

TEST_P(ComponentRunnerQwen38Gpu, AcceptTwoMatchesTwoSingleRowSteps) {
  const auto got = Shared(PlanWaves(PromptThen({0, 3, 2})));
  const auto want = Shared(PlanWaves(DecodeTwo()));
  const auto full_three = Shared(PlanWaves(PromptThen({0, 3, 3})));
  const auto single_three = Shared(PlanWaves(DecodeThree()));
  CompareAcceptedStates(got.states, want.states, full_three.states, single_three.states, 10, 12);
}

TEST_P(ComponentRunnerQwen38Gpu, RejectsInvalidArguments) {
  const auto lowered = Shared(PlanWaves(PromptThen({0, 3, 2})));
  EXPECT_EQ(lowered.checked_commits, 1U);
}

INSTANTIATE_TEST_SUITE_P(Qwen38, ComponentRunnerQwen38Gpu,
                         testing::Values(Case{.name = "modelopt", .v1_name = "qwen38-modelopt"},
                                         Case{.name = "gguf", .v1_name = "qwen38-gguf"}),
                         [](const testing::TestParamInfo<Case>& info) { return info.param.name; });

}  // namespace
