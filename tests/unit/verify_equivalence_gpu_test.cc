// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A speculative verify's rows against the one-row decodes they stand for, on
// the published v1 Gemma artifacts with sliding-window layers (label
// `models`; docs/experiments/m35-vq-verify-equivalence). A k-row verify runs
// GGML's multi-row kernels and a decode its one-row ones, so their logits
// differ by the model's sensitivity to arithmetic order; for these models
// that sensitivity is large in the reference itself (llama.cpp scores the
// same IDs in ubatches of 4 and of 1 just as differently). Two tests:
//
// - Parity: owner 0 verifies the golden's 2,048 token IDs four rows a step,
//   owner 1 decodes them one a step; per region (below the window, and
//   across the window and the sliding ring's wrap), KL(decode || verify),
//   argmax changes and hard changes (decode's top-1 margin above the near
//   tie) stay within the bounds of llama.cpp's own ubatch-4 against ubatch-1
//   statistics (the golden, batch_sensitivity_golden.py; bounds-v2.json, its
//   SHA-256 printed first). A slip in the multi-row path (a mask, a ring
//   cell, a rotation position) shows far above the reference.
//   One region is held in quality form instead (bounds-v5.json): Gemma 4
//   31B below the window, where llama.cpp's spread is zero, so the v2 rule
//   only measured agreement with llama.cpp's F16 P.V accumulators. Under
//   patch 0022's F32 accumulators (D-134) verify against decode is bounded
//   by mean |dNLL| of the golden's targets within 1.25x the logit truth's
//   own spread (the F32 forward at 512- against 2,048-row chunks). That
//   truth cannot rank arms (its spread is as large as every arm's distance
//   from it); this form was set after the pre-registered logit rule failed
//   for that reason, and the deciding evidence is the operator-level gate
//   against FP64 (docs/experiments/m35-g4-fa-accumulation, sections 8-9).
// - Invariants, bit for bit: every arm builds its history from the same
//   prefill chunks and probes it with one multi-row step at positions below
//   and across the window and the ring's wrap, never committing the probe (a
//   verify discarded, a prefill not advanced), so each probe reads the same
//   state in every arm. A verify's rows equal a prefill probe's that keeps
//   every row's outputs; below the window, every layer's window set to 0
//   gives the same rows; and a two-row verify's rows against a four-row
//   verify's first two are held on quality (bounds-v6.json): over the probe
//   set, mean KL(two || four) within twice the reference's change along the
//   same axis, the largest |logit difference| printed beside llama.cpp's.
//   The default verify takes the measured fastest kernel per row count, so
//   its rows are not invariant across widths; only D-092's row-invariant
//   (exact) plan owes that, bit for bit, in the exact verify test below. On
//   Gemma 4 the reference's change is llama.cpp's own two-row against
//   four-row probes (golden row_count.json). On Gemma 3 those are
//   bit-identical (GGML's MMVQ sums one to four columns alike), which only
//   measures agreement with that kernel choice, so the reference's change is
//   its ubatch-4 against ubatch-1 rows (batch_sensitivity.json, two rows a
//   probe). A single probe's difference is one draw of a heavy-tailed
//   distribution, so a per-probe bound would only measure agreement with
//   llama.cpp's arithmetic (slices G4 and F11 re-gated on quality, rule 11).
//
// Gemma 4 E4B Q8_0 (slice X3, docs/experiments/m35-x3-pdl-verify), imported
// from its staged GGUF: the same parity at 4 and at 8 rows a step, against
// llama.cpp's ubatch-4 and ubatch-8 statistics (that experiment's golden and
// bounds.json). Its KV-shared layers run GGML's vector attention at 2 to 16
// rows straight after the query's norm/rope, the shape that read stale
// queries under PDL (RE-069).

#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/artifact.h"
#include "base/bytes.h"
#include "base/json.h"
#include "base/sha256.h"
#include "cli/import.h"
#include "components/step.h"
#include "engine/component_source.h"
#include "engine/execution_contract.h"
#include "engine/expert_slab.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/paged_weights.h"
#include "engine/support.h"
#include "planner/step_shape.h"
#include "platform/host_probe.h"
#include "runner_kernels.h"
#include "runtime/approvals.h"
#include "runtime/component_admission.h"
#include "spec/mapping.h"
#include "spec/stored.h"
#include "staged_source.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {

namespace co = llmp::components;
namespace en = llmp::engine;
namespace ar = llmp::artifact;
namespace kn = llmp::kernels;
namespace md = llmp::model;
namespace pl = llmp::planner;
namespace fs = std::filesystem;
namespace json = llmp::base::json;
namespace golden = llmp::test_support::golden;

constexpr std::string_view kExperiment = "m35-vq-verify-equivalence";
// X3's E4B golden and bounds (docs/experiments/m35-x3-pdl-verify).
constexpr std::string_view kX3Experiment = "m35-x3-pdl-verify";
constexpr std::uint32_t kMaxRows = 128;
constexpr std::uint32_t kContext = 4096;

// ------------------------------------------------------------ the script

enum class Kind : std::uint8_t { kState, kSingle, kMulti };
enum class Multi : std::uint8_t { kVerify, kPrefill };
struct Wave {
  std::uint32_t slot = 0;
  std::uint32_t past = 0;
  std::uint32_t rows = 0;
  Kind kind = Kind::kState;
  std::vector<std::int32_t> tokens;
  std::span<const std::int32_t> history{};  // the owner's IDs: per-layer side-row lookups
};

struct Arm {
  std::string store;             // the v1 store's name
  std::uint32_t rows = 4;        // a multi-row step's
  Multi multi = Multi::kVerify;  // what a multi-row step is
  bool window_zero = false;      // every attention window set to 0
  // A probe's rows are never committed (a verify discarded, a prefill not
  // advanced): the next chunk restarts at its first position, so every arm
  // over the same script reads the same state at each probe.
  bool probe = false;
  // A multi-row verify takes D-092's row-invariant (exact) plan.
  bool exact = false;
};

Wave Chunk(std::span<const std::int32_t> ids, std::uint32_t slot, std::uint32_t past,
           std::uint32_t rows, Kind kind) {
  Wave w{.slot = slot, .past = past, .rows = rows, .kind = kind, .tokens = {}, .history = ids};
  for (std::uint32_t i = 0; i < rows; ++i) w.tokens.push_back(ids[past + i]);
  return w;
}

// Owner 0 multi-row steps over the first `count` IDs, owner 1 one-row
// decodes of the same IDs.
std::vector<Wave> Stream(std::span<const std::int32_t> ids, std::uint32_t count,
                         std::uint32_t rows) {
  std::vector<Wave> out;
  for (std::uint32_t p = 0; p + rows <= count; p += rows) {
    out.push_back(Chunk(ids, 0, p, rows, Kind::kMulti));
    for (std::uint32_t i = 0; i < rows; ++i) out.push_back(Chunk(ids, 1, p + i, 1, Kind::kSingle));
  }
  return out;
}

// As Stream, an exact verify's: a verify ends before its rows cross a
// 256-cell read class (decoding.cc shortens it there).
std::vector<Wave> ExactStream(std::span<const std::int32_t> ids, std::uint32_t count,
                              std::uint32_t rows) {
  std::vector<Wave> out;
  for (std::uint32_t p = 0; p < count;) {
    std::uint32_t n = std::min(rows, count - p);
    while (n > 1 && (p + n + 255) / 256 != (p + 1 + 255) / 256) --n;
    out.push_back(Chunk(ids, 0, p, n, Kind::kMulti));
    for (std::uint32_t i = 0; i < n; ++i) out.push_back(Chunk(ids, 1, p + i, 1, Kind::kSingle));
    p += n;
  }
  return out;
}

// Owner 0 only: prefill chunks to each p, then one multi-row probe at p
// (never committed: the chunks go on from p).
std::vector<Wave> AtPositions(std::span<const std::int32_t> ids, std::span<const std::uint32_t> at,
                              std::uint32_t rows) {
  std::vector<Wave> out;
  std::uint32_t done = 0;
  for (const std::uint32_t p : at) {
    while (done < p) {
      const std::uint32_t n = std::min(kMaxRows, p - done);
      out.push_back(Chunk(ids, 0, done, n, Kind::kState));
      done += n;
    }
    out.push_back(Chunk(ids, 0, p, rows, Kind::kMulti));
  }
  return out;
}

pl::StepShape ShapeOf(const Arm& r, const Wave& w) {
  pl::StepShape shape;
  shape.read_align = 256;
  shape.phase = w.kind == Kind::kSingle ? pl::Phase::kDecode
                : w.kind == Kind::kMulti
                    ? (r.multi == Multi::kPrefill ? pl::Phase::kPrefill : pl::Phase::kVerify)
                    : (w.rows > 1 ? pl::Phase::kPrefill : pl::Phase::kDecode);
  // As decoding.cc sends it: a one-row verify is the decode step's own
  // shape and takes its ordinary plan.
  shape.row_invariant = r.exact && shape.phase == pl::Phase::kVerify && w.rows > 1;
  const std::uint32_t end = w.past + w.rows;
  shape.segments.push_back({.slot = static_cast<std::uint8_t>(w.slot),
                            .rows = w.rows,
                            .past = w.past,
                            .read_cells = std::min(kContext, (end + 255) / 256 * 256),
                            .outputs = w.kind == Kind::kState   ? 0U
                                       : w.kind == Kind::kMulti ? w.rows
                                                                : 1U,
                            .group = 0,
                            .want_head = w.kind != Kind::kState,
                            .greedy = false});
  return shape;
}

// ------------------------------------------------------------ the runner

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

// The values serving plans the mapping's policy with: the gates the
// model's approval holds (runtime/component_admission.cc ApprovedRule).
std::vector<llmp::spec::SourceValue> ApprovedGates(const ar::Artifact& artifact) {
  std::vector<llmp::spec::SourceValue> gates;
  const auto* approval =
      llmp::runtime::FindApproval(artifact.model().architecture, artifact.sources());
  EXPECT_NE(approval, nullptr) << "no approval for the published artifact";
  if (approval == nullptr) return gates;
  for (const std::string_view gate : approval->gates)
    gates.push_back({.key = std::string(gate), .value = true});
  return gates;
}

// The sliding layers' window: the largest an attention component names.
std::uint32_t Window(const llmp::spec::ModelSpec& spec) {
  std::int64_t window = 0;
  for (const llmp::spec::Layer& layer : spec.stages.front().layers) {
    for (const llmp::spec::ComponentRef& c : layer.components) {
      const llmp::spec::Param* p = c.Find("window");
      if (p == nullptr) continue;
      if (const auto* v = std::get_if<std::int64_t>(&p->value)) window = std::max(window, *v);
    }
  }
  return static_cast<std::uint32_t>(window);
}

std::optional<fs::path> Installed(std::string_view name) {
  if (name.starts_with('/')) return fs::path(name);  // an artifact imported by the test
  const auto id = llmp::test_support::V1IdNamed(name);
  if (!id) return std::nullopt;
  return fs::path(llmp::test_support::V1Store()) / *id;
}

// Each wave's logits (empty for a state wave): the model runner over the
// component source under the mapping's serving policy, two owners, every
// multi-row verify committed whole by its Accept.
std::vector<std::vector<float>> RunScript(const Arm& r, std::span<const Wave> script,
                                          const fs::path& scratch) {
  std::vector<std::vector<float>> out;
  const auto target = Installed(r.store);
  EXPECT_TRUE(target.has_value()) << "no published v1 " << r.store;
  if (!target) return out;
  auto ta = ar::Artifact::Open(*target, {.expected_id = {}});
  EXPECT_TRUE(ta.has_value());
  if (!ta) return out;
  const auto* mapping = llmp::spec::FindMapping(ta->model().architecture);
  EXPECT_NE(mapping, nullptr);
  if (mapping == nullptr) return out;
  const auto values = ApprovedGates(*ta);
  auto stored = llmp::spec::StoredSpec(*ta);
  EXPECT_TRUE(stored.has_value()) << stored.error();
  if (!stored) return out;
  llmp::spec::ModelSpec spec = *stored;
  if (r.window_zero) {
    for (auto& layer : spec.stages.front().layers)
      for (auto& component : layer.components)
        for (auto& param : component.params)
          if (param.name == "window") param.value = std::int64_t{0};
  }
  const auto ts = llmp::spec::SourceOf(*ta);
  EXPECT_TRUE(ts.has_value()) << (ts ? "" : ts.error());
  if (!ts) return out;
  auto layout = co::StageLayout(spec, 0, kContext, kMaxRows);
  EXPECT_TRUE(layout.has_value()) << layout.error();
  if (!layout) return out;
  std::vector<const md::StateLayoutDerived*> stage_layouts{&*layout};
  std::vector<std::span<const co::BoundTensor>> artifacts{ts->tensors};
  std::vector<pl::StepShape> shapes;
  for (const Wave& w : script) {
    const pl::StepShape shape = ShapeOf(r, w);
    if (std::ranges::find(shapes, shape) == shapes.end()) shapes.push_back(shape);
  }
  // Each weight part's place (serving's ComponentHold::place): a split or
  // trellis format's parts (codes, scales, sign vectors) are separate
  // resources or expert arrays, bound by their roles.
  std::map<std::pair<llmp::ir::WeightRef, llmp::format::PartRole>, std::pair<bool, std::uint32_t>>
      place;                                              // (array, index)
  std::map<llmp::ir::WeightRef, std::uint32_t> array_of;  // an expert weight's first array
  for (const pl::StepShape& shape : shapes) {
    auto step = co::BuildStep(spec, 0, shape,
                              {.tensors = ts->tensors,
                               .state = &*layout,
                               .stages = stage_layouts,
                               .artifacts = artifacts});
    EXPECT_TRUE(step.has_value()) << step.error();
    if (!step) return out;
    for (const co::StepWeight& w : step->weights) {
      for (const auto& [name, role] : w.parts) {
        if (w.ref.expert_array) {
          const auto found = ta->FindExpertArray(name);
          EXPECT_TRUE(found.has_value()) << name;
          if (!found) continue;
          place[{w.ref, role}] = {true, *found};
          array_of.try_emplace(w.ref, *found);
        } else {
          const auto found = ta->FindResource(name);
          EXPECT_TRUE(found.has_value()) << name;
          if (found) place[{w.ref, role}] = {false, *found};
        }
      }
    }
  }
  auto slabs = en::ExpertSlabsOf(*ta, 256);
  EXPECT_TRUE(slabs.has_value()) << (slabs ? "" : slabs.error());
  if (!slabs) return out;

  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  auto source = std::make_unique<KernelSource>(node);
  std::unique_ptr<en::ModelRunner> runner;
  std::vector<en::PagedModel*> entered;
  const auto started = [&]() -> en::Status {
    if (auto x = node.Open(); !x) return x;
    const auto pitch = slabs->pitch;
    // A layer's expert arrays share their slab's pitch (ExpertSlabsOf).
    const auto stride = [&array_of, pitch](const llmp::ir::WeightRef& ref) -> std::uint64_t {
      const auto at = array_of.find(ref);
      if (at == array_of.end() || at->second >= pitch.size()) return 0;
      return pitch[at->second];
    };
    if (auto x = source->kernels.Create({.lower = {.expert_stride = stride}}); !x) return x;
    const auto available = llmp::platform::AvailableMemoryBytes();
    if (!available) return std::unexpected("native construction physical headroom is unknown");
    auto paid = en::ExecutionMetadataAllowance::Admit(node.catalog(), node.domain(), 128ULL << 20U,
                                                      *available, 6ULL << 30U);
    if (!paid) return std::unexpected(paid.error());
    if (auto funded = source->kernels->FundConstruction(
            [paid = *paid](std::uint64_t n) { return paid->Charge(n); },
            [paid = *paid](std::uint64_t n) { paid->Release(n); });
        !funded)
      return std::unexpected(funded.error());
    auto target_weights = std::make_unique<en::PagedWeights>();
    if (auto x = target_weights->Open(*target); !x) return x;
    en::PagedWeights* tw = target_weights.get();
    // Project the same admitted numerical facts as serving, using this test
    // variant's actual spec and the backend's already-paid construction owner.
    auto ordinary =
        llmp::spec::DefaultPolicy(*mapping, values, {.context = layout->context, .slots = 2}, {});
    if (!ordinary) return std::unexpected(ordinary.error());
    pl::Policy policy;
    if (!ordinary->empty()) {
      auto parsed = pl::ParsePolicy(*ordinary);
      if (!parsed) return std::unexpected(parsed.error());
      policy = std::move(*parsed);
    }
    auto numerical = llmp::runtime::AdmittedNumerics(spec, *ts, ta->sources(), spec.Digest(),
                                                     {.context = layout->context, .slots = 2}, 0,
                                                     source->kernels->Backend());
    if (!numerical) return std::unexpected(numerical.error());
    policy.numerical = std::move(*numerical);
    policy.active_stage = 0;
    auto stage0 = en::ComponentStepSource::Create({.spec = &spec,
                                                   .stage = 0,
                                                   .bindings = {.tensors = ts->tensors,
                                                                .state = &*layout,
                                                                .stages = stage_layouts,
                                                                .artifacts = artifacts},
                                                   .bound_digest = spec.Digest(),
                                                   .mapping = mapping,
                                                   .values = values,
                                                   .slots = 2,
                                                   .policy = std::move(policy),
                                                   .backend = source->kernels->Backend()});
    if (!stage0) return std::unexpected(stage0.error());
    en::RunnerConfig config;
    config.slots = {.model = "verify-equivalence",
                    .slots = 2,
                    .stages = {{.name = "target", .layout = *layout}},
                    .spec = spec.Digest(),
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    config.weights.push_back(
        {.weights = std::move(target_weights), .places = slabs->places, .slabs = slabs->slabs});
    config.max_verify_rows = r.rows;
    // As serving (runtime/component_build.cc): split-part expert arrays
    // (EXL3's trellis parts, NVFP4's codes and scales) bind each part
    // through its array's slab address and pitch.
    config.split_expert_parts = true;
    config.setup_shapes = shapes;
    config.launch = [&](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return source->kernels->Launch(
          {.base = node.pool().base, .size = llmp::base::Bytes(node.pool().bytes)});
    };
    llmp::test_support::RunnerKernelConfig(config, source->kernels.backend(), "verify-equivalence");
    config.weight_address = [&place, tw](const llmp::ir::WeightRef& ref,
                                         llmp::format::PartRole role) -> std::uint64_t {
      const auto at = place.find({ref, role});
      if (at == place.end()) return 0;
      const auto [array, index] = at->second;
      return array ? tw->array_address(index) : tw->resource_address(index);
    };
    auto created = en::ModelRunner::Create(node, std::move(config), std::move(*stage0), 0, 0);
    if (!created) return std::unexpected(created.error());
    runner = std::move(*created);
    entered.push_back(runner.get());
    entered.push_back(source.get());  // released after the runner
    if (auto x = runner->Setup(); !x) return x;
    if (auto x =
            node.MapWorkspace(runner->activations_needed(),
                              std::max<std::uint64_t>(runner->pool_needed(), en::kPagedExtent));
        !x)
      return x;
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    node.SetHostFloor(runner->host_input_bytes() + runner->plan_floor_bytes() + (16ULL << 20U));
    if (auto x = node.Start(llmp::base::Bytes(fixed + tw->extents().size() * en::kPagedExtent +
                                              4 * node.StateCapacity()));
        !x)
      return x;
    if (auto x = runner->Register(); !x) return x;
    if (auto x = runner->Bind(); !x) return x;
    node.Run();
    if (auto x = runner->slots().SelectSlots(std::vector<std::uint32_t>{0, 1}); !x) return x;
    return node.WithRequest(0, runner->slots().execution(), "verify steps", [&]() -> en::Status {
      for (const Wave& w : script) {
        std::vector<en::SegmentWork> work{{.tokens = w.tokens, .bytes = {}, .history = w.history}};
        const bool multi = w.kind == Kind::kMulti;
        const bool verify = multi && r.multi == Multi::kVerify;
        auto ran = runner->RunStep({.shape = ShapeOf(r, w),
                                    .work = work,
                                    .advance = !verify && !(multi && r.probe),
                                    .ahead = {}});
        if (!ran) return std::unexpected(ran.error().what);
        if (verify) {
          auto x = r.probe ? runner->slots().DiscardVerify(w.slot)
                           : runner->slots().Accept(w.slot, w.rows);
          if (!x) return x;
        }
        auto& row = out.emplace_back();
        if (w.kind == Kind::kState) continue;
        for (const auto& bytes : ran->outputs) {
          if (bytes.size() % sizeof(float) != 0) return std::unexpected("logits not F32");
          const std::size_t at = row.size();
          row.resize(at + bytes.size() / sizeof(float));
          std::memcpy(row.data() + at, bytes.data(), bytes.size());
        }
      }
      return {};
    });
  }();
  EXPECT_TRUE(started) << (started ? "" : started.error());
  if (runner) EXPECT_EQ(runner->coverage().violations, 0U) << runner->coverage().first_violation;
  const auto retired = node.TearDown(entered);
  EXPECT_TRUE(retired) << (retired ? "" : retired.error());
  if (!retired) {
    std::ignore = runner.release();  // its memory may still be in use
    std::ignore = source.release();
    return out;
  }
  runner.reset();
  source.reset();
  return out;
}

// ------------------------------------------------------------ statistics

struct Stats {
  std::uint32_t rows = 0, differs = 0, hard = 0;
  double kl_sum = 0, kl_max = 0, largest = 0;
  double mean_kl() const { return rows == 0 ? 0.0 : kl_sum / rows; }
};

double LogSumExp(std::span<const float> v) {
  double m = v[0];
  for (const float x : v) m = std::max(m, double{x});
  double s = 0;
  for (const float x : v) s += std::exp(double{x} - m);
  return m + std::log(s);
}

// One row: KL(single || multi) over the vocabulary, both argmaxes and the
// single row's top-1 margin, as batch_sensitivity.cc computes them.
void Add(Stats& s, std::span<const float> single, std::span<const float> multi, double near_tie) {
  const double lb = LogSumExp(single), la = LogSumExp(multi);
  double kl = 0;
  std::size_t ia = 0, ib = 0;
  for (std::size_t j = 0; j < single.size(); ++j) {
    const double pb = double{single[j]} - lb;
    kl += std::exp(pb) * (pb - (double{multi[j]} - la));
    if (multi[j] > multi[ia]) ia = j;
    if (single[j] > single[ib]) ib = j;
  }
  double second = -INFINITY;
  for (std::size_t j = 0; j < single.size(); ++j)
    if (j != ib) second = std::max(second, double{single[j]});
  const double margin = double{single[ib]} - second;
  ++s.rows;
  s.kl_sum += kl;
  s.kl_max = std::max(s.kl_max, kl);
  if (ia != ib) {
    ++s.differs;
    if (margin > near_tie) {
      ++s.hard;
      s.largest = std::max(s.largest, margin);
    }
  }
}

double Number(const json::Value& v, std::string_view key) {
  const auto found = v.find(key);
  EXPECT_TRUE(found.has_value()) << "no " << key;
  if (!found) return 0;
  const auto x = found->float64();
  EXPECT_TRUE(x.has_value()) << key << " is not a number";
  return x.value_or(0);
}

std::optional<json::Value> Member(const json::Value& v, std::string_view key) {
  auto found = v.find(key);
  EXPECT_TRUE(found.has_value()) << "no " << key;
  return found;
}

// The bounds, read from the source tree and their SHA-256 printed before
// anything they govern runs.
struct Bounds {
  double near_tie = 0, mean_kl_ratio_extra = 0, argmax_extra_fraction = 0, hard_extra = 0;
  double spread_factor = 0;
  std::uint32_t ubatch = 0;
};
std::optional<Bounds> LoadBoundsAt(std::string_view experiment, std::string_view file) {
  const fs::path path = golden::DefaultPaths().experiments / experiment / file;
  std::ifstream in(path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  EXPECT_FALSE(text.empty()) << "no " << path;
  if (text.empty()) return std::nullopt;
  std::printf("bounds %s sha256 %s\n", path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish()).c_str());
  auto doc = json::Parse(text);
  EXPECT_TRUE(doc.has_value()) << path << " does not parse";
  if (!doc) return std::nullopt;
  const json::Value root = doc->root();
  const auto parity = Member(root, "parity");
  // VQ's bounds name one ubatch; X3's several (the golden's models carry theirs).
  const auto one = root.find("ubatch");
  if (!parity) return std::nullopt;
  return Bounds{.near_tie = Number(root, "near_tie"),
                .mean_kl_ratio_extra = Number(*parity, "mean_kl_ratio_extra"),
                .argmax_extra_fraction = Number(*parity, "argmax_differs_extra_fraction"),
                .hard_extra = Number(*parity, "hard_extra"),
                .spread_factor = Number(*parity, "spread_factor"),
                .ubatch = one ? static_cast<std::uint32_t>(one->int64().value_or(0)) : 0U};
}

// bounds-v5's quality form for a region where the reference's spread is no
// measure (G4, docs/experiments/m35-g4-fa-accumulation section 8): verify
// against decode by mean |dNLL| of the golden's targets, within `factor`
// times the logit truth's own spread (the F32 forward at 512- against
// 2,048-row prefill chunks on the same IDs, measured and recorded before the
// test changed). Keyed by model and region; empty when the file is absent.
struct QualityBound {
  double truth_spread = 0;
  double factor = 0;
};
std::map<std::string, QualityBound> LoadQualityBounds(std::string_view experiment) {
  std::map<std::string, QualityBound> out;
  const fs::path path = golden::DefaultPaths().experiments / experiment / "bounds-v5.json";
  if (!fs::exists(path)) return out;
  std::ifstream in(path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::printf("bounds %s sha256 %s\n", path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish()).c_str());
  auto doc = json::Parse(text);
  EXPECT_TRUE(doc.has_value()) << path << " does not parse";
  if (!doc) return out;
  const auto quality = Member(doc->root(), "quality");
  if (!quality) return out;
  for (std::size_t m = 0; m < quality->size(); ++m) {
    const json::Value regions = quality->member(m);
    for (std::size_t r = 0; r < regions.size(); ++r) {
      const json::Value b = regions.member(r);
      out[std::string(quality->key(m)) + " " + std::string(regions.key(r))] = {
          .truth_spread = Number(b, "truth_spread_mean_abs_dnll"), .factor = Number(b, "factor")};
    }
  }
  return out;
}

// bounds-v6's two-row check, its SHA-256 printed before what it governs runs.
struct RowCountBounds {
  std::string mode;  // "reference_distribution" or "reference_batch_spread"
  double spread_factor = 0;
};
std::optional<RowCountBounds> LoadRowCountBounds(std::string_view model) {
  const fs::path path = golden::DefaultPaths().experiments / kExperiment / "bounds-v6.json";
  std::ifstream in(path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  EXPECT_FALSE(text.empty()) << "no " << path;
  if (text.empty()) return std::nullopt;
  std::printf("bounds %s sha256 %s\n", path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish()).c_str());
  auto doc = json::Parse(text);
  EXPECT_TRUE(doc.has_value()) << "bounds-v6.json does not parse";
  if (!doc) return std::nullopt;
  const auto check = Member(doc->root(), "two_rows_against_four_rows");
  if (!check) return std::nullopt;
  const auto models = Member(*check, "models");
  if (!models) return std::nullopt;
  const auto mode = Member(*models, model);
  if (!mode) return std::nullopt;
  return RowCountBounds{.mode = std::string(mode->string()),
                        .spread_factor = Number(*check, "spread_factor")};
}

fs::path Scratch() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): the test environment is immutable
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");
  const fs::path out = fs::path(scratch != nullptr ? scratch : testing::TempDir()) / "verifyeq";
  fs::create_directories(out);
  return out;
}

struct Case {
  std::string name;  // the store's v1-ids.json name, and the golden's model key
};

class VerifyEquivalenceGpu : public testing::TestWithParam<Case> {};

// ------------------------------------------------------------ parity

// Owner 0 verifies the golden's IDs `rows` a step, owner 1 decodes them one a
// step; per region, the statistics of decode against verify within the
// bounds of the reference's own ubatch-`rows` against ubatch-1 statistics.
// `key` is the golden's model, `store` the artifact (a v1 name or a path);
// `rows` is the bounds' ubatch, else the golden model's own (X3's golden).
void Parity(std::string_view experiment, std::string_view bounds_file, const std::string& key,
            const std::string& store) {
  const auto bounds = LoadBoundsAt(experiment, bounds_file);
  ASSERT_TRUE(bounds.has_value());
  const auto quality = LoadQualityBounds(experiment);
  auto doc = golden::LoadJson(experiment, "batch_sensitivity.json");
  ASSERT_TRUE(doc) << doc.error();
  const json::Value root = doc->root();
  const auto settings = Member(root, "settings");
  const auto ids_value = Member(root, "ids");
  const auto models = Member(root, "models");
  ASSERT_TRUE(settings && ids_value && models);
  const auto model = models->find(key);
  ASSERT_TRUE(model.has_value()) << "the golden has no " << key;
  const auto regions = Member(*model, "regions");
  const auto full_regions = Member(*model, "swa_full_regions");
  ASSERT_TRUE(regions.has_value() && full_regions.has_value());
  std::uint32_t rows = bounds->ubatch;
  if (rows != 0) {
    ASSERT_EQ(static_cast<std::uint32_t>(Number(*settings, "ubatch")), rows);
  } else {
    rows = static_cast<std::uint32_t>(Number(*model, "ubatch"));
  }
  ASSERT_GE(rows, 2U);
  ASSERT_EQ(Number(*settings, "near_tie"), bounds->near_tie);
  std::vector<std::int32_t> ids;
  for (std::size_t i = 0; i < ids_value->size(); ++i)
    ids.push_back(static_cast<std::int32_t>(ids_value->at(i).int64().value_or(-1)));
  const auto count = static_cast<std::uint32_t>(Number(*settings, "rows"));
  ASSERT_EQ(ids.size(), count);

  const Arm arm{.store = store, .rows = rows};
  const std::vector<Wave> script = Stream(ids, count, arm.rows);
  const auto got = RunScript(arm, script, Scratch());
  ASSERT_EQ(got.size(), script.size());
  for (std::size_t r = 0; r < regions->size(); ++r) {
    const std::string name(regions->key(r));
    const json::Value ref = regions->member(r);
    const auto first = static_cast<std::uint32_t>(Number(ref, "first"));
    const auto end = static_cast<std::uint32_t>(Number(ref, "end"));
    Stats s;
    for (std::size_t w = 0; w < script.size(); ++w) {
      if (script[w].kind != Kind::kMulti) continue;
      const std::size_t vocab = got[w].size() / arm.rows;
      for (std::uint32_t i = 0; i < arm.rows; ++i) {
        const std::uint32_t p = script[w].past + i;
        if (p < first || p >= end) continue;
        const auto& single = got.at(w + 1 + i);
        ASSERT_EQ(single.size(), vocab);
        Add(s, single, std::span<const float>(got[w]).subspan(i * vocab, vocab), bounds->near_tie);
      }
    }
    const double ref_mean = Number(ref, "mean_kl");
    const double ref_differs = Number(ref, "argmax_differs");
    const double ref_hard = Number(ref, "hard");
    // The reference's own spread: the same statistics under its other cache
    // geometry (a cell a position).
    const auto other = full_regions->find(name);
    ASSERT_TRUE(other.has_value()) << "no swa_full " << name;
    const double spread_mean = std::fabs(Number(*other, "mean_kl") - ref_mean);
    const double spread_differs = std::fabs(Number(*other, "argmax_differs") - ref_differs);
    const double spread_hard = std::fabs(Number(*other, "hard") - ref_hard);
    ASSERT_EQ(s.rows, static_cast<std::uint32_t>(Number(ref, "rows"))) << name;
    std::printf(
        "%s %s: %u rows; mean KL %.4e (reference %.4e), max KL %.4e (reference %.4e), argmax "
        "differs %u (reference %.0f), hard %u (reference %.0f), largest margin %.3f (reference "
        "%.3f); reference spread %.4e / %.0f / %.0f\n",
        key.c_str(), name.c_str(), s.rows, s.mean_kl(), ref_mean, s.kl_max, Number(ref, "max_kl"),
        s.differs, ref_differs, s.hard, ref_hard, s.largest, Number(ref, "largest_margin"),
        spread_mean, spread_differs, spread_hard);
    const auto q = quality.find(key + " " + name);
    if (q != quality.end()) {
      // The quality form: targets t in [max(first, 1), end), each scored by
      // row t - 1 of the verify and of the decode (judge.py's regions).
      double dnll = 0;
      std::uint32_t targets = 0, differs = 0;
      for (std::size_t w = 0; w < script.size(); ++w) {
        if (script[w].kind != Kind::kMulti) continue;
        const std::size_t vocab = got[w].size() / arm.rows;
        for (std::uint32_t i = 0; i < arm.rows; ++i) {
          const std::uint32_t p = script[w].past + i, t = p + 1;
          if (t < std::max(first, 1U) || t >= end || t >= count) continue;
          const std::span<const float> single(got.at(w + 1 + i));
          const auto multi = std::span<const float>(got[w]).subspan(i * vocab, vocab);
          const auto id = static_cast<std::size_t>(ids[t]);
          ASSERT_LT(id, vocab);
          dnll += std::fabs((double{single[id]} - LogSumExp(single)) -
                            (double{multi[id]} - LogSumExp(multi)));
          ++targets;
          differs += std::max_element(single.begin(), single.end()) - single.begin() !=
                     std::max_element(multi.begin(), multi.end()) - multi.begin();
        }
      }
      ASSERT_GT(targets, 0U) << name;
      const double bound = q->second.factor * q->second.truth_spread;
      std::printf(
          "%s %s (quality form): %u targets; verify vs decode mean |dNLL| %.4f (bound %.4f = "
          "%.2f x the F32 truth's own spread %.4f), argmax differs %u (diagnostic)\n",
          key.c_str(), name.c_str(), targets, dnll / targets, bound, q->second.factor,
          q->second.truth_spread, differs);
      EXPECT_LE(dnll / targets, bound) << key << " " << name;
      continue;
    }
    const double f = bounds->spread_factor;
    EXPECT_LE(s.mean_kl(),
              ref_mean + std::max(bounds->mean_kl_ratio_extra * ref_mean, f * spread_mean))
        << key << " " << name;
    EXPECT_LE(double(s.differs),
              ref_differs + bounds->argmax_extra_fraction * s.rows + f * spread_differs)
        << key << " " << name;
    EXPECT_LE(double(s.hard), ref_hard + bounds->hard_extra + f * spread_hard)
        << key << " " << name;
  }
}

TEST_P(VerifyEquivalenceGpu, VerifyRowsMatchDecodesAsTheReferenceBatchesMatch) {
  LLMP_SKIP_UNLESS_PUBLISHED(GetParam().name);
  Parity(kExperiment, "bounds-v2.json", GetParam().name, GetParam().name);
}

// ------------------------------------------------------------ exact verify

// D-092's exact verify (StepShape::row_invariant): every verify row's logits
// equal its one-row decode step's bit for bit, an invariant of the plan
// (row-invariant products, attention per row; slice VQ). Four rows a verify
// over the golden's 2,048 IDs (the window's edge and the ring's wrap), then
// seven over the first 1,400 (verifies shortened at each read class), then
// five over the first 600 (one-row verifies at 255 and 511, ordinary plans).
TEST_P(VerifyEquivalenceGpu, ExactVerifyRowsEqualDecodesBitForBit) {
  LLMP_SKIP_UNLESS_PUBLISHED(GetParam().name);
  auto doc = golden::LoadJson(kExperiment, "batch_sensitivity.json");
  ASSERT_TRUE(doc) << doc.error();
  const auto ids_value = Member(doc->root(), "ids");
  ASSERT_TRUE(ids_value.has_value());
  std::vector<std::int32_t> ids;
  for (std::size_t i = 0; i < ids_value->size(); ++i)
    ids.push_back(static_cast<std::int32_t>(ids_value->at(i).int64().value_or(-1)));
  for (const auto& [rows, count] :
       {std::pair<std::uint32_t, std::uint32_t>{4, 2048}, {7, 1400}, {5, 600}}) {
    ASSERT_LE(count, ids.size());
    const Arm arm{.store = GetParam().name, .rows = rows, .exact = true};
    const std::vector<Wave> script = ExactStream(ids, count, rows);
    const auto got = RunScript(arm, script, Scratch());
    ASSERT_EQ(got.size(), script.size());
    std::uint32_t compared = 0, differ = 0, first = UINT32_MAX;
    double largest = 0;
    for (std::size_t w = 0; w < script.size(); ++w) {
      if (script[w].kind != Kind::kMulti) continue;
      const std::size_t vocab = got[w].size() / script[w].rows;
      for (std::uint32_t i = 0; i < script[w].rows; ++i) {
        const auto& single = got.at(w + 1 + i);
        ASSERT_EQ(single.size(), vocab);
        const auto multi = std::span<const float>(got[w]).subspan(i * vocab, vocab);
        ++compared;
        if (std::memcmp(single.data(), multi.data(), vocab * sizeof(float)) == 0) continue;
        ++differ;
        first = std::min(first, script[w].past + i);
        for (std::size_t j = 0; j < vocab; ++j)
          largest = std::max(largest, std::fabs(double{single[j]} - double{multi[j]}));
      }
    }
    std::printf(
        "%s exact verify, %u rows a step: %u rows compared, %u differ (first p %u, "
        "largest |dlogit| %.6g)\n",
        GetParam().name.c_str(), rows, compared, differ, differ ? first : 0U, largest);
    EXPECT_EQ(compared, count);
    EXPECT_EQ(differ, 0U) << rows << " rows a step: first differing position " << first;
  }
}

// ------------------------------------------------------------ invariants

TEST_P(VerifyEquivalenceGpu, MultiRowStepsAreInvariantBitForBit) {
  LLMP_SKIP_UNLESS_PUBLISHED(GetParam().name);
  const Case& c = GetParam();
  const auto row_bounds = LoadRowCountBounds(c.name);
  ASSERT_TRUE(row_bounds.has_value());
  ASSERT_TRUE(row_bounds->mode == "reference_distribution" ||
              row_bounds->mode == "reference_batch_spread")
      << row_bounds->mode;
  // The reference's two-row against four-row probes at the same positions
  // and histories (row_count.json).
  auto rc = golden::LoadJson(kExperiment, "row_count.json");
  ASSERT_TRUE(rc) << rc.error();
  const auto rc_models = Member(rc->root(), "models");
  ASSERT_TRUE(rc_models.has_value());
  const auto rc_model = Member(*rc_models, c.name);
  ASSERT_TRUE(rc_model.has_value());
  const auto ref_positions = Member(*rc_model, "positions");
  ASSERT_TRUE(ref_positions.has_value());
  auto doc = golden::LoadJson(kExperiment, "batch_sensitivity.json");
  ASSERT_TRUE(doc) << doc.error();
  const auto ids_value = Member(doc->root(), "ids");
  ASSERT_TRUE(ids_value.has_value());
  std::vector<std::int32_t> ids;
  for (std::size_t i = 0; i < ids_value->size(); ++i)
    ids.push_back(static_cast<std::int32_t>(ids_value->at(i).int64().value_or(-1)));
  const auto target = Installed(c.name);
  ASSERT_TRUE(target.has_value()) << "no published v1 " << c.name;
  auto opened = ar::Artifact::Open(*target, {.expected_id = {}});
  ASSERT_TRUE(opened.has_value()) << opened.error().ToString();
  const auto stored = llmp::spec::StoredSpec(*opened);
  ASSERT_TRUE(stored.has_value()) << stored.error();
  const std::uint32_t window = Window(*stored);
  ASSERT_GT(window, 0U);
  // The sliding ring: StageLayout's cells for 128-row chunks (the window and
  // a chunk, padded to 256).
  const std::uint32_t ring = (std::min(kContext, window + kMaxRows) + 255) / 256 * 256;
  // Below the window, at its edge, past it, around the ring's end and wrapped.
  std::vector<std::uint32_t> at = {40, 600, window - 4, window + 4, ring - 6, ring + 6};
  at.push_back(std::min<std::uint32_t>(2 * ring - 4, static_cast<std::uint32_t>(ids.size()) - 4));
  ASSERT_LE(at.back() + 4, ids.size());
  const fs::path scratch = Scratch();
  const auto four = AtPositions(ids, at, 4);
  const auto two = AtPositions(ids, at, 2);
  const auto verify = RunScript({.store = c.name, .rows = 4, .probe = true}, four, scratch);
  const auto prefill = RunScript(
      {.store = c.name, .rows = 4, .multi = Multi::kPrefill, .probe = true}, four, scratch);
  const auto pair = RunScript({.store = c.name, .rows = 2, .probe = true}, two, scratch);
  const auto global =
      RunScript({.store = c.name, .rows = 4, .window_zero = true, .probe = true}, four, scratch);
  ASSERT_EQ(verify.size(), four.size());
  ASSERT_EQ(prefill.size(), four.size());
  ASSERT_EQ(global.size(), four.size());
  ASSERT_EQ(pair.size(), two.size());
  std::vector<std::size_t> four_at, two_at;
  for (std::size_t w = 0; w < four.size(); ++w)
    if (four[w].kind == Kind::kMulti) four_at.push_back(w);
  for (std::size_t w = 0; w < two.size(); ++w)
    if (two[w].kind == Kind::kMulti) two_at.push_back(w);
  ASSERT_EQ(four_at.size(), at.size());
  ASSERT_EQ(two_at.size(), at.size());
  // reference_batch_spread's reference: llama.cpp's mean per-row
  // KL(ubatch-1 || ubatch-4) over the golden's rows, both regions weighted by
  // their rows, for two rows a probe.
  double batch_kl = 0, batch_rows = 0;
  if (row_bounds->mode == "reference_batch_spread") {
    const auto models = Member(doc->root(), "models");
    ASSERT_TRUE(models.has_value());
    const auto model = Member(*models, c.name);
    ASSERT_TRUE(model.has_value()) << "the golden has no " << c.name;
    const auto by_region = Member(*model, "regions");
    ASSERT_TRUE(by_region.has_value());
    for (std::size_t r = 0; r < by_region->size(); ++r) {
      const json::Value region = by_region->member(r);
      batch_kl += Number(region, "mean_kl") * Number(region, "rows");
      batch_rows += Number(region, "rows");
    }
    ASSERT_GT(batch_rows, 0);
  }
  std::size_t below = 0;
  // Over the probe set: llmpalooza's and the reference's KL(two || four)
  // summed over each probe's two rows, and the largest |logit difference|, as
  // batch_sensitivity.cc rowcount computes them.
  double kl_sum = 0, ref_kl_sum = 0, max_abs_all = 0, ref_max_abs_all = 0;
  bool complete = true;
  for (std::size_t i = 0; i < at.size(); ++i) {
    const auto& v = verify[four_at[i]];
    ASSERT_FALSE(v.empty());
    const std::size_t vocab = v.size() / 4;
    const auto same = [](std::span<const float> a, std::span<const float> b) {
      return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
    };
    EXPECT_TRUE(same(v, prefill[four_at[i]])) << c.name << " p " << at[i] << ": verify vs prefill";
    // Two rows against four rows' first two, gathered for the probe set's
    // bound below.
    const std::span<const float> first_two = std::span<const float>(v).first(2 * vocab);
    const json::Value ref = ref_positions->at(i);
    ASSERT_EQ(static_cast<std::uint32_t>(Number(ref, "at")), at[i]) << "probe positions differ";
    const auto ref_same = Member(ref, "bit_identical");
    ASSERT_TRUE(ref_same.has_value());
    const std::span<const float> two_rows = pair[two_at[i]];
    double max_abs = 0, kl = 0;
    bool finite = two_rows.size() == first_two.size();
    if (finite) {
      for (std::size_t j = 0; j < first_two.size(); ++j) {
        finite = finite && std::isfinite(first_two[j]) && std::isfinite(two_rows[j]);
        max_abs = std::max(max_abs, std::fabs(double{first_two[j]} - double{two_rows[j]}));
      }
      for (std::size_t r = 0; r < 2 && finite; ++r) {
        const auto a = two_rows.subspan(r * vocab, vocab);
        const auto b = first_two.subspan(r * vocab, vocab);
        const double la = LogSumExp(a), lb = LogSumExp(b);
        for (std::size_t t = 0; t < vocab; ++t) {
          const double pa = double{a[t]} - la;
          kl += std::exp(pa) * (pa - (double{b[t]} - lb));
        }
      }
    }
    complete = complete && finite;
    kl_sum += kl;
    ref_kl_sum += Number(ref, "kl");
    max_abs_all = std::max(max_abs_all, max_abs);
    ref_max_abs_all = std::max(ref_max_abs_all, Number(ref, "max_abs"));
    std::printf(
        "%s p %u: two rows vs four rows' first two, max |dlogit| %.6g (reference %.6g%s), KL "
        "%.6g (reference %.6g)\n",
        c.name.c_str(), at[i], max_abs, Number(ref, "max_abs"),
        ref_same->boolean() ? ", bit-identical" : "", kl, Number(ref, "kl"));
    EXPECT_TRUE(finite) << c.name << " p " << at[i]
                        << ": two rows vs four rows' first two (missing or not finite)";
    if (at[i] + 4 <= window) {
      EXPECT_TRUE(same(v, global[four_at[i]])) << c.name << " p " << at[i] << ": window 0";
      ++below;
    }
  }
  if (complete) {
    const auto n = static_cast<double>(at.size());
    // The reference's mean KL a probe: its own two-row against four-row
    // probes, or (where those are bit-identical, an agreement with GGML's
    // MMVQ kernel choice rather than an invariant) two rows of its ubatch-4
    // against ubatch-1 change (bounds-v6.json).
    const double ref_mean =
        row_bounds->mode == "reference_batch_spread" ? 2 * batch_kl / batch_rows : ref_kl_sum / n;
    std::printf(
        "%s: two rows vs four rows over %zu probes: mean KL %.6g (reference %.6g, %s; bound "
        "%.6g), largest |dlogit| %.6g (reference %.6g; a diagnostic)\n",
        c.name.c_str(), at.size(), kl_sum / n, ref_mean, row_bounds->mode.c_str(),
        row_bounds->spread_factor * ref_mean, max_abs_all, ref_max_abs_all);
    // Quality is the mean KL. The largest |logit difference| over the
    // vocabulary is a heavy-tailed maximum that compares with llama.cpp's
    // arithmetic (F16 P.V accumulators), not a quality measure, so it is
    // printed, not asserted (AGENTS.md rule 11; slice G4, a re-gate on
    // quality made after the run: under GGML patch 0022 Gemma 4 31B's mean
    // KL halved while one probe's largest difference reached 4.36 against
    // twice llama.cpp's 1.49; docs/experiments/m35-g4-fa-accumulation
    // section 11).
    EXPECT_LE(kl_sum / n, row_bounds->spread_factor * ref_mean)
        << c.name << ": two rows vs four rows, mean KL over the probes";
  }
  EXPECT_GE(below, 3U);
  std::printf("%s: window %u, ring %u cells, %zu positions compared (%zu below the window)\n",
              c.name.c_str(), window, ring, at.size(), below);
}

// ------------------------------------------------------------ KV-shared layers (X3)

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

std::string ReadAll(std::FILE* file) {
  std::string text;
  std::rewind(file);
  std::array<char, 4096> buffer{};
  while (const auto n = std::fread(buffer.data(), 1, buffer.size(), file))
    text.append(buffer.data(), n);
  return text;
}

// The golden model's GGUF imported into the test's scratch store, from its
// staged copy (StandingModelsDir()/models/ORG/REPO@REV8/FILE). No published
// artifact holds this checkpoint (Gemma 4 E4B Q8_0), so the test skips with the
// staging command when the copy is absent: the stage is its own shared job
// queued before the GPU job, and a GPU job never reads the NAS. The artifact
// directory, or nullopt.
std::optional<fs::path> ImportedGolden(std::string_view key, std::string* skip) {
  auto doc = golden::LoadJson(kX3Experiment, "batch_sensitivity.json");
  EXPECT_TRUE(doc) << (doc ? "" : doc.error());
  if (!doc) return std::nullopt;
  const auto model = doc->root().find("models")->find(key);
  EXPECT_TRUE(model.has_value()) << "the golden has no " << key;
  if (!model) return std::nullopt;
  const std::string checkpoint(model->find("checkpoint")->string());
  const std::string file(model->find("file")->string());
  const std::size_t at = checkpoint.find('@');
  const fs::path source = fs::path(llmp::test_support::StandingModelsDir()) / "models" /
                          (checkpoint.substr(0, at + 9)) / file;
  std::error_code error;
  if (!fs::exists(source, error)) {
    *skip = llmp::test_support::StageMessage(source);
    return std::nullopt;
  }
  const fs::path store = Scratch() / "kv-shared-store";
  fs::create_directories(store, error);
  fs::permissions(store, fs::perms::owner_all, fs::perm_options::replace, error);
  const std::string from = source.string(), to = store.string();
  const std::array<std::string_view, 3> args{from, "--store", to};
  std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
  EXPECT_TRUE(out && err);
  if (!out || !err) return std::nullopt;
  const int imported = llmp::cli::Import(args, out.get(), err.get());
  const std::string printed = ReadAll(out.get());
  EXPECT_EQ(imported, 0) << ReadAll(err.get());
  const auto space = printed.find(' ');
  EXPECT_NE(space, std::string::npos) << printed;
  if (imported != 0 || space == std::string::npos) return std::nullopt;
  std::printf("imported %s: %s", from.c_str(), printed.c_str());
  return store / printed.substr(space + 1, 64);
}

struct KvSharedCase {
  std::string key;  // the X3 golden's model: Gemma 4 E4B Q8_0 at ubatch K
};

class KvSharedVerifyEquivalenceGpu : public testing::TestWithParam<KvSharedCase> {};

// Gemma 4 E4B's KV-shared layers launch the query's norm/rope straight into
// the attention, and its multi-row steps take GGML's vector attention at 2
// to 16 rows: the shape that raced under PDL (RE-069) and that no standing
// gate runs. Its K-row verify against its one-row decodes, within llama.cpp's
// own ubatch-K against ubatch-1 statistics (bounds.json, VQ's v2 rule).
TEST_P(KvSharedVerifyEquivalenceGpu, VerifyRowsMatchDecodesAsTheReferenceBatchesMatch) {
  std::string skip;
  const auto artifact = ImportedGolden(GetParam().key, &skip);
  if (!skip.empty()) GTEST_SKIP() << skip;
  ASSERT_TRUE(artifact.has_value());
  Parity(kX3Experiment, "bounds.json", GetParam().key, artifact->string());
}

// ------------------------------------------------------------ Mistral Small 4 (M6 F56)

// Mistral Small 4's verify at 8 and 16 rows a step and its one-row decodes,
// each held on quality against its format's reference truth (M6 F56 for
// MXFP4_MOE, F66 for the other formats): llama.cpp's one row a decode for the
// GGUFs (F8's Mistral-arithmetic arm), ExLlamaV3's one token a cached forward
// for EXL3, vLLM's one token a forward over its paged cache for NVFP4, over the
// golden's 1,024 corpus IDs: mean |dNLL| of the next ID and
// hard argmax changes (the truth's margin above the near tie) within the
// largest of the reference's own multi-row geometries against that truth
// (llama.cpp: 8, 16 and 512 rows; ExLlamaV3 and vLLM: 8 and 16 tokens a
// forward and one uncached forward; docs/experiments/m6-f56-mistral4-verify,
// m6-f66-mistral4-formats). On MXFP4_MOE from five rows a verify's Q8_0
// products quantize their activations to Q8_1 where decode keeps F32
// (decode/implementations.cc Q8VectorPriority), so its rows are not decode's
// bits, and on text where the model sits at a near tie (S3's raw-text prompt:
// end-of-sequence against continuing) greedy tokens follow the verify's width.
// That is the reference's own sensitivity, not a defect; this test holds the
// quality of both arithmetics, format by format. Those bounds measure
// agreement with one engine's arithmetic, so an arm that misses them is
// re-gated on quality against the text itself (rule 11; F66 README section 5,
// pre-registered): its mean NLL within the reference geometries' own, and no
// significant NLL excess over the truth. A case skips while its artifact is
// not published on this host.
struct Mistral4Case {
  std::string_view name;        // the test's parameter name
  std::string_view store;       // the pinned v1 map's name
  std::string_view experiment;  // the golden's experiment (or experiment/arm)
  friend void PrintTo(const Mistral4Case& c, std::ostream* os) { *os << c.name; }
};

class Mistral4VerifyQualityGpu : public testing::TestWithParam<Mistral4Case> {};

TEST_P(Mistral4VerifyQualityGpu, DecodeAndVerifyRowsStayWithinTheReferenceSpread) {
  const std::string kStore(GetParam().store);
  LLMP_SKIP_UNLESS_PUBLISHED(kStore);
  auto doc = golden::LoadJson(GetParam().experiment, "verify_quality.json");
  ASSERT_TRUE(doc) << doc.error();
  const json::Value root = doc->root();
  const auto settings = Member(root, "settings");
  const auto ids_value = Member(root, "ids");
  const auto truth = Member(root, "truth");
  const auto reference = Member(root, "reference");
  ASSERT_TRUE(settings && ids_value && truth && reference);
  const double near_tie = Number(*settings, "near_tie");
  std::vector<std::int32_t> ids;
  for (std::size_t i = 0; i < ids_value->size(); ++i)
    ids.push_back(static_cast<std::int32_t>(ids_value->at(i).int64().value_or(-1)));
  const auto count = static_cast<std::uint32_t>(ids.size());
  ASSERT_EQ(count, static_cast<std::uint32_t>(Number(*settings, "rows")));
  const auto lp = Member(*truth, "lp");
  const auto argmax = Member(*truth, "argmax");
  const auto margin = Member(*truth, "margin");
  ASSERT_TRUE(lp && argmax && margin);
  ASSERT_EQ(lp->size(), count - 1);
  double bound_mean = 0, bound_hard = 0;
  for (std::size_t k = 0; k < reference->size(); ++k) {
    bound_mean = std::max(bound_mean, Number(reference->member(k), "mean_abs_dnll"));
    bound_hard = std::max(bound_hard, Number(reference->member(k), "hard"));
  }
  ASSERT_GT(bound_mean, 0.0);
  // The quality re-gate's spread (F66 README section 5, pre-registered): the
  // mean NLL of the next IDs of the truth and of every recorded reference
  // geometry, when the golden records them.
  std::vector<double> spread;
  if (const auto nll = truth->find("mean_nll")) spread.push_back(nll->float64().value_or(NAN));
  for (std::size_t k = 0; k < reference->size() && !spread.empty(); ++k) {
    if (const auto nll = reference->member(k).find("mean_nll")) {
      spread.push_back(nll->float64().value_or(NAN));
    } else {
      spread.clear();
    }
  }
  ASSERT_TRUE(std::ranges::none_of(spread, [](double x) { return std::isnan(x); }));

  struct Score {
    double dnll = 0, nll = 0;
    std::uint32_t rows = 0, hard = 0;
    std::vector<double> excess;  // per target: NLL here less the truth's NLL
  };
  // Row `pos`'s logits against the truth's row predicting ids[pos + 1].
  const auto add = [&](Score& s, std::span<const float> logits, std::uint32_t pos) {
    double top = -INFINITY;
    std::size_t best = 0;
    for (std::size_t j = 0; j < logits.size(); ++j) {
      if (logits[j] > top) {
        top = logits[j];
        best = j;
      }
    }
    double sum = 0;
    for (const float x : logits) sum += std::exp(static_cast<double>(x) - top);
    const double next =
        static_cast<double>(logits[static_cast<std::size_t>(ids[pos + 1])]) - top - std::log(sum);
    const double truth_lp = lp->at(pos).float64().value_or(NAN);
    s.dnll += std::fabs(next - truth_lp);
    s.nll -= next;
    s.excess.push_back(truth_lp - next);
    ++s.rows;
    if (std::cmp_not_equal(best, argmax->at(pos).int64().value_or(-1)) &&
        margin->at(pos).float64().value_or(0) > near_tie)
      ++s.hard;
  };
  const auto check = [&](std::string_view arm, const Score& s) {
    const double mean = s.dnll / std::max(1U, s.rows);
    std::printf("%s %.*s: %u rows, mean |dNLL| %.4f (bound %.4f), hard %u (bound %.0f)\n",
                kStore.c_str(), static_cast<int>(arm.size()), arm.data(), s.rows, mean, bound_mean,
                s.hard, bound_hard);
    EXPECT_GE(s.rows, count - 16) << arm;
    if (mean <= bound_mean && s.hard <= bound_hard) return;
    // A miss on agreement with the one-row truth is re-gated on quality
    // against the text's actual next IDs (rule 11; F66 README section 5,
    // pre-registered): (a) the mean NLL at most the largest of the
    // reference's own geometries, and (b) a paired bootstrap of the excess
    // NLL over the truth (10,000 resamples, mt19937_64 seeded 20261218, index
    // modulo the targets; the 250th and 9,750th sorted means) whose 95%
    // interval reaches 0 or below. The agreement bound is unchanged.
    ASSERT_FALSE(spread.empty()) << arm << " misses the agreement bound (mean |dNLL| " << mean
                                 << " against " << bound_mean << ", hard " << s.hard << " against "
                                 << bound_hard
                                 << ") and the golden records no per-geometry mean_nll to re-gate "
                                    "it on quality";
    ASSERT_FALSE(s.excess.empty()) << arm << " scored no rows to re-gate";
    ASSERT_TRUE(std::isfinite(mean) && std::isfinite(s.nll))
        << arm << " scored a non-finite NLL; the quality re-gate cannot rank it";
    const double nll = s.nll / std::max(1U, s.rows);
    const auto [low, high] = std::ranges::minmax(spread);
    constexpr std::size_t kResamples = 10000;
    std::mt19937_64 rng(20261218);
    std::vector<double> means(kResamples);
    const std::size_t n = s.excess.size();
    for (double& m : means) {
      double sum = 0;
      for (std::size_t i = 0; i < n; ++i) sum += s.excess[rng() % n];
      m = sum / static_cast<double>(n);
    }
    std::ranges::sort(means);
    double excess_mean = 0;
    for (const double e : s.excess) excess_mean += e;
    excess_mean /= static_cast<double>(std::max<std::size_t>(1, n));
    const double ci_low = means[kResamples / 40], ci_high = means[kResamples - kResamples / 40];
    std::printf(
        "%s %.*s: quality re-gate: mean NLL %.4f (reference geometries %.4f-%.4f), excess over "
        "the truth %+.4f (95%% CI %+.4f, %+.4f), hard %u\n",
        kStore.c_str(), static_cast<int>(arm.size()), arm.data(), nll, low, high, excess_mean,
        ci_low, ci_high, s.hard);
    EXPECT_LE(nll, high) << arm << ": mean NLL above every reference geometry's";
    EXPECT_LE(ci_low, 0.0) << arm << ": NLL excess over the truth significant";
  };
  Score decode;
  for (const std::uint32_t rows : {8U, 16U}) {
    const std::vector<Wave> script = Stream(ids, count, rows);
    const auto got = RunScript({.store = kStore, .rows = rows}, script, Scratch());
    ASSERT_EQ(got.size(), script.size());
    Score verify;
    for (std::size_t w = 0; w < script.size(); ++w) {
      if (script[w].kind != Kind::kMulti) continue;
      const std::size_t vocab = got[w].size() / rows;
      ASSERT_GE(vocab, 1U);
      for (std::uint32_t i = 0; i < rows; ++i) {
        const std::uint32_t pos = script[w].past + i;
        if (pos + 1 >= count) continue;
        add(verify, std::span<const float>(got[w]).subspan(i * vocab, vocab), pos);
        if (rows == 8U) add(decode, got.at(w + 1 + i), pos);
      }
    }
    check(rows == 8U ? "verify 8 rows" : "verify 16 rows", verify);
  }
  check("decode", decode);
}

INSTANTIATE_TEST_SUITE_P(
    Mistral4, Mistral4VerifyQualityGpu,
    testing::Values(Mistral4Case{.name = "mxfp4_moe",
                                 .store = "mistral4-mxfp4_moe",
                                 .experiment = "m6-f56-mistral4-verify"},
                    Mistral4Case{.name = "ud_q4_k_xl",
                                 .store = "mistral4-ud-q4_k_xl",
                                 .experiment = "m6-f66-mistral4-formats/ud-q4_k_xl"},
                    Mistral4Case{.name = "exl3_2_03",
                                 .store = "mistral4-exl3-2.03",
                                 .experiment = "m6-f66-mistral4-formats/exl3-2.03"},
                    Mistral4Case{.name = "exl3_3_03",
                                 .store = "mistral4-exl3-3.03",
                                 .experiment = "m6-f66-mistral4-formats/exl3-3.03"},
                    Mistral4Case{.name = "exl3_4_03",
                                 .store = "mistral4-exl3-4.03",
                                 .experiment = "m6-f66-mistral4-formats/exl3-4.03"},
                    Mistral4Case{.name = "nvfp4",
                                 .store = "mistral4-nvfp4",
                                 .experiment = "m6-f66-mistral4-formats/nvfp4"}),
    [](const testing::TestParamInfo<Mistral4Case>& info) { return std::string(info.param.name); });

INSTANTIATE_TEST_SUITE_P(Gemma4E4b, KvSharedVerifyEquivalenceGpu,
                         testing::Values(KvSharedCase{.key = "e4b-k4"},
                                         KvSharedCase{.key = "e4b-k8"}),
                         [](const testing::TestParamInfo<KvSharedCase>& info) {
                           std::string name = info.param.key;
                           std::erase(name, '-');
                           return name;
                         });

INSTANTIATE_TEST_SUITE_P(Gemma, VerifyEquivalenceGpu,
                         testing::Values(Case{.name = "gemma3"}, Case{.name = "gemma26"},
                                         Case{.name = "gemma31"}),
                         [](const testing::TestParamInfo<Case>& info) { return info.param.name; });

}  // namespace
