// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice I2: the engine's hidden-state export (planner::Segment::hidden,
// engine/prefill.h PromptWork::hidden) on the real Clef-Flash backbone
// (Qwen3.5-9B), through the one model runner, the component step source and
// the GGML lowering on the GB10 (label `models`).
//
// Two published v1 artifacts, each against its own independent reference
// (goldens through support/golden.h, generator tools/reference/
// qwen35_hidden_golden.py):
// - the BF16 safetensors checkpoint against transformers' last_hidden_state
//   (float32 truth; docs/experiments/m35-i2-hidden-export/golden);
// - the Q4_K_M GGUF against llama.cpp's per-token final-norm rows (its
//   graph's result_norm at every position; the GGUF is arch `clef`, whose
//   embeddings API returns the decision head's output instead)
//   (docs/experiments/m35-i2-hidden-export-gguf/golden).
// The bounds (docs/experiments/m35-i2-hidden-export/bounds-v3.json; v1 and
// v2 beside it) were written from the references' own variance before the
// runs they govern.
//
// One runner, four slots, 512-row chunks. Scenarios: each prompt alone
// (slot 0), then the four ragged prompts batched (slots 0-3), then a
// selecting prompt (spans, a state-only chunk). Every published row goes
// both to the host outputs and to a device port (runner-mapped runtime
// memory, read back by a job of its own). Checked: every stored golden row
// within the bounds; port rows equal host rows bit for bit; batched rows
// within the batched-vs-solo bound of the solo rows; selected rows equal
// to the same rows of the solo run within that bound; the hidden steps'
// host outputs exactly rows x width x 4 bytes; no live state retained
// after each request (the slot cleared and released: live-state occupancy
// back to its value before the request).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/bytes.h"
#include "base/json.h"
#include "base/sha256.h"
#include "components/step.h"
#include "engine/component_source.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/paged_weights.h"
#include "engine/prefill.h"
#include "engine/support.h"
#include "engine/wave_composer.h"
#include "kernels/compose/kernel_set.h"
#include "kernels/ggml/step_program.h"
#include "planner/step_shape.h"
#include "platform/host_probe.h"
#include "providers/device_runtime.h"
#include "runner_kernels.h"
#include "spec/mapping.h"
#include "spec/stored.h"
#include "support/golden.h"
#include "v1_frozen.h"

namespace {

namespace co = llmp::components;
namespace en = llmp::engine;
namespace ar = llmp::artifact;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace pr = llmp::providers;
namespace gd = llmp::test_support::golden;
namespace fs = std::filesystem;

constexpr std::uint32_t kContext = 2048;
constexpr std::uint32_t kChunk = 512;
constexpr std::uint32_t kSlots = 4;
constexpr std::string_view kExperiment = "m35-i2-hidden-export";

struct Doc {
  std::vector<std::int32_t> ids;
  std::vector<std::int32_t> rows;  // the stored golden rows
  std::vector<float> want;         // [rows, width]
};

// The reference: its documents and the key of its truth.
struct Golden {
  std::vector<Doc> docs;
  std::uint64_t width = 0;
};

std::expected<Golden, std::string> LoadGolden(std::string_view sub, std::string_view file,
                                              std::string_view truth) {
  auto g = gd::LoadSafetensors(sub, file);
  if (!g) return std::unexpected(g.error());
  Golden out;
  for (std::size_t d = 0;; ++d) {
    auto ids = g->find(std::format("ids.{}", d));
    if (!ids) break;
    auto rows = g->find(std::format("rows.{}", d));
    auto want = g->find(std::format("hidden.{}.{}", truth, d));
    if (!rows || !want) return std::unexpected("a golden document lacks its rows");
    Doc doc;
    auto i = (*ids)->AsDoubles();
    auto r = (*rows)->AsDoubles();
    auto w = (*want)->AsFloats();
    if (!i || !r || !w) return std::unexpected("a golden tensor does not decode");
    for (double v : *i) doc.ids.push_back(static_cast<std::int32_t>(v));
    for (double v : *r) doc.rows.push_back(static_cast<std::int32_t>(v));
    doc.want = std::move(*w);
    out.width = (*want)->shape.at(1);
    out.docs.push_back(std::move(doc));
  }
  if (out.docs.empty()) return std::unexpected("an empty golden");
  return out;
}

// bounds-v3.json (prereg-v3.json; v2's solo worst-row bound failed after
// K2 on the most ill-conditioned row, README "v3"; bounds.json is v1, whose
// per-row batched maximum failed, README "v1"): solo rows against the
// reference truth (every stored row, the mean and, where given, the p99;
// a row whose own reference spread was measured above the row bound has
// its own bound), batched rows against solo rows as a distribution over
// every row (mean and p99, as v2).
struct RowBound {
  std::int64_t doc = 0, row = 0;
  double max_rel = 0;
};
struct Bounds {
  double max_rel = 0, mean_rel = 0, p99_rel = 0;     // solo vs the reference truth (0: unchecked)
  std::vector<RowBound> rows;                        // per-row exceptions to max_rel
  double batched_mean_rel = 0, batched_p99_rel = 0;  // batched vs solo, every row
  double RowMax(std::size_t doc, std::size_t row) const {
    for (const RowBound& r : rows)
      if (std::cmp_equal(r.doc, doc) && std::cmp_equal(r.row, row)) return r.max_rel;
    return max_rel;
  }
};

std::expected<Bounds, std::string> LoadBounds(std::string_view key) {
  const auto path = gd::DefaultPaths().experiments / kExperiment / "bounds-v3.json";
  std::ifstream in(path);
  if (!in) return std::unexpected("no bounds file " + path.string());
  std::stringstream text;
  text << in.rdbuf();
  const std::string bytes = text.str();
  llmp::base::Sha256 hash;
  hash.Update(std::as_bytes(std::span(bytes)));
  std::printf("bounds %s sha256 %s\n", path.c_str(), llmp::base::ToHex(hash.Finish()).c_str());
  auto doc = llmp::base::json::Parse(bytes);
  if (!doc) return std::unexpected("bounds do not parse");
  const auto entry = doc->root().find(key);
  if (!entry) return std::unexpected(std::format("no bounds for {}", key));
  const auto num = [&](std::string_view name) -> double {
    const auto v = entry->find(name);
    return v ? v->float64().value_or(0) : 0;
  };
  Bounds out{.max_rel = num("max_rel"),
             .mean_rel = num("mean_rel"),
             .p99_rel = num("p99_rel"),
             .rows = {},
             .batched_mean_rel = num("batched_mean_rel"),
             .batched_p99_rel = num("batched_p99_rel")};
  if (const auto list = entry->find("rows"); list) {
    if (!list->is_array())
      return std::unexpected(std::format("row bounds for {} are not an array", key));
    for (std::size_t i = 0; i < list->size(); ++i) {
      const auto r = list->at(i);
      const auto at_doc = r.find("doc"), at_row = r.find("row"), max = r.find("max_rel");
      if (!at_doc || !at_row || !max || !at_doc->int64() || !at_row->int64() || !max->float64())
        return std::unexpected(std::format("a malformed row bound for {}", key));
      out.rows.push_back(
          {.doc = *at_doc->int64(), .row = *at_row->int64(), .max_rel = *max->float64()});
    }
  }
  if (!(out.max_rel > 0) || !(out.mean_rel > 0) || !(out.batched_mean_rel > 0) ||
      !(out.batched_p99_rel > 0))
    return std::unexpected(std::format("incomplete bounds for {}", key));
  return out;
}

// The q-quantile of `values` (rank round(q (n - 1)), as tools/reference/
// qwen35_hidden_variance.py computes the references').
double Quantile(std::vector<double> values, double q) {
  std::ranges::sort(values);
  const auto i = static_cast<std::size_t>(std::llround(q * static_cast<double>(values.size() - 1)));
  return values[std::min(i, values.size() - 1)];
}

double RelativeError(std::span<const float> got, std::span<const float> want) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = double{got[i]} - want[i];
    num += d * d;
    den += double{want[i]} * want[i];
  }
  return std::sqrt(num / den);
}

// ------------------------------------------------------------------ scenarios

struct Prompt {
  std::uint32_t slot = 0;
  std::uint32_t doc = 0;
  std::vector<en::RowSpan> select{};  // empty: every row
};
using Scenario = std::vector<Prompt>;  // run together

// The rows each prompt published, by prompt: host rows and port rows, in
// published order, each `width` floats.
struct Published {
  std::vector<std::vector<float>> host, port;
  std::vector<std::uint64_t> host_bytes;  // each hidden chunk's host output bytes
  std::vector<std::uint32_t> host_rows;   // and its rows
};

// The chunks the orchestrator runs for a scenario (its ChunkAt rules at
// state_only, 512 rows), composed as RunWave composes them: the shapes the
// runner measures at setup.
std::vector<pl::StepShape> ShapesOf(const en::WaveComposer& composer,
                                    const std::vector<Scenario>& scenarios,
                                    const std::vector<Doc>& docs) {
  std::vector<pl::StepShape> shapes;
  for (const Scenario& sc : scenarios) {
    std::vector<std::uint32_t> at(sc.size(), 0);
    for (;;) {
      std::vector<en::PendingWork> pending;
      for (std::size_t i = 0; i < sc.size(); ++i) {
        const auto n = static_cast<std::uint32_t>(docs[sc[i].doc].ids.size());
        if (at[i] >= n) continue;
        const std::uint32_t rows = std::min(kChunk, n - at[i]);
        bool head = true;
        if (!sc[i].select.empty()) {
          head = std::ranges::any_of(sc[i].select, [&](const en::RowSpan& s) {
            return s.first < at[i] + rows && s.first + s.rows > at[i];
          });
        }
        pending.push_back({.slot = sc[i].slot,
                           .phase = pl::Phase::kPrefill,
                           .past = at[i],
                           .rows = rows,
                           .outputs = head ? rows : 0U,
                           .want_head = head,
                           .hidden = head});
        at[i] += rows;
      }
      if (pending.empty()) break;
      auto composed = composer.Compose(pending);
      for (auto& step : composed.steps)
        if (std::ranges::find(shapes, step.shape) == shapes.end()) shapes.push_back(step.shape);
    }
  }
  return shapes;
}

// Released after the runner, once the node has fenced its work.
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

struct Result {
  std::vector<Published> scenarios;
  bool state_released = true;
  std::uint64_t retained_live_bytes = 0;
};

Result RunScenarios(const fs::path& root, const llmp::spec::ModelSpec& spec,
                    const llmp::spec::Mapping& mapping, const std::vector<Doc>& docs,
                    std::uint64_t width, const std::vector<Scenario>& scenarios,
                    const fs::path& scratch) {
  Result out;
  auto artifact = ar::Artifact::Open(root, {.expected_id = {}});
  EXPECT_TRUE(artifact.has_value());
  if (!artifact) return out;
  const auto source = llmp::spec::SourceOf(*artifact);
  EXPECT_TRUE(source.has_value()) << (source ? "" : source.error());
  if (!source) return out;
  auto layout = co::StageLayout(spec, 0, kContext, kChunk);
  EXPECT_TRUE(layout.has_value()) << layout.error();
  if (!layout) return out;
  auto caps = co::StageBatching(spec, 0);
  EXPECT_TRUE(caps.has_value()) << caps.error();
  if (!caps) return out;
  auto planning = en::WaveComposer::Make(*caps, {{.context = kContext, .read_align = 256}});
  EXPECT_TRUE(planning.has_value()) << planning.error();
  if (!planning) return out;
  const std::vector<pl::StepShape> shapes = ShapesOf(*planning, scenarios, docs);
  // Each weight's resource, by what the hidden steps bind.
  std::map<llmp::ir::WeightRef, std::uint32_t> resource;
  for (const auto& shape : shapes) {
    auto step = co::BuildStep(spec, 0, shape, {.tensors = source->tensors, .state = &*layout});
    EXPECT_TRUE(step.has_value()) << step.error();
    if (!step) return out;
    for (const co::StepWeight& w : step->weights) {
      const auto found = artifact->FindResource(w.parts.front().first);
      EXPECT_TRUE(found.has_value()) << w.parts.front().first;
      if (found) resource[w.ref] = *found;
    }
  }
  // One port region per scenario, each holding every row it publishes.
  std::uint64_t port_bytes = 0;
  std::vector<std::uint64_t> port_first;
  for (const Scenario& sc : scenarios) {
    port_first.push_back(port_bytes);
    for (const Prompt& p : sc) {
      en::PromptWork w{
          .tokens = docs[p.doc].ids, .all_outputs = true, .hidden = true, .select = p.select};
      port_bytes += en::PublishedRows(w) * width * sizeof(float);
    }
  }

  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::unique_ptr<en::ModelRunner> runner;
  auto kernel = std::make_unique<KernelSource>(node);
  std::uint64_t port_base = 0;
  std::vector<en::PagedModel*> entered;
  void* host = nullptr;
  std::vector<llmp::catalog::ExtentId> staging;
  const auto started = [&]() -> en::Status {
    if (auto x = node.Open(); !x) return x;
    static_cast<void>(kn::RegisterBuildKernels());
    entered.push_back(kernel.get());
    if (auto x = kernel->kernels.Create(); !x) return x;
    const auto available = llmp::platform::AvailableMemoryBytes();
    if (!available) return std::unexpected("native construction physical headroom is unknown");
    auto paid = en::ExecutionMetadataAllowance::Admit(node.catalog(), node.domain(), 128ULL << 20U,
                                                      *available, 6ULL << 30U);
    if (!paid) return std::unexpected(paid.error());
    if (auto funded = kernel->kernels->FundConstruction(
            [paid = *paid](std::uint64_t n) { return paid->Charge(n); },
            [paid = *paid](std::uint64_t n) { paid->Release(n); });
        !funded)
      return std::unexpected(funded.error());
    auto weights = std::make_unique<en::PagedWeights>();
    if (auto x = weights->Open(root); !x) return x;
    en::PagedWeights* paged = weights.get();
    auto component = en::ComponentStepSource::Create(
        {.spec = &spec,
         .stage = 0,
         .bindings = {.tensors = source->tensors, .state = &*layout},
         .bound_digest = spec.Digest(),
         .mapping = &mapping,
         .values = {},
         .policy = std::nullopt,
         .backend = kernel->kernels->Backend()});
    if (!component) return std::unexpected(component.error());
    en::RunnerConfig config;
    config.slots = {.model = "hidden",
                    .slots = kSlots,
                    .stages = {{.name = "target", .layout = *layout}},
                    .spec = spec.Digest(),
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    std::vector<en::GroupPlace> places(paged->artifact().groups().size(), en::GroupPlace::kDevice);
    config.weights.push_back(
        {.weights = std::move(weights), .places = std::move(places), .slabs = {}});
    config.setup_shapes = shapes;
    config.launch = [&](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return kernel->kernels->Launch(
          {.base = node.pool().base, .size = llmp::base::Bytes(node.pool().bytes)});
    };
    // The backend's kernel memory, then the consumer's port: the runner's
    // own runtime memory here (a composite maps its own; the runner only
    // checks the port's coverage).
    llmp::test_support::RunnerKernelConfig(config, kernel->kernels.backend(), "hidden export");
    const std::size_t backend_regions = config.kernel_memory.size();
    config.kernel_memory.push_back({.name = "hidden port", .bytes = port_bytes});
    auto bind = std::move(config.prepare);
    config.prepare = [&, backend_regions,
                      bind = std::move(bind)](std::span<const std::uint64_t> bases) -> en::Status {
      if (bases.size() != backend_regions + 1)
        return std::unexpected("kernel memory is not mapped");
      port_base = bases.back();
      return bind(bases.first(backend_regions));
    };
    config.weight_address = [&resource, paged](const llmp::ir::WeightRef& ref,
                                               llmp::format::PartRole) -> std::uint64_t {
      const auto at = resource.find(ref);
      return at == resource.end() ? 0 : paged->resource_address(at->second);
    };
    auto created = en::ModelRunner::Create(node, std::move(config), std::move(*component), 0, 0);
    if (!created) return std::unexpected(created.error());
    runner = std::move(*created);
    entered.insert(entered.begin(), runner.get());
    if (auto x = runner->Setup(); !x) return x;
    if (auto x =
            node.MapWorkspace(runner->activations_needed(),
                              std::max<std::uint64_t>(runner->pool_needed(), en::kPagedExtent));
        !x)
      return x;
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    node.SetHostFloor(runner->host_input_bytes() + runner->plan_floor_bytes() + (16ULL << 20U));
    if (auto x = node.Start(llmp::base::Bytes(fixed + paged->extents().size() * en::kPagedExtent +
                                              4 * node.StateCapacity() + (256ULL << 20U)));
        !x)
      return x;
    if (auto x = runner->Register(); !x) return x;
    if (auto x = runner->Bind(); !x) return x;
    node.Run();
    auto pinned = node.Pinned(
        (port_bytes + en::kPagedExtent - 1) / en::kPagedExtent * en::kPagedExtent, 0, staging);
    if (!pinned) return std::unexpected(pinned.error());
    host = *pinned;
    auto composer = en::WaveComposer::For(*caps, runner->slots());
    if (!composer) return std::unexpected(composer.error());
    en::PrefillOrchestrator orchestrator(
        *runner, *composer,
        {.chunk_rows = kChunk, .lookahead = 0, .capture_ahead = false, .prepare_ahead = false});
    const auto live = [&] {
      return node.catalog()
          .OccupancyOf(node.domain())
          .by_class[static_cast<std::size_t>(llmp::catalog::MemoryClass::kLiveState)]
          .value();
    };
    for (std::size_t s = 0; s < scenarios.size(); ++s) {
      const Scenario& sc = scenarios[s];
      std::vector<std::uint32_t> slots;
      for (const Prompt& p : sc) slots.push_back(p.slot);
      const std::uint64_t live_before = live();
      if (auto x = runner->slots().SelectSlots(slots); !x) return x;
      Published& pub = out.scenarios.emplace_back();
      pub.host.resize(sc.size());
      pub.port.resize(sc.size());
      // Each prompt's port region and rows published so far.
      std::vector<std::uint64_t> port_at(sc.size());
      std::uint64_t at_bytes = port_first[s];
      for (std::size_t i = 0; i < sc.size(); ++i) {
        port_at[i] = at_bytes;
        en::PromptWork w{.tokens = docs[sc[i].doc].ids,
                         .all_outputs = true,
                         .hidden = true,
                         .select = sc[i].select};
        at_bytes += en::PublishedRows(w) * width * sizeof(float);
      }
      auto ran =
          node.WithRequest(0, runner->slots().execution(), "hidden prompts", [&]() -> en::Status {
            std::vector<std::uint32_t> done(sc.size(), 0);
            std::vector<std::uint64_t> published(sc.size(), 0);
            for (;;) {
              std::vector<en::PromptWork> prompts;
              std::vector<std::size_t> of;
              std::vector<std::vector<en::RowSpan>> shifted(sc.size());
              for (std::size_t i = 0; i < sc.size(); ++i) {
                const auto& ids = docs[sc[i].doc].ids;
                if (done[i] >= ids.size()) continue;
                // Selected spans in rows of the remaining tokens.
                for (const en::RowSpan& span : sc[i].select) {
                  const std::uint32_t end = span.first + span.rows;
                  if (end <= done[i]) continue;
                  const std::uint32_t first = std::max(span.first, done[i]);
                  shifted[i].push_back({.first = first - done[i], .rows = end - first});
                }
                prompts.push_back({.slot = sc[i].slot,
                                   .tokens = std::span(ids).subspan(done[i]),
                                   .past = done[i],
                                   .want_head = true,
                                   .all_outputs = true,
                                   .hidden = true,
                                   .select = shifted[i],
                                   .port = {.address = port_base + port_at[i],
                                            .bytes = port_bytes - port_at[i],
                                            .owner = 0},
                                   .port_row = published[i]});
                of.push_back(i);
              }
              if (prompts.empty()) break;
              auto report = orchestrator.Step(prompts);
              if (report.refusal) return std::unexpected(report.refusal->what);
              for (std::size_t j = 0; j < prompts.size(); ++j) {
                const auto& o = report.outcomes()[j];
                if (o.refusal) return std::unexpected(o.refusal->what);
                const std::size_t i = of[j];
                if (o.published != 0) {
                  // The chunk's host rows: every output row (selected chunks
                  // run every row); keep the published ones.
                  const auto& bytes = o.outputs;
                  pub.host_bytes.push_back(bytes.size());
                  pub.host_rows.push_back(o.rows);
                  const auto* f = reinterpret_cast<const float*>(bytes.data());
                  for (std::uint32_t r = 0; r < o.rows; ++r) {
                    const std::uint32_t row = done[i] + r;
                    const bool keep = sc[i].select.empty() ||
                                      std::ranges::any_of(sc[i].select, [&](const en::RowSpan& sp) {
                                        return row >= sp.first && row < sp.first + sp.rows;
                                      });
                    if (keep)
                      pub.host[i].insert(pub.host[i].end(), f + r * width, f + (r + 1) * width);
                  }
                }
                published[i] += o.published;
                done[i] += o.rows;
              }
            }
            // Read the ports back (a job of its own on the runner's stream).
            return node.Job(
                runner->slots().execution(),
                [&](pr::NativeStream native) {
                  return pr::CopyAsync(native, host, en::support::Pointer(port_base), port_bytes,
                                       pr::CopyKind::kDeviceToHost)
                                 .ok()
                             ? llmp::scheduler::JobResult::kQueued
                             : llmp::scheduler::JobResult::kUnknown;
                },
                "read the hidden ports", 0);
          });
      if (!ran) return ran;
      for (std::size_t i = 0; i < sc.size(); ++i) {
        const auto* f =
            reinterpret_cast<const float*>(static_cast<const std::byte*>(host) + port_at[i]);
        pub.port[i].assign(f, f + pub.host[i].size());
      }
      // No state retained: every slot discarded, the live state back.
      for (const Prompt& p : sc)
        if (auto x = runner->slots().ClearIdle(p.slot); !x) return x;
      if (auto x = runner->slots().SelectSlots({}); !x) return x;
      if (live() > live_before) {
        out.state_released = false;
        out.retained_live_bytes = std::max(out.retained_live_bytes, live() - live_before);
      }
    }
    return {};
  }();
  EXPECT_TRUE(started) << (started ? "" : started.error());
  if (host != nullptr) EXPECT_TRUE(node.FreePinned(host));
  const auto retired = node.TearDown(entered);
  EXPECT_TRUE(retired) << (retired ? "" : retired.error());
  if (!retired) {
    std::ignore = runner.release();
    std::ignore = kernel.release();
  }
  runner.reset();
  kernel.reset();
  return out;
}

struct Case {
  std::string name;
  std::string artifact;  // the published v1 ID (llmp import, docs/experiments/m35-i2-hidden-export)
  std::string golden_dir, golden_file, truth, bounds;
};

class HiddenExportGpu : public testing::TestWithParam<Case> {};

TEST_P(HiddenExportGpu, MatchesTheReferenceBatchedAndSoloWithoutRetainedState) {
  const Case& c = GetParam();
  LLMP_SKIP_UNLESS_PUBLISHED(c.artifact);
  const auto bounds = LoadBounds(c.bounds);
  ASSERT_TRUE(bounds.has_value()) << bounds.error();
  const auto golden = LoadGolden(c.golden_dir, c.golden_file, c.truth);
  ASSERT_TRUE(golden.has_value()) << golden.error();
  const fs::path root = fs::path(llmp::test_support::V1Store()) / c.artifact;
  ASSERT_TRUE(fs::exists(root)) << "no published artifact " << root;
  auto artifact = ar::Artifact::Open(root, {.expected_id = {}});
  ASSERT_TRUE(artifact.has_value()) << artifact.error().ToString();
  const auto* mapping = llmp::spec::FindMapping(artifact->model().architecture);
  ASSERT_NE(mapping, nullptr);
  const auto spec = llmp::spec::StoredSpec(*artifact);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  ASSERT_EQ(golden->docs.size(), 4U);
  const std::uint64_t width = golden->width;
  // The four prompts, then companions of the first three's lengths and
  // other content (each token id mapped to another below 248,000: the
  // checkpoint's ordinary ids), for the contamination gate.
  std::vector<Doc> docs = golden->docs;
  for (std::size_t d = 0; d < 3; ++d) {
    Doc other;
    for (const std::int32_t id : golden->docs[d].ids)
      other.ids.push_back(static_cast<std::int32_t>((std::int64_t{id} * 31 + 7) % 248000));
    docs.push_back(std::move(other));
  }
  const char* scratch_env = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path scratch =
      fs::path(scratch_env != nullptr ? scratch_env : testing::TempDir()) / "hidden";
  fs::create_directories(scratch);
  const auto last = static_cast<std::uint32_t>(docs[3].ids.size());
  std::vector<Scenario> scenarios;
  for (std::uint32_t d = 0; d < 4; ++d) scenarios.push_back({{.slot = 0, .doc = d}});
  scenarios.push_back(
      {{.slot = 0, .doc = 0}, {.slot = 1, .doc = 1}, {.slot = 2, .doc = 2}, {.slot = 3, .doc = 3}});
  // The contamination gate: doc 3 beside other-content companions of the
  // same lengths, and the same four prompts handed over in another order
  // (doc 3 first, the same slots): each request's rows must be bit-equal to
  // the batch above. Then the prompts on other slots (doc 3 in slot 0: its
  // segment first in every joined step, its rows at other GEMM row
  // offsets), another batched geometry: within the v2 batched bounds.
  const std::size_t kCompanions = scenarios.size(), kPermuted = kCompanions + 1,
                    kReslotted = kCompanions + 2;
  scenarios.push_back(
      {{.slot = 0, .doc = 4}, {.slot = 1, .doc = 5}, {.slot = 2, .doc = 6}, {.slot = 3, .doc = 3}});
  scenarios.push_back(
      {{.slot = 3, .doc = 3}, {.slot = 0, .doc = 0}, {.slot = 1, .doc = 1}, {.slot = 2, .doc = 2}});
  scenarios.push_back(
      {{.slot = 0, .doc = 3}, {.slot = 1, .doc = 0}, {.slot = 2, .doc = 1}, {.slot = 3, .doc = 2}});
  // Spans across a chunk boundary, then one in the last chunk only (the
  // first two chunks state-only).
  scenarios.push_back({{.slot = 1,
                        .doc = 3,
                        .select = {{.first = 3, .rows = 7},
                                   {.first = 500, .rows = 200},
                                   {.first = last - 10, .rows = 10}}}});
  scenarios.push_back({{.slot = 2, .doc = 3, .select = {{.first = last - 10, .rows = 10}}}});
  const Result result = RunScenarios(root, *spec, *mapping, docs, width, scenarios, scratch);
  ASSERT_EQ(result.scenarios.size(), scenarios.size());
  EXPECT_TRUE(result.state_released) << result.retained_live_bytes << " live bytes retained";

  // Solo against the reference.
  double worst = 0, sum = 0;
  std::size_t count = 0;
  std::vector<double> solo_rel;
  std::size_t row_exceptions_used = 0;
  for (std::size_t d = 0; d < 4; ++d) {
    const Published& solo = result.scenarios[d];
    ASSERT_EQ(solo.host[0].size(), docs[d].ids.size() * width);
    // Host outputs are exactly the chunk's rows of the final norm's width.
    for (std::size_t k = 0; k < solo.host_bytes.size(); ++k)
      EXPECT_EQ(solo.host_bytes[k], std::uint64_t{solo.host_rows[k]} * width * sizeof(float));
    EXPECT_EQ(
        std::memcmp(solo.host[0].data(), solo.port[0].data(), solo.host[0].size() * sizeof(float)),
        0)
        << "doc " << d << ": the port rows differ from the host rows";
    for (std::size_t k = 0; k < docs[d].rows.size(); ++k) {
      const auto row = static_cast<std::size_t>(docs[d].rows[k]);
      const double e = RelativeError(std::span(solo.host[0]).subspan(row * width, width),
                                     std::span(docs[d].want).subspan(k * width, width));
      EXPECT_LE(e, bounds->RowMax(d, row)) << "doc " << d << " row " << row;
      solo_rel.push_back(e);
      row_exceptions_used += bounds->RowMax(d, row) != bounds->max_rel ? 1U : 0U;
      if (e > bounds->max_rel)
        std::printf("%s solo doc %zu row %zu rel %.6g\n", c.name.c_str(), d, row, e);
      worst = std::max(worst, e);
      sum += e;
      ++count;
    }
  }
  const double mean = sum / static_cast<double>(count);
  EXPECT_LE(mean, bounds->mean_rel);
  const double solo_p99 = Quantile(solo_rel, 0.99);
  // Every per-row exception names a stored row (a typo would leave it unused).
  EXPECT_EQ(row_exceptions_used, bounds->rows.size());
  if (bounds->p99_rel > 0) EXPECT_LE(solo_p99, bounds->p99_rel);
  // Batched against solo: a distribution over every row (bounds-v2).
  const Published& batched = result.scenarios[4];
  std::vector<double> batched_rel;
  double batched_worst = 0, batched_ref_worst = 0;
  std::size_t batched_equal = 0;
  for (std::size_t d = 0; d < 4; ++d) {
    const auto& got = batched.host[d];
    const auto& solo = result.scenarios[d].host[0];
    ASSERT_EQ(got.size(), solo.size());
    EXPECT_EQ(std::memcmp(got.data(), batched.port[d].data(), got.size() * sizeof(float)), 0);
    for (std::size_t r = 0; r < docs[d].ids.size(); ++r) {
      const double e = RelativeError(std::span(got).subspan(r * width, width),
                                     std::span(solo).subspan(r * width, width));
      batched_worst = std::max(batched_worst, e);
      batched_rel.push_back(e);
      batched_equal += e == 0 ? 1U : 0U;
    }
    // For information: the batched rows against the reference truth.
    for (std::size_t k = 0; k < docs[d].rows.size(); ++k) {
      const auto row = static_cast<std::size_t>(docs[d].rows[k]);
      batched_ref_worst = std::max(
          batched_ref_worst, RelativeError(std::span(got).subspan(row * width, width),
                                           std::span(docs[d].want).subspan(k * width, width)));
    }
  }
  double batched_sum = 0;
  for (const double e : batched_rel) batched_sum += e;
  const double batched_mean = batched_sum / static_cast<double>(batched_rel.size());
  const double batched_p99 = Quantile(batched_rel, 0.99);
  EXPECT_LE(batched_mean, bounds->batched_mean_rel);
  EXPECT_LE(batched_p99, bounds->batched_p99_rel);
  std::printf(
      "%s batched: %zu rows, %zu bit-equal to solo, mean rel %.6g (bound %.6g), p99 %.6g "
      "(bound %.6g), max %.6g; against the reference worst %.6g\n",
      c.name.c_str(), batched_rel.size(), batched_equal, batched_mean, bounds->batched_mean_rel,
      batched_p99, bounds->batched_p99_rel, batched_worst, batched_ref_worst);
  // The contamination gate, exact: a request's rows do not depend on its
  // companions' content or on the segment order at a fixed geometry.
  const auto same = [&](const Published& a, std::size_t ia, std::size_t ib, const char* what) {
    ASSERT_EQ(a.host[ia].size(), batched.host[ib].size()) << what;
    EXPECT_EQ(
        std::memcmp(a.host[ia].data(), batched.host[ib].data(), a.host[ia].size() * sizeof(float)),
        0)
        << what;
  };
  same(result.scenarios[kCompanions], 3, 3, "doc 3 beside other companions");
  for (std::size_t i = 0; i < 4; ++i)
    same(result.scenarios[kPermuted], i, (i + 3) % 4, "a prompt handed over in another order");
  // On other slots: every row against solo, within the v2 batched bounds.
  std::vector<double> reslotted_rel;
  std::size_t reslotted_equal = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    const std::size_t d = (i + 3) % 4;
    const auto& got = result.scenarios[kReslotted].host[i];
    const auto& solo = result.scenarios[d].host[0];
    ASSERT_EQ(got.size(), solo.size());
    for (std::size_t r = 0; r < docs[d].ids.size(); ++r)
      reslotted_rel.push_back(RelativeError(std::span(got).subspan(r * width, width),
                                            std::span(solo).subspan(r * width, width)));
    reslotted_equal +=
        std::memcmp(got.data(), result.scenarios[4].host[d].data(), got.size() * sizeof(float)) == 0
            ? 1U
            : 0U;
  }
  double reslotted_sum = 0;
  for (const double e : reslotted_rel) reslotted_sum += e;
  const double reslotted_mean = reslotted_sum / static_cast<double>(reslotted_rel.size());
  const double reslotted_p99 = Quantile(reslotted_rel, 0.99);
  EXPECT_LE(reslotted_mean, bounds->batched_mean_rel);
  EXPECT_LE(reslotted_p99, bounds->batched_p99_rel);
  std::printf(
      "%s on other slots: mean rel %.6g p99 %.6g vs solo; %zu of 4 prompts bit-equal to "
      "the first batch\n",
      c.name.c_str(), reslotted_mean, reslotted_p99, reslotted_equal);
  // Selected rows against the same rows alone.
  double selected_worst = 0;
  for (std::size_t s = kReslotted + 1; s < scenarios.size(); ++s) {
    const Prompt& p = scenarios[s][0];
    const Published& sel = result.scenarios[s];
    const auto& solo = result.scenarios[p.doc].host[0];
    std::size_t k = 0;
    for (const en::RowSpan& span : p.select)
      for (std::uint32_t r = span.first; r < span.first + span.rows; ++r, ++k) {
        ASSERT_LE((k + 1) * width, sel.port[0].size());
        const double e = RelativeError(std::span(sel.port[0]).subspan(k * width, width),
                                       std::span(solo).subspan(r * width, width));
        selected_worst = std::max(selected_worst, e);
        // Exact: the same chunk geometry as solo (a state-only chunk
        // skips only the head).
        EXPECT_EQ(e, 0.0) << "selected row " << r;
      }
    EXPECT_EQ(k * width, sel.port[0].size());
    EXPECT_EQ(
        std::memcmp(sel.host[0].data(), sel.port[0].data(), sel.host[0].size() * sizeof(float)), 0);
  }
  std::printf(
      "%s: %zu reference rows, worst rel %.6g mean %.6g p99 %.6g (bounds %.6g with %zu row "
      "exceptions, %.6g, %.6g); selected worst %.6g (exact)\n",
      c.name.c_str(), count, worst, mean, solo_p99, bounds->max_rel, bounds->rows.size(),
      bounds->mean_rel, bounds->p99_rel, selected_worst);
}

INSTANTIATE_TEST_SUITE_P(
    ClefFlash, HiddenExportGpu,
    testing::Values(
        Case{.name = "bf16",
             .artifact = "538d5b315a533491d11f07f177135f7be3ea6eff3833cb5271dd054aa0877587",
             .golden_dir = "m35-i2-hidden-export",
             .golden_file = "qwen35_hidden_hf.safetensors",
             .truth = "fp32",
             .bounds = "hf"},
        Case{.name = "q4_k_m",
             .artifact = "7b636085a5d949ffa4a14a8db422613f4bd0c545c96200db8899ff9908f5c889",
             .golden_dir = "m35-i2-hidden-export-gguf",
             .golden_file = "qwen35_hidden_gguf.safetensors",
             .truth = "fa_on",
             .bounds = "gguf"}),
    [](const testing::TestParamInfo<Case>& info) { return info.param.name; });

}  // namespace
