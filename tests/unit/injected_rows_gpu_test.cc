// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice I3: injected rows into the LLM prefill graph (planner::Segment::
// embeds, ::spans; engine/prefill.h PromptWork::injected, ::spans) on the
// real Gemma 3 4B QAT, through the one model runner, the component step
// source and the GGML lowering on the GB10 (label `models`).
//
// The reference is llama.cpp's mtmd on the same GGUF and its mmproj with the
// committed image (docs/experiments/m35-i3-embedding-injection; generator
// tools/reference/gemma3_mtmd_golden.py, read through support/golden.h): the
// golden holds the prompt's IDs (the image rows its placeholder's), the
// encoder's 256 rows llama.cpp injected, and its teacher-forced scores. The
// bounds-d3a.json mechanically applies I3's 2x reference-spread rule to
// llama.cpp v0.9.0 under prereg-d3a-mtmd.json; historical bounds.json and
// bounds-v2.json retain the v0.6.0 record. The test prints the bounds SHA-256.
//
// Scenarios, each on a fresh slot of one runner: the image prompt in one
// chunk; in two (the image's rows the first chunk's last, the text after it
// the second's); joined in one step with a token prompt of the same rows;
// two controls (no injection: the placeholder's token rows; causal image
// rows); and the refusal of a chunk narrower than the image's span.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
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
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace gd = llmp::test_support::golden;
namespace fs = std::filesystem;

constexpr std::uint32_t kContext = 2048;
constexpr std::uint32_t kChunk = 512;
constexpr std::uint32_t kSlots = 2;
constexpr std::string_view kExperiment = "m35-i3-embedding-injection";

// ------------------------------------------------------------------ the golden

struct Golden {
  std::vector<std::int32_t> ids;
  std::uint32_t image_first = 0, image_rows = 0;
  std::uint64_t width = 0;
  std::vector<float> embd;  // [image_rows, width]
  struct Row {
    std::uint32_t position = 0;
    std::int32_t target = 0;
    double target_logprob = 0;
    std::vector<std::int32_t> top_ids;
    std::vector<double> top_logprob;
  };
  std::vector<Row> rows;  // the scored positions after the image
};

std::expected<Golden, std::string> LoadGolden() {
  auto g = gd::LoadSafetensors(kExperiment, "gemma3_mtmd.safetensors");
  if (!g) return std::unexpected(g.error());
  const auto get = [&](std::string_view name) -> std::expected<std::vector<double>, std::string> {
    auto t = g->find(name);
    if (!t) return std::unexpected(t.error());
    return (*t)->AsDoubles();
  };
  Golden out;
  auto ids = get("ids");
  auto image = get("image");
  auto positions = get("positions");
  auto target = get("target");
  auto target_logprob = get("target_logprob");
  auto top_ids = get("top_ids");
  auto top_logprob = get("top_logprob");
  auto embd = g->find("embd");
  if (!ids || !image || !positions || !target || !target_logprob || !top_ids || !top_logprob ||
      !embd)
    return std::unexpected("the golden lacks a tensor");
  for (const double v : *ids) out.ids.push_back(static_cast<std::int32_t>(v));
  out.image_first = static_cast<std::uint32_t>((*image)[0]);
  out.image_rows = static_cast<std::uint32_t>((*image)[1]);
  auto values = (*embd)->AsFloats();
  if (!values || (*embd)->shape.size() != 2 || (*embd)->shape[0] != out.image_rows)
    return std::unexpected("the golden's encoder rows are not [image rows, width]");
  out.width = (*embd)->shape[1];
  out.embd = std::move(*values);
  const std::size_t k = top_ids->size() / positions->size();
  const std::uint32_t image_end = out.image_first + out.image_rows;
  for (std::size_t i = 0; i < positions->size(); ++i) {
    Golden::Row row{.position = static_cast<std::uint32_t>((*positions)[i]),
                    .target = static_cast<std::int32_t>((*target)[i]),
                    .target_logprob = (*target_logprob)[i],
                    .top_ids = {},
                    .top_logprob = {}};
    if (row.position <= image_end) continue;  // the text before the image
    for (std::size_t j = 0; j < k; ++j) {
      row.top_ids.push_back(static_cast<std::int32_t>((*top_ids)[(i * k) + j]));
      row.top_logprob.push_back((*top_logprob)[(i * k) + j]);
    }
    out.rows.push_back(std::move(row));
  }
  return out;
}

struct Bounds {
  double mean_nll = 0, p99_nll = 0, mean_topk = 0, p99_topk = 0, near_tie = 0;
  std::uint32_t max_hard = 0;
};

std::expected<Bounds, std::string> LoadBounds(std::string_view key) {
  const auto path = gd::DefaultPaths().experiments / kExperiment / "bounds-d3a.json";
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
  const auto tie = doc->root().find("near_tie");
  if (!entry || !tie) return std::unexpected(std::format("no bounds for {}", key));
  const auto num = [&](std::string_view name) -> double {
    const auto v = entry->find(name);
    return v ? v->float64().value_or(0) : 0;
  };
  return Bounds{.mean_nll = num("mean_abs_nll_diff"),
                .p99_nll = num("p99_abs_nll_diff"),
                .mean_topk = num("mean_topk_diff"),
                .p99_topk = num("p99_topk_diff"),
                .near_tie = tie->float64().value_or(0),
                .max_hard = static_cast<std::uint32_t>(num("max_hard_mismatches"))};
}

std::expected<double, std::string> LoadControl(std::string_view key) {
  const auto path = gd::DefaultPaths().experiments / kExperiment / "bounds-d3a.json";
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  auto doc = llmp::base::json::Parse(text.str());
  if (!doc) return std::unexpected("bounds do not parse");
  const auto controls = doc->root().find("controls");
  if (!controls) return std::unexpected("no control bounds");
  const auto v = controls->find(key);
  if (!v || !v->float64()) return std::unexpected(std::format("no control bound {}", key));
  return *v->float64();
}

double Quantile(std::vector<double> values, double q) {
  std::ranges::sort(values);
  const auto i = static_cast<std::size_t>(std::llround(q * static_cast<double>(values.size() - 1)));
  return values[std::min(i, values.size() - 1)];
}

// One scored row's native log-softmax (float64 over the whole vocabulary).
struct Scores {
  std::vector<double> logprob;
  std::int32_t argmax = 0;
  double at(std::int32_t token) const { return logprob.at(static_cast<std::size_t>(token)); }
};
Scores LogSoftmax(std::span<const float> logits) {
  Scores s;
  double top = -INFINITY;
  for (std::size_t v = 0; v < logits.size(); ++v) {
    if (logits[v] > top) {
      top = logits[v];
      s.argmax = static_cast<std::int32_t>(v);
    }
  }
  double total = 0;
  for (const float l : logits) total += std::exp(double{l} - top);
  const double shift = top + std::log(total);
  s.logprob.resize(logits.size());
  for (std::size_t v = 0; v < logits.size(); ++v) s.logprob[v] = double{logits[v]} - shift;
  return s;
}

struct Comparison {
  double mean_nll = 0, p99_nll = 0, max_nll = 0, mean_topk = 0, p99_topk = 0;
  std::uint32_t hard = 0, ties = 0, agree = 0, rows = 0;
};

// `rows[r]` scores position first + r + 1 (row first + r's logits, by
// vocabulary); against the golden's rows (`truth`), or with `against` a
// native run's scores at the same positions.
Comparison Compare(const Golden& g, const std::vector<std::vector<float>>& rows,
                   std::uint32_t first, double near_tie,
                   const std::vector<std::vector<float>>* against = nullptr) {
  Comparison c;
  std::vector<double> nll, topk;
  for (const Golden::Row& want : g.rows) {
    const std::uint32_t r = want.position - 1 - first;
    if (r >= rows.size()) {
      ADD_FAILURE() << "no native row scores position " << want.position;
      continue;
    }
    const Scores got = LogSoftmax(rows[r]);
    std::vector<std::int32_t> ref_ids = want.top_ids;
    std::vector<double> ref_lp = want.top_logprob;
    double ref_target = want.target_logprob;
    if (against != nullptr) {
      // The other native run's own top 32 and target.
      const Scores ref = LogSoftmax((*against)[r]);
      std::vector<std::int32_t> order(ref.logprob.size());
      for (std::size_t v = 0; v < order.size(); ++v) order[v] = static_cast<std::int32_t>(v);
      std::partial_sort(order.begin(), order.begin() + 32, order.end(),
                        [&](std::int32_t a, std::int32_t b) {
                          return ref.at(a) > ref.at(b) || (ref.at(a) == ref.at(b) && a < b);
                        });
      ref_ids.assign(order.begin(), order.begin() + 32);
      ref_lp.clear();
      for (const auto id : ref_ids) ref_lp.push_back(ref.at(id));
      ref_target = ref.at(want.target);
    }
    nll.push_back(std::abs(got.at(want.target) - ref_target));
    double worst = 0;
    for (std::size_t j = 0; j < ref_ids.size(); ++j)
      worst = std::max(worst, std::abs(got.at(ref_ids[j]) - ref_lp[j]));
    topk.push_back(worst);
    const std::int32_t ref_arg = ref_ids.front();
    if (got.argmax == ref_arg) {
      ++c.agree;
    } else {
      const auto at = std::ranges::find(ref_ids, got.argmax);
      const bool tie =
          at != ref_ids.end() &&
          ref_lp.front() - ref_lp[static_cast<std::size_t>(at - ref_ids.begin())] <= near_tie &&
          got.at(got.argmax) - got.at(ref_arg) <= near_tie;
      (tie ? c.ties : c.hard) += 1;
    }
  }
  c.rows = static_cast<std::uint32_t>(nll.size());
  if (nll.empty()) return c;
  for (const double v : nll) c.mean_nll += v / static_cast<double>(nll.size());
  for (const double v : topk) c.mean_topk += v / static_cast<double>(topk.size());
  c.p99_nll = Quantile(nll, 0.99);
  c.max_nll = *std::ranges::max_element(nll);
  c.p99_topk = Quantile(topk, 0.99);
  return c;
}

void Report(const char* what, const Comparison& c) {
  std::printf(
      "%s: %u rows, greedy agree %u, near ties %u, hard %u; |nll| mean %.6g p99 %.6g max %.6g; "
      "top-32 |logprob| mean %.6g p99 %.6g\n",
      what, c.rows, c.agree, c.ties, c.hard, c.mean_nll, c.p99_nll, c.max_nll, c.mean_topk,
      c.p99_topk);
}

void ExpectWithin(const char* what, const Comparison& c, const Bounds& b) {
  Report(what, c);
  EXPECT_LE(c.mean_nll, b.mean_nll) << what;
  EXPECT_LE(c.p99_nll, b.p99_nll) << what;
  EXPECT_LE(c.mean_topk, b.mean_topk) << what;
  EXPECT_LE(c.p99_topk, b.p99_topk) << what;
  EXPECT_LE(c.hard, b.max_hard) << what;
}

// ------------------------------------------------------------------ scenarios

struct Prompt {
  std::uint32_t slot = 0;
  std::vector<std::int32_t> ids;
  bool inject = true;       // the encoder's rows at the image's rows
  bool spans = true;        // the image's rows bidirectional
  std::uint32_t split = 0;  // a chunk boundary (0: none)
  bool port = false;        // the encoder's rows from a device port, not host memory
};
struct Scenario {
  std::vector<Prompt> prompts;
  std::uint32_t chunk = kChunk;
};
// What each prompt's last chunk returned: its last `tail` rows' logits.
struct Ran {
  std::vector<std::vector<std::vector<float>>> rows;  // by prompt, by row, by vocabulary
  std::vector<std::uint32_t> steps;                   // the steps of each unit
  std::optional<std::string> refused;
  double seconds = 0;  // its Step calls' wall time
};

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

// A prompt's work from row `at` (its remaining tokens): the injected rows
// and spans in those rows, and its chunk boundary.
struct Work {
  std::vector<en::InjectedRows> injected;
  std::vector<en::RowSpan> spans;
  en::PromptWork prompt;
};
Work WorkAt(const Golden& g, const Prompt& p, std::uint32_t at, std::uint32_t tail,
            std::uint64_t port) {
  Work w;
  const std::uint32_t first = g.image_first, end = g.image_first + g.image_rows;
  if (end > at) {
    const std::uint32_t lo = std::max(first, at);
    if (p.inject && p.port)
      w.injected.push_back({.first = lo - at,
                            .rows = end - lo,
                            .values = {},
                            .device = port + (std::uint64_t{lo - first} * g.width * 4),
                            .device_bytes = std::uint64_t{end - lo} * g.width * 4,
                            .owner = 0});
    else if (p.inject)
      w.injected.push_back(
          {.first = lo - at,
           .rows = end - lo,
           .values = std::span(g.embd).subspan((lo - first) * g.width, (end - lo) * g.width)});
    if (p.spans) w.spans.push_back({.first = lo - at, .rows = end - lo});
  }
  w.prompt = {.slot = p.slot,
              .tokens = std::span(p.ids).subspan(at),
              .past = at,
              .want_head = true,
              .all_outputs = false,
              .last_outputs = tail,
              .boundary = p.split > at ? p.split - at : 0U};
  return w;
}

// The chunks the orchestrator runs for a scenario (its ChunkAt rules),
// composed as RunWave composes them: the shapes the runner measures.
std::vector<pl::StepShape> ShapesOf(const en::WaveComposer& composer, const Golden& g,
                                    const std::vector<Scenario>& scenarios, std::uint32_t tail) {
  std::vector<pl::StepShape> shapes;
  for (const Scenario& sc : scenarios) {
    std::vector<std::uint32_t> at(sc.prompts.size(), 0);
    for (;;) {
      std::vector<en::PendingWork> pending;
      for (std::size_t i = 0; i < sc.prompts.size(); ++i) {
        const Prompt& p = sc.prompts[i];
        const auto n = static_cast<std::uint32_t>(p.ids.size());
        if (at[i] >= n) continue;
        std::uint32_t rows = std::min(sc.chunk, n - at[i]);
        if (p.split > at[i]) rows = std::min(rows, p.split - at[i]);
        const bool last = at[i] + rows == n;
        const std::uint32_t end = g.image_first + g.image_rows;
        const bool image = g.image_first < at[i] + rows && end > at[i];
        pending.push_back({.slot = p.slot,
                           .phase = pl::Phase::kPrefill,
                           .past = at[i],
                           .rows = rows,
                           .outputs = last ? std::min(tail, rows) : 0U,
                           .want_head = last,
                           .embeds = image && p.inject,
                           .spans = image && p.spans});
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

std::vector<Ran> RunScenarios(const fs::path& root, const llmp::spec::ModelSpec& spec,
                              const llmp::spec::Mapping& mapping, const Golden& g,
                              const std::vector<Scenario>& scenarios, std::uint32_t tail,
                              const fs::path& scratch, std::uint32_t max_rows = kChunk) {
  std::vector<Ran> out;
  auto artifact = ar::Artifact::Open(root, {.expected_id = {}});
  EXPECT_TRUE(artifact.has_value());
  if (!artifact) return out;
  const auto source = llmp::spec::SourceOf(*artifact);
  EXPECT_TRUE(source.has_value()) << (source ? "" : source.error());
  if (!source) return out;
  auto layout = co::StageLayout(spec, 0, kContext, max_rows);
  EXPECT_TRUE(layout.has_value()) << layout.error();
  if (!layout) return out;
  auto caps = co::StageBatching(spec, 0);
  EXPECT_TRUE(caps.has_value()) << caps.error();
  if (!caps) return out;
  auto planning = en::WaveComposer::Make(*caps, {{.context = kContext, .read_align = 256}});
  EXPECT_TRUE(planning.has_value()) << planning.error();
  if (!planning) return out;
  std::vector<Scenario> measured;
  for (const Scenario& sc : scenarios)
    if (sc.chunk >= g.image_rows) measured.push_back(sc);
  const std::vector<pl::StepShape> shapes = ShapesOf(*planning, g, measured, tail);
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

  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::unique_ptr<en::ModelRunner> runner;
  auto kernel = std::make_unique<KernelSource>(node);
  std::vector<en::PagedModel*> entered;
  std::uint64_t port_base = 0;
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
    config.slots = {.model = "injected",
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
    llmp::test_support::RunnerKernelConfig(config, kernel->kernels.backend(), "injected rows");
    // An encoder stage's output port: runtime memory of this runner's owner
    // holding the golden's rows (a composite maps its own).
    const std::size_t backend_regions = config.kernel_memory.size();
    config.kernel_memory.push_back(
        {.name = "encoder port", .bytes = g.embd.size() * sizeof(float)});
    auto bind = std::move(config.prepare);
    config.prepare = [&, backend_regions,
                      bind = std::move(bind)](std::span<const std::uint64_t> bases) -> en::Status {
      if (bases.size() != backend_regions + 1) return std::unexpected("the port is not mapped");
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
    if (runner->embeds_row_bytes() != g.width * sizeof(float))
      return std::unexpected(std::format("setup measured injected rows of {} bytes, not {}",
                                         runner->embeds_row_bytes(), g.width * sizeof(float)));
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
    {
      const std::uint64_t bytes = g.embd.size() * sizeof(float);
      auto pinned = node.Pinned(
          (bytes + en::kPagedExtent - 1) / en::kPagedExtent * en::kPagedExtent, 0, staging);
      if (!pinned) return std::unexpected(pinned.error());
      host = *pinned;
      std::memcpy(host, g.embd.data(), bytes);
      if (auto x = node.Job(
              runner->slots().execution(),
              [&](llmp::providers::NativeStream native) {
                return llmp::providers::CopyAsync(native, en::support::Pointer(port_base), host,
                                                  bytes, llmp::providers::CopyKind::kHostToDevice)
                               .ok()
                           ? llmp::scheduler::JobResult::kQueued
                           : llmp::scheduler::JobResult::kUnknown;
              },
              "write the encoder port", 0);
          !x)
        return x;
    }
    auto composer = en::WaveComposer::For(*caps, runner->slots());
    if (!composer) return std::unexpected(composer.error());
    for (const Scenario& sc : scenarios) {
      en::PrefillOrchestrator orchestrator(
          *runner, *composer,
          {.chunk_rows = sc.chunk, .lookahead = 0, .capture_ahead = false, .prepare_ahead = false});
      Ran& ran = out.emplace_back();
      ran.rows.resize(sc.prompts.size());
      std::vector<std::uint32_t> slots;
      for (const Prompt& p : sc.prompts) slots.push_back(p.slot);
      if (auto x = runner->slots().SelectSlots(slots); !x) return x;
      auto done =
          node.WithRequest(0, runner->slots().execution(), "injected rows", [&]() -> en::Status {
            std::vector<std::uint32_t> at(sc.prompts.size(), 0);
            for (;;) {
              std::vector<Work> works;
              std::vector<std::size_t> of;
              for (std::size_t i = 0; i < sc.prompts.size(); ++i) {
                if (at[i] >= sc.prompts[i].ids.size()) continue;
                works.push_back(WorkAt(g, sc.prompts[i], at[i], tail, port_base));
                of.push_back(i);
              }
              if (works.empty()) return {};
              std::vector<en::PromptWork> prompts;
              for (Work& w : works) {
                w.prompt.injected = w.injected;
                w.prompt.spans = w.spans;
                prompts.push_back(w.prompt);
              }
              const auto began = std::chrono::steady_clock::now();
              auto report = orchestrator.Step(prompts);
              ran.seconds +=
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
              if (report.refusal) {
                ran.refused = report.refusal->what;
                return {};
              }
              for (std::size_t j = 0; j < prompts.size(); ++j) {
                const auto& o = report.outcomes()[j];
                if (o.refusal) return std::unexpected(o.refusal->what);
                const std::size_t i = of[j];
                ran.steps.push_back(report.steps);
                if (o.last) {
                  const std::size_t bytes = o.outputs.size();
                  const std::uint32_t outputs = std::min(tail, o.rows);
                  if (bytes == 0 || bytes % (std::size_t{outputs} * sizeof(float)) != 0)
                    return std::unexpected("a last chunk returned no logits rows");
                  const std::size_t vocab = bytes / (std::size_t{outputs} * sizeof(float));
                  const auto* f = reinterpret_cast<const float*>(o.outputs.data());
                  for (std::uint32_t r = 0; r < outputs; ++r)
                    ran.rows[i].emplace_back(f + (r * vocab), f + ((r + 1) * vocab));
                }
                at[i] += o.rows;
              }
            }
          });
      if (!done) return done;
      for (const Prompt& p : sc.prompts)
        if (auto x = runner->slots().ClearIdle(p.slot); !x) return x;
      if (auto x = runner->slots().SelectSlots({}); !x) return x;
    }
    std::printf("graphs: %llu captured, %llu replayed\n",
                static_cast<unsigned long long>(runner->graph_stats().captured),
                static_cast<unsigned long long>(runner->graph_stats().replayed));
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

TEST(InjectedRowsGpu, Gemma3ImageMatchesLlamaCppMtmd) {
  const auto solo_bounds = LoadBounds("solo");
  ASSERT_TRUE(solo_bounds.has_value()) << solo_bounds.error();
  const auto batched_bounds = LoadBounds("batched");
  ASSERT_TRUE(batched_bounds.has_value()) << batched_bounds.error();
  const auto causal_bound = LoadControl("causal_image_must_exceed_mean_abs_nll_diff");
  ASSERT_TRUE(causal_bound.has_value()) << causal_bound.error();
  const auto golden = LoadGolden();
  ASSERT_TRUE(golden.has_value()) << golden.error();
  const Golden& g = *golden;
  ASSERT_EQ(g.image_rows, 256U);
  ASSERT_EQ(g.rows.size(), 51U);
  const auto id = llmp::test_support::V1IdNamed("gemma3");
  if (!id) GTEST_FAIL() << "no published v1 gemma3 in " << llmp::test_support::V1Store();
  LLMP_SKIP_UNLESS_PUBLISHED("gemma3");
  const fs::path root = fs::path(llmp::test_support::V1Store()) / *id;
  auto artifact = ar::Artifact::Open(root, {.expected_id = {}});
  ASSERT_TRUE(artifact.has_value()) << artifact.error().ToString();
  const auto* mapping = llmp::spec::FindMapping(artifact->model().architecture);
  ASSERT_NE(mapping, nullptr);
  const auto spec = llmp::spec::StoredSpec(*artifact);
  ASSERT_TRUE(spec.has_value()) << spec.error();
  const char* scratch_env = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path scratch =
      fs::path(scratch_env != nullptr ? scratch_env : testing::TempDir()) / "injected";
  fs::create_directories(scratch);

  const auto n = static_cast<std::uint32_t>(g.ids.size());
  const std::uint32_t image_end = g.image_first + g.image_rows;
  // The rows the comparison reads: the text rows after the image (each
  // scores the next position; the last scores none).
  const std::uint32_t tail = n - image_end;
  // A token prompt of the same rows: the image's rows the prompt's text.
  Prompt text{.slot = 1, .ids = g.ids, .inject = false, .spans = false};
  for (std::uint32_t r = g.image_first; r < image_end; ++r)
    text.ids[r] = g.ids[image_end + ((r - g.image_first) % (n - image_end))];
  const std::vector<Scenario> scenarios{
      {.prompts = {{.slot = 0, .ids = g.ids}}},                      // 0: one chunk
      {.prompts = {{.slot = 1, .ids = g.ids, .split = image_end}}},  // 1: two chunks
      {.prompts = {{.slot = 0, .ids = g.ids}, text}},                // 2: joined
      {.prompts = {text}},                                           // 3: the token prompt alone
      {.prompts = {{.slot = 0, .ids = g.ids, .inject = false}}},     // 4: no injection
      {.prompts = {{.slot = 0, .ids = g.ids, .spans = false}}},      // 5: causal image rows
      {.prompts = {{.slot = 1, .ids = g.ids, .split = g.image_first}}},  // 6: image at past 5
      {.prompts = {{.slot = 0, .ids = g.ids, .port = true}}},            // 7: from the port
      {.prompts = {{.slot = 0, .ids = g.ids}}},                          // 8: host (replays)
      {.prompts = {{.slot = 0, .ids = g.ids, .port = true}}},            // 9: port (replays)
      {.prompts = {{.slot = 0, .ids = g.ids}}},                          // 10: host
      {.prompts = {{.slot = 0, .ids = g.ids, .port = true}}},            // 11: port
      {.prompts = {{.slot = 0, .ids = g.ids}}, .chunk = 128},            // 12: refused
  };
  const std::vector<Ran> ran = RunScenarios(root, *spec, *mapping, g, scenarios, tail, scratch);
  ASSERT_EQ(ran.size(), scenarios.size());
  const std::uint32_t first = n - tail;  // the first returned row's position
  for (std::size_t s = 0; s + 1 < scenarios.size(); ++s) {
    ASSERT_FALSE(ran[s].refused) << "scenario " << s << ": " << *ran[s].refused;
    for (std::size_t p = 0; p < scenarios[s].prompts.size(); ++p)
      ASSERT_EQ(ran[s].rows[p].size(), tail) << "scenario " << s << " prompt " << p;
  }
  // Against llama.cpp mtmd.
  ExpectWithin("one chunk vs llama.cpp", Compare(g, ran[0].rows[0], first, solo_bounds->near_tie),
               *solo_bounds);
  ExpectWithin("two chunks vs llama.cpp", Compare(g, ran[1].rows[0], first, solo_bounds->near_tie),
               *solo_bounds);
  // Joined with a token prompt in one step: each owner within the
  // batched bounds of its own run alone.
  EXPECT_TRUE(std::ranges::all_of(ran[2].steps, [](std::uint32_t s) { return s == 1; }))
      << "the image prompt and the token prompt did not join one step";
  ExpectWithin("joined image prompt vs alone",
               Compare(g, ran[2].rows[0], first, batched_bounds->near_tie, &ran[0].rows[0]),
               *batched_bounds);
  ExpectWithin("joined token prompt vs alone",
               Compare(g, ran[2].rows[1], first, batched_bounds->near_tie, &ran[3].rows[0]),
               *batched_bounds);
  ExpectWithin("joined image prompt vs llama.cpp",
               Compare(g, ran[2].rows[0], first, solo_bounds->near_tie), *solo_bounds);
  // The controls: without the encoder's rows the comparison fails (it
  // sees the image), and with the image rows causal it fails too (it sees
  // the span mask: bounds-v2.json).
  const Comparison none = Compare(g, ran[4].rows[0], first, solo_bounds->near_tie);
  Report("control, no injection, vs llama.cpp", none);
  EXPECT_GT(none.mean_nll, solo_bounds->mean_nll) << "the image's rows changed nothing measurable";
  const Comparison causal = Compare(g, ran[5].rows[0], first, solo_bounds->near_tie);
  Report("control, causal image rows, vs llama.cpp", causal);
  EXPECT_GT(causal.mean_nll, *causal_bound) << "causal image rows changed nothing measurable";
  // The image as a later chunk's first rows (past 5): span ends and the
  // masks' offsets from a nonzero past.
  ExpectWithin("two chunks split at the image's start vs llama.cpp",
               Compare(g, ran[6].rows[0], first, solo_bounds->near_tie), *solo_bounds);
  // A span wider than the chunk: refused before any work.
  // The encoder's rows from a device port: the same rows as from host
  // memory, bit for bit, whether the step ran, was captured or replayed
  // (host and port runs alternating over one plan), and what the port's
  // device-to-host copy into the staging costs (the Step calls' wall time).
  for (const std::size_t s : {7U, 8U, 9U, 10U, 11U}) {
    ASSERT_EQ(ran[s].rows[0].size(), ran[0].rows[0].size()) << s;
    for (std::size_t r = 0; r < ran[0].rows[0].size(); ++r)
      EXPECT_EQ(ran[s].rows[0][r], ran[0].rows[0][r]) << "scenario " << s << " row " << r;
  }
  std::printf("one-chunk step wall: host %.3f %.3f %.3f ms, port %.3f %.3f %.3f ms\n",
              ran[0].seconds * 1e3, ran[8].seconds * 1e3, ran[10].seconds * 1e3,
              ran[7].seconds * 1e3, ran[9].seconds * 1e3, ran[11].seconds * 1e3);
  ASSERT_TRUE(ran[12].refused.has_value());
  EXPECT_NE(ran[12].refused->find("wider than a chunk"), std::string::npos) << *ran[12].refused;

  // RE-036's exception (runtime/prefill.h): a chunk that takes a span whole
  // can be 1,024 rows or more and no multiple of 8. A 1,025-row span of
  // synthetic rows (the golden's 256 encoder rows repeated) between the
  // prompt's text, at 2,048 rows a chunk: one 1,082-row chunk, against the
  // same rows split at 1,032 (a multiple of 8). Every logit finite, and
  // the last 50 rows' scores within the batched (geometry) bounds of each
  // other.
  Golden big = g;
  big.image_rows = 1025;
  big.ids.assign(g.ids.begin(), g.ids.begin() + g.image_first);
  big.ids.insert(big.ids.end(), big.image_rows, g.ids[g.image_first]);
  big.ids.insert(big.ids.end(), g.ids.begin() + image_end, g.ids.end());
  big.embd.clear();
  for (std::uint32_t r = 0; r < big.image_rows; ++r) {
    const auto row = std::span(g.embd).subspan((r % g.image_rows) * g.width, g.width);
    big.embd.insert(big.embd.end(), row.begin(), row.end());
  }
  const auto big_n = static_cast<std::uint32_t>(big.ids.size());
  ASSERT_EQ(big_n, 1082U);
  const std::uint32_t big_tail = 50;
  big.rows.clear();
  for (std::uint32_t p = big_n - big_tail + 1; p < big_n; ++p)
    big.rows.push_back({.position = p,
                        .target = big.ids[p],
                        .target_logprob = 0,
                        .top_ids = {},
                        .top_logprob = {}});
  const std::vector<Scenario> wide{
      {.prompts = {{.slot = 0, .ids = big.ids}}, .chunk = 2048},
      {.prompts = {{.slot = 1, .ids = big.ids, .split = 1032}}, .chunk = 2048},
  };
  const std::vector<Ran> wide_ran =
      RunScenarios(root, *spec, *mapping, big, wide, big_tail, scratch, 2048);
  ASSERT_EQ(wide_ran.size(), 2U);
  for (const Ran& r : wide_ran) {
    ASSERT_FALSE(r.refused) << *r.refused;
    ASSERT_EQ(r.rows[0].size(), big_tail);
    for (const auto& row : r.rows[0])
      EXPECT_TRUE(std::ranges::all_of(row, [](float v) { return std::isfinite(v); }));
  }
  ExpectWithin("a 1,082-row chunk vs split at 1,032",
               Compare(big, wide_ran[0].rows[0], big_n - big_tail, batched_bounds->near_tie,
                       &wide_ran[1].rows[0]),
               *batched_bounds);
}

}  // namespace
