// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// INK-4b diagnosis harness (labels `gpu;models`; docs/experiments/m35-ink4/
// README.md "INK-4b"): the imported Inkling 2 Mini artifact's stream after
// its first k visits against the PR's captured hidden states
// (truth.py --hidden: visit-XX.f32, row-major [rows, 2304] F32, visit k the
// output of the k-th visit, visit 0 the normed embedding).
//
// The stored spec is cut to its first k visits and its final norm replaced
// by a bare RMS norm (norm.rms, unscaled), so the hidden export
// (planner::Segment::hidden, as hidden_export_gpu_test.cc drives it)
// publishes x / rms(x) of the stream leaving visit k - 1; the PR's visit k
// rows are normed the same way and compared row by row. One prompt, one
// slot, one chunk.
//
// Environment: LLMP_INK_VISIT_ARTIFACT (the artifact's directory),
// LLMP_INK_VISIT_HIDDEN (the PR's *_hidden directory), LLMP_INK_VISIT_PROMPTS
// (the llmp-logit-prompts/1 file whose first document's ids are the rows),
// LLMP_INK_VISIT_K (visit counts, comma-separated; default 1),
// LLMP_INK_VISIT_ROWS (default 64), LLMP_INK_VISIT_CUT (components kept of
// the last visit; 0, the default: all) and LLMP_INK_VISIT_TRUTH (an F32
// [rows, width] file compared with instead of visit-XX.f32: hooks.py's).
// Skipped without the first three.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/json.h"
#include "components/step.h"
#include "engine/component_source.h"
#include "engine/expert_slab.h"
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
#include "runner_kernels.h"
#include "spec/mapping.h"
#include "spec/spec.h"
#include "spec/stored.h"

namespace {

namespace co = llmp::components;
namespace en = llmp::engine;
namespace ar = llmp::artifact;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace fs = std::filesystem;

constexpr std::uint32_t kContext = 2048;
constexpr std::uint64_t kWidth = 2304;
constexpr double kEps = 1e-6;

const char* Env(const char* name) {
  const char* v = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
  return v != nullptr && v[0] != '\0' ? v : nullptr;
}

std::vector<std::int32_t> PromptIds(const fs::path& path, std::uint32_t rows) {
  std::ifstream in(path);
  if (!in) return {};
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  auto doc = llmp::base::json::Parse(text);
  if (!doc) return {};
  const auto documents = doc->root().find("documents");
  if (!documents || documents->size() == 0) return {};
  const auto ids = documents->at(0).find("ids");
  if (!ids) return {};
  std::vector<std::int32_t> out;
  for (std::size_t i = 0; i < ids->size() && out.size() < rows; ++i) {
    const auto v = ids->at(i).int64();
    if (!v) return {};
    out.push_back(static_cast<std::int32_t>(*v));
  }
  return out;
}

std::vector<float> ReadF32Rows(const fs::path& path, std::size_t rows) {
  std::ifstream file(path, std::ios::binary);
  if (!file) return {};
  std::vector<float> out(rows * kWidth);
  file.read(reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(out.size() * sizeof(float)));
  return file ? out : std::vector<float>{};
}

// The spec's first `visits` visits (the last cut after `cut` components) with
// a bare RMS norm as the final norm.
llmp::spec::ModelSpec Truncated(const llmp::spec::ModelSpec& full, std::size_t visits,
                                std::size_t cut) {
  llmp::spec::ModelSpec spec = full;
  llmp::spec::Stage& stage = spec.stages.at(0);
  stage.layers.resize(std::min(visits, stage.layers.size()));
  // cut: keep only the last visit's first `cut` components (0: all of them).
  if (cut != 0 && !stage.layers.empty()) {
    auto& components = stage.layers.back().components;
    components.resize(std::min(cut, components.size()));
  }
  llmp::spec::ComponentRef norm;
  norm.kind = "norm.rms";
  norm.version = 1;
  norm.params = {{.name = "eps", .value = kEps},
                 {.name = "norm", .value = std::string("rms")},
                 {.name = "norm_zero_centered", .value = false},
                 {.name = "scaled", .value = false}};
  stage.heads.final_norm = std::move(norm);
  stage.taps.clear();
  return spec;
}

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

// The hidden rows [rows, width] the truncated spec publishes for `ids`.
std::expected<std::vector<float>, std::string> HiddenRows(const fs::path& root,
                                                          const llmp::spec::ModelSpec& spec,
                                                          const llmp::spec::Mapping& mapping,
                                                          std::span<const std::int32_t> ids,
                                                          const fs::path& scratch) {
  const auto chunk = static_cast<std::uint32_t>(ids.size());
  auto artifact = ar::Artifact::Open(root, {.expected_id = {}});
  if (!artifact) return std::unexpected(artifact.error().ToString());
  const auto source = llmp::spec::SourceOf(*artifact);
  if (!source) return std::unexpected(source.error());
  auto layout = co::StageLayout(spec, 0, kContext, chunk);
  if (!layout) return std::unexpected(layout.error());
  auto caps = co::StageBatching(spec, 0);
  if (!caps) return std::unexpected(caps.error());
  auto planning = en::WaveComposer::Make(*caps, {{.context = kContext, .read_align = 256}});
  if (!planning) return std::unexpected(planning.error());
  std::vector<pl::StepShape> shapes;
  {
    std::vector<en::PendingWork> pending{{.slot = 0,
                                          .phase = pl::Phase::kPrefill,
                                          .past = 0,
                                          .rows = chunk,
                                          .outputs = chunk,
                                          .want_head = true,
                                          .hidden = true}};
    auto composed = planning->Compose(pending);
    for (auto& step : composed.steps) shapes.push_back(step.shape);
  }
  // Each weight part's resource or expert array (the routed experts' codes
  // and block scales are arrays), as the runtime's component_build.cc places
  // them.
  struct Place {
    std::uint32_t index = 0;
    bool array = false;
  };
  std::map<std::pair<llmp::ir::WeightRef, llmp::format::PartRole>, Place> place;
  std::map<llmp::ir::WeightRef, std::uint64_t> pitch_of;
  auto slabs = en::ExpertSlabsOf(*artifact, 16);
  if (!slabs) return std::unexpected(slabs.error());
  for (const auto& shape : shapes) {
    auto step = co::BuildStep(spec, 0, shape, {.tensors = source->tensors, .state = &*layout});
    if (!step) return std::unexpected(step.error());
    for (const co::StepWeight& w : step->weights) {
      for (const auto& [name, part] : w.parts) {
        if (const auto found = artifact->FindResource(name); found) {
          place[{w.ref, part}] = {.index = *found, .array = false};
        } else if (const auto array = artifact->FindExpertArray(name); array) {
          place[{w.ref, part}] = {.index = *array, .array = true};
          pitch_of[w.ref] = slabs->pitch.at(*array);
        } else {
          return std::unexpected("no resource or expert array " + name);
        }
      }
    }
  }
  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::unique_ptr<en::ModelRunner> runner;
  auto kernel = std::make_unique<KernelSource>(node);
  std::vector<en::PagedModel*> entered;
  std::vector<float> rows;
  const auto started = [&]() -> en::Status {
    if (auto x = node.Open(); !x) return x;
    static_cast<void>(kn::RegisterBuildKernels());
    entered.push_back(kernel.get());
    const auto stride = [&pitch_of](const llmp::ir::WeightRef& ref) -> std::uint64_t {
      const auto at = pitch_of.find(ref);
      return at == pitch_of.end() ? 0 : at->second;
    };
    if (auto x = kernel->kernels.Create({.lower = {.expert_stride = stride}}); !x) return x;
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
    config.slots = {.model = "visit",
                    .slots = 1,
                    .stages = {{.name = "target", .layout = *layout}},
                    .spec = spec.Digest(),
                    .read_align = 256,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    config.weights.push_back(
        {.weights = std::move(weights), .places = slabs->places, .slabs = slabs->slabs});
    config.setup_shapes = shapes;
    config.split_expert_parts = true;  // the importer's split-part expert arrays
    config.launch = [&](llmp::providers::AddressRange)
        -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return kernel->kernels->Launch(
          {.base = node.pool().base, .size = llmp::base::Bytes(node.pool().bytes)});
    };
    llmp::test_support::RunnerKernelConfig(config, kernel->kernels.backend(), "visit harness");
    config.weight_address = [&place, paged](const llmp::ir::WeightRef& ref,
                                            llmp::format::PartRole part) -> std::uint64_t {
      const auto at = place.find({ref, part});
      if (at == place.end()) return 0;
      return at->second.array ? paged->array_address(at->second.index)
                              : paged->resource_address(at->second.index);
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
    auto composer = en::WaveComposer::For(*caps, runner->slots());
    if (!composer) return std::unexpected(composer.error());
    en::PrefillOrchestrator orchestrator(
        *runner, *composer,
        {.chunk_rows = chunk, .lookahead = 0, .capture_ahead = false, .prepare_ahead = false});
    const std::vector<std::uint32_t> slot0{0};
    if (auto x = runner->slots().SelectSlots(slot0); !x) return x;
    auto ran =
        node.WithRequest(0, runner->slots().execution(), "visit prompt", [&]() -> en::Status {
          std::vector<en::PromptWork> prompts{{.slot = 0,
                                               .tokens = ids,
                                               .past = 0,
                                               .want_head = true,
                                               .all_outputs = true,
                                               .hidden = true}};
          auto report = orchestrator.Step(prompts);
          if (report.refusal) return std::unexpected(report.refusal->what);
          const auto& o = report.outcomes()[0];
          if (o.refusal) return std::unexpected(o.refusal->what);
          if (o.rows != chunk || o.outputs.size() != chunk * kWidth * sizeof(float))
            return std::unexpected(std::format("the hidden chunk published {} rows, {} bytes",
                                               o.rows, o.outputs.size()));
          const auto* f = reinterpret_cast<const float*>(o.outputs.data());
          rows.assign(f, f + (chunk * kWidth));
          return {};
        });
    if (!ran) return ran;
    if (auto x = runner->slots().ClearIdle(0); !x) return x;
    return runner->slots().SelectSlots({});
  }();
  const auto retired = node.TearDown(entered);
  if (!retired) {
    std::ignore = runner.release();
    std::ignore = kernel.release();
  }
  runner.reset();
  kernel.reset();
  if (!started) return std::unexpected(started.error());
  if (!retired) return std::unexpected(retired.error());
  return rows;
}

// x / rms(x) of each row, in double.
std::vector<double> Normed(std::span<const float> x, std::size_t rows) {
  std::vector<double> out(rows * kWidth);
  for (std::size_t r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (std::size_t c = 0; c < kWidth; ++c) {
      const double v = x[(r * kWidth) + c];
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt((ss / static_cast<double>(kWidth)) + kEps);
    for (std::size_t c = 0; c < kWidth; ++c) out[(r * kWidth) + c] = x[(r * kWidth) + c] * inv;
  }
  return out;
}

TEST(InklingVisitGpu, StreamAfterEachVisitAgainstThePrsHiddenStates) {
  const char* root = Env("LLMP_INK_VISIT_ARTIFACT");
  const char* hidden = Env("LLMP_INK_VISIT_HIDDEN");
  const char* prompts = Env("LLMP_INK_VISIT_PROMPTS");
  if (root == nullptr || hidden == nullptr || prompts == nullptr)
    GTEST_SKIP() << "LLMP_INK_VISIT_{ARTIFACT,HIDDEN,PROMPTS} unset";
  const std::uint32_t rows = static_cast<std::uint32_t>(
      Env("LLMP_INK_VISIT_ROWS") != nullptr ? std::atoi(Env("LLMP_INK_VISIT_ROWS")) : 64);
  std::vector<std::size_t> visits;
  {
    std::string list = Env("LLMP_INK_VISIT_K") != nullptr ? Env("LLMP_INK_VISIT_K") : "1";
    for (std::size_t at = 0; at < list.size();) {
      const std::size_t end = std::min(list.find(',', at), list.size());
      visits.push_back(std::stoul(list.substr(at, end - at)));
      at = end + 1;
    }
  }
  const std::size_t cut =
      Env("LLMP_INK_VISIT_CUT") != nullptr ? std::stoul(Env("LLMP_INK_VISIT_CUT")) : 0;
  const char* truth = Env("LLMP_INK_VISIT_TRUTH");  // one file in place of visit-XX.f32
  const std::vector<std::int32_t> ids = PromptIds(prompts, rows);
  ASSERT_EQ(ids.size(), rows) << prompts;
  auto artifact = ar::Artifact::Open(root, {.expected_id = {}});
  ASSERT_TRUE(artifact.has_value()) << artifact.error().ToString();
  const auto* mapping = llmp::spec::FindMapping(artifact->model().architecture);
  ASSERT_NE(mapping, nullptr);
  const auto full = llmp::spec::StoredSpec(*artifact);
  ASSERT_TRUE(full.has_value()) << full.error();
  const char* scratch_env = Env("LLMP_TEST_SCRATCH");
  const fs::path scratch =
      fs::path(scratch_env != nullptr ? scratch_env : testing::TempDir()) / "ink-visit";
  fs::create_directories(scratch);
  std::printf("visit | rows | RMS(d)/RMS(pr) | max over rows | worst row | max |d| elem\n");
  for (const std::size_t k : visits) {
    const auto spec = Truncated(*full, k, cut);
    const auto got = HiddenRows(root, spec, *mapping, ids, scratch);
    ASSERT_TRUE(got.has_value()) << "visit " << k << ": " << got.error();
    const std::vector<float> pr = ReadF32Rows(
        truth != nullptr ? fs::path(truth) : fs::path(hidden) / std::format("visit-{:02}.f32", k),
        rows);
    ASSERT_EQ(pr.size(), std::size_t{rows} * kWidth) << "visit " << k;
    const std::vector<double> want = Normed(pr, rows);
    double sum_d = 0.0;
    double sum_w = 0.0;
    double worst = 0.0;
    double max_elem = 0.0;
    std::size_t worst_row = 0;
    for (std::size_t r = 0; r < rows; ++r) {
      double d = 0.0;
      double w = 0.0;
      for (std::size_t c = 0; c < kWidth; ++c) {
        const double diff = (*got)[(r * kWidth) + c] - want[(r * kWidth) + c];
        d += diff * diff;
        w += want[(r * kWidth) + c] * want[(r * kWidth) + c];
        max_elem = std::max(max_elem, std::fabs(diff));
      }
      sum_d += d;
      sum_w += w;
      const double rel = std::sqrt(d / w);
      if (rel > worst) {
        worst = rel;
        worst_row = r;
      }
    }
    std::printf("%5zu | %4u | %.5f | %.5f | %zu | %.4f\n", k, rows, std::sqrt(sum_d / sum_w), worst,
                worst_row, max_elem);
    std::fflush(stdout);
  }
}

}  // namespace
