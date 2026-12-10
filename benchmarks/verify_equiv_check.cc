// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Standalone multi-row verify-equivalence and timing benchmark tool
// (`llmp_verify_equiv_check`).
//
// Loads any v1 artifact through ModelRunner, runs teacher-forced 1-row decode
// (`Phase::kDecode`, rows = 1) as the baseline, then runs multi-row verify
// (`Phase::kVerify`, rows = w for each requested width in `--widths`) over the
// same token sequence and compares logits row-by-row:
//   - kl_mean, kl_max: KL(decode || verify) over the full vocabulary
//   - max_abs_dlogprob: max |log p_decode(j) - log p_verify(j)|
//   - mean_abs_dnll: mean |log p_decode(t) - log p_verify(t)| on target tokens
//   - argmax_match_rate: fraction of rows with matching top-1 token
//   - hard_argmax_mismatches: argmax mismatches where decode top-1 margin > 0.5 nats
//
// Also times `--iters` steady-state iterations at rows = 1 (plain_ms) and each
// verify width w (`ms_per_step`, `ms_per_row`), fitting OLS (c0, c1) for
// `ms_per_step(w) = c0 + c1 * (w - 1)` to characterize hardware verify cost.
//
// Prints a single JSON report to stdout; diagnostics go to stderr.

#include <unistd.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/bytes.h"
#include "base/json.h"
#include "components/step.h"
#include "config/node_config.h"
#include "engine/component_source.h"
#include "engine/device_backend.h"
#include "engine/execution_contract.h"
#include "engine/expert_slab.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "engine/paged_weights.h"
#include "engine/support.h"
#include "kernels/common/device_backend.h"
#include "model/state_contract.h"
#include "planner/step_shape.h"
#include "platform/host_probe.h"
#include "runtime/approvals.h"
#include "runtime/component_admission.h"
#include "runtime/model_settings.h"
#include "spec/mapping.h"
#include "spec/stored.h"
#include "tokenizer/tokenizer.h"

namespace {

namespace ar = llmp::artifact;
namespace co = llmp::components;
namespace en = llmp::engine;
namespace fs = std::filesystem;
namespace json = llmp::base::json;
namespace kn = llmp::kernels;
namespace md = llmp::model;
namespace pl = llmp::planner;
namespace rt = llmp::runtime;

constexpr double kHardMarginNats = 0.5;
constexpr std::uint32_t kDefaultReadAlign = 256;
constexpr std::uint32_t kWarmupIters = 3;

constexpr std::string_view kDefaultCorpus =
    "In numerical linear algebra and large language model inference, floating-point "
    "summation order affects intermediate activations whenever matrix multiplications "
    "are partitioned across different tile shapes or batch sizes. Prefill processes "
    "hundreds of prompt tokens simultaneously through multi-row matrix-matrix kernels, "
    "while autoregressive decode processes a single token or a small speculative "
    "verification block through matrix-vector kernels. When both paths are implemented "
    "correctly with matching RoPE frequencies, causal or sliding-window masks, KV cache "
    "layouts, normalization epsilons, and gating recurrences, the resulting logit "
    "distributions stay within a tight, measurable numerical noise floor.\n\n"
    "template <typename T, std::size_t Capacity>\n"
    "class RingBuffer {\n"
    " public:\n"
    "  bool Push(const T& value) {\n"
    "    if (count_ == Capacity) return false;\n"
    "    data_[(head_ + count_) % Capacity] = value;\n"
    "    ++count_;\n"
    "    return true;\n"
    "  }\n"
    "  std::optional<T> Pop() {\n"
    "    if (count_ == 0) return std::nullopt;\n"
    "    T out = std::move(data_[head_]);\n"
    "    head_ = (head_ + 1) % Capacity;\n"
    "    --count_;\n"
    "    return out;\n"
    "  }\n"
    " private:\n"
    "  std::array<T, Capacity> data_{};\n"
    "  std::size_t head_ = 0;\n"
    "  std::size_t count_ = 0;\n"
    "};\n\n";

struct Options {
  std::string artifact_path;
  std::uint32_t tokens = 256;
  std::vector<std::uint32_t> widths{2, 4, 8, 16};
  std::uint32_t iters = 20;
  std::uint32_t context = 4096;
  bool exact = false;
};

void PrintUsage() {
  std::cerr << "usage: llmp_verify_equiv_check --artifact <path> [options]\n"
            << "  --artifact <path>   path to v1 artifact directory (required)\n"
            << "  --tokens <N>        teacher-forced tokens (default: 256)\n"
            << "  --widths <csv>      verify row widths >= 2 (default: 2,4,8,16)\n"
            << "  --iters <N>         timed iterations per width (default: 20)\n"
            << "  --context <N>       context length cap (default: 4096)\n"
            << "  --exact             use row-invariant exact verify plans (D-092)\n";
}

bool ParseU32(std::string_view s, std::uint32_t& out) {
  std::uint32_t v = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
  out = v;
  return true;
}

bool ParseWidths(std::string_view csv, std::vector<std::uint32_t>& out) {
  out.clear();
  std::size_t pos = 0;
  while (pos < csv.size()) {
    const std::size_t comma = csv.find(',', pos);
    const std::string_view part =
        comma == std::string_view::npos ? csv.substr(pos) : csv.substr(pos, comma - pos);
    std::uint32_t w = 0;
    if (part.empty() || !ParseU32(part, w) || w < 2U) return false;
    if (std::ranges::find(out, w) == out.end()) out.push_back(w);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return !out.empty();
}

bool ParseArgs(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    const auto need_value = [&](std::string_view flag) -> std::optional<std::string_view> {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << flag << "\n";
        return std::nullopt;
      }
      return std::string_view(argv[++i]);
    };
    if (arg == "--help" || arg == "-h") {
      PrintUsage();
      std::exit(0);
    } else if (arg == "--artifact") {
      auto v = need_value(arg);
      if (!v) return false;
      opts.artifact_path = std::string(*v);
    } else if (arg == "--tokens") {
      auto v = need_value(arg);
      if (!v || !ParseU32(*v, opts.tokens) || opts.tokens < 2U) return false;
    } else if (arg == "--widths") {
      auto v = need_value(arg);
      if (!v || !ParseWidths(*v, opts.widths)) return false;
    } else if (arg == "--iters") {
      auto v = need_value(arg);
      if (!v || !ParseU32(*v, opts.iters)) return false;
    } else if (arg == "--context") {
      auto v = need_value(arg);
      if (!v || !ParseU32(*v, opts.context) || opts.context < 16U) return false;
    } else if (arg == "--exact") {
      opts.exact = true;
    } else {
      std::cerr << "unknown argument: " << arg << "\n";
      return false;
    }
  }
  if (opts.artifact_path.empty()) {
    std::cerr << "--artifact is required\n";
    return false;
  }
  return true;
}

class BackendOwner final : public en::PagedModel {
 public:
  explicit BackendOwner(std::unique_ptr<kn::DeviceBackend> backend)
      : backend_(std::move(backend)) {}
  std::uint32_t stream() const override { return 0; }
  const llmp::catalog::Closure& fence_closure() const override { return nothing_; }
  std::vector<llmp::catalog::ExtentId> managed_extents() const override { return {}; }
  en::Status Release() override {
    backend_.reset();
    return {};
  }
  kn::DeviceBackend& backend() { return *backend_; }

 private:
  std::unique_ptr<kn::DeviceBackend> backend_;
  llmp::catalog::Closure nothing_;
};

std::uint32_t ArrayIndex(const ar::Artifact& a, std::string_view name) {
  const auto arrays = a.expert_arrays();
  return static_cast<std::uint32_t>(std::ranges::find(arrays, name, &ar::ExpertArray::name) -
                                    arrays.begin());
}

pl::StepShape MakeShape(pl::Phase phase, std::uint32_t past, std::uint32_t rows,
                        std::uint32_t context, bool exact) {
  pl::StepShape shape;
  shape.read_align = kDefaultReadAlign;
  shape.phase = phase;
  shape.row_invariant = exact && phase == pl::Phase::kVerify && rows > 1U;
  const std::uint32_t end = past + rows;
  const std::uint32_t read_cells =
      std::min(context, ((end + kDefaultReadAlign - 1U) / kDefaultReadAlign) * kDefaultReadAlign);
  shape.segments.push_back({.slot = 0,
                            .rows = rows,
                            .past = past,
                            .read_cells = read_cells,
                            .outputs = phase == pl::Phase::kVerify ? rows : 1U,
                            .group = 0,
                            .want_head = true,
                            .greedy = false});
  return shape;
}

std::vector<std::int32_t> BuildTokenSequence(const ar::Artifact& ta, std::uint32_t vocab,
                                             std::uint32_t count) {
  std::vector<std::int32_t> ids;
  llmp::config::ModelEntry entry;
  entry.name = "verify_equiv_check";
  if (auto assets = rt::ReadChatAssets(ta, entry)) {
    if (auto tok = llmp::tokenizer::Tokenizer::Create(std::move(assets->spec))) {
      std::vector<llmp::tokenizer::TokenId> encoded;
      if (tok->Encode(kDefaultCorpus, {}, encoded) && !encoded.empty()) {
        ids.reserve(count);
        if (const auto bos = tok->bos(); bos && *bos >= 0 && std::cmp_less(*bos, vocab)) {
          ids.push_back(*bos);
        }
        while (ids.size() < count) {
          for (const auto id : encoded) {
            if (ids.size() >= count) break;
            if (id >= 0 && std::cmp_less(id, vocab)) ids.push_back(id);
          }
        }
        return ids;
      }
    }
  }
  // Deterministic fallback when no tokenizer metadata is kept.
  ids.reserve(count);
  const std::uint32_t lo = vocab > 256U ? 100U : 1U;
  const std::uint32_t span = std::max<std::uint32_t>(1U, std::min<std::uint32_t>(vocab - lo, 8192U));
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  for (std::uint32_t i = 0; i < count; ++i) {
    state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
    ids.push_back(static_cast<std::int32_t>(lo + ((state >> 32U) % span)));
  }
  return ids;
}

double LogSumExp(std::span<const float> v) {
  double m = v[0];
  for (const float x : v) m = std::max(m, static_cast<double>(x));
  double s = 0.0;
  for (const float x : v) s += std::exp(static_cast<double>(x) - m);
  return m + std::log(s);
}

struct WidthResult {
  std::uint32_t width = 0;
  std::uint32_t rows_compared = 0;
  double kl_mean = 0.0;
  double kl_max = 0.0;
  double max_abs_dlogprob = 0.0;
  double mean_abs_dnll = 0.0;
  double argmax_match_rate = 0.0;
  std::uint32_t hard_argmax_mismatches = 0;
  double ms_per_step = 0.0;
  double ms_per_row = 0.0;
  std::string skipped;
};

void AccumulateRow(std::span<const float> single, std::span<const float> multi,
                   std::optional<std::int32_t> target_token, double& kl_sum, double& kl_max,
                   double& max_abs_dlogprob, double& dnll_sum, std::uint32_t& dnll_count,
                   std::uint32_t& argmax_matches, std::uint32_t& hard_mismatches) {
  const double lb = LogSumExp(single);
  const double la = LogSumExp(multi);
  double kl = 0.0;
  std::size_t ia = 0;
  std::size_t ib = 0;
  for (std::size_t j = 0; j < single.size(); ++j) {
    const double lpb = static_cast<double>(single[j]) - lb;
    const double lpa = static_cast<double>(multi[j]) - la;
    kl += std::exp(lpb) * (lpb - lpa);
    max_abs_dlogprob = std::max(max_abs_dlogprob, std::fabs(lpb - lpa));
    if (multi[j] > multi[ia]) ia = j;
    if (single[j] > single[ib]) ib = j;
  }
  if (target_token && *target_token >= 0 &&
      static_cast<std::size_t>(*target_token) < single.size()) {
    const auto idx = static_cast<std::size_t>(*target_token);
    const double lpb = static_cast<double>(single[idx]) - lb;
    const double lpa = static_cast<double>(multi[idx]) - la;
    dnll_sum += std::fabs(lpb - lpa);
    ++dnll_count;
  }
  kl_sum += kl;
  kl_max = std::max(kl_max, kl);
  if (ia == ib) {
    ++argmax_matches;
  } else {
    double second = -INFINITY;
    for (std::size_t j = 0; j < single.size(); ++j) {
      if (j != ib) second = std::max(second, static_cast<double>(single[j]));
    }
    const double margin = static_cast<double>(single[ib]) - second;
    if (margin > kHardMarginNats) ++hard_mismatches;
  }
}

void PrintJson(const Options& opts, std::string_view arch, std::string_view container,
               double plain_ms, double c0, double c1, bool ols_fitted,
               std::span<const WidthResult> results) {
  std::string art_q;
  json::AppendQuoted(opts.artifact_path, art_q);
  std::string arch_q;
  json::AppendQuoted(arch, arch_q);
  std::string cont_q;
  json::AppendQuoted(container, cont_q);

  std::printf("{\n");
  std::printf("  \"artifact\": %s,\n", art_q.c_str());
  std::printf("  \"architecture\": %s,\n", arch_q.c_str());
  std::printf("  \"container\": %s,\n", cont_q.c_str());
  std::printf("  \"tokens\": %u,\n", opts.tokens);
  std::printf("  \"iters\": %u,\n", opts.iters);
  std::printf("  \"exact\": %s,\n", opts.exact ? "true" : "false");
  std::printf("  \"plain_ms\": %.6f,\n", plain_ms);
  std::printf("  \"c0\": %.6f,\n", c0);
  std::printf("  \"c1\": %.6f,\n", c1);
  std::printf("  \"ols_fitted\": %s,\n", ols_fitted ? "true" : "false");
  std::printf("  \"widths\": [\n");
  for (std::size_t i = 0; i < results.size(); ++i) {
    const WidthResult& r = results[i];
    std::printf("    {\n");
    std::printf("      \"width\": %u,\n", r.width);
    if (!r.skipped.empty()) {
      std::string skip_q;
      json::AppendQuoted(r.skipped, skip_q);
      std::printf("      \"skipped\": %s\n", skip_q.c_str());
    } else {
      std::printf("      \"rows_compared\": %u,\n", r.rows_compared);
      std::printf("      \"kl_mean\": %.8e,\n", r.kl_mean);
      std::printf("      \"kl_max\": %.8e,\n", r.kl_max);
      std::printf("      \"max_abs_dlogprob\": %.8e,\n", r.max_abs_dlogprob);
      std::printf("      \"mean_abs_dnll\": %.8e,\n", r.mean_abs_dnll);
      std::printf("      \"argmax_match_rate\": %.6f,\n", r.argmax_match_rate);
      std::printf("      \"hard_argmax_mismatches\": %u,\n", r.hard_argmax_mismatches);
      std::printf("      \"ms_per_step\": %.6f,\n", r.ms_per_step);
      std::printf("      \"ms_per_row\": %.6f\n", r.ms_per_row);
    }
    std::printf("    }%s\n", (i + 1 < results.size()) ? "," : "");
  }
  std::printf("  ]\n");
  std::printf("}\n");
}

}  // namespace

int main(int argc, char** argv) {
  Options opts;
  if (!ParseArgs(argc, argv, opts)) {
    PrintUsage();
    return 2;
  }

  const fs::path artifact_dir(opts.artifact_path);
  auto ta = ar::Artifact::Open(artifact_dir, {.expected_id = {}});
  if (!ta) {
    std::cerr << "open artifact failed: " << ta.error().ToString() << "\n";
    return 1;
  }
  const std::string arch = ta->model().architecture;
  const std::string container = ta->model().container;
  const auto* mapping = llmp::spec::FindMapping(arch, container);
  if (mapping == nullptr) mapping = llmp::spec::FindMapping(arch);
  if (mapping == nullptr) {
    std::cerr << "no mapping for architecture " << arch << " (" << container << ")\n";
    return 1;
  }
  auto stored = llmp::spec::StoredSpec(*ta);
  if (!stored) {
    std::cerr << "stored spec failed: " << stored.error() << "\n";
    return 1;
  }
  llmp::spec::ModelSpec spec = *stored;
  auto ts = llmp::spec::SourceOf(*ta);
  if (!ts) {
    std::cerr << "source of artifact failed: " << ts.error() << "\n";
    return 1;
  }
  auto vocab_exp = llmp::spec::Vocabulary(spec, *ts);
  if (!vocab_exp) {
    std::cerr << "vocabulary failed: " << vocab_exp.error() << "\n";
    return 1;
  }
  const std::uint32_t vocab = *vocab_exp;

  const std::uint32_t context =
      std::min<std::uint32_t>(opts.context, spec.stages.front().context);
  if (opts.tokens > context) {
    std::cerr << "tokens (" << opts.tokens << ") exceeds context (" << context << ")\n";
    return 1;
  }
  const std::uint32_t requested_max_w = *std::ranges::max_element(opts.widths);
  const std::uint32_t layout_max_rows = std::max<std::uint32_t>(128U, requested_max_w);
  auto layout = co::StageLayout(spec, 0, context, layout_max_rows);
  if (!layout) {
    std::cerr << "stage layout failed: " << layout.error() << "\n";
    return 1;
  }
  std::uint32_t effective_max_verify = layout->max_rows;
  const auto subs = md::SubSegmentRows(*layout);
  if (!subs.empty()) effective_max_verify = std::min(effective_max_verify, subs.front());
  if (opts.exact) effective_max_verify = std::min<std::uint32_t>(effective_max_verify, 8U);

  std::vector<std::uint32_t> runnable_widths;
  for (const std::uint32_t w : opts.widths) {
    if (w <= effective_max_verify && w <= opts.tokens) runnable_widths.push_back(w);
  }
  const std::uint32_t max_verify_rows =
      runnable_widths.empty() ? 1U : *std::ranges::max_element(runnable_widths);

  const std::vector<std::int32_t> ids = BuildTokenSequence(*ta, vocab, opts.tokens);

  // Collect setup shapes: decode (rows=1) and each runnable verify width at past=0
  // and at the highest read class reached by `tokens`.
  std::vector<pl::StepShape> shapes;
  const auto add_shape = [&](const pl::StepShape& s) {
    if (std::ranges::find(shapes, s) == shapes.end()) shapes.push_back(s);
  };
  for (std::uint32_t p = 0; p <= opts.tokens; p += kDefaultReadAlign) {
    if (p + 1U <= context) add_shape(MakeShape(pl::Phase::kDecode, p, 1U, context, opts.exact));
    for (const std::uint32_t w : runnable_widths) {
      if (p + w <= context) add_shape(MakeShape(pl::Phase::kVerify, p, w, context, opts.exact));
    }
  }

  std::vector<const md::StateLayoutDerived*> stage_layouts{&*layout};
  std::vector<std::span<const co::BoundTensor>> artifacts{ts->tensors};
  std::map<llmp::ir::WeightRef, std::pair<bool, std::uint32_t>> place;
  for (const pl::StepShape& shape : shapes) {
    auto step = co::BuildStep(spec, 0, shape,
                              {.tensors = ts->tensors,
                               .state = &*layout,
                               .stages = stage_layouts,
                               .artifacts = artifacts});
    if (!step) {
      std::cerr << "BuildStep failed: " << step.error() << "\n";
      return 1;
    }
    for (const co::StepWeight& w : step->weights) {
      const std::string& name = w.parts.front().first;
      if (w.ref.expert_array) {
        place[w.ref] = {true, ArrayIndex(*ta, name)};
      } else {
        const auto found = ta->FindResource(name);
        if (!found) {
          std::cerr << "missing resource: " << name << "\n";
          return 1;
        }
        place[w.ref] = {false, *found};
      }
    }
  }
  auto slabs = en::ExpertSlabsOf(*ta, 256);
  if (!slabs) {
    std::cerr << "ExpertSlabsOf failed: " << slabs.error() << "\n";
    return 1;
  }

  std::vector<llmp::spec::SourceValue> values;
  if (const auto* approval = rt::FindApproval(arch, ta->sources())) {
    for (const std::string_view gate : approval->gates) {
      values.push_back({.key = std::string(gate), .value = true});
    }
  } else {
    values = llmp::spec::PolicyGates(*mapping, spec, container, ts->architecture);
  }

  const fs::path scratch = fs::temp_directory_path() /
                           std::format("llmp-verify-equiv-{}", static_cast<long>(::getpid()));
  fs::create_directories(scratch);

  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::unique_ptr<BackendOwner> backend_owner;
  std::unique_ptr<en::ModelRunner> runner;
  std::vector<en::PagedModel*> entered;

  std::vector<WidthResult> results;
  results.reserve(opts.widths.size());
  double plain_ms = 0.0;
  double fit_c0 = 0.0;
  double fit_c1 = 0.0;
  bool ols_fitted = false;

  const auto run_all = [&]() -> en::Status {
    if (auto x = node.Open(); !x) return x;
    const auto pitch = slabs->pitch;
    const auto stride = [&place, pitch](const llmp::ir::WeightRef& ref) -> std::uint64_t {
      const auto at = place.find(ref);
      if (at == place.end() || !at->second.first || at->second.second >= pitch.size()) return 0;
      return pitch[at->second.second];
    };
    auto made_backend = en::CreateDeviceBackend(node, 0, {.lower = {.expert_stride = stride}});
    if (!made_backend) return std::unexpected(made_backend.error());
    backend_owner = std::make_unique<BackendOwner>(std::move(*made_backend));
    kn::DeviceBackend& backend = backend_owner->backend();

    const auto available = llmp::platform::AvailableMemoryBytes();
    if (!available) return std::unexpected("available memory is unknown");
    auto paid = en::ExecutionMetadataAllowance::Admit(node.catalog(), node.domain(), 128ULL << 20U,
                                                      *available, 6ULL << 30U);
    if (!paid) return std::unexpected(paid.error());
    if (auto funded = backend.FundConstruction(
            [paid = *paid](std::uint64_t n) { return paid->Charge(n); },
            [paid = *paid](std::uint64_t n) { paid->Release(n); });
        !funded) {
      return std::unexpected(funded.error());
    }

    auto target_weights = std::make_unique<en::PagedWeights>();
    if (auto x = target_weights->Open(artifact_dir); !x) return x;
    en::PagedWeights* tw = target_weights.get();

    auto ordinary = llmp::spec::DefaultPolicy(*mapping, values, {.context = context, .slots = 1},
                                              {.architecture = ts->architecture,
                                               .container = container});
    if (!ordinary) return std::unexpected(ordinary.error());
    pl::Policy policy;
    if (!ordinary->empty()) {
      auto parsed = pl::ParsePolicy(*ordinary);
      if (!parsed) return std::unexpected(parsed.error());
      policy = std::move(*parsed);
    }
    auto numerical = rt::AdmittedNumerics(spec, *ts, ta->sources(), spec.Digest(),
                                          {.context = context, .slots = 1}, 0, backend.Backend());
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
                                                   .slots = 1,
                                                   .policy = std::move(policy),
                                                   .backend = backend.Backend()});
    if (!stage0) return std::unexpected(stage0.error());

    en::RunnerConfig config;
    config.slots = {.model = "verify-equiv-check",
                    .slots = 1,
                    .stages = {{.name = "target", .layout = *layout}},
                    .spec = spec.Digest(),
                    .read_align = kDefaultReadAlign,
                    .spill_place = {},
                    .spill_directory = scratch,
                    .invalidate = {},
                    .drop_plans = {}};
    config.weights.push_back(
        {.weights = std::move(target_weights), .places = slabs->places, .slabs = slabs->slabs});
    config.max_verify_rows = max_verify_rows;
    config.setup_shapes = shapes;
    config.launch =
        [&](std::uint64_t) -> std::expected<std::unique_ptr<kn::StepLaunch>, std::string> {
      return backend.Launch(
          {.base = node.pool().base, .size = llmp::base::Bytes(node.pool().bytes)});
    };
    config.kernel_memory = en::BackendKernelMemory(backend, "verify-equiv-check");
    config.prepare = [&backend](std::span<const std::uint64_t> bases) {
      return backend.BindWorkspaces(bases);
    };
    config.retire = [&backend] { backend.ReleaseWorkspaces(); };
    config.weight_address = [&place, tw](const llmp::ir::WeightRef& ref,
                                         llmp::format::PartRole) -> std::uint64_t {
      const auto at = place.find(ref);
      if (at == place.end()) return 0;
      const auto [array, index] = at->second;
      return array ? tw->array_address(index) : tw->resource_address(index);
    };

    auto created = en::ModelRunner::Create(node, std::move(config), std::move(*stage0), 0, 0);
    if (!created) return std::unexpected(created.error());
    runner = std::move(*created);
    entered.push_back(runner.get());
    entered.push_back(backend_owner.get());
    if (auto x = runner->Setup(); !x) return x;
    if (auto x =
            node.MapWorkspace(runner->activations_needed(),
                              std::max<std::uint64_t>(runner->pool_needed(), en::kPagedExtent));
        !x) {
      return x;
    }
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    node.SetHostFloor(runner->host_input_bytes() + runner->plan_floor_bytes() + (16ULL << 20U));
    if (auto x = node.Start(llmp::base::Bytes(fixed + (tw->extents().size() * en::kPagedExtent) +
                                              (4 * node.StateCapacity())));
        !x) {
      return x;
    }
    if (auto x = runner->Register(); !x) return x;
    if (auto x = runner->Bind(); !x) return x;
    node.Run();
    if (auto x = runner->slots().SelectSlots(std::vector<std::uint32_t>{0}); !x) return x;

    return node.WithRequest(0, runner->slots().execution(), "verify-equiv-check", [&]() -> en::Status {
      const auto extract_logits = [](const en::StepReport& res,
                                     std::vector<float>& out) -> en::Status {
        out.clear();
        for (const auto& bytes : res.outputs) {
          if (bytes.size() % sizeof(float) != 0) return std::unexpected("logits are not F32");
          const std::size_t at = out.size();
          out.resize(at + (bytes.size() / sizeof(float)));
          std::memcpy(out.data() + at, bytes.data(), bytes.size());
        }
        return {};
      };

      // 1. Baseline: teacher-forced 1-row decode over [0 .. tokens).
      std::vector<std::vector<float>> baseline(opts.tokens);
      for (std::uint32_t p = 0; p < opts.tokens; ++p) {
        const std::span<const std::int32_t> tok(ids.data() + p, 1U);
        std::vector<en::SegmentWork> work{{.tokens = tok, .bytes = {}, .history = ids}};
        auto ran = runner->RunStep({.shape = MakeShape(pl::Phase::kDecode, p, 1U, context, false),
                                    .work = work,
                                    .advance = true,
                                    .ahead = {}});
        if (!ran) return std::unexpected(ran.error().what);
        if (auto ok = extract_logits(*ran, baseline[p]); !ok) return ok;
        if (baseline[p].empty()) return std::unexpected("decode step produced empty logits");
      }

      // 2. Multi-row verify equivalence for each requested width.
      for (const std::uint32_t w : opts.widths) {
        WidthResult res{};
        res.width = w;
        if (w > effective_max_verify) {
          res.skipped = std::format("width {} exceeds layout verify bound {}", w,
                                    effective_max_verify);
          results.push_back(std::move(res));
          continue;
        }
        if (w > opts.tokens) {
          res.skipped = std::format("width {} exceeds token count {}", w, opts.tokens);
          results.push_back(std::move(res));
          continue;
        }
        if (auto cleared = runner->slots().Clear(0); !cleared) return cleared;

        double kl_sum = 0.0;
        double kl_max = 0.0;
        double max_abs_dlogprob = 0.0;
        double dnll_sum = 0.0;
        std::uint32_t dnll_count = 0;
        std::uint32_t argmax_matches = 0;
        std::uint32_t hard_mismatches = 0;
        std::uint32_t compared = 0;
        std::vector<float> multi_logits;

        for (std::uint32_t p = 0; p + w <= opts.tokens;) {
          std::uint32_t step_rows = w;
          if (opts.exact) {
            while (step_rows > 1U &&
                   (p + step_rows + kDefaultReadAlign - 1U) / kDefaultReadAlign !=
                       (p + 1U + kDefaultReadAlign - 1U) / kDefaultReadAlign) {
              --step_rows;
            }
          }
          const std::span<const std::int32_t> toks(ids.data() + p, step_rows);
          std::vector<en::SegmentWork> work{{.tokens = toks, .bytes = {}, .history = ids}};
          auto ran = runner->RunStep(
              {.shape = MakeShape(pl::Phase::kVerify, p, step_rows, context, opts.exact),
               .work = work,
               .advance = false,
               .ahead = {}});
          if (!ran) return std::unexpected(ran.error().what);
          if (auto acc = runner->slots().Accept(0, step_rows); !acc) return acc;
          if (auto ok = extract_logits(*ran, multi_logits); !ok) return ok;
          const std::size_t row_vocab = baseline[p].size();
          if (multi_logits.size() != static_cast<std::size_t>(step_rows) * row_vocab) {
            return std::unexpected(std::format(
                "verify step returned {} floats, expected {} ({} rows x {} vocab)",
                multi_logits.size(), static_cast<std::size_t>(step_rows) * row_vocab, step_rows,
                row_vocab));
          }
          for (std::uint32_t r = 0; r < step_rows; ++r) {
            const std::uint32_t pos = p + r;
            const std::optional<std::int32_t> target_tok =
                (pos + 1U < opts.tokens) ? std::optional<std::int32_t>{ids[pos + 1U]}
                                         : std::nullopt;
            AccumulateRow(baseline[pos],
                          std::span<const float>(multi_logits).subspan(r * row_vocab, row_vocab),
                          target_tok, kl_sum, kl_max, max_abs_dlogprob, dnll_sum, dnll_count,
                          argmax_matches, hard_mismatches);
            ++compared;
          }
          p += step_rows;
        }
        res.rows_compared = compared;
        res.kl_mean = compared > 0U ? (kl_sum / static_cast<double>(compared)) : 0.0;
        res.kl_max = kl_max;
        res.max_abs_dlogprob = max_abs_dlogprob;
        res.mean_abs_dnll = dnll_count > 0U ? (dnll_sum / static_cast<double>(dnll_count)) : 0.0;
        res.argmax_match_rate =
            compared > 0U ? (static_cast<double>(argmax_matches) / static_cast<double>(compared))
                          : 0.0;
        res.hard_argmax_mismatches = hard_mismatches;
        results.push_back(std::move(res));
      }

      // 3. Steady-state timing pass at fixed `past` to measure plain_ms, c0, c1.
      if (opts.iters > 0U) {
        const std::uint32_t timing_past =
            std::min<std::uint32_t>(runner->slots().positions(0), context - max_verify_rows);
        if (runner->slots().positions(0) != timing_past) {
          if (auto cleared = runner->slots().Clear(0); !cleared) return cleared;
          for (std::uint32_t p = 0; p < timing_past; ++p) {
            const std::span<const std::int32_t> tok(ids.data() + p, 1U);
            std::vector<en::SegmentWork> work{{.tokens = tok, .bytes = {}, .history = ids}};
            auto ran = runner->RunStep({.shape = MakeShape(pl::Phase::kDecode, p, 1U, context, false),
                                        .work = work,
                                        .advance = true,
                                        .ahead = {}});
            if (!ran) return std::unexpected(ran.error().what);
          }
        }
        const auto time_phase = [&](pl::Phase phase, std::uint32_t rows) -> std::expected<double, std::string> {
          const std::span<const std::int32_t> toks(ids.data(), rows);
          std::vector<en::SegmentWork> work{{.tokens = toks, .bytes = {}, .history = ids}};
          const pl::StepShape shape = MakeShape(phase, timing_past, rows, context, opts.exact);
          const auto one = [&]() -> en::Status {
            auto ran = runner->RunStep({.shape = shape, .work = work, .advance = false, .ahead = {}});
            if (!ran) return std::unexpected(ran.error().what);
            if (phase == pl::Phase::kVerify) {
              if (auto disc = runner->slots().DiscardVerify(0); !disc) return disc;
            }
            return {};
          };
          for (std::uint32_t i = 0; i < kWarmupIters; ++i) {
            if (auto ok = one(); !ok) return std::unexpected(ok.error());
          }
          const auto t0 = std::chrono::steady_clock::now();
          for (std::uint32_t i = 0; i < opts.iters; ++i) {
            if (auto ok = one(); !ok) return std::unexpected(ok.error());
          }
          const auto t1 = std::chrono::steady_clock::now();
          const double total_ms =
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          return total_ms / static_cast<double>(opts.iters);
        };

        auto p_ms = time_phase(pl::Phase::kDecode, 1U);
        if (!p_ms) return std::unexpected(p_ms.error());
        plain_ms = *p_ms;

        // OLS fit over draft_width = w - 1 >= 1: ms(w) = c0 + c1 * (w - 1).
        double sum_x = 0.0;
        double sum_y = 0.0;
        std::vector<std::pair<double, double>> pts;
        for (WidthResult& r : results) {
          if (!r.skipped.empty()) continue;
          auto v_ms = time_phase(pl::Phase::kVerify, r.width);
          if (!v_ms) return std::unexpected(v_ms.error());
          r.ms_per_step = *v_ms;
          r.ms_per_row = *v_ms / static_cast<double>(r.width);
          const double x = static_cast<double>(r.width - 1U);
          pts.emplace_back(x, *v_ms);
          sum_x += x;
          sum_y += *v_ms;
        }
        if (pts.size() >= 2U) {
          const double mx = sum_x / static_cast<double>(pts.size());
          const double my = sum_y / static_cast<double>(pts.size());
          double s_xx = 0.0;
          double s_xy = 0.0;
          for (const auto& [x, y] : pts) {
            s_xx += (x - mx) * (x - mx);
            s_xy += (x - mx) * (y - my);
          }
          if (s_xx > 1e-12) {
            fit_c1 = std::max(0.0, s_xy / s_xx);
            fit_c0 = my - (fit_c1 * mx);
            ols_fitted = std::isfinite(fit_c0) && std::isfinite(fit_c1) && fit_c0 > 0.0;
          }
        }
      }
      return {};
    });
  }();

  const auto retired = node.TearDown(entered);
  if (retired) {
    runner.reset();
    backend_owner.reset();
  } else {
    std::ignore = runner.release();
    std::ignore = backend_owner.release();
    std::cerr << "teardown failed: " << retired.error() << "\n";
  }
  std::error_code ec;
  fs::remove_all(scratch, ec);

  if (!run_all) {
    std::cerr << "verify_equiv_check failed: " << run_all.error() << "\n";
    return 1;
  }
  PrintJson(opts, arch, container, plain_ms, fit_c0, fit_c1, ols_fitted, results);
  return 0;
}
