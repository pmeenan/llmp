// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Standalone multi-row verify-equivalence and timing benchmark tool
// (`llmp_verify_equiv_check`).
//
// Loads any v1 artifact through the production `ComponentLlmBuild` +
// `ModelRunner` path, runs teacher-forced 1-row decode (`Phase::kDecode`,
// rows = 1) as the baseline, then runs multi-row verify (`Phase::kVerify`,
// rows = w for each requested width in `--widths`) over the same token
// sequence and compares logits row-by-row:
//   - kl_mean, kl_max: KL(decode || verify) over the active vocabulary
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
#include <array>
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
#include <fstream>
#include <iostream>
#include <limits>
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
#include "config/node_config.h"
#include "engine/model_runner.h"
#include "engine/paged_node.h"
#include "planner/step_shape.h"
#include "runtime/component_build.h"
#include "runtime/model_settings.h"
#include "spec/stored.h"
#include "tokenizer/tokenizer.h"

namespace {

namespace ar = llmp::artifact;
namespace en = llmp::engine;
namespace fs = std::filesystem;
namespace json = llmp::base::json;
namespace pl = llmp::planner;
namespace rt = llmp::runtime;

constexpr double kHardMarginNats = 0.5;
constexpr std::uint32_t kDefaultReadAlign = 256;
constexpr std::uint32_t kWarmupIters = 3;
constexpr std::uint64_t kHostHeadroomBytes = 16ULL << 20U;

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
  bool tokens_given = false;
  std::vector<std::uint32_t> widths{2, 4, 8, 16};
  std::uint32_t iters = 20;
  std::uint32_t context = 4096;
  bool exact = false;
  // Teacher-forced IDs from a file (whitespace-separated) instead of the
  // built-in corpus; --tokens then defaults to all of them.
  std::string ids_path;
  // Per-row scores as JSON lines (decode and each width: the next ID's
  // log-probability, the argmax and its log-probability) from row dump_from.
  std::string dump_path;
  std::uint32_t dump_from = 0;
};

void PrintUsage() {
  std::cerr << "usage: llmp_verify_equiv_check --artifact <path> [options]\n"
            << "  --artifact <path>   path to v1 artifact directory (required)\n"
            << "  --tokens <N>        teacher-forced tokens (default: 256)\n"
            << "  --widths <csv>      verify row widths >= 2 (default: 2,4,8,16)\n"
            << "  --iters <N>         timed iterations per width (default: 20)\n"
            << "  --context <N>       context length cap (default: 4096)\n"
            << "  --exact             use row-invariant exact verify plans (D-092)\n"
            << "  --ids <path>        teacher-forced token IDs (whitespace-separated)\n"
            << "  --dump <path>       per-row scores as JSON lines\n"
            << "  --dump-from <N>     first row dumped (default: 0)\n";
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
      opts.tokens_given = true;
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
    } else if (arg == "--ids") {
      auto v = need_value(arg);
      if (!v) return false;
      opts.ids_path = std::string(*v);
    } else if (arg == "--dump") {
      auto v = need_value(arg);
      if (!v) return false;
      opts.dump_path = std::string(*v);
    } else if (arg == "--dump-from") {
      auto v = need_value(arg);
      if (!v || !ParseU32(*v, opts.dump_from)) return false;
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

pl::StepShape MakeShape(pl::Phase phase, std::uint32_t past, std::uint32_t rows,
                        std::uint32_t context, std::uint32_t read_align, bool exact) {
  pl::StepShape shape;
  shape.read_align = read_align;
  shape.phase = phase;
  shape.row_invariant = exact && phase == pl::Phase::kVerify && rows > 1U;
  const std::uint32_t end = past + rows;
  const std::uint32_t read_cells =
      std::min(context, ((end + read_align - 1U) / read_align) * read_align);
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
  entry.name = "verify-equiv-check";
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
  const std::uint32_t span =
      std::max<std::uint32_t>(1U, std::min<std::uint32_t>(vocab - lo, 8192U));
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  for (std::uint32_t i = 0; i < count; ++i) {
    state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
    ids.push_back(static_cast<std::int32_t>(lo + ((state >> 32U) % span)));
  }
  return ids;
}

double LogSumExp(std::span<const float> v) {
  double m = -INFINITY;
  for (const float x : v) {
    if (std::isfinite(x)) m = std::max(m, static_cast<double>(x));
  }
  if (!std::isfinite(m)) return m;
  double s = 0.0;
  for (const float x : v) {
    if (std::isfinite(x)) s += std::exp(static_cast<double>(x) - m);
  }
  return m + std::log(s);
}

// One row's scores for --dump: the next ID's log-probability, the argmax
// and its log-probability, and the runner-up's.
struct RowScore {
  double target_lp = NAN;
  std::int64_t argmax = -1;
  double argmax_lp = NAN;
  double second_lp = NAN;
};

RowScore ScoreRow(std::span<const float> logits, std::optional<std::int32_t> target) {
  RowScore r;
  const double lse = LogSumExp(logits);
  std::size_t best = 0;
  for (std::size_t j = 1; j < logits.size(); ++j)
    if (logits[j] > logits[best]) best = j;
  double second = -INFINITY;
  for (std::size_t j = 0; j < logits.size(); ++j)
    if (j != best) second = std::max(second, static_cast<double>(logits[j]));
  r.argmax = static_cast<std::int64_t>(best);
  r.argmax_lp = static_cast<double>(logits[best]) - lse;
  r.second_lp = second - lse;
  if (target && *target >= 0 && std::cmp_less(*target, logits.size()))
    r.target_lp = static_cast<double>(logits[static_cast<std::size_t>(*target)]) - lse;
  return r;
}

// A row no step scored (past a width's last whole step) prints nulls.
std::string ScoreJson(const RowScore& r) {
  const auto number = [](double v) {
    return std::isfinite(v) ? std::format("{:.6f}", v) : std::string("null");
  };
  return std::format(R"({{"lp":{},"argmax":{},"argmax_lp":{},"second_lp":{}}})",
                     number(r.target_lp), r.argmax, number(r.argmax_lp), number(r.second_lp));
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

en::Status AccumulateRow(std::span<const float> single, std::span<const float> multi,
                         std::optional<std::int32_t> target_token, double& kl_sum, double& kl_max,
                         double& max_abs_dlogprob, double& dnll_sum, std::uint32_t& dnll_count,
                         std::uint32_t& argmax_matches, std::uint32_t& hard_mismatches) {
  for (std::size_t j = 0; j < single.size(); ++j) {
    if (std::isnan(single[j]) || std::isnan(multi[j])) {
      return std::unexpected(std::format(
          "non-finite NaN logit at vocab index {} (decode={}, verify={})", j, single[j], multi[j]));
    }
  }
  const double lb = LogSumExp(single);
  const double la = LogSumExp(multi);
  if (!std::isfinite(lb) || !std::isfinite(la)) {
    return std::unexpected(std::format("non-finite LogSumExp (decode={}, verify={})", lb, la));
  }
  double kl = 0.0;
  std::size_t ia = 0;
  std::size_t ib = 0;
  for (std::size_t j = 0; j < single.size(); ++j) {
    if (multi[j] > multi[ia]) ia = j;
    if (single[j] > single[ib]) ib = j;
    if (!std::isfinite(single[j]) && !std::isfinite(multi[j])) continue;
    const double lpb = static_cast<double>(single[j]) - lb;
    const double lpa = static_cast<double>(multi[j]) - la;
    const double p = std::exp(lpb);
    if (std::isfinite(single[j]) && !std::isfinite(multi[j]) && p > 0.0) {
      return std::unexpected(
          std::format("verify dropped decode probability support at vocab index {} "
                      "(decode={}, verify={}, p={:.3e})",
                      j, single[j], multi[j], p));
    }
    if (p > 0.0 && std::isfinite(lpa)) {
      kl += p * (lpb - lpa);
    }
    if (std::isfinite(lpb) && std::isfinite(lpa)) {
      max_abs_dlogprob = std::max(max_abs_dlogprob, std::fabs(lpb - lpa));
    }
  }
  if (target_token && *target_token >= 0 &&
      static_cast<std::size_t>(*target_token) < single.size()) {
    const auto idx = static_cast<std::size_t>(*target_token);
    if (std::isfinite(single[idx]) && !std::isfinite(multi[idx])) {
      return std::unexpected(
          std::format("verify dropped decode probability support at target token {} "
                      "(decode={}, verify={})",
                      idx, single[idx], multi[idx]));
    }
    if (std::isfinite(single[idx]) && std::isfinite(multi[idx])) {
      const double lpb = static_cast<double>(single[idx]) - lb;
      const double lpa = static_cast<double>(multi[idx]) - la;
      dnll_sum += std::fabs(lpb - lpa);
      ++dnll_count;
    }
  }
  kl_sum += kl;
  kl_max = std::max(kl_max, kl);
  if (ia == ib) {
    ++argmax_matches;
  } else {
    double second = -INFINITY;
    for (std::size_t j = 0; j < single.size(); ++j) {
      if (j != ib && std::isfinite(single[j])) {
        second = std::max(second, static_cast<double>(single[j]));
      }
    }
    const double margin = static_cast<double>(single[ib]) - second;
    if (margin > kHardMarginNats) ++hard_mismatches;
  }
  return {};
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
  std::vector<std::int32_t> given_ids;
  if (!opts.ids_path.empty()) {
    std::ifstream in(opts.ids_path);
    std::int64_t id = 0;
    while (in >> id) {
      if (id < 0 || id > std::numeric_limits<std::int32_t>::max()) {
        std::cerr << "--ids holds an ID out of range: " << id << "\n";
        return 2;
      }
      given_ids.push_back(static_cast<std::int32_t>(id));
    }
    if (given_ids.size() < 2U || !in.eof()) {
      std::cerr << "--ids must hold at least two whitespace-separated IDs\n";
      return 2;
    }
    if (!opts.tokens_given || opts.tokens > given_ids.size())
      opts.tokens = static_cast<std::uint32_t>(given_ids.size());
  }

  std::error_code path_ec;
  fs::path artifact_dir = fs::weakly_canonical(opts.artifact_path, path_ec);
  if (path_ec) artifact_dir = fs::path(opts.artifact_path).lexically_normal();
  if (!artifact_dir.has_filename()) artifact_dir = artifact_dir.parent_path();

  std::string arch;
  std::string container;
  std::uint32_t context = opts.context;
  {
    auto ta = ar::Artifact::Open(artifact_dir, {.expected_id = {}});
    if (!ta) {
      std::cerr << "open artifact failed: " << ta.error().ToString() << "\n";
      return 1;
    }
    arch = ta->model().architecture;
    container = ta->model().container;
    auto stored = llmp::spec::StoredSpec(*ta);
    if (!stored) {
      std::cerr << "stored spec failed: " << stored.error() << "\n";
      return 1;
    }
    context = std::min<std::uint32_t>(opts.context, stored->stages.front().context);
  }
  if (opts.tokens > context) {
    std::cerr << "tokens (" << opts.tokens << ") exceeds context (" << context << ")\n";
    return 1;
  }
  const std::uint32_t requested_max_w = *std::ranges::max_element(opts.widths);
  const std::uint32_t wanted_max_verify =
      opts.exact ? std::min<std::uint32_t>(requested_max_w, 8U) : requested_max_w;

  const fs::path scratch = fs::temp_directory_path() /
                           std::format("llmp-verify-equiv-{}", static_cast<long>(::getpid()));
  fs::create_directories(scratch);

  en::PagedNode node{{.slot_bytes = en::kSlabSlotBytes}};
  std::shared_ptr<void> keep;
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

    llmp::config::ModelEntry entry;
    entry.name = "verify-equiv-check";
    entry.artifact = artifact_dir.filename().string();

    rt::ModelSettings settings;
    settings.name = entry.name;
    settings.architecture = arch;
    settings.container = container;
    settings.context.value = context;
    settings.prefill_chunk.value = std::max<std::uint32_t>(128U, wanted_max_verify);
    settings.prefill_chunk.source = rt::SettingSource::kOverride;
    settings.max_slots.value = 1;
    settings.speculation.value = false;
    settings.draft_rows.value = 0;
    settings.history_rows.value = wanted_max_verify > 1U ? (wanted_max_verify - 1U) : 0U;
    settings.history_rows.source = rt::SettingSource::kDerived;
    settings.exact_verify.value = opts.exact;
    settings.wave_read_align.value = kDefaultReadAlign;

    const rt::LlmBuild build =
        rt::ComponentLlmBuild(node, artifact_dir.parent_path(), entry, 0, {.chat_assets = true});
    auto parts = build(settings);
    if (!parts) return std::unexpected(parts.error());
    keep = std::move(parts->keep);
    parts->config.slots.spill_directory = scratch;

    const std::uint32_t read_align =
        parts->config.slots.read_align > 0U ? parts->config.slots.read_align : kDefaultReadAlign;
    const std::uint32_t effective_max_verify =
        std::min<std::uint32_t>(parts->config.max_verify_rows, wanted_max_verify);
    const std::uint32_t vocab =
        parts->choice_vocabulary > 0U ? parts->choice_vocabulary : parts->logit_width;
    std::vector<std::int32_t> ids =
        given_ids.empty()
            ? BuildTokenSequence(*parts->target_artifact, vocab,
                                 opts.tokens + std::max<std::uint32_t>(1U, effective_max_verify))
            : given_ids;
    // Rows past --tokens are only ever read by the timing pass.
    ids.resize(opts.tokens + std::max<std::uint32_t>(1U, effective_max_verify), ids.back());

    auto created =
        en::ModelRunner::Create(node, std::move(parts->config), std::move(parts->source), 0, 0);
    if (!created) return std::unexpected(created.error());
    runner = std::move(*created);
    entered.push_back(runner.get());

    if (auto x = runner->Setup(); !x) return x;
    if (auto x =
            node.MapWorkspace(runner->activations_needed(),
                              std::max<std::uint64_t>(runner->pool_needed(), en::kPagedExtent));
        !x) {
      return x;
    }
    const auto fixed = node.catalog().OccupancyOf(node.domain()).Total().value();
    node.SetHostFloor(runner->host_input_bytes() + runner->plan_floor_bytes() + kHostHeadroomBytes);
    if (auto x =
            node.Start(llmp::base::Bytes(fixed + (runner->weights().size() * en::kPagedExtent) +
                                         (4 * node.StateCapacity()) + kHostHeadroomBytes));
        !x) {
      return x;
    }
    if (auto x = runner->Register(); !x) return x;
    node.Run();
    if (auto x = runner->Bind(); !x) return x;
    if (auto x = runner->slots().SelectSlots(std::array<std::uint32_t, 1>{0}); !x) return x;

    return node.WithRequest(
        0, runner->slots().execution(), "verify-equiv-check", [&]() -> en::Status {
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
            const std::span<const std::int32_t> hist(ids.data(), p + 1U);
            std::vector<en::SegmentWork> work{{.tokens = tok, .bytes = {}, .history = hist}};
            auto ran = runner->RunStep(
                {.shape = MakeShape(pl::Phase::kDecode, p, 1U, context, read_align, false),
                 .work = work,
                 .advance = true,
                 .ahead = {}});
            if (!ran) return std::unexpected(ran.error().what);
            if (auto ok = extract_logits(*ran, baseline[p]); !ok) return ok;
            if (baseline[p].empty()) return std::unexpected("decode step produced empty logits");
          }

          const std::size_t row_vocab = baseline[0].size();
          const std::size_t compare_vocab =
              (vocab > 0U && vocab < row_vocab) ? static_cast<std::size_t>(vocab) : row_vocab;

          // 2. Multi-row verify equivalence for each requested width.
          const bool dumping = !opts.dump_path.empty();
          std::vector<std::vector<RowScore>> dumped(dumping ? opts.widths.size() + 1U : 0U);
          if (dumping) {
            dumped[0].resize(opts.tokens);
            for (std::uint32_t pos = opts.dump_from; pos < opts.tokens; ++pos)
              dumped[0][pos] =
                  ScoreRow(std::span<const float>(baseline[pos]).subspan(0, compare_vocab),
                           pos + 1U < opts.tokens ? std::optional<std::int32_t>{ids[pos + 1U]}
                                                  : std::nullopt);
          }
          for (const std::uint32_t w : opts.widths) {
            if (dumping) dumped[1U + results.size()].resize(opts.tokens);
            WidthResult res{};
            res.width = w;
            if (w > effective_max_verify) {
              res.skipped =
                  std::format("width {} exceeds layout verify bound {}", w, effective_max_verify);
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
                while (step_rows > 1U && (p + step_rows + read_align - 1U) / read_align !=
                                             (p + 1U + read_align - 1U) / read_align) {
                  --step_rows;
                }
              }
              const std::span<const std::int32_t> toks(ids.data() + p, step_rows);
              const std::span<const std::int32_t> hist(ids.data(), p + step_rows);
              std::vector<en::SegmentWork> work{{.tokens = toks, .bytes = {}, .history = hist}};
              auto ran = runner->RunStep({.shape = MakeShape(pl::Phase::kVerify, p, step_rows,
                                                             context, read_align, opts.exact),
                                          .work = work,
                                          .advance = false,
                                          .ahead = {}});
              if (!ran) return std::unexpected(ran.error().what);
              if (auto acc = runner->slots().Accept(0, step_rows); !acc) return acc;
              if (auto ok = extract_logits(*ran, multi_logits); !ok) return ok;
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
                if (auto acc_ok = AccumulateRow(
                        std::span<const float>(baseline[pos]).subspan(0, compare_vocab),
                        std::span<const float>(multi_logits).subspan(r * row_vocab, compare_vocab),
                        target_tok, kl_sum, kl_max, max_abs_dlogprob, dnll_sum, dnll_count,
                        argmax_matches, hard_mismatches);
                    !acc_ok) {
                  return std::unexpected(
                      std::format("width {} pos {}: {}", w, pos, acc_ok.error()));
                }
                if (dumping && pos >= opts.dump_from)
                  dumped[1U + results.size()][pos] = ScoreRow(
                      std::span<const float>(multi_logits).subspan(r * row_vocab, compare_vocab),
                      target_tok);
                ++compared;
              }
              p += step_rows;
            }
            res.rows_compared = compared;
            res.kl_mean = compared > 0U ? (kl_sum / static_cast<double>(compared)) : 0.0;
            res.kl_max = kl_max;
            res.max_abs_dlogprob = max_abs_dlogprob;
            res.mean_abs_dnll =
                dnll_count > 0U ? (dnll_sum / static_cast<double>(dnll_count)) : 0.0;
            res.argmax_match_rate =
                compared > 0U
                    ? (static_cast<double>(argmax_matches) / static_cast<double>(compared))
                    : 0.0;
            res.hard_argmax_mismatches = hard_mismatches;
            results.push_back(std::move(res));
          }

          if (dumping) {
            std::ofstream out(opts.dump_path);
            for (std::uint32_t pos = opts.dump_from; pos < opts.tokens; ++pos) {
              std::string line = std::format(R"({{"pos":{},"next":{},"decode":{})", pos,
                                             pos + 1U < opts.tokens ? ids[pos + 1U] : -1,
                                             ScoreJson(dumped[0][pos]));
              for (std::size_t i = 0; i < opts.widths.size(); ++i)
                line += std::format(R"(,"w{}":{})", opts.widths[i], ScoreJson(dumped[1U + i][pos]));
              out << line << "}\n";
            }
            if (!out) return std::unexpected("--dump: the file could not be written");
          }

          // 3. Steady-state timing pass at fixed `past` to measure plain_ms, c0, c1.
          if (opts.iters > 0U) {
            const std::uint32_t max_rows_needed = std::max<std::uint32_t>(1U, effective_max_verify);
            const std::uint32_t timing_past =
                std::min<std::uint32_t>(runner->slots().positions(0), context - max_rows_needed);
            if (runner->slots().positions(0) != timing_past) {
              if (auto cleared = runner->slots().Clear(0); !cleared) return cleared;
              for (std::uint32_t p = 0; p < timing_past; ++p) {
                const std::span<const std::int32_t> tok(ids.data() + p, 1U);
                const std::span<const std::int32_t> hist(ids.data(), p + 1U);
                std::vector<en::SegmentWork> work{{.tokens = tok, .bytes = {}, .history = hist}};
                auto ran = runner->RunStep(
                    {.shape = MakeShape(pl::Phase::kDecode, p, 1U, context, read_align, false),
                     .work = work,
                     .advance = true,
                     .ahead = {}});
                if (!ran) return std::unexpected(ran.error().what);
              }
            }
            const auto time_phase = [&](pl::Phase phase,
                                        std::uint32_t rows) -> std::expected<double, std::string> {
              const std::span<const std::int32_t> toks(ids.data() + timing_past, rows);
              const std::span<const std::int32_t> hist(ids.data(), timing_past + rows);
              std::vector<en::SegmentWork> work{{.tokens = toks, .bytes = {}, .history = hist}};
              const pl::StepShape shape =
                  MakeShape(phase, timing_past, rows, context, read_align, opts.exact);
              const auto one = [&]() -> en::Status {
                auto ran =
                    runner->RunStep({.shape = shape, .work = work, .advance = false, .ahead = {}});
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
              const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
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
    keep.reset();
  } else {
    std::ignore = runner.release();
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
