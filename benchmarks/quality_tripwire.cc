// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared reference-free quality tripwire harness that every served LLM family
// runs unchanged (docs/experiments/m35-quality-tripwires/README.md):
//
// 1. Decode-against-prefill check: prefill a prompt, advance ~1K tokens
//    through decode (teacher-forced for plain models, or speculative
//    draft+verify rollout when a drafter is attached), clear the branch, and
//    rescore the entire sequence by chunked prefill (`BeginScoringPrompt`).
//    Compares every decode/verify logit row against its chunked-prefill row
//    using full-vocabulary KL, top-1 margin (benign vs non-benign flips), and
//    top-10 overlap (`benchmarks/tripwire_metrics.h`).
// 2. Sampler PIT/KS uniformity check on live rollouts: runs non-greedy
//    autoregressive rollouts (speculative when a drafter is attached),
//    computes RandomizedPit for every emitted token against its exact target
//    logit row, and gates with EvaluatePitUniformity + KS p-value.
// 3. Optional `--poison-on-remap` diagnostic mode (`LLMP_POISON_ON_REMAP=1`)
//    to poison discardable extents on every (re)map.
//
// Manual harness, never run directly by CTest.

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <charconv>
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
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/json.h"
#include "config/node_config.h"
#include "execution/sampling.h"
#include "runtime/serving.h"
#include "tokenizer/tokenizer.h"
#include "tripwire_metrics.h"

namespace {

namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace ex = llmp::execution;
namespace rt = llmp::runtime;
namespace json = llmp::base::json;

constexpr std::string_view kDefaultCorpus =
    "In numerical linear algebra and large language model inference, floating-point "
    "summation order affects intermediate activations whenever matrix multiplications "
    "are partitioned across different tile shapes or batch sizes. Prefill processes "
    "hundreds of prompt tokens simultaneously through multi-row matrix-matrix kernels, "
    "while autoregressive decode processes a single token or a small speculative "
    "verification block through matrix-vector kernels. When both paths are implemented "
    "correctly—with matching RoPE frequencies, causal or sliding-window masks, KV cache "
    "layouts, normalization epsilons, and gating recurrences—the resulting logit "
    "distributions stay within a tight, measurable numerical noise floor.\n\n"
    "Consider a compact C++23 implementation of a ring buffer for streaming telemetry:\n"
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
    "};\n\n"
    "Reference-free quality tripwires catch regressions without requiring an external "
    "reference engine. First, decode-against-prefill teacher-forces or decodes a "
    "continuation of roughly one thousand tokens, then clears the KV cache and rescores "
    "the full sequence with chunked prefill. Any divergence in KV quantization, paging "
    "restore, sliding-window ring wrap, recurrent state update, or speculative verify "
    "mask surfaces immediately in full-vocabulary Kullback-Leibler divergence, top-1 "
    "disagreement beyond the benign tie margin, and top-10 set overlap.\n\n"
    "Second, the randomized Probability Integral Transform (PIT) evaluates live "
    "stochastic rollouts directly on the model's filtered sampling distribution. For "
    "each drawn token x with probability p(x), the quantity F(x-) + U * p(x), where U "
    "is an independent Uniform(0, 1) draw, follows Uniform(0, 1) if and only if the "
    "sampler—including temperature scaling, top-k, top-p, min-p, and speculative "
    "draft acceptance/rejection—samples from the exact target distribution. A "
    "two-sided Kolmogorov-Smirnov test detects subtle probability distortion or "
    "out-of-support draws in a few hundred live tokens.\n\n";

struct Options {
  std::string store;
  std::string artifact;
  std::string drafter;
  std::string v1_ids_path;
  std::string mode = "auto";  // auto | teacher | rollout
  std::string bounds_path;
  std::string json_out_path;
  std::string text_file;
  std::uint32_t context = 4096;
  std::uint32_t prefill_chunk = 0;  // 0 = model's default serving recipe
  std::uint32_t prompt_tokens = 64;
  std::uint32_t decode_tokens = 1024;
  std::uint32_t pit_rollouts = 4;
  std::uint32_t pit_tokens = 64;
  float temperature = 0.8F;
  std::uint32_t top_k = 40;
  float top_p = 0.95F;
  float min_p = 0.0F;
  std::uint64_t seed = 20261020ULL;
  double alpha = 1e-4;
  double benign_margin = 0.0;
  bool has_benign_margin = false;
  bool poison_on_remap = false;
  bool add_bos = false;
  std::uint32_t trace_rows = 0;
};

void PrintUsage() {
  std::cerr
      << "usage: llmp_quality_tripwire --artifact <id-or-name> [options]\n"
      << "  --store <dir>             v1 artifact store (default: $LLMP_TEST_V1_STORE or "
         "~/.local/share/llmp/artifacts)\n"
      << "  --artifact <id-or-name>   64-hex artifact ID or name in v1-ids.json\n"
      << "  --drafter <id-or-name>    optional drafter artifact ID or name\n"
      << "  --v1-ids <path>           path to v1-ids.json for name resolution\n"
      << "  --mode <auto|teacher|rollout>  decode mode (default: auto; teacher without drafter, "
         "rollout with drafter)\n"
      << "  --context <N>             context length (default: 4096)\n"
      << "  --prefill-chunk <N>       override prefill_chunk (0 = default serving recipe)\n"
      << "  --prompt-tokens <N>       prompt prefix length (default: 64)\n"
      << "  --decode-tokens <N>       decode-against-prefill tokens (default: 1024; 0 = skip)\n"
      << "  --pit-rollouts <N>        number of live sampled rollouts for PIT/KS (default: 4; 0 = "
         "skip)\n"
      << "  --pit-tokens <N>          tokens per PIT/KS rollout (default: 64)\n"
      << "  --temperature <F>         PIT/KS sampling temperature (default: 0.8)\n"
      << "  --top-k <N>               PIT/KS top-k (default: 40)\n"
      << "  --top-p <F>               PIT/KS top-p (default: 0.95)\n"
      << "  --min-p <F>               PIT/KS min-p (default: 0.0)\n"
      << "  --seed <U64>              base RNG seed (default: 20261020)\n"
      << "  --alpha <F>               KS significance level (default: 1e-4)\n"
      << "  --benign-margin <F>       benign top-1 margin threshold (default: 0.0, or from "
         "--bounds)\n"
      << "  --bounds <file.json>      declared TripwireBounds JSON to gate pass/fail\n"
      << "  --poison-on-remap         enable LLMP_POISON_ON_REMAP=1 diagnostic mode\n"
      << "  --add-bos                 apply the tokenizer's declared BOS/EOS postprocessor\n"
      << "  --trace-rows <N>          print first N and top-N worst KL decode rows (default: 0)\n"
      << "  --text-file <path>        optional text file for prompt/teacher tokens\n"
      << "  --json-out <path>         write machine-readable JSON report\n";
}

bool ParseU32(std::string_view s, std::uint32_t& out) {
  std::uint32_t val = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
  out = val;
  return true;
}

bool ParseU64(std::string_view s, std::uint64_t& out) {
  std::uint64_t val = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
  out = val;
  return true;
}

bool ParseDouble(std::string_view s, double& out) {
  std::string copy(s);
  char* end = nullptr;
  const double val = std::strtod(copy.c_str(), &end);
  if (end == copy.c_str() || *end != '\0' || !std::isfinite(val)) return false;
  out = val;
  return true;
}

bool IsHex64(std::string_view s) {
  if (s.size() != 64) return false;
  for (const char c : s) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    if (!ok) return false;
  }
  return true;
}

std::optional<std::string> ReadFileText(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string DefaultStorePath() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): single-threaded CLI startup
  if (const char* env = std::getenv("LLMP_TEST_V1_STORE"); env != nullptr && env[0] != '\0') {
    return env;
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe): single-threaded CLI startup
  if (const char* models = std::getenv("LLMP_TEST_MODELS");
      models != nullptr && models[0] != '\0') {
    return (fs::path(models) / "artifacts").string();
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe): single-threaded CLI startup
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return (fs::path(home) / ".local" / "share" / "llmp" / "artifacts").string();
  }
  return "";
}

std::string DefaultV1IdsPath() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): single-threaded CLI startup
  if (const char* data = std::getenv("LLMP_TEST_DATA"); data != nullptr && data[0] != '\0') {
    const fs::path p = fs::path(data) / "v1_frozen" / "v1-ids.json";
    if (fs::exists(p)) return p.string();
  }
  for (const char* candidate :
       {"tests/unit/data/v1_frozen/v1-ids.json", "../tests/unit/data/v1_frozen/v1-ids.json",
        "../../tests/unit/data/v1_frozen/v1-ids.json"}) {
    if (fs::exists(candidate)) return candidate;
  }
  return "";
}

std::expected<std::string, std::string> ResolveArtifactId(std::string_view spec,
                                                          std::string_view v1_ids_path) {
  if (IsHex64(spec)) return std::string(spec);
  if (v1_ids_path.empty()) {
    return std::unexpected(
        std::format("artifact '{}' is not a 64-hex ID and no v1-ids.json was found", spec));
  }
  const auto text = ReadFileText(fs::path(v1_ids_path));
  if (!text) {
    return std::unexpected(std::format("failed to read v1-ids file '{}'", v1_ids_path));
  }
  auto doc = json::Parse(*text);
  if (!doc) return std::unexpected(doc.error().ToString());
  const auto names = doc->root().find("names");
  const auto artifacts = doc->root().find("artifacts");
  if (!names || !names->is_object() || !artifacts || !artifacts->is_object()) {
    return std::unexpected("v1-ids.json missing 'names' or 'artifacts' object");
  }
  for (std::size_t i = 0; i < names->size(); ++i) {
    if (names->member(i).is_string() && names->member(i).string() == spec) {
      const auto found = artifacts->find(names->key(i));
      if (found && found->is_string()) {
        return std::string(found->string());
      }
    }
  }
  return std::unexpected(std::format("artifact name '{}' not found in '{}'", spec, v1_ids_path));
}

std::expected<Options, std::string> ParseArgs(int argc, char** argv) {
  Options opts;
  opts.store = DefaultStorePath();
  opts.v1_ids_path = DefaultV1IdsPath();

  auto need_val = [&](int& i,
                      std::string_view flag) -> std::expected<std::string_view, std::string> {
    if (i + 1 >= argc) return std::unexpected(std::format("missing value for {}", flag));
    return std::string_view(argv[++i]);
  };

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      PrintUsage();
      std::exit(0);
    } else if (arg == "--store") {
      auto v = need_val(i, arg);
      if (!v) return std::unexpected(v.error());
      opts.store = std::string(*v);
    } else if (arg == "--artifact") {
      auto v = need_val(i, arg);
      if (!v) return std::unexpected(v.error());
      opts.artifact = std::string(*v);
    } else if (arg == "--drafter") {
      auto v = need_val(i, arg);
      if (!v) return std::unexpected(v.error());
      opts.drafter = std::string(*v);
    } else if (arg == "--v1-ids") {
      auto v = need_val(i, arg);
      if (!v) return std::unexpected(v.error());
      opts.v1_ids_path = std::string(*v);
    } else if (arg == "--mode") {
      auto v = need_val(i, arg);
      if (!v) return std::unexpected(v.error());
      if (*v != "auto" && *v != "teacher" && *v != "rollout") {
        return std::unexpected(std::format("invalid --mode '{}'", *v));
      }
      opts.mode = std::string(*v);
    } else if (arg == "--bounds") {
      auto v = need_val(i, arg);
      if (!v) return std::unexpected(v.error());
      opts.bounds_path = std::string(*v);
    } else if (arg == "--json-out") {
      auto v = need_val(i, arg);
      if (!v) return std::unexpected(v.error());
      opts.json_out_path = std::string(*v);
    } else if (arg == "--text-file") {
      auto v = need_val(i, arg);
      if (!v) return std::unexpected(v.error());
      opts.text_file = std::string(*v);
    } else if (arg == "--context") {
      auto v = need_val(i, arg);
      if (!v || !ParseU32(*v, opts.context) || opts.context < 64) {
        return std::unexpected("invalid --context");
      }
    } else if (arg == "--prefill-chunk") {
      auto v = need_val(i, arg);
      if (!v || !ParseU32(*v, opts.prefill_chunk)) {
        return std::unexpected("invalid --prefill-chunk");
      }
    } else if (arg == "--prompt-tokens") {
      auto v = need_val(i, arg);
      if (!v || !ParseU32(*v, opts.prompt_tokens) || opts.prompt_tokens < 4) {
        return std::unexpected("invalid --prompt-tokens");
      }
    } else if (arg == "--decode-tokens") {
      auto v = need_val(i, arg);
      if (!v || !ParseU32(*v, opts.decode_tokens)) {
        return std::unexpected("invalid --decode-tokens");
      }
    } else if (arg == "--pit-rollouts") {
      auto v = need_val(i, arg);
      if (!v || !ParseU32(*v, opts.pit_rollouts)) {
        return std::unexpected("invalid --pit-rollouts");
      }
    } else if (arg == "--pit-tokens") {
      auto v = need_val(i, arg);
      if (!v || !ParseU32(*v, opts.pit_tokens)) {
        return std::unexpected("invalid --pit-tokens");
      }
    } else if (arg == "--temperature") {
      auto v = need_val(i, arg);
      double d = 0.0;
      if (!v || !ParseDouble(*v, d) || d <= 0.0) return std::unexpected("invalid --temperature");
      opts.temperature = static_cast<float>(d);
    } else if (arg == "--top-k") {
      auto v = need_val(i, arg);
      if (!v || !ParseU32(*v, opts.top_k)) return std::unexpected("invalid --top-k");
    } else if (arg == "--top-p") {
      auto v = need_val(i, arg);
      double d = 0.0;
      if (!v || !ParseDouble(*v, d) || d <= 0.0 || d > 1.0) {
        return std::unexpected("invalid --top-p");
      }
      opts.top_p = static_cast<float>(d);
    } else if (arg == "--min-p") {
      auto v = need_val(i, arg);
      double d = 0.0;
      if (!v || !ParseDouble(*v, d) || d < 0.0 || d > 1.0) {
        return std::unexpected("invalid --min-p");
      }
      opts.min_p = static_cast<float>(d);
    } else if (arg == "--seed") {
      auto v = need_val(i, arg);
      if (!v || !ParseU64(*v, opts.seed)) return std::unexpected("invalid --seed");
    } else if (arg == "--alpha") {
      auto v = need_val(i, arg);
      if (!v || !ParseDouble(*v, opts.alpha) || opts.alpha <= 0.0 || opts.alpha >= 1.0) {
        return std::unexpected("invalid --alpha");
      }
    } else if (arg == "--benign-margin") {
      auto v = need_val(i, arg);
      if (!v || !ParseDouble(*v, opts.benign_margin) || opts.benign_margin < 0.0) {
        return std::unexpected("invalid --benign-margin");
      }
      opts.has_benign_margin = true;
    } else if (arg == "--poison-on-remap") {
      opts.poison_on_remap = true;
    } else if (arg == "--add-bos") {
      opts.add_bos = true;
    } else if (arg == "--trace-rows") {
      auto v = need_val(i, arg);
      if (!v || !ParseU32(*v, opts.trace_rows)) return std::unexpected("invalid --trace-rows");
    } else {
      return std::unexpected(std::format("unknown argument '{}'", arg));
    }
  }
  if (opts.artifact.empty()) return std::unexpected("--artifact is required");
  if (opts.store.empty()) return std::unexpected("--store could not be determined");
  return opts;
}

std::expected<std::vector<std::int32_t>, std::string> BuildCorpusTokens(const rt::Llm& model,
                                                                        std::string_view base_text,
                                                                        std::size_t needed,
                                                                        bool add_bos) {
  std::vector<llmp::tokenizer::TokenId> tokens;
  std::string text;
  std::size_t section = 1;
  const llmp::tokenizer::EncodeOptions enc_opts{.add_bos_eos = add_bos};
  while (tokens.size() < needed) {
    text += std::format("Section {}:\n", section++);
    text.append(base_text);
    tokens.clear();
    if (auto enc = model.tokenizer().Encode(text, enc_opts, tokens); !enc) {
      return std::unexpected(std::format("tokenizer encode failed: {}", enc.error().ToString()));
    }
    if (tokens.empty()) {
      return std::unexpected("tokenizer produced zero tokens for corpus");
    }
  }
  std::vector<std::int32_t> out(tokens.begin(),
                                tokens.begin() + static_cast<std::ptrdiff_t>(needed));
  return out;
}

std::expected<std::vector<float>, std::string> PrefillPrompt(rt::Llm::Branch& branch,
                                                             std::span<const std::int32_t> prompt) {
  if (auto cleared = branch.Clear(); !cleared) return std::unexpected(cleared.error());
  auto begun = branch.BeginPrompt(prompt);
  if (!begun) return std::unexpected(begun.error());
  auto session = std::move(*begun);
  while (!session->done()) {
    if (auto adv = session->Advance(); !adv) {
      session->Cancel();
      (void)session->Finish();
      return std::unexpected(adv.error());
    }
  }
  std::vector<float> last = session->last();
  if (auto fin = session->Finish(); !fin) return std::unexpected(fin.error());
  return last;
}

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (const char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      default:
        out.push_back(c);
        break;
    }
  }
  out.push_back('"');
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  umask(0077);
  auto parsed = ParseArgs(argc, argv);
  if (!parsed) {
    std::cerr << "error: " << parsed.error() << '\n';
    PrintUsage();
    return 2;
  }
  const Options opts = *parsed;

  if (opts.poison_on_remap) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): single-threaded before Server::Start
    setenv("LLMP_POISON_ON_REMAP", "1", 1);
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe): single-threaded read
  const char* poison_env = std::getenv("LLMP_POISON_ON_REMAP");
  const bool poison_active = poison_env != nullptr && std::string_view(poison_env) == "1";

  const auto artifact_id = ResolveArtifactId(opts.artifact, opts.v1_ids_path);
  if (!artifact_id) {
    std::cerr << "error: " << artifact_id.error() << '\n';
    return 2;
  }
  std::string drafter_id;
  if (!opts.drafter.empty()) {
    auto resolved = ResolveArtifactId(opts.drafter, opts.v1_ids_path);
    if (!resolved) {
      std::cerr << "error: " << resolved.error() << '\n';
      return 2;
    }
    drafter_id = *resolved;
  }

  std::optional<ex::TripwireBounds> declared_bounds;
  if (!opts.bounds_path.empty()) {
    const auto text = ReadFileText(opts.bounds_path);
    if (!text) {
      std::cerr << "error: failed to read bounds file '" << opts.bounds_path << "'\n";
      return 2;
    }
    auto b = ex::ParseTripwireBoundsJson(*text);
    if (!b) {
      std::cerr << "error: " << b.error() << '\n';
      return 2;
    }
    declared_bounds = *b;
  }
  const double benign_margin = opts.has_benign_margin
                                   ? opts.benign_margin
                                   : (declared_bounds ? declared_bounds->benign_top1_margin : 0.0);

  std::string corpus_text(kDefaultCorpus);
  if (!opts.text_file.empty()) {
    auto loaded = ReadFileText(opts.text_file);
    if (!loaded || loaded->empty()) {
      std::cerr << "error: failed to read non-empty --text-file '" << opts.text_file << "'\n";
      return 2;
    }
    corpus_text = std::move(*loaded);
  }

  // Create scratch directory for spill/state.
  const fs::path tmp_base = fs::temp_directory_path();
  std::string scratch_tmpl = (tmp_base / "llmp-tripwire-XXXXXX").string();
  if (mkdtemp(scratch_tmpl.data()) == nullptr) {
    std::cerr << "error: mkdtemp failed\n";
    return 1;
  }
  const fs::path scratch(scratch_tmpl);
  cfg::RuntimeRoles roles;
  roles.installed = opts.store;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  std::error_code ec;
  fs::create_directories(roles.spill, ec);
  fs::create_directories(roles.state, ec);
  (void)chmod(roles.spill.c_str(), 0700);
  (void)chmod(roles.state.c_str(), 0700);

  cfg::NodeConfig config;
  cfg::ModelEntry entry;
  entry.name = "tripwire";
  entry.artifact = *artifact_id;
  if (!drafter_id.empty()) entry.drafter = drafter_id;
  entry.overrides["context"] = static_cast<std::int64_t>(opts.context);
  entry.overrides["max_slots"] = std::int64_t{1};
  if (opts.prefill_chunk > 0) {
    entry.overrides["prefill_chunk"] = static_cast<std::int64_t>(opts.prefill_chunk);
  }
  config.models.push_back(std::move(entry));

  std::FILE* log_file = std::tmpfile();
  rt::ServingOptions serving_opts;
  auto server = std::make_unique<rt::Server>(config, roles, serving_opts, log_file);

  auto cleanup = [&](bool uncertain) {
    if (!uncertain && server) {
      if (auto retired = server->TearDown(); !retired) {
        std::cerr << "warning: server teardown failed: " << retired.error() << '\n';
        std::ignore = server.release();
      }
    } else if (uncertain && server) {
      std::ignore = server.release();
    }
    if (log_file != nullptr) (void)std::fclose(log_file);
    std::error_code rm_ec;
    fs::remove_all(scratch, rm_ec);
  };

  if (auto started = server->Start(true); !started) {
    std::cerr << "error: server start failed: " << started.error() << '\n';
    cleanup(false);
    return 1;
  }

  auto* model = dynamic_cast<rt::Llm*>(server->Find("tripwire"));
  if (model == nullptr) {
    std::cerr << "error: model 'tripwire' is not a served LLM\n";
    cleanup(false);
    return 1;
  }

  rt::SwapParts activation;
  if (auto active = server->Activate(*model, activation); !active) {
    std::cerr << "error: model activation failed: " << active.error() << '\n';
    cleanup(false);
    return 1;
  }
  auto branch_exp = model->branch(0);
  if (!branch_exp) {
    std::cerr << "error: branch(0) failed: " << branch_exp.error() << '\n';
    cleanup(false);
    return 1;
  }
  rt::Llm::Branch* branch = *branch_exp;
  std::array<rt::Llm::Branch*, 1> selected{branch};
  if (auto sel = server->SelectRequestBranches(*model, selected); !sel) {
    std::cerr << "error: SelectRequestBranches failed: " << sel.error() << '\n';
    cleanup(false);
    return 1;
  }

  const std::size_t vocab =
      model->choice_vocabulary() != 0 ? model->choice_vocabulary() : model->logit_width();
  const std::size_t needed_tokens = std::max<std::size_t>(
      std::size_t{opts.prompt_tokens} + std::size_t{opts.decode_tokens} + 16,
      std::size_t{opts.prompt_tokens} + (std::size_t{opts.pit_rollouts} * 16) + 64);
  if (std::size_t{opts.prompt_tokens} + std::size_t{opts.decode_tokens} + 2 >= opts.context) {
    std::cerr << "error: prompt_tokens + decode_tokens + 2 must be < context\n";
    cleanup(false);
    return 2;
  }

  const auto corpus = BuildCorpusTokens(*model, corpus_text, needed_tokens, opts.add_bos);
  if (!corpus) {
    std::cerr << "error: " << corpus.error() << '\n';
    cleanup(false);
    return 1;
  }

  const std::string effective_mode =
      opts.mode == "auto" ? (drafter_id.empty() ? "teacher" : "rollout") : opts.mode;

  std::printf(
      "tripwire artifact=%s (%s) drafter=%s vocab=%zu context=%u prefill_chunk=%u "
      "mode=%s poison_on_remap=%s\n",
      opts.artifact.c_str(), artifact_id->substr(0, 12).c_str(),
      drafter_id.empty() ? "none" : drafter_id.substr(0, 12).c_str(), vocab, opts.context,
      model->settings().prefill_chunk.value, effective_mode.c_str(), poison_active ? "on" : "off");

  bool all_passed = true;

  // -------------------------------------------------------------------------
  // 1. Decode-against-prefill check
  // -------------------------------------------------------------------------
  bool ran_decode_check = false;
  ex::SequenceTripwireSummary decode_summary;
  ex::TripwireBounds derived_bounds;
  std::uint64_t decode_drafted = 0;
  std::uint64_t decode_accepted = 0;
  std::uint64_t decode_steps = 0;
  bool decode_passed = true;

  if (opts.decode_tokens > 0) {
    ran_decode_check = true;
    const std::span<const std::int32_t> prompt(corpus->data(), opts.prompt_tokens);
    const std::span<const std::int32_t> teacher_span(corpus->data() + opts.prompt_tokens,
                                                     opts.decode_tokens + 1);

    auto last = PrefillPrompt(*branch, prompt);
    if (!last) {
      std::cerr << "error: prefill failed: " << last.error() << '\n';
      cleanup(true);
      return 1;
    }

    // Collect decode/verify logit rows for steps 1..decode_tokens (step 0 is the
    // prompt prefill's last row, not a decode step).
    std::vector<std::vector<float>> decode_rows;
    decode_rows.reserve(opts.decode_tokens);
    std::size_t step_seen = 0;

    rt::GenerateOptions gen_opts;
    gen_opts.max_tokens = opts.decode_tokens + 1;
    gen_opts.stop = false;
    gen_opts.keep_logits = false;
    if (effective_mode == "teacher") {
      gen_opts.teacher = teacher_span;
    }
    gen_opts.on_logits = [&](std::int32_t, std::span<const float> row) -> bool {
      const auto vrow = ex::VocabularyRow(row, vocab);
      if (step_seen >= 1 && decode_rows.size() < opts.decode_tokens) {
        decode_rows.emplace_back(vrow.begin(), vrow.end());
      }
      ++step_seen;
      return true;
    };

    rt::Generation gen;
    if (auto ran = branch->Generate(*last, gen_opts, gen); !ran) {
      std::cerr << "error: decode-against-prefill generation failed: " << ran.error() << '\n';
      cleanup(true);
      return 1;
    }
    decode_drafted = gen.drafted;
    decode_accepted = gen.accepted;
    decode_steps = gen.steps;

    if (decode_rows.size() != opts.decode_tokens || gen.tokens.size() < opts.decode_tokens + 1) {
      std::cerr << std::format("error: expected {} decode rows, got {} (tokens={})\n",
                               opts.decode_tokens, decode_rows.size(), gen.tokens.size());
      cleanup(false);
      return 1;
    }

    // Build full sequence [prompt..., gen.tokens[0..decode_tokens]] and rescore
    // from an empty KV cache via chunked prefill.
    std::vector<std::int32_t> full_seq;
    full_seq.reserve(prompt.size() + opts.decode_tokens + 1);
    full_seq.insert(full_seq.end(), prompt.begin(), prompt.end());
    full_seq.insert(full_seq.end(), gen.tokens.begin(),
                    gen.tokens.begin() + static_cast<std::ptrdiff_t>(opts.decode_tokens + 1));

    if (auto cleared = branch->Clear(); !cleared) {
      std::cerr << "error: branch clear failed: " << cleared.error() << '\n';
      cleanup(false);
      return 1;
    }

    std::vector<ex::RowTripwireMetrics> row_metrics;
    row_metrics.reserve(opts.decode_tokens);
    std::size_t score_pos = 1;  // BeginScoringPrompt emits j = 1 .. full_seq.size() - 1
    std::string compare_err;

    auto scoring = branch->BeginScoringPrompt(
        full_seq,
        [&](std::int32_t token_id, std::span<const float> prefill_row) -> bool {
          const std::size_t j = score_pos++;
          if (j >= prompt.size() + 1 && j <= prompt.size() + opts.decode_tokens) {
            const std::size_t k = j - prompt.size() - 1;  // 0 .. decode_tokens - 1
            if (token_id != gen.tokens[k + 1]) {
              compare_err = std::format(
                  "scoring alignment mismatch at j={}: scored token {} != decode token {}", j,
                  token_id, gen.tokens[k + 1]);
              return false;
            }
            const auto cmp = ex::CompareLogitRow(prefill_row, decode_rows[k], vocab);
            if (!cmp) {
              compare_err = std::format("CompareLogitRow failed at row {}: {}", k,
                                        ex::SamplingErrorName(cmp.error()));
              return false;
            }
            row_metrics.push_back(*cmp);
          }
          return true;
        },
        /*reuse=*/false);
    if (!scoring) {
      std::cerr << "error: BeginScoringPrompt failed: " << scoring.error() << '\n';
      cleanup(true);
      return 1;
    }
    auto score_session = std::move(*scoring);
    while (!score_session->done()) {
      if (auto adv = score_session->Advance(); !adv) {
        score_session->Cancel();
        (void)score_session->Finish();
        std::cerr << "error: scoring advance failed: " << adv.error() << '\n';
        cleanup(true);
        return 1;
      }
    }
    if (auto fin = score_session->Finish(); !fin) {
      std::cerr << "error: scoring finish failed: " << fin.error() << '\n';
      cleanup(true);
      return 1;
    }
    // Release decode logit buffer promptly.
    decode_rows.clear();
    decode_rows.shrink_to_fit();

    if (!compare_err.empty()) {
      std::cerr << "error: " << compare_err << '\n';
      cleanup(false);
      return 1;
    }
    if (row_metrics.size() != opts.decode_tokens) {
      std::cerr << std::format("error: compared {} rows, expected {}\n", row_metrics.size(),
                               opts.decode_tokens);
      cleanup(false);
      return 1;
    }

    auto sum = ex::SummarizeTripwireRows(row_metrics, benign_margin);
    if (!sum) {
      std::cerr << "error: SummarizeTripwireRows failed: " << ex::SamplingErrorName(sum.error())
                << '\n';
      cleanup(false);
      return 1;
    }
    decode_summary = *sum;
    derived_bounds = ex::DeriveThreeWayBounds(decode_summary, 2.0);
    if (declared_bounds) {
      decode_passed = decode_summary.passed(*declared_bounds);
      all_passed = all_passed && decode_passed;
    }

    std::printf(
        "decode_vs_prefill: rows=%zu mean_kl=%.6e max_kl=%.6e mean_top10=%.4f min_top10=%.4f "
        "top1_flips=%zu (benign=%zu non_benign=%zu benign_margin=%.4g max_flipped_margin=%.4g) "
        "steps=%llu drafted=%llu accepted=%llu status=%s\n",
        decode_summary.rows, decode_summary.mean_kl, decode_summary.max_kl,
        decode_summary.mean_top10_overlap, decode_summary.min_top10_overlap,
        decode_summary.total_top1_flips, decode_summary.benign_top1_flips,
        decode_summary.non_benign_top1_flips, benign_margin, decode_summary.max_flipped_ref_margin,
        static_cast<unsigned long long>(decode_steps),
        static_cast<unsigned long long>(decode_drafted),
        static_cast<unsigned long long>(decode_accepted),
        declared_bounds ? (decode_passed ? "PASS" : "FAIL") : "RECORDED");
    std::printf("derived_bounds(2x): %s\n", ex::FormatTripwireBoundsJson(derived_bounds).c_str());
    if (opts.trace_rows > 0) {
      const std::size_t n = std::min<std::size_t>(opts.trace_rows, row_metrics.size());
      std::printf("trace_first_%zu:\n", n);
      for (std::size_t k = 0; k < n; ++k) {
        const auto& m = row_metrics[k];
        std::printf("  k=%4zu pos=%4zu kl=%.6e top10=%.2f ref_top1=%d cand_top1=%d margin=%.4g\n",
                    k, prompt.size() + k, m.kl_divergence, m.top10_overlap, m.ref_top1, m.cand_top1,
                    m.ref_top1_margin);
      }
      std::vector<std::size_t> order(row_metrics.size());
      for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
      std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n), order.end(),
                        [&](std::size_t a, std::size_t b) {
                          return row_metrics[a].kl_divergence > row_metrics[b].kl_divergence;
                        });
      std::printf("trace_worst_%zu:\n", n);
      for (std::size_t i = 0; i < n; ++i) {
        const std::size_t k = order[i];
        const auto& m = row_metrics[k];
        std::printf("  k=%4zu pos=%4zu kl=%.6e top10=%.2f ref_top1=%d cand_top1=%d margin=%.4g\n",
                    k, prompt.size() + k, m.kl_divergence, m.top10_overlap, m.ref_top1, m.cand_top1,
                    m.ref_top1_margin);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. Sampler PIT/KS uniformity check on live rollouts
  // -------------------------------------------------------------------------
  bool ran_pit_check = false;
  ex::PitKsReport pit_report;
  double pit_pvalue = 1.0;
  std::uint64_t pit_drafted = 0;
  std::uint64_t pit_accepted = 0;
  std::uint64_t pit_steps = 0;

  if (opts.pit_rollouts > 0 && opts.pit_tokens > 0) {
    ran_pit_check = true;
    const ex::SamplingParams sparams{
        .temperature = opts.temperature,
        .top_k = opts.top_k,
        .top_p = opts.top_p,
        .min_p = opts.min_p,
    };

    std::vector<double> pit_values;
    pit_values.reserve(std::size_t{opts.pit_rollouts} * std::size_t{opts.pit_tokens});
    std::size_t out_of_support = 0;
    std::vector<ex::SamplingCandidate> pit_scratch;

    for (std::uint32_t r = 0; r < opts.pit_rollouts; ++r) {
      const std::size_t offset = std::size_t{r} * 16;
      const std::span<const std::int32_t> prompt(corpus->data() + offset, opts.prompt_tokens);
      auto last = PrefillPrompt(*branch, prompt);
      if (!last) {
        std::cerr << "error: PIT rollout " << r << " prefill failed: " << last.error() << '\n';
        cleanup(true);
        return 1;
      }

      std::uint64_t pos = 0;
      rt::GenerateOptions pit_opts;
      pit_opts.max_tokens = opts.pit_tokens;
      pit_opts.stop = false;
      pit_opts.keep_logits = false;
      pit_opts.sampling = sparams;
      pit_opts.seed = opts.seed + r;
      pit_opts.on_logits = [&](std::int32_t token, std::span<const float> row) -> bool {
        const auto vrow = ex::VocabularyRow(row, vocab);
        const ex::SamplingKey key{.seed = pit_opts.seed, .stream = r, .position = pos++};
        const auto pit = ex::RandomizedPit(vrow, token, sparams, key, pit_scratch);
        if (!pit) {
          ++out_of_support;
        } else {
          pit_values.push_back(*pit);
        }
        return true;
      };

      rt::Generation pit_gen;
      if (auto ran = branch->Generate(*last, pit_opts, pit_gen); !ran) {
        std::cerr << "error: PIT rollout " << r << " generation failed: " << ran.error() << '\n';
        cleanup(true);
        return 1;
      }
      pit_drafted += pit_gen.drafted;
      pit_accepted += pit_gen.accepted;
      pit_steps += pit_gen.steps;
    }

    pit_report = ex::EvaluatePitUniformity(pit_values, out_of_support, opts.alpha);
    pit_pvalue = ex::KolmogorovSmirnovPValue(pit_report.ks_statistic, pit_report.samples);
    all_passed = all_passed && pit_report.passed;

    std::printf(
        "sampler_pit_ks: samples=%zu out_of_support=%zu ks=%.6f bound=%.6f (alpha=%.2g) "
        "p_value=%.6f steps=%llu drafted=%llu accepted=%llu status=%s\n",
        pit_report.samples, pit_report.out_of_support, pit_report.ks_statistic, pit_report.bound,
        opts.alpha, pit_pvalue, static_cast<unsigned long long>(pit_steps),
        static_cast<unsigned long long>(pit_drafted), static_cast<unsigned long long>(pit_accepted),
        pit_report.passed ? "PASS" : "FAIL");
  }

  if (!opts.json_out_path.empty()) {
    std::ofstream out(opts.json_out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
      std::cerr << "error: failed to write --json-out '" << opts.json_out_path << "'\n";
      cleanup(false);
      return 1;
    }
    out << "{\n"
        << "  \"artifact\": " << JsonEscape(opts.artifact) << ",\n"
        << "  \"artifact_id\": " << JsonEscape(*artifact_id) << ",\n"
        << "  \"drafter\": " << JsonEscape(opts.drafter) << ",\n"
        << "  \"drafter_id\": " << JsonEscape(drafter_id) << ",\n"
        << "  \"vocab\": " << vocab << ",\n"
        << "  \"context\": " << opts.context << ",\n"
        << "  \"prefill_chunk\": " << model->settings().prefill_chunk.value << ",\n"
        << "  \"mode\": " << JsonEscape(effective_mode) << ",\n"
        << "  \"poison_on_remap\": " << (poison_active ? "true" : "false") << ",\n";
    if (ran_decode_check) {
      out << "  \"decode_vs_prefill\": {\n"
          << "    \"rows\": " << decode_summary.rows << ",\n"
          << std::format("    \"mean_kl\": {:.12g},\n", decode_summary.mean_kl)
          << std::format("    \"max_kl\": {:.12g},\n", decode_summary.max_kl)
          << std::format("    \"mean_top10_overlap\": {:.12g},\n",
                         decode_summary.mean_top10_overlap)
          << std::format("    \"min_top10_overlap\": {:.12g},\n", decode_summary.min_top10_overlap)
          << "    \"total_top1_flips\": " << decode_summary.total_top1_flips << ",\n"
          << "    \"benign_top1_flips\": " << decode_summary.benign_top1_flips << ",\n"
          << "    \"non_benign_top1_flips\": " << decode_summary.non_benign_top1_flips << ",\n"
          << std::format("    \"benign_top1_margin\": {:.12g},\n", benign_margin)
          << std::format("    \"max_flipped_ref_margin\": {:.12g},\n",
                         decode_summary.max_flipped_ref_margin)
          << "    \"steps\": " << decode_steps << ",\n"
          << "    \"drafted\": " << decode_drafted << ",\n"
          << "    \"accepted\": " << decode_accepted << ",\n"
          << "    \"passed\": " << (decode_passed ? "true" : "false") << ",\n"
          << "    \"derived_bounds_2x\": " << ex::FormatTripwireBoundsJson(derived_bounds) << "\n"
          << "  },\n";
    }
    if (ran_pit_check) {
      out << "  \"sampler_pit_ks\": {\n"
          << "    \"samples\": " << pit_report.samples << ",\n"
          << "    \"out_of_support\": " << pit_report.out_of_support << ",\n"
          << std::format("    \"ks_statistic\": {:.12g},\n", pit_report.ks_statistic)
          << std::format("    \"bound\": {:.12g},\n", pit_report.bound)
          << std::format("    \"alpha\": {:.12g},\n", opts.alpha)
          << std::format("    \"p_value\": {:.12g},\n", pit_pvalue)
          << std::format("    \"temperature\": {:.6g},\n", opts.temperature)
          << "    \"top_k\": " << opts.top_k << ",\n"
          << std::format("    \"top_p\": {:.6g},\n", opts.top_p)
          << std::format("    \"min_p\": {:.6g},\n", opts.min_p) << "    \"steps\": " << pit_steps
          << ",\n"
          << "    \"drafted\": " << pit_drafted << ",\n"
          << "    \"accepted\": " << pit_accepted << ",\n"
          << "    \"passed\": " << (pit_report.passed ? "true" : "false") << "\n"
          << "  },\n";
    }
    out << "  \"passed\": " << (all_passed ? "true" : "false") << "\n"
        << "}\n";
  }

  cleanup(false);
  return all_passed ? 0 : 1;
}
