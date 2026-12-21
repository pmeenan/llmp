// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/bench_cmd.h"

#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "cli/chat_cmd.h"
#include "cli/cli.h"
#include "config/node_config.h"

namespace llmp::cli {
namespace {

constexpr std::size_t kMaxHttpResponseBytes = std::size_t{16} << 20U;
constexpr std::string_view kDefaultEndpoint = "http://127.0.0.1:8114";

constexpr std::string_view kBenchHelp =
    "Usage: llmp bench [model] [--prompt-tokens N] [--max-tokens N] [--repeats N]\n"
    "                  [--endpoint URL] [--api-key KEY] [--ca-cert PATH] [--json] [--help]\n"
    "\n"
    "Quick local prefill/decode sanity benchmark over streaming /v1/chat/completions.\n"
    "\n"
    "Options:\n"
    "  --prompt-tokens N    approximate prompt length in tokens (default 128)\n"
    "  --max-tokens N       maximum completion tokens per run (default 64)\n"
    "  --repeats N          number of measured runs (default 3)\n"
    "  --endpoint URL       llmp HTTP/HTTPS endpoint\n"
    "  --api-key KEY        optional API key for bearer authorization\n"
    "  --ca-cert PATH       optional PEM CA bundle for https:// verification\n"
    "  --json               emit structured JSON summary\n"
    "  --help, -h           print this help\n";

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

class CurlGlobalInit {
 public:
  CurlGlobalInit() { (void)curl_global_init(CURL_GLOBAL_DEFAULT); }
};

void EnsureCurlInit() {
  static CurlGlobalInit init;
  (void)init;
}

struct CurlDeleter {
  void operator()(CURL* h) const noexcept {
    if (h != nullptr) curl_easy_cleanup(h);
  }
};

struct SlistDeleter {
  void operator()(curl_slist* l) const noexcept {
    if (l != nullptr) curl_slist_free_all(l);
  }
};

using CurlHandle = std::unique_ptr<CURL, CurlDeleter>;
using CurlSlist = std::unique_ptr<curl_slist, SlistDeleter>;

std::string StripTrailingSlash(std::string url) {
  while (!url.empty() && url.back() == '/') {
    url.pop_back();
  }
  return url;
}

std::string LowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return out;
}

std::string ResolveDefaultEndpoint() {
  if (const char* env = std::getenv("LLMP_ENDPOINT"); env != nullptr && env[0] != '\0') {
    return StripTrailingSlash(env);
  }
  config::LoadOptions opts;
  opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
  if (const char* env_cfg = std::getenv("LLMP_CONFIG"); env_cfg != nullptr && env_cfg[0] != '\0') {
    opts.main_file = std::filesystem::path(env_cfg);
  }
  opts.main_file_optional = true;
  if (auto cfg = config::LoadNodeConfig(opts)) {
    return std::format("http://127.0.0.1:{}", cfg->client.port);
  }
  return std::string(kDefaultEndpoint);
}

std::string ResolveDefaultModelFromConfig() {
  config::LoadOptions opts;
  opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
  if (const char* env_cfg = std::getenv("LLMP_CONFIG"); env_cfg != nullptr && env_cfg[0] != '\0') {
    opts.main_file = std::filesystem::path(env_cfg);
  }
  opts.main_file_optional = true;
  if (auto cfg = config::LoadNodeConfig(opts)) {
    return cfg->client.default_model;
  }
  return {};
}

std::string ResolveDefaultApiKey() {
  if (const char* env = std::getenv("LLMP_API_KEY"); env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

std::optional<std::uint32_t> ParseU32(std::string_view s) {
  std::uint32_t val = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;
  return val;
}

struct BufferState {
  std::string body;
};

std::size_t BufferWrite(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  const std::size_t bytes = size * nmemb;
  auto* st = static_cast<BufferState*>(userdata);
  if (st->body.size() + bytes > kMaxHttpResponseBytes) return 0;
  st->body.append(ptr, bytes);
  return bytes;
}

void RestrictCurlProtocols(CURL* curl) {
#if LIBCURL_VERSION_NUM >= 0x075500
  curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
#else
  curl_easy_setopt(curl, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
}

std::expected<std::string, std::string> AutoPickModel(const std::string& endpoint,
                                                      const std::string& api_key,
                                                      const std::string& ca_cert) {
  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init() failed");
  BufferState buf;
  CurlSlist headers;
  if (!api_key.empty()) {
    headers.reset(curl_slist_append(headers.release(),
                                    std::format("Authorization: Bearer {}", api_key).c_str()));
  }
  const std::string url = endpoint + "/v1/models";
  RestrictCurlProtocols(curl.get());
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, BufferWrite);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buf);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, 15L);
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
  if (!ca_cert.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, ca_cert.c_str());
  }
  const CURLcode rc = curl_easy_perform(curl.get());
  if (rc != CURLE_OK) {
    return std::unexpected(std::format("GET {} failed: {}", url, curl_easy_strerror(rc)));
  }
  long status = 0;
  (void)curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
  if (status < 200 || status >= 300) {
    return std::unexpected(std::format("GET /v1/models returned HTTP {}", status));
  }
  auto doc = base::json::Parse(buf.body);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected("invalid JSON response from GET /v1/models");
  }
  const auto data = doc->root().find("data");
  if (!data || !data->is_array() || data->size() == 0) {
    return std::unexpected("no models available on server");
  }
  std::string fallback;
  for (std::size_t i = 0; i < data->size(); ++i) {
    const auto item = data->at(i);
    if (!item.is_object()) continue;
    const auto id = item.find("id");
    if (!id || !id->is_string() || id->string().empty()) continue;
    if (fallback.empty()) fallback = std::string(id->string());
    const std::string lower = LowerAscii(id->string());
    if (lower.find("embed") == std::string::npos && lower.find("whisper") == std::string::npos &&
        lower.find("tts") == std::string::npos && lower.find("flux") == std::string::npos) {
      return std::string(id->string());
    }
  }
  if (fallback.empty()) return std::unexpected("no model ids returned by GET /v1/models");
  return fallback;
}

std::string MakeBenchPrompt(std::uint32_t target_tokens, std::uint32_t repeat_idx) {
  static constexpr std::array<std::string_view, 32> kWords = {
      "alpha",    "bridge",  "canvas",   "delta",   "engine",  "forest",  "garden",  "harbor",
      "island",   "jungle",  "kernel",   "lantern", "meadow",  "nebula",  "oracle",  "planet",
      "quartz",   "river",   "summit",   "timber",  "uplink",  "valley",  "window",  "zenith",
      "archive",  "beacon",  "cipher",   "dynamo",  "ember",   "falcon",  "glacier", "horizon"};
  static const std::uint64_t kRunNonce = [] {
    std::random_device rd;
    const std::uint64_t hi = static_cast<std::uint64_t>(rd());
    const std::uint64_t lo = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return (hi << 32U) ^ lo;
  }();
  // Prefix with a unique per-repeat nonce so server-side prefix caching cannot
  // distort cold prefill measurements across repeats or runs.
  std::string out = std::format(
      "[nonce:{:016x}-{}] Run {} benchmark input. Summarize the following sequence of words in "
      "clear prose:\n",
      kRunNonce, repeat_idx + 1, repeat_idx + 1);
  // Roughly one word per token; subtract small header allowance.
  const std::uint32_t words_needed = target_tokens > 24 ? target_tokens - 24 : 8;
  for (std::uint32_t i = 0; i < words_needed; ++i) {
    if (i > 0) out.push_back(' ');
    out.append(kWords[(i + repeat_idx * 7U) % kWords.size()]);
  }
  return out;
}

BenchStats ComputeStats(std::vector<double> values) {
  if (values.empty()) return {};
  double sum = 0.0;
  for (double v : values) sum += v;
  std::ranges::sort(values);
  const std::size_t n = values.size();
  const double median =
      (n % 2 == 1) ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
  return {.mean = sum / static_cast<double>(n), .median = median};
}

struct BenchStreamState {
  SseChatParser parser;
  std::chrono::steady_clock::time_point start;
  std::optional<std::chrono::steady_clock::time_point> first_token;
  std::uint64_t delta_chunks = 0;
  std::uint64_t usage_prompt = 0;
  std::uint64_t usage_completion = 0;
  bool has_usage = false;
  bool saw_done = false;
  bool saw_finish_reason = false;
  std::string stream_error;
  std::string error_body;
  CURL* curl = nullptr;
  long http_status = 0;

  void OnDelta(const SseChatDelta& d, std::chrono::steady_clock::time_point ts) {
    if (d.has_error) {
      if (stream_error.empty()) {
        stream_error = d.error.empty() ? "stream error" : d.error;
      }
      return;
    }
    if (d.done) saw_done = true;
    if (!d.finish_reason.empty()) saw_finish_reason = true;
    if (!d.content.empty() || !d.reasoning.empty()) {
      if (!first_token) first_token = ts;
      ++delta_chunks;
    }
    if (d.has_usage) {
      has_usage = true;
      usage_prompt = d.prompt_tokens;
      usage_completion = d.completion_tokens;
    }
  }
};

std::size_t BenchWrite(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  const std::size_t bytes = size * nmemb;
  auto* st = static_cast<BenchStreamState*>(userdata);
  if (st->http_status == 0 && st->curl != nullptr) {
    (void)curl_easy_getinfo(st->curl, CURLINFO_RESPONSE_CODE, &st->http_status);
  }
  if (st->http_status >= 400) {
    if (st->error_body.size() + bytes <= 65536) {
      st->error_body.append(ptr, bytes);
    }
    return bytes;
  }
  const auto now = std::chrono::steady_clock::now();
  st->parser.Feed(std::string_view(ptr, bytes), [&](const SseChatDelta& d) {
    st->OnDelta(d, now);
  });
  return bytes;
}

std::expected<BenchRunResult, std::string> RunSingleBench(const std::string& endpoint,
                                                          const std::string& api_key,
                                                          const std::string& ca_cert,
                                                          const std::string& model,
                                                          std::uint32_t prompt_tokens,
                                                          std::uint32_t max_tokens,
                                                          std::uint32_t repeat_idx) {
  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init() failed");

  const std::string prompt = MakeBenchPrompt(prompt_tokens, repeat_idx);
  std::string body = "{\"model\":";
  base::json::AppendQuoted(model, body);
  body.append(",\"messages\":[{\"role\":\"user\",\"content\":");
  base::json::AppendQuoted(prompt, body);
  body.append(std::format(
      "}}],\"stream\":true,\"stream_options\":{{\"include_usage\":true}},\"max_tokens\":{},\"temperature\":0}}",
      max_tokens));

  CurlSlist headers;
  headers.reset(curl_slist_append(headers.release(), "Content-Type: application/json"));
  headers.reset(curl_slist_append(headers.release(), "llmp-retain: none"));
  if (!api_key.empty()) {
    headers.reset(curl_slist_append(
        headers.release(), std::format("Authorization: Bearer {}", api_key).c_str()));
  }

  BenchStreamState st;
  st.curl = curl.get();
  st.start = std::chrono::steady_clock::now();

  const std::string url = endpoint + "/v1/chat/completions";
  RestrictCurlProtocols(curl.get());
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_POST, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, body.data());
  curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body.size()));
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, BenchWrite);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &st);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, 300L);
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
  if (!ca_cert.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, ca_cert.c_str());
  }

  const CURLcode rc = curl_easy_perform(curl.get());
  const auto end = std::chrono::steady_clock::now();
  if (!st.stream_error.empty()) {
    return std::unexpected(st.stream_error);
  }
  if (rc != CURLE_OK) {
    return std::unexpected(std::format("POST {} failed: {}", url, curl_easy_strerror(rc)));
  }
  long status = 0;
  (void)curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
  if (status < 200 || status >= 300) {
    return std::unexpected(std::format("HTTP {}: {}", status, st.error_body));
  }
  st.parser.Finish([&](const SseChatDelta& d) { st.OnDelta(d, end); });
  if (!st.stream_error.empty()) {
    return std::unexpected(st.stream_error);
  }
  if (!st.saw_done && !st.saw_finish_reason) {
    return std::unexpected("incomplete stream: missing [DONE] or finish_reason");
  }
  if (st.delta_chunks == 0 && !(st.has_usage && st.usage_completion > 0)) {
    return std::unexpected("stream completed with zero generated tokens");
  }

  BenchRunResult r;
  r.total_ms = std::chrono::duration<double, std::milli>(end - st.start).count();
  r.ttft_ms = st.first_token
                  ? std::chrono::duration<double, std::milli>(*st.first_token - st.start).count()
                  : r.total_ms;
  if (st.has_usage && st.usage_prompt > 0) {
    r.prompt_tokens = st.usage_prompt;
    r.prompt_tokens_estimated = false;
  } else {
    r.prompt_tokens = prompt_tokens;
    r.prompt_tokens_estimated = true;
  }
  if (st.has_usage && st.usage_completion > 0) {
    r.completion_tokens = st.usage_completion;
    r.completion_tokens_estimated = false;
  } else {
    r.completion_tokens = st.delta_chunks;
    r.completion_tokens_estimated = true;
  }
  if (r.ttft_ms > 0.0) {
    r.prefill_tok_s = static_cast<double>(r.prompt_tokens) / (r.ttft_ms / 1000.0);
  }
  const double decode_ms = r.total_ms - r.ttft_ms;
  if (r.completion_tokens > 1 && decode_ms > 0.0) {
    r.decode_tok_s = static_cast<double>(r.completion_tokens - 1) / (decode_ms / 1000.0);
  } else if (r.total_ms > 0.0 && r.completion_tokens > 0) {
    r.decode_tok_s = static_cast<double>(r.completion_tokens) / (r.total_ms / 1000.0);
  }
  return r;
}

}  // namespace

BenchSummary ComputeBenchSummary(std::string model, std::string endpoint,
                                 std::uint32_t target_prompt_tokens, std::uint32_t max_tokens,
                                 std::vector<BenchRunResult> runs) {
  BenchSummary s;
  s.model = std::move(model);
  s.endpoint = std::move(endpoint);
  s.target_prompt_tokens = target_prompt_tokens;
  s.max_tokens = max_tokens;
  s.runs = std::move(runs);

  std::vector<double> ttfts;
  std::vector<double> prefills;
  std::vector<double> decodes;
  std::vector<double> totals;
  ttfts.reserve(s.runs.size());
  prefills.reserve(s.runs.size());
  decodes.reserve(s.runs.size());
  totals.reserve(s.runs.size());
  for (const auto& r : s.runs) {
    ttfts.push_back(r.ttft_ms);
    prefills.push_back(r.prefill_tok_s);
    decodes.push_back(r.decode_tok_s);
    totals.push_back(r.total_ms);
  }
  s.ttft_ms = ComputeStats(std::move(ttfts));
  s.prefill_tok_s = ComputeStats(std::move(prefills));
  s.decode_tok_s = ComputeStats(std::move(decodes));
  s.total_ms = ComputeStats(std::move(totals));
  return s;
}

std::string FormatBenchTable(const BenchSummary& s) {
  std::string out = std::format("Model:    {}\nEndpoint: {}\nRepeats:  {} (target {} prompt / "
                                "{} max gen tokens)\n\n",
                                s.model, s.endpoint, s.runs.size(), s.target_prompt_tokens,
                                s.max_tokens);
  out += std::format("{:<8} {:>10} {:>10} {:>12} {:>14} {:>14} {:>12}\n", "RUN", "PROMPT", "GEN",
                     "TTFT (ms)", "PREFILL tok/s", "DECODE tok/s", "TOTAL (ms)");
  out += std::string(86, '-') + "\n";
  for (std::size_t i = 0; i < s.runs.size(); ++i) {
    const auto& r = s.runs[i];
    out += std::format("{:<8} {:>9}{} {:>9}{} {:>12.1f} {:>14.1f} {:>14.1f} {:>12.1f}\n", i + 1,
                       r.prompt_tokens, r.prompt_tokens_estimated ? "~" : " ",
                       r.completion_tokens, r.completion_tokens_estimated ? "~" : " ", r.ttft_ms,
                       r.prefill_tok_s, r.decode_tok_s, r.total_ms);
  }
  out += std::string(86, '-') + "\n";
  out += std::format("{:<8} {:>10} {:>10} {:>12.1f} {:>14.1f} {:>14.1f} {:>12.1f}\n", "mean", "",
                     "", s.ttft_ms.mean, s.prefill_tok_s.mean, s.decode_tok_s.mean,
                     s.total_ms.mean);
  out += std::format("{:<8} {:>10} {:>10} {:>12.1f} {:>14.1f} {:>14.1f} {:>12.1f}\n", "median", "",
                     "", s.ttft_ms.median, s.prefill_tok_s.median, s.decode_tok_s.median,
                     s.total_ms.median);
  return out;
}

std::string FormatBenchJson(const BenchSummary& s) {
  std::string out = "{\"model\":";
  base::json::AppendQuoted(s.model, out);
  out.append(",\"endpoint\":");
  base::json::AppendQuoted(s.endpoint, out);
  out.append(std::format(",\"target_prompt_tokens\":{},\"max_tokens\":{},\"runs\":[",
                         s.target_prompt_tokens, s.max_tokens));
  for (std::size_t i = 0; i < s.runs.size(); ++i) {
    if (i > 0) out.push_back(',');
    const auto& r = s.runs[i];
    out.append(std::format(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"prompt_tokens_estimated\":{},"
        "\"completion_tokens_estimated\":{},\"ttft_ms\":{:.3f},\"total_ms\":{:.3f},"
        "\"prefill_tok_s\":{:.3f},\"decode_tok_s\":{:.3f}}}",
        r.prompt_tokens, r.completion_tokens, r.prompt_tokens_estimated ? "true" : "false",
        r.completion_tokens_estimated ? "true" : "false", r.ttft_ms, r.total_ms, r.prefill_tok_s,
        r.decode_tok_s));
  }
  out.append(std::format(
      "],\"summary\":{{\"ttft_ms\":{{\"mean\":{:.3f},\"median\":{:.3f}}},"
      "\"prefill_tok_s\":{{\"mean\":{:.3f},\"median\":{:.3f}}},"
      "\"decode_tok_s\":{{\"mean\":{:.3f},\"median\":{:.3f}}},"
      "\"total_ms\":{{\"mean\":{:.3f},\"median\":{:.3f}}}}}}}\n",
      s.ttft_ms.mean, s.ttft_ms.median, s.prefill_tok_s.mean, s.prefill_tok_s.median,
      s.decode_tok_s.mean, s.decode_tok_s.median, s.total_ms.mean, s.total_ms.median));
  return out;
}

int RunBench(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::string model;
  std::uint32_t prompt_tokens = 128;
  std::uint32_t max_tokens = 64;
  std::uint32_t repeats = 3;
  std::string endpoint = ResolveDefaultEndpoint();
  std::string api_key = ResolveDefaultApiKey();
  std::string ca_cert;
  bool as_json = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kBenchHelp) ? kExitOk : kExitFailure;
    }
    if (arg == "--prompt-tokens") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp bench: --prompt-tokens requires a number\n");
        return kExitUsage;
      }
      const auto n = ParseU32(args[++i]);
      if (!n || *n == 0) {
        WriteText(err, "llmp bench: --prompt-tokens must be a positive integer\n");
        return kExitUsage;
      }
      prompt_tokens = *n;
    } else if (arg == "--max-tokens") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp bench: --max-tokens requires a number\n");
        return kExitUsage;
      }
      const auto n = ParseU32(args[++i]);
      if (!n || *n == 0) {
        WriteText(err, "llmp bench: --max-tokens must be a positive integer\n");
        return kExitUsage;
      }
      max_tokens = *n;
    } else if (arg == "--repeats") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp bench: --repeats requires a number\n");
        return kExitUsage;
      }
      const auto n = ParseU32(args[++i]);
      if (!n || *n == 0 || *n > 100) {
        WriteText(err, "llmp bench: --repeats must be between 1 and 100\n");
        return kExitUsage;
      }
      repeats = *n;
    } else if (arg == "--endpoint") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp bench: --endpoint requires a URL\n");
        return kExitUsage;
      }
      endpoint = StripTrailingSlash(std::string(args[++i]));
    } else if (arg == "--api-key") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp bench: --api-key requires a value\n");
        return kExitUsage;
      }
      api_key = std::string(args[++i]);
    } else if (arg == "--ca-cert") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp bench: --ca-cert requires a path\n");
        return kExitUsage;
      }
      ca_cert = std::string(args[++i]);
    } else if (arg == "--json") {
      as_json = true;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp bench: unknown option '{}'\n", arg));
      return kExitUsage;
    } else if (model.empty()) {
      model = std::string(arg);
    } else {
      WriteText(err, std::format("llmp bench: unexpected argument '{}'\n", arg));
      return kExitUsage;
    }
  }

  if (!endpoint.starts_with("http://") && !endpoint.starts_with("https://")) {
    WriteText(err, std::format("llmp bench: invalid endpoint URL '{}'\n", endpoint));
    return kExitUsage;
  }

  if (model.empty()) model = ResolveDefaultModelFromConfig();
  if (model.empty()) {
    auto picked = AutoPickModel(endpoint, api_key, ca_cert);
    if (!picked) {
      WriteText(err, std::format("llmp bench: {}\n", picked.error()));
      return kExitFailure;
    }
    model = std::move(*picked);
  }

  std::vector<BenchRunResult> runs;
  runs.reserve(repeats);
  for (std::uint32_t r = 0; r < repeats; ++r) {
    auto res = RunSingleBench(endpoint, api_key, ca_cert, model, prompt_tokens, max_tokens, r);
    if (!res) {
      WriteText(err, std::format("llmp bench: run {} failed: {}\n", r + 1, res.error()));
      return kExitFailure;
    }
    runs.push_back(*res);
  }

  const BenchSummary summary =
      ComputeBenchSummary(std::move(model), std::move(endpoint), prompt_tokens, max_tokens,
                          std::move(runs));
  if (as_json) {
    return WriteText(out, FormatBenchJson(summary)) ? kExitOk : kExitFailure;
  }
  return WriteText(out, FormatBenchTable(summary)) ? kExitOk : kExitFailure;
}

}  // namespace llmp::cli
