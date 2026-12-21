// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/top.h"

#include <curl/curl.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <expected>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "cli/cli.h"
#include "config/node_config.h"
#include "platform/diagnostics_probe.h"
#include "providers/device_probe.h"

namespace llmp::cli {
namespace {

constexpr std::size_t kMaxHttpResponseBytes = std::size_t{8} << 20U;
constexpr std::size_t kMaxHistorySamples = 120;
constexpr std::string_view kDefaultEndpoint = "http://127.0.0.1:8114";
constexpr std::string_view kDefaultManagementUrl = "http://127.0.0.1:8115";

constexpr std::array<std::string_view, 8> kSparkGlyphs = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};

constexpr std::string_view kTopHelp =
    "Usage: llmp top [--endpoint URL] [--management-url URL] [--api-key KEY]\n"
    "                [--ca-cert PATH] [--interval MS] [--once] [--json]\n"
    "                [--no-color] [--help]\n"
    "\n"
    "Live btop-style console monitor for llmpalooza backed by /metrics,\n"
    "/llmp/v1/status (fallback /llmp/v1/node/status), and device telemetry.\n"
    "\n"
    "Keys:\n"
    "  q / Ctrl-C           quit\n"
    "  r                    refresh immediately\n"
    "  p                    pause / resume polling\n"
    "  + / -                increase / decrease refresh interval (250 ms steps)\n";

volatile std::sig_atomic_t g_top_stop = 0;

void HandleTopSignal(int) noexcept { g_top_stop = 1; }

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

struct HttpBuf {
  std::string body;
};

std::size_t HttpWriteCb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  const std::size_t bytes = size * nmemb;
  auto* buf = static_cast<HttpBuf*>(userdata);
  if (buf->body.size() + bytes > kMaxHttpResponseBytes) return 0;
  buf->body.append(ptr, bytes);
  return bytes;
}

std::string StripTrailingSlash(std::string url) {
  while (!url.empty() && url.back() == '/') {
    url.pop_back();
  }
  return url;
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

bool ValidateEndpointUrl(std::string_view url) {
  return url.starts_with("http://") || url.starts_with("https://");
}

std::string ResolveDefaultManagementUrl() {
  if (const char* env = std::getenv("LLMP_MANAGEMENT_URL"); env != nullptr && env[0] != '\0') {
    return StripTrailingSlash(env);
  }
  config::LoadOptions opts;
  opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
  if (const char* env_cfg = std::getenv("LLMP_CONFIG"); env_cfg != nullptr && env_cfg[0] != '\0') {
    opts.main_file = std::filesystem::path(env_cfg);
  }
  opts.main_file_optional = true;
  if (auto cfg = config::LoadNodeConfig(opts)) {
    return std::format("http://127.0.0.1:{}", cfg->management.port);
  }
  return std::string(kDefaultManagementUrl);
}

std::string ResolveDefaultApiKey() {
  if (const char* env = std::getenv("LLMP_API_KEY"); env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

std::string CurrentUtcTimestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  gmtime_r(&now, &utc);
  std::array<char, 32> buf{};
  const std::size_t n = std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return std::string(buf.data(), n);
}

std::expected<std::string, std::string> HttpGetUrl(const std::string& url,
                                                   const std::string& api_key,
                                                   const std::string& ca_cert, long timeout_s) {
  if (!ValidateEndpointUrl(url)) {
    return std::unexpected("unsupported URL scheme (only http:// and https:// are allowed)");
  }
  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init() failed");
  HttpBuf buf;
  CurlSlist headers;
  if (!api_key.empty()) {
    headers.reset(curl_slist_append(headers.release(),
                                    std::format("Authorization: Bearer {}", api_key).c_str()));
  }
#if LIBCURL_VERSION_NUM >= 0x075500
  curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "http,https");
#else
  curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, HttpWriteCb);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buf);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 3L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, timeout_s);
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
  if (!ca_cert.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, ca_cert.c_str());
  }
  const CURLcode rc = curl_easy_perform(curl.get());
  if (rc != CURLE_OK) {
    return std::unexpected(curl_easy_strerror(rc));
  }
  long status = 0;
  (void)curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
  if (status < 200 || status >= 300) {
    return std::unexpected(std::format("HTTP {}", status));
  }
  return std::move(buf.body);
}

std::string_view TrimAscii(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) {
    s.remove_prefix(1);
  }
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) {
    s.remove_suffix(1);
  }
  return s;
}

std::map<std::string, std::string> ParsePromLabels(std::string_view label_str) {
  std::map<std::string, std::string> labels;
  std::size_t i = 0;
  while (i < label_str.size()) {
    while (i < label_str.size() &&
           (std::isspace(static_cast<unsigned char>(label_str[i])) != 0 || label_str[i] == ',')) {
      ++i;
    }
    if (i >= label_str.size()) break;
    const std::size_t eq = label_str.find('=', i);
    if (eq == std::string_view::npos) break;
    const std::string_view key = TrimAscii(label_str.substr(i, eq - i));
    i = eq + 1;
    while (i < label_str.size() && std::isspace(static_cast<unsigned char>(label_str[i])) != 0) {
      ++i;
    }
    if (i >= label_str.size() || label_str[i] != '"') break;
    ++i;  // skip opening quote
    std::string val;
    while (i < label_str.size() && label_str[i] != '"') {
      if (label_str[i] == '\\' && i + 1 < label_str.size()) {
        ++i;
        switch (label_str[i]) {
          case 'n':
            val.push_back('\n');
            break;
          case '\\':
            val.push_back('\\');
            break;
          case '"':
            val.push_back('"');
            break;
          default:
            val.push_back(label_str[i]);
            break;
        }
      } else {
        val.push_back(label_str[i]);
      }
      ++i;
    }
    if (i < label_str.size() && label_str[i] == '"') ++i;
    if (!key.empty()) {
      labels.emplace(std::string(key), std::move(val));
    }
  }
  return labels;
}

std::optional<double> ParsePromValue(std::string_view s) {
  s = TrimAscii(s);
  if (s.empty()) return std::nullopt;
  // Strip optional trailing timestamp token.
  const std::size_t sp = s.find_first_of(" \t");
  if (sp != std::string_view::npos) {
    s = s.substr(0, sp);
  }
  if (s == "NaN" || s == "+Inf" || s == "Inf" || s == "-Inf") {
    return std::nullopt;
  }
  std::string tmp(s);
  char* end = nullptr;
  const double v = std::strtod(tmp.c_str(), &end);
  if (end == tmp.c_str() || *end != '\0' || !std::isfinite(v)) return std::nullopt;
  return v;
}

std::uint64_t ToU64Safe(double v) {
  if (!std::isfinite(v) || v <= 0.0) return 0;
  constexpr double kMax = 1.8446744e19;
  if (v >= kMax) return UINT64_MAX;
  return static_cast<std::uint64_t>(std::llround(v));
}

TopModelMetrics& FindOrCreateModel(TopMetrics& m, const std::string& name) {
  for (auto& existing : m.models) {
    if (existing.name == name) return existing;
  }
  TopModelMetrics entry;
  entry.name = name;
  m.models.push_back(std::move(entry));
  return m.models.back();
}

TopModelStatus& FindOrCreateModelStatus(TopSnapshot& snap, const std::string& name) {
  for (auto& existing : snap.models) {
    if (existing.name == name) return existing;
  }
  TopModelStatus entry;
  entry.name = name;
  snap.models.push_back(std::move(entry));
  return snap.models.back();
}

std::string FormatBytesCompact(std::uint64_t bytes) {
  constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
  constexpr double kMib = 1024.0 * 1024.0;
  if (bytes >= (std::uint64_t{1} << 30U)) {
    return std::format("{:.1f} GiB", static_cast<double>(bytes) / kGib);
  }
  if (bytes >= (std::uint64_t{1} << 20U)) {
    return std::format("{:.0f} MiB", static_cast<double>(bytes) / kMib);
  }
  if (bytes >= 1024) {
    return std::format("{:.0f} KiB", static_cast<double>(bytes) / 1024.0);
  }
  return std::format("{} B", bytes);
}

std::string RepeatUtf8(std::string_view glyph, std::size_t count) {
  std::string out;
  out.reserve(glyph.size() * count);
  for (std::size_t i = 0; i < count; ++i) {
    out.append(glyph);
  }
  return out;
}

std::string TruncateAscii(std::string_view s, std::size_t max_chars) {
  if (max_chars == 0) return {};
  if (s.size() <= max_chars) return std::string(s);
  if (max_chars <= 1) return std::string(s.substr(0, max_chars));
  std::string out(s.substr(0, max_chars - 1));
  out.push_back('~');
  return out;
}

std::string RenderBar(double ratio, std::size_t width, bool use_color) {
  if (width == 0) return {};
  const double clamped = std::clamp(std::isfinite(ratio) ? ratio : 0.0, 0.0, 1.0);
  const std::size_t filled =
      static_cast<std::size_t>(std::llround(clamped * static_cast<double>(width)));
  std::string out;
  if (use_color) {
    if (clamped >= 0.90) {
      out.append("\x1b[31m");
    } else if (clamped >= 0.70) {
      out.append("\x1b[33m");
    } else {
      out.append("\x1b[32m");
    }
  }
  out.append(RepeatUtf8("█", filled));
  if (use_color) {
    out.append("\x1b[90m");
  }
  out.append(RepeatUtf8("░", width - filled));
  if (use_color) {
    out.append("\x1b[0m");
  }
  return out;
}

std::size_t VisibleWidth(std::string_view s) {
  std::size_t w = 0;
  for (std::size_t i = 0; i < s.size();) {
    const auto c = static_cast<unsigned char>(s[i]);
    if (c == 0x1B && i + 1 < s.size() && s[i + 1] == '[') {
      i += 2;
      while (i < s.size() && (s[i] < '@' || s[i] > '~')) ++i;
      if (i < s.size()) ++i;
      continue;
    }
    if ((c & 0xC0U) != 0x80U) {
      ++w;
    }
    ++i;
  }
  return w;
}

std::string BoxLine(std::string_view content, std::size_t inner_width, bool use_color) {
  const std::size_t vis = VisibleWidth(content);
  std::string out = use_color ? "\x1b[36m│\x1b[0m " : "│ ";
  out.append(content);
  if (vis < inner_width) {
    out.append(inner_width - vis, ' ');
  }
  out.append(use_color ? " \x1b[36m│\x1b[0m\n" : " │\n");
  return out;
}

std::string BoxTop(std::string_view title, std::size_t inner_width, bool use_color) {
  const std::size_t total_dashes = inner_width + 2;
  std::string out = use_color ? "\x1b[36m╭" : "╭";
  if (title.empty()) {
    out.append(RepeatUtf8("─", total_dashes));
  } else {
    std::string label = std::format(" {} ", title);
    if (label.size() + 2 > total_dashes) {
      label = TruncateAscii(label, total_dashes > 2 ? total_dashes - 2 : 0);
    }
    out.append("─");
    if (use_color) out.append("\x1b[1;37m");
    out.append(label);
    if (use_color) out.append("\x1b[0;36m");
    const std::size_t rem =
        total_dashes > (1 + label.size()) ? total_dashes - 1 - label.size() : 0;
    out.append(RepeatUtf8("─", rem));
  }
  out.append(use_color ? "╮\x1b[0m\n" : "╮\n");
  return out;
}

std::string BoxBottom(std::size_t inner_width, bool use_color) {
  std::string out = use_color ? "\x1b[36m╰" : "╰";
  out.append(RepeatUtf8("─", inner_width + 2));
  out.append(use_color ? "╯\x1b[0m\n" : "╯\n");
  return out;
}

void PushHistory(std::vector<double>& hist, double val) {
  hist.push_back(std::isfinite(val) && val > 0.0 ? val : 0.0);
  if (hist.size() > kMaxHistorySamples) {
    hist.erase(hist.begin(),
               hist.begin() + static_cast<std::ptrdiff_t>(hist.size() - kMaxHistorySamples));
  }
}

std::optional<std::uint32_t> ParseU32(std::string_view s) {
  std::uint32_t val = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;
  return val;
}

void MergeMetricsIntoSnapshot(const TopMetrics& m, TopSnapshot& snap) {
  snap.metrics = m;
  if (snap.budget_bytes == 0 && m.memory_budget_bytes > 0) {
    snap.budget_bytes = m.memory_budget_bytes;
  }
  if (snap.resident_weights_bytes == 0 && m.memory_weights_bytes > 0) {
    snap.resident_weights_bytes = m.memory_weights_bytes;
  }
  if (snap.resident_state_bytes == 0 && m.memory_state_bytes > 0) {
    snap.resident_state_bytes = m.memory_state_bytes;
  }
  if (snap.spill_bytes == 0 && m.memory_spill_bytes > 0) {
    snap.spill_bytes = m.memory_spill_bytes;
  }

  double ttft_sum = 0.0;
  double ttft_count = 0.0;
  for (const auto& mm : m.models) {
    auto& ms = FindOrCreateModelStatus(snap, mm.name);
    ms.requests_running = mm.requests_running;
    ms.requests_waiting = mm.requests_waiting;
    if (mm.kv_cache_usage_ratio) ms.kv_cache_usage_ratio = mm.kv_cache_usage_ratio;
    if (ms.state.empty()) {
      if (mm.requests_running > 0) {
        ms.state = "active";
      } else if (mm.has_resident_metric) {
        ms.state = mm.resident ? "resident" : "paged-out";
      }
    }
    ttft_sum += mm.ttft_sum_s;
    ttft_count += mm.ttft_count;
  }
  if (ttft_count > 0.0) {
    snap.avg_ttft_ms = (ttft_sum / ttft_count) * 1000.0;
  }
}

void OptionalDoubleJson(const char* key, const std::optional<double>& val, std::string& out) {
  out.append(",\"");
  out.append(key);
  out.append("\":");
  if (val && std::isfinite(*val)) {
    out.append(std::format("{:.2f}", *val));
  } else {
    out.append("null");
  }
}

void OptionalU64Json(const char* key, const std::optional<std::uint64_t>& val, std::string& out) {
  out.append(",\"");
  out.append(key);
  out.append("\":");
  if (val) {
    out.append(std::to_string(*val));
  } else {
    out.append("null");
  }
}

struct AltScreenGuard {
  std::FILE* out = nullptr;
  bool active = false;
  AltScreenGuard(std::FILE* stream, bool enable) : out(stream), active(enable) {
    if (active && out != nullptr) {
      WriteText(out, "\x1b[?1049h\x1b[?25l");
    }
  }
  AltScreenGuard(const AltScreenGuard&) = delete;
  AltScreenGuard& operator=(const AltScreenGuard&) = delete;
  ~AltScreenGuard() {
    if (active && out != nullptr) {
      WriteText(out, "\x1b[?25h\x1b[?1049l\x1b[0m");
    }
  }
};

}  // namespace

TopMetrics ParsePrometheusMetrics(std::string_view text) {
  TopMetrics out;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t nl = text.find('\n', pos);
    std::string_view line =
        (nl == std::string_view::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
    pos = (nl == std::string_view::npos) ? text.size() : nl + 1;
    line = TrimAscii(line);
    if (line.empty() || line.front() == '#') continue;

    std::string_view name;
    std::string_view label_str;
    std::string_view val_str;

    const std::size_t brace = line.find('{');
    const std::size_t space = line.find_first_of(" \t");
    if (brace != std::string_view::npos && (space == std::string_view::npos || brace < space)) {
      name = TrimAscii(line.substr(0, brace));
      // Find closing '}' respecting quoted strings.
      bool in_quote = false;
      std::size_t rbrace = std::string_view::npos;
      for (std::size_t k = brace + 1; k < line.size(); ++k) {
        if (line[k] == '\\' && in_quote && k + 1 < line.size()) {
          ++k;
          continue;
        }
        if (line[k] == '"') {
          in_quote = !in_quote;
        } else if (line[k] == '}' && !in_quote) {
          rbrace = k;
          break;
        }
      }
      if (rbrace == std::string_view::npos) continue;
      label_str = line.substr(brace + 1, rbrace - brace - 1);
      val_str = TrimAscii(line.substr(rbrace + 1));
    } else if (space != std::string_view::npos) {
      name = TrimAscii(line.substr(0, space));
      val_str = TrimAscii(line.substr(space + 1));
    } else {
      continue;
    }

    const auto val_opt = ParsePromValue(val_str);
    if (!val_opt) continue;
    const double val = *val_opt;
    const auto labels = label_str.empty() ? std::map<std::string, std::string>{}
                                          : ParsePromLabels(label_str);

    const auto find_label = [&](const char* k) -> std::string {
      if (auto it = labels.find(k); it != labels.end()) return it->second;
      return {};
    };
    const std::string model_name = [&]() {
      std::string n = find_label("model_name");
      if (n.empty()) n = find_label("model");
      return n;
    }();

    if (name == "llmp_build_info") {
      if (const std::string v = find_label("version"); !v.empty()) out.version = v;
    } else if (name == "llmp_memory_budget_bytes") {
      out.memory_budget_bytes = ToU64Safe(val);
    } else if (name == "llmp_memory_charged_bytes") {
      const std::string part = find_label("part");
      const std::uint64_t bytes = ToU64Safe(val);
      if (!part.empty()) out.memory_parts[part] = bytes;
      if (part.find("weight") != std::string::npos) {
        out.memory_weights_bytes += bytes;
      } else if (part.find("state") != std::string::npos || part.find("kv") != std::string::npos ||
                 part.find("retained") != std::string::npos) {
        out.memory_state_bytes += bytes;
      } else if (part.find("spill") != std::string::npos) {
        out.memory_spill_bytes += bytes;
      } else {
        out.memory_other_bytes += bytes;
      }
    } else if (name == "llmp_swaps_total") {
      out.swaps_total = ToU64Safe(val);
    } else if (name == "llmp_swap_seconds_sum") {
      out.swap_seconds_sum = val;
    } else if (name == "llmp_swap_seconds_count") {
      out.swap_seconds_count = val;
    } else if (name == "llmp_swap_read_bytes_total") {
      out.swap_read_bytes = ToU64Safe(val);
    } else if (name == "llmp_spill_write_bytes_total") {
      out.spill_write_bytes = ToU64Safe(val);
    } else if (name == "llmp_page_in_events_total") {
      out.page_in_events = ToU64Safe(val);
    } else if (name == "llmp_request_yields_total") {
      out.request_yields = ToU64Safe(val);
    } else if (name == "llmp_model_resident" && !model_name.empty()) {
      auto& mm = FindOrCreateModel(out, model_name);
      mm.resident = val >= 0.5;
      mm.has_resident_metric = true;
    } else if (name == "llmp_spills_total" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).spills = ToU64Safe(val);
    } else if (name == "llmp_spilled_bytes_total" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).spilled_bytes = ToU64Safe(val);
    } else if (name == "llmp_restores_total" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).restores = ToU64Safe(val);
    } else if (name == "llmp_restored_bytes_total" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).restored_bytes = ToU64Safe(val);
    } else if (name == "vllm:num_requests_running" && !model_name.empty()) {
      const auto u = ToU64Safe(val);
      FindOrCreateModel(out, model_name).requests_running = u;
      out.total_running += u;
    } else if (name == "vllm:num_requests_waiting" && !model_name.empty()) {
      const auto u = ToU64Safe(val);
      FindOrCreateModel(out, model_name).requests_waiting = u;
      out.total_waiting += u;
    } else if (name == "vllm:kv_cache_usage_perc" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).kv_cache_usage_ratio = std::clamp(val, 0.0, 1.0);
    } else if (name == "vllm:prompt_tokens_total" && !model_name.empty()) {
      const auto u = ToU64Safe(val);
      FindOrCreateModel(out, model_name).prompt_tokens = u;
      out.total_prompt_tokens += u;
    } else if (name == "vllm:generation_tokens_total" && !model_name.empty()) {
      const auto u = ToU64Safe(val);
      FindOrCreateModel(out, model_name).generation_tokens = u;
      out.total_generation_tokens += u;
    } else if (name == "vllm:prefix_cache_queries_total" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).prefix_cache_queries = ToU64Safe(val);
    } else if (name == "vllm:prefix_cache_hits_total" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).prefix_cache_hits = ToU64Safe(val);
    } else if (name == "vllm:time_to_first_token_seconds_sum" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).ttft_sum_s = val;
    } else if (name == "vllm:time_to_first_token_seconds_count" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).ttft_count = val;
    } else if (name == "vllm:inter_token_latency_seconds_sum" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).itl_sum_s = val;
    } else if (name == "vllm:inter_token_latency_seconds_count" && !model_name.empty()) {
      FindOrCreateModel(out, model_name).itl_count = val;
    }
  }
  return out;
}

void MergeStatusJson(std::string_view status_json, TopSnapshot& snapshot) {
  auto doc = base::json::Parse(status_json);
  if (!doc || !doc->root().is_object()) return;
  const auto& root = doc->root();

  // /llmp/v1/status format (src/runtime/node_diagnostics.cc)
  if (const auto node = root.find("node"); node && node->is_object()) {
    if (const auto b = node->find("budget_bytes"); b && b->uint64()) {
      snapshot.budget_bytes = *b->uint64();
    }
    if (const auto f = node->find("free_bytes"); f && f->uint64()) {
      snapshot.free_bytes = *f->uint64();
    }
    if (const auto occ = node->find("occupancy"); occ && occ->is_object()) {
      if (const auto idle = occ->find("idle_bytes"); idle && idle->uint64()) {
        snapshot.reclaimable_bytes = *idle->uint64();
      }
      if (const auto ret = occ->find("retained_bytes"); ret && ret->uint64()) {
        snapshot.reclaimable_bytes += *ret->uint64();
      }
      if (const auto pin = occ->find("pinned_bytes"); pin && pin->uint64()) {
        snapshot.pinned_bytes = *pin->uint64();
      }
    }
  }
  // Fallback /llmp/v1/node/status format
  if (const auto mem = root.find("memory"); mem && mem->is_object()) {
    if (snapshot.budget_bytes == 0) {
      if (const auto b = mem->find("budget_bytes"); b && b->uint64()) {
        snapshot.budget_bytes = *b->uint64();
      } else if (const auto t = mem->find("total_bytes"); t && t->uint64()) {
        snapshot.budget_bytes = *t->uint64();
      }
    }
    if (snapshot.free_bytes == 0) {
      if (const auto u = mem->find("used_bytes"); u && u->uint64() &&
                                                  snapshot.budget_bytes >= *u->uint64()) {
        snapshot.free_bytes = snapshot.budget_bytes - *u->uint64();
      }
    }
    if (const auto s = mem->find("spill_bytes"); s && s->uint64()) {
      snapshot.spill_bytes = *s->uint64();
    }
  }
  if (const auto spill = root.find("spill"); spill && spill->is_object()) {
    std::uint64_t sb = 0;
    if (const auto cb = spill->find("conversations_bytes"); cb && cb->uint64()) {
      sb += *cb->uint64();
    }
    if (const auto es = spill->find("entry_store"); es && es->is_object()) {
      if (const auto used = es->find("used_bytes"); used && used->uint64()) {
        sb += *used->uint64();
      }
    }
    snapshot.spill_bytes = sb;
  } else if (const auto sb_top = root.find("spill_bytes"); sb_top && sb_top->uint64()) {
    snapshot.spill_bytes = *sb_top->uint64();
  }

  std::uint64_t sum_weights = 0;
  std::uint64_t sum_state = 0;
  std::uint64_t sum_slots = 0;
  std::uint64_t sum_busy = 0;
  if (const auto models = root.find("models"); models && models->is_array()) {
    for (std::size_t i = 0; i < models->size(); ++i) {
      const auto m = models->at(i);
      if (!m.is_object()) continue;
      std::string name;
      if (const auto n = m.find("model"); n && n->is_string()) {
        name = std::string(n->string());
      } else if (const auto n2 = m.find("name"); n2 && n2->is_string()) {
        name = std::string(n2->string());
      } else if (const auto id = m.find("id"); id && id->is_string()) {
        name = std::string(id->string());
      }
      if (name.empty()) continue;

      auto& ms = FindOrCreateModelStatus(snapshot, name);
      if (const auto wb = m.find("weight_bytes"); wb && wb->uint64()) ms.weight_bytes = *wb->uint64();
      if (const auto wrb = m.find("weight_resident_bytes"); wrb && wrb->uint64()) {
        ms.weight_resident_bytes = *wrb->uint64();
      } else if (const auto rb = m.find("resident_bytes"); rb && rb->uint64()) {
        ms.weight_resident_bytes = *rb->uint64();
      } else if (const auto vb = m.find("vram_bytes"); vb && vb->uint64()) {
        ms.weight_resident_bytes = *vb->uint64();
      }
      if (const auto srb = m.find("state_resident_bytes"); srb && srb->uint64()) {
        ms.state_resident_bytes = *srb->uint64();
      }
      if (const auto ssb = m.find("state_spilled_bytes"); ssb && ssb->uint64()) {
        ms.state_spilled_bytes = *ssb->uint64();
      } else if (const auto sp = m.find("spill_bytes"); sp && sp->uint64()) {
        ms.state_spilled_bytes = *sp->uint64();
      }
      if (const auto sl = m.find("slots"); sl && sl->uint64()) ms.slots = *sl->uint64();
      if (const auto bz = m.find("busy"); bz && bz->uint64()) ms.busy = *bz->uint64();
      if (const auto hd = m.find("held"); hd && hd->uint64()) ms.held = *hd->uint64();
      if (const auto ls = m.find("last_swap_ms"); ls && ls->float64()) {
        ms.last_swap_ms = *ls->float64();
      }
      if (const auto st = m.find("state"); st && st->is_string()) {
        ms.state = std::string(st->string());
      } else if (const auto running = m.find("running"); running && running->is_bool() &&
                                                       running->boolean()) {
        ms.state = "active";
      } else if (const auto active = m.find("active"); active && active->is_bool() &&
                                                      active->boolean()) {
        ms.state = "resident";
      } else if (const auto res = m.find("resident"); res && res->is_bool()) {
        ms.state = res->boolean() ? "resident" : "paged-out";
      } else if (ms.weight_resident_bytes > 0) {
        ms.state = "resident";
      } else {
        ms.state = "paged-out";
      }
      sum_weights += ms.weight_resident_bytes;
      sum_state += ms.state_resident_bytes;
      sum_slots += ms.slots;
      sum_busy += ms.busy;
    }
  }
  if (sum_weights > 0) snapshot.resident_weights_bytes = sum_weights;
  if (sum_state > 0) snapshot.resident_state_bytes = sum_state;
  snapshot.total_slots = sum_slots;
  snapshot.busy_slots = sum_busy;
}

std::string RenderSparkline(std::span<const double> values, std::size_t width, double min_max) {
  if (width == 0) return {};
  double hi = min_max > 0.0 ? min_max : 1.0;
  for (double v : values) {
    if (std::isfinite(v) && v > hi) hi = v;
  }
  std::string out;
  out.reserve(width * 3);
  if (values.size() >= width) {
    const std::size_t offset = values.size() - width;
    for (std::size_t i = 0; i < width; ++i) {
      const double v = std::max(0.0, std::isfinite(values[offset + i]) ? values[offset + i] : 0.0);
      const std::size_t idx = std::min<std::size_t>(
          7, static_cast<std::size_t>(std::floor((v / hi) * 7.999)));
      out.append(kSparkGlyphs[idx]);
    }
  } else {
    const std::size_t pad = width - values.size();
    for (std::size_t i = 0; i < pad; ++i) {
      out.append(kSparkGlyphs[0]);
    }
    for (double raw : values) {
      const double v = std::max(0.0, std::isfinite(raw) ? raw : 0.0);
      const std::size_t idx = std::min<std::size_t>(
          7, static_cast<std::size_t>(std::floor((v / hi) * 7.999)));
      out.append(kSparkGlyphs[idx]);
    }
  }
  return out;
}

std::string RenderTopFrame(const TopSnapshot& snap, std::uint16_t cols, std::uint16_t rows,
                           bool use_color) {
  const std::size_t clamped_cols = std::clamp<std::size_t>(cols, 40, 220);
  const std::size_t inner = clamped_cols > 4 ? clamped_cols - 4 : 36;
  const std::size_t bar_w = std::clamp<std::size_t>(inner / 3, 10, 32);
  const std::size_t spark_w = std::clamp<std::size_t>(inner > 28 ? inner - 28 : 10, 10, 56);

  std::string out;
  const std::string mode_badge = snap.paused ? "PAUSED" : "LIVE";
  out += BoxTop(std::format("llmp top  {}  {}ms  {}", mode_badge, snap.interval_ms,
                            snap.timestamp_utc),
                inner, use_color);
  out += BoxLine(std::format("endpoint: {}{}", TruncateAscii(snap.endpoint, inner - 14),
                             snap.metrics.version.empty()
                                 ? ""
                                 : std::format("  v{}", TruncateAscii(snap.metrics.version, 16))),
                 inner, use_color);
  if (!snap.status_error.empty() || !snap.metrics_error.empty()) {
    std::string warn = "warn:";
    if (!snap.status_error.empty()) warn += " status=" + snap.status_error;
    if (!snap.metrics_error.empty()) warn += " metrics=" + snap.metrics_error;
    out += BoxLine(TruncateAscii(warn, inner), inner, use_color);
  }
  out += BoxBottom(inner, use_color);

  // GPU panel
  out += BoxTop("GPU", inner, use_color);
  if (snap.devices.empty()) {
    out += BoxLine("no device telemetry reported (CPU-only or telemetry unavailable)", inner,
                   use_color);
  } else {
    for (const auto& d : snap.devices) {
      const double util = d.gpu_utilization_pct.value_or(0.0);
      const std::string name = TruncateAscii(d.name.empty() ? "GPU" : d.name, 24);
      const std::string util_str = d.gpu_utilization_pct
                                       ? std::format("{:5.1f}%", *d.gpu_utilization_pct)
                                       : "  n/a ";
      const std::string clk_str = d.graphics_clock_mhz
                                      ? std::format("{}MHz", *d.graphics_clock_mhz)
                                      : "n/a";
      const std::string mem_clk = d.mem_clock_mhz
                                      ? std::format("/{}MHz", *d.mem_clock_mhz)
                                      : "";
      const std::string pwr_str =
          d.power_watts ? (d.power_limit_watts
                               ? std::format("{:.0f}/{:.0f}W", *d.power_watts, *d.power_limit_watts)
                               : std::format("{:.0f}W", *d.power_watts))
                        : "n/a";
      const std::string temp_str = d.temperature_c ? std::format("{}C", *d.temperature_c) : "n/a";
      out += BoxLine(
          std::format("#{} {:<24} {} {}  clk {}{}  pwr {}  temp {}", d.device_index, name,
                      RenderBar(util / 100.0, bar_w / 2 + 4, use_color), util_str, clk_str, mem_clk,
                      pwr_str, temp_str),
          inner, use_color);
      if (d.mem_total_bytes && *d.mem_total_bytes > 0) {
        const std::uint64_t used = d.mem_used_bytes.value_or(0);
        const double ratio =
            static_cast<double>(used) / static_cast<double>(*d.mem_total_bytes);
        out += BoxLine(
            std::format("   {} {} {:>8} / {:<8} ({:5.1f}%)",
                        d.unified_memory ? "Unified" : "VRAM   ",
                        RenderBar(ratio, bar_w, use_color), FormatBytesCompact(used),
                        FormatBytesCompact(*d.mem_total_bytes), ratio * 100.0),
            inner, use_color);
      }
    }
  }
  out += BoxBottom(inner, use_color);

  // Memory & VMM Catalog panel
  out += BoxTop("Memory & VMM Catalog", inner, use_color);
  const std::uint64_t used_total = snap.resident_weights_bytes + snap.resident_state_bytes;
  if (snap.budget_bytes > 0) {
    const double ratio =
        static_cast<double>(used_total) / static_cast<double>(snap.budget_bytes);
    out += BoxLine(std::format("Budget {} {:>8} / {:<8} ({:5.1f}%)",
                               RenderBar(ratio, bar_w, use_color), FormatBytesCompact(used_total),
                               FormatBytesCompact(snap.budget_bytes), ratio * 100.0),
                   inner, use_color);
  }
  out += BoxLine(
      std::format("Weights: {:<10}  KV/State: {:<10}  Spill: {:<10}  Free: {}",
                  FormatBytesCompact(snap.resident_weights_bytes),
                  FormatBytesCompact(snap.resident_state_bytes),
                  FormatBytesCompact(snap.spill_bytes), FormatBytesCompact(snap.free_bytes)),
      inner, use_color);
  out += BoxLine(std::format("Reclaimable: {:<10}  Pinned: {:<10}  Swaps: {}  Page-ins: {}",
                             FormatBytesCompact(snap.reclaimable_bytes),
                             FormatBytesCompact(snap.pinned_bytes), snap.metrics.swaps_total,
                             snap.metrics.page_in_events),
                 inner, use_color);
  out += BoxBottom(inner, use_color);

  // Models panel
  out += BoxTop("Models", inner, use_color);
  if (snap.models.empty()) {
    out += BoxLine("no models reported", inner, use_color);
  } else {
    const std::size_t name_w = std::clamp<std::size_t>(inner > 46 ? inner - 46 : 12, 12, 32);
    out += BoxLine(std::format("{:<{}} {:<10} {:>9} {:>9} {:>6} {:>7}", "MODEL", name_w, "STATE",
                               "RESIDENT", "SPILL", "SLOTS", "SWAPms"),
                   inner, use_color);
    const std::size_t max_model_rows = rows > 20 ? static_cast<std::size_t>(rows - 18) : 4;
    const std::size_t shown = std::min(snap.models.size(), std::max<std::size_t>(1, max_model_rows));
    for (std::size_t i = 0; i < shown; ++i) {
      const auto& m = snap.models[i];
      const std::string slot_str =
          m.slots > 0 ? std::format("{}/{}", m.busy, m.slots)
                      : std::format("{}/{}", m.requests_running, m.requests_waiting);
      const std::string swap_str = m.last_swap_ms ? std::format("{:.0f}", *m.last_swap_ms) : "-";
      out += BoxLine(
          std::format("{:<{}} {:<10} {:>9} {:>9} {:>6} {:>7}", TruncateAscii(m.name, name_w),
                      name_w, TruncateAscii(m.state.empty() ? "unknown" : m.state, 10),
                      FormatBytesCompact(m.weight_resident_bytes + m.state_resident_bytes),
                      FormatBytesCompact(m.state_spilled_bytes), slot_str, swap_str),
          inner, use_color);
    }
    if (snap.models.size() > shown) {
      out += BoxLine(std::format("... {} more models", snap.models.size() - shown), inner,
                     use_color);
    }
  }
  out += BoxBottom(inner, use_color);

  // Throughput & Queues panel
  out += BoxTop("Throughput & Queues", inner, use_color);
  out += BoxLine(
      std::format("Running: {}  Waiting: {}  Slots: {}/{}  Yields: {}",
                  snap.metrics.total_running, snap.metrics.total_waiting, snap.busy_slots,
                  snap.total_slots, snap.metrics.request_yields),
      inner, use_color);
  out += BoxLine(std::format("Prefill {:>7.1f} t/s  {}", snap.prefill_tok_s,
                             RenderSparkline(snap.prefill_history, spark_w, 100.0)),
                 inner, use_color);
  out += BoxLine(std::format("Decode  {:>7.1f} t/s  {}", snap.decode_tok_s,
                             RenderSparkline(snap.decode_history, spark_w, 20.0)),
                 inner, use_color);
  out += BoxLine(std::format("TTFT    {:>7.1f} ms   {}", snap.avg_ttft_ms,
                             RenderSparkline(snap.ttft_history_ms, spark_w, 50.0)),
                 inner, use_color);
  out += BoxBottom(inner, use_color);

  if (use_color) {
    out += "\x1b[2m q quit   r refresh   p pause   +/- interval\x1b[0m\n";
  } else {
    out += " q quit   r refresh   p pause   +/- interval\n";
  }
  return out;
}

std::string FormatTopSnapshotJson(const TopSnapshot& snap) {
  std::string out = "{\"endpoint\":";
  base::json::AppendQuoted(snap.endpoint, out);
  out.append(",\"timestamp_utc\":");
  base::json::AppendQuoted(snap.timestamp_utc, out);
  out.append(std::format(",\"paused\":{},\"interval_ms\":{},\"version\":",
                         snap.paused ? "true" : "false", snap.interval_ms));
  base::json::AppendQuoted(snap.metrics.version, out);
  out.append(",\"devices\":[");
  for (std::size_t i = 0; i < snap.devices.size(); ++i) {
    if (i > 0) out.push_back(',');
    const auto& d = snap.devices[i];
    out.append(std::format("{{\"index\":{},\"name\":", d.device_index));
    base::json::AppendQuoted(d.name, out);
    out.append(std::format(",\"unified_memory\":{}", d.unified_memory ? "true" : "false"));
    OptionalDoubleJson("gpu_utilization_pct", d.gpu_utilization_pct, out);
    OptionalDoubleJson("mem_utilization_pct", d.mem_utilization_pct, out);
    out.append(",\"graphics_clock_mhz\":");
    out.append(d.graphics_clock_mhz ? std::to_string(*d.graphics_clock_mhz) : "null");
    out.append(",\"mem_clock_mhz\":");
    out.append(d.mem_clock_mhz ? std::to_string(*d.mem_clock_mhz) : "null");
    OptionalDoubleJson("power_watts", d.power_watts, out);
    OptionalDoubleJson("power_limit_watts", d.power_limit_watts, out);
    out.append(",\"temperature_c\":");
    out.append(d.temperature_c ? std::to_string(*d.temperature_c) : "null");
    OptionalU64Json("mem_used_bytes", d.mem_used_bytes, out);
    OptionalU64Json("mem_total_bytes", d.mem_total_bytes, out);
    out.push_back('}');
  }
  out.append(std::format(
      "],\"memory\":{{\"budget_bytes\":{},\"free_bytes\":{},\"resident_weights_bytes\":{},"
      "\"resident_state_bytes\":{},\"spill_bytes\":{},\"reclaimable_bytes\":{},\"pinned_bytes\":{}}},"
      "\"throughput\":{{\"prefill_tok_s\":{:.2f},\"decode_tok_s\":{:.2f},\"avg_ttft_ms\":{:.2f},"
      "\"running\":{},\"waiting\":{},\"busy_slots\":{},\"total_slots\":{},\"swaps_total\":{},"
      "\"page_in_events\":{},\"request_yields\":{}}},\"models\":[",
      snap.budget_bytes, snap.free_bytes, snap.resident_weights_bytes, snap.resident_state_bytes,
      snap.spill_bytes, snap.reclaimable_bytes, snap.pinned_bytes, snap.prefill_tok_s,
      snap.decode_tok_s, snap.avg_ttft_ms, snap.metrics.total_running, snap.metrics.total_waiting,
      snap.busy_slots, snap.total_slots, snap.metrics.swaps_total, snap.metrics.page_in_events,
      snap.metrics.request_yields));
  for (std::size_t i = 0; i < snap.models.size(); ++i) {
    if (i > 0) out.push_back(',');
    const auto& m = snap.models[i];
    out.append("{\"name\":");
    base::json::AppendQuoted(m.name, out);
    out.append(",\"state\":");
    base::json::AppendQuoted(m.state, out);
    out.append(std::format(
        ",\"weight_bytes\":{},\"weight_resident_bytes\":{},\"state_resident_bytes\":{},"
        "\"state_spilled_bytes\":{},\"slots\":{},\"busy\":{},\"requests_running\":{},"
        "\"requests_waiting\":{}",
        m.weight_bytes, m.weight_resident_bytes, m.state_resident_bytes, m.state_spilled_bytes,
        m.slots, m.busy, m.requests_running, m.requests_waiting));
    OptionalDoubleJson("last_swap_ms", m.last_swap_ms, out);
    OptionalDoubleJson("kv_cache_usage_ratio", m.kv_cache_usage_ratio, out);
    out.push_back('}');
  }
  out.append("]");
  if (!snap.status_error.empty()) {
    out.append(",\"status_error\":");
    base::json::AppendQuoted(snap.status_error, out);
  }
  if (!snap.metrics_error.empty()) {
    out.append(",\"metrics_error\":");
    base::json::AppendQuoted(snap.metrics_error, out);
  }
  out.append("}\n");
  return out;
}

int RunTop(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::string endpoint = ResolveDefaultEndpoint();
  std::string mgmt_url = ResolveDefaultManagementUrl();
  std::string api_key = ResolveDefaultApiKey();
  std::string ca_cert;
  std::uint32_t interval_ms = 1000;
  bool once = false;
  bool as_json = false;
  bool no_color = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kTopHelp) ? kExitOk : kExitFailure;
    }
    if (arg == "--endpoint") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp top: --endpoint requires a URL\n");
        return kExitUsage;
      }
      endpoint = StripTrailingSlash(std::string(args[++i]));
    } else if (arg == "--management-url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp top: --management-url requires a URL\n");
        return kExitUsage;
      }
      mgmt_url = StripTrailingSlash(std::string(args[++i]));
    } else if (arg == "--api-key") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp top: --api-key requires a value\n");
        return kExitUsage;
      }
      api_key = std::string(args[++i]);
    } else if (arg == "--ca-cert") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp top: --ca-cert requires a path\n");
        return kExitUsage;
      }
      ca_cert = std::string(args[++i]);
    } else if (arg == "--interval") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp top: --interval requires milliseconds\n");
        return kExitUsage;
      }
      const auto ms = ParseU32(args[++i]);
      if (!ms || *ms < 100 || *ms > 60000) {
        WriteText(err, "llmp top: --interval must be between 100 and 60000 ms\n");
        return kExitUsage;
      }
      interval_ms = *ms;
    } else if (arg == "--once") {
      once = true;
    } else if (arg == "--json") {
      as_json = true;
    } else if (arg == "--no-color") {
      no_color = true;
    } else {
      WriteText(err, std::format("llmp top: unknown option '{}'\n", arg));
      return kExitUsage;
    }
  }

  if (!ValidateEndpointUrl(endpoint)) {
    WriteText(err, std::format("llmp top: invalid endpoint URL '{}' (must start with http:// or "
                               "https://)\n",
                               endpoint));
    return kExitUsage;
  }
  if (!ValidateEndpointUrl(mgmt_url)) {
    WriteText(err, std::format("llmp top: invalid management URL '{}' (must start with http:// "
                               "or https://)\n",
                               mgmt_url));
    return kExitUsage;
  }

  const bool out_tty = (::isatty(fileno(out)) == 1);
  const bool in_tty = (::isatty(STDIN_FILENO) == 1);
  const bool interactive = !once && !as_json && out_tty && in_tty;
  const bool use_color = !no_color && out_tty && !as_json;

  g_top_stop = 0;
  std::optional<std::chrono::steady_clock::time_point> prev_time;
  std::uint64_t prev_prompt = 0;
  std::uint64_t prev_gen = 0;
  TopSnapshot state;
  state.endpoint = endpoint;
  state.interval_ms = interval_ms;

  const auto sample_once = [&]() {
    const auto now = std::chrono::steady_clock::now();
    TopSnapshot next;
    next.endpoint = endpoint;
    next.timestamp_utc = CurrentUtcTimestamp();
    next.paused = state.paused;
    next.interval_ms = state.interval_ms;
    next.prefill_history = state.prefill_history;
    next.decode_history = state.decode_history;
    next.ttft_history_ms = state.ttft_history_ms;
    next.devices = providers::ProbeDeviceTelemetry();

    auto status_res = HttpGetUrl(endpoint + "/llmp/v1/status", api_key, ca_cert, 3L);
    if (!status_res && !mgmt_url.empty()) {
      auto fb = HttpGetUrl(mgmt_url + "/llmp/v1/node/status", api_key, ca_cert, 3L);
      if (fb) status_res = std::move(fb);
    }
    if (status_res) {
      MergeStatusJson(*status_res, next);
    } else {
      next.status_error = status_res.error();
    }

    auto metrics_res = HttpGetUrl(endpoint + "/metrics", api_key, ca_cert, 3L);
    if (metrics_res) {
      const TopMetrics parsed = ParsePrometheusMetrics(*metrics_res);
      MergeMetricsIntoSnapshot(parsed, next);
      if (prev_time) {
        const double dt_s = std::chrono::duration<double>(now - *prev_time).count();
        if (dt_s > 0.05) {
          if (parsed.total_prompt_tokens >= prev_prompt) {
            next.prefill_tok_s =
                static_cast<double>(parsed.total_prompt_tokens - prev_prompt) / dt_s;
          }
          if (parsed.total_generation_tokens >= prev_gen) {
            next.decode_tok_s =
                static_cast<double>(parsed.total_generation_tokens - prev_gen) / dt_s;
          }
        }
      }
      prev_time = now;
      prev_prompt = parsed.total_prompt_tokens;
      prev_gen = parsed.total_generation_tokens;
    } else {
      next.metrics_error = metrics_res.error();
    }

    PushHistory(next.prefill_history, next.prefill_tok_s);
    PushHistory(next.decode_history, next.decode_tok_s);
    PushHistory(next.ttft_history_ms, next.avg_ttft_ms);
    state = std::move(next);
  };

  if (!interactive) {
    sample_once();
    if (as_json) {
      return WriteText(out, FormatTopSnapshotJson(state)) ? kExitOk : kExitFailure;
    }
    const auto dims = platform::TerminalSize(fileno(out));
    return WriteText(out, RenderTopFrame(state, dims.cols, dims.rows, use_color)) ? kExitOk
                                                                                  : kExitFailure;
  }

  auto prev_sigint = std::signal(SIGINT, HandleTopSignal);
  auto prev_sigterm = std::signal(SIGTERM, HandleTopSignal);
  struct SignalRestore {
    void (*old_int)(int);
    void (*old_term)(int);
    ~SignalRestore() {
      std::signal(SIGINT, old_int);
      std::signal(SIGTERM, old_term);
    }
  } sig_restore{prev_sigint, prev_sigterm};

  platform::RawTerminalGuard raw_tty(STDIN_FILENO);
  AltScreenGuard alt_screen(out, true);

  bool need_refresh = true;
  while (g_top_stop == 0) {
    if (need_refresh && !state.paused) {
      sample_once();
    }
    need_refresh = false;
    const auto dims = platform::TerminalSize(fileno(out));
    WriteText(out, "\x1b[H\x1b[J");
    WriteText(out, RenderTopFrame(state, dims.cols, dims.rows, use_color));

    pollfd pfd{};
    pfd.fd = STDIN_FILENO;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, static_cast<int>(state.interval_ms));
    if (pr > 0 && (pfd.revents & POLLIN) != 0) {
      char ch = 0;
      const ssize_t n = ::read(STDIN_FILENO, &ch, 1);
      if (n <= 0) break;
      if (ch == 'q' || ch == 'Q' || ch == '\x03') {
        break;
      }
      if (ch == 'r' || ch == 'R') {
        const bool was_paused = state.paused;
        state.paused = false;
        sample_once();
        state.paused = was_paused;
      } else if (ch == 'p' || ch == 'P') {
        state.paused = !state.paused;
      } else if (ch == '+' || ch == '=') {
        state.interval_ms = std::min<std::uint32_t>(60000, state.interval_ms + 250);
      } else if (ch == '-' || ch == '_') {
        state.interval_ms = std::max<std::uint32_t>(200, state.interval_ms > 250
                                                               ? state.interval_ms - 250
                                                               : 200);
      }
    } else if (pr == 0) {
      need_refresh = true;
    }
  }

  return kExitOk;
}

}  // namespace llmp::cli
