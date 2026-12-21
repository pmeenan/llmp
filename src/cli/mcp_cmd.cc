// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/mcp_cmd.h"

#include <curl/curl.h>
#include <poll.h>
#include <unistd.h>

#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "base/build_info.h"
#include "base/json.h"
#include "cli/cli.h"
#include "cli/run_cmd.h"
#include "config/node_config.h"
#include "mcp/artifact_handles.h"
#include "mcp/mcp_tools.h"
#include "platform/file_lock.h"

namespace llmp::cli {
namespace {

constexpr std::size_t kMaxUpstreamBodyBytes = std::size_t{64} << 20U;
constexpr std::string_view kDefaultEndpoint = "http://127.0.0.1:8114";

constexpr std::string_view kMcpHelp =
    "Usage: llmp mcp [OPTIONS]\n"
    "\n"
    "Run the full-capability MCP (Model Context Protocol) JSON-RPC 2.0 server\n"
    "over stdio, reusing llmp_mcp_lib for 100% parity with remote /mcp.\n"
    "Logs and diagnostics go strictly to stderr.\n"
    "\n"
    "Options:\n"
    "  --endpoint URL      connect to an explicit HTTP/HTTPS llmp endpoint\n"
    "  --api-key KEY       bearer API key (default $LLMP_API_KEY)\n"
    "  --ca-cert PATH      PEM CA bundle for https:// verification\n"
    "  --standalone        spawn ephemeral local llmp-runtime with GPU lockfile\n"
    "  --admin             enable admin scope (exposes destructive remove_model)\n"
    "  --config FILE       node config file (default /etc/llmp/llmp.toml)\n"
    "  --runtime-bin PATH  explicit path to llmp-runtime binary\n"
    "  --lock-file PATH    GPU lockfile path\n"
    "  --lock-timeout SEC  wait up to SEC seconds for GPU lock (exit 3 if busy)\n"
    "  --timeout SEC       upstream HTTP timeout in seconds (default 0)\n"
    "  --help, -h          print this help\n";

bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

std::string LowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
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

std::string StripTrailingSlash(std::string url) {
  while (!url.empty() && url.back() == '/') {
    url.pop_back();
  }
  return url;
}

std::optional<std::int64_t> ParseI64(std::string_view s) {
  if (s.empty()) return std::nullopt;
  std::int64_t val = 0;
  const auto* end = s.data() + s.size();
  auto [ptr, ec] = std::from_chars(s.data(), end, val);
  if (ec != std::errc{} || ptr != end) return std::nullopt;
  return val;
}

std::optional<double> ParseDouble(std::string_view s) {
  if (s.empty()) return std::nullopt;
  std::string tmp(s);
  char* end = nullptr;
  const double v = std::strtod(tmp.c_str(), &end);
  if (end != tmp.c_str() + tmp.size() || !std::isfinite(v)) return std::nullopt;
  return v;
}

std::string CompactJsonLine(std::string_view raw) {
  if (auto doc = base::json::Parse(raw)) {
    std::string out;
    base::json::AppendValue(doc->root(), out);
    return out;
  }
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if (c == '\r' || c == '\n') {
      out.push_back(' ');
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::string ResolveEnvEndpoint() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env = std::getenv("LLMP_ENDPOINT"); env != nullptr && env[0] != '\0') {
    return StripTrailingSlash(env);
  }
  return {};
}

std::string ResolveConfiguredEndpoint(const std::optional<std::filesystem::path>& config_file) {
  if (std::string env = ResolveEnvEndpoint(); !env.empty()) {
    return env;
  }
  config::LoadOptions opts;
  if (config_file) {
    opts.main_file = *config_file;
    opts.main_file_optional = true;
  } else if (const char* env = std::getenv("LLMP_CONFIG"); env != nullptr && env[0] != '\0') {
    opts.main_file = std::filesystem::path(env);
    opts.main_file_optional = true;
  } else {
    opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
    opts.main_file_optional = true;
  }
  if (auto cfg = config::LoadNodeConfig(opts)) {
    return std::format("http://127.0.0.1:{}", cfg->client.port);
  }
  return std::string(kDefaultEndpoint);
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

struct UpstreamCurlState {
  std::string body;
  std::string sse_buf;
  bool stream_sse = false;
  bool overflow = false;
  std::unordered_map<std::string, std::string> headers;
  const std::function<void(std::string_view)>* on_sse_line = nullptr;
};

std::size_t UpstreamWriteCb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* st = static_cast<UpstreamCurlState*>(userdata);
  const std::size_t bytes = size * nmemb;
  if (st->body.size() + bytes > kMaxUpstreamBodyBytes) {
    st->overflow = true;
    return 0;
  }
  if (st->stream_sse && st->on_sse_line != nullptr && *st->on_sse_line) {
    st->sse_buf.append(ptr, bytes);
    std::size_t pos = 0;
    while (true) {
      const std::size_t nl = st->sse_buf.find('\n', pos);
      if (nl == std::string::npos) break;
      std::string_view line(st->sse_buf.data() + pos, nl - pos);
      if (line.ends_with('\r')) line.remove_suffix(1);
      if (line.starts_with("data:")) {
        std::string_view payload = line.substr(5);
        while (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
        (*st->on_sse_line)(payload);
      }
      pos = nl + 1;
    }
    if (pos > 0) st->sse_buf.erase(0, pos);
  }
  st->body.append(ptr, bytes);
  return bytes;
}

std::size_t UpstreamHeaderCb(char* buffer, std::size_t size, std::size_t nitems, void* userdata) {
  auto* st = static_cast<UpstreamCurlState*>(userdata);
  const std::size_t bytes = size * nitems;
  std::string_view line(buffer, bytes);
  const std::size_t colon = line.find(':');
  if (colon != std::string_view::npos) {
    const std::string name = LowerAscii(TrimAscii(line.substr(0, colon)));
    const std::string value(TrimAscii(line.substr(colon + 1)));
    if (!name.empty()) {
      st->headers[name] = value;
    }
  }
  return bytes;
}

int CurlProgressCb(void* /*clientp*/, curl_off_t /*dltotal*/, curl_off_t /*dlnow*/,
                   curl_off_t /*ultotal*/, curl_off_t /*ulnow*/) {
  return StandaloneSignalReceived() != 0 ? 1 : 0;
}

std::expected<mcp::UpstreamResponse, std::string> CurlUpstreamCall(
    const std::string& base_url, const std::string& api_key, const std::string& ca_cert_path,
    int timeout_seconds, const mcp::UpstreamRequest& req) {
  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init failed");

  const std::string url = StripTrailingSlash(base_url) + req.path;
  UpstreamCurlState st;
  st.stream_sse = req.stream_sse;
  st.on_sse_line = &req.on_sse_line;

  CurlSlist hdrs;
  hdrs.reset(curl_slist_append(hdrs.release(), "Accept: */*"));
  if (!req.content_type.empty()) {
    const std::string ct = std::format("Content-Type: {}", req.content_type);
    hdrs.reset(curl_slist_append(hdrs.release(), ct.c_str()));
  }
  bool saw_auth = false;
  for (const auto& [k, v] : req.headers) {
    if (LowerAscii(k) == "authorization") saw_auth = true;
    const std::string line = std::format("{}: {}", k, v);
    hdrs.reset(curl_slist_append(hdrs.release(), line.c_str()));
  }
  if (!saw_auth && !api_key.empty()) {
    const std::string auth = std::format("Authorization: Bearer {}", api_key);
    hdrs.reset(curl_slist_append(hdrs.release(), auth.c_str()));
  }

  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, hdrs.get());
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, UpstreamWriteCb);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &st);
  curl_easy_setopt(curl.get(), CURLOPT_HEADERFUNCTION, UpstreamHeaderCb);
  curl_easy_setopt(curl.get(), CURLOPT_HEADERDATA, &st);
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, CurlProgressCb);
  if (timeout_seconds > 0) {
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, static_cast<long>(timeout_seconds));
  }
  if (!ca_cert_path.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, ca_cert_path.c_str());
  }

  if (req.method == "GET") {
    curl_easy_setopt(curl.get(), CURLOPT_HTTPGET, 1L);
  } else {
    curl_easy_setopt(curl.get(), CURLOPT_CUSTOMREQUEST, req.method.c_str());
    if (!req.body.empty() || req.method == "POST" || req.method == "PUT" ||
        req.method == "PATCH") {
      curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, req.body.data());
      curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE, static_cast<long>(req.body.size()));
    }
  }

  const CURLcode rc = curl_easy_perform(curl.get());
  if (st.overflow) return std::unexpected("upstream response exceeded maximum size");
  if (rc != CURLE_OK) return std::unexpected(curl_easy_strerror(rc));

  long status = 0;
  (void)curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
  return mcp::UpstreamResponse{
      .status = static_cast<int>(status),
      .body = std::move(st.body),
      .headers = std::move(st.headers),
  };
}

}  // namespace

int RunMcpStdioWithTransport(const McpCliOptions& options, std::FILE* in, std::FILE* out,
                             std::FILE* err, mcp::UpstreamTransportFn transport) {
  mcp::ArtifactStore artifacts;
  mcp::ConversationState conversations;
  mcp::McpToolContext ctx;
  ctx.public_base_url = options.endpoint.value_or(std::string(kDefaultEndpoint));
  ctx.version = std::string(base::GetBuildInfo().version);
  ctx.session_id = "cli-stdio";
  ctx.auth_scope = options.admin ? mcp::AuthScope::kAdmin : mcp::AuthScope::kInference;
  if (!options.api_key.empty()) {
    // Send Bearer auth only (never X-Api-Key, which switches /v1/models into
    // Anthropic format without OpenAI `modalities` metadata).
    ctx.authorization_header = "Bearer " + options.api_key;
  }
  ctx.artifacts = &artifacts;
  ctx.conversations = &conversations;
  ctx.transport = std::move(transport);

  constexpr std::size_t kMaxMcpLineBytes = std::size_t{16} << 20U;
  auto dispatch_line = [&](std::string_view raw) -> bool {
    const std::string_view trimmed = TrimAscii(raw);
    if (trimmed.empty()) return true;
    if (auto reply = mcp::HandleMcpMessage(trimmed, ctx)) {
      const std::string out_line = CompactJsonLine(*reply) + "\n";
      if (!WriteAll(out, out_line)) {
        WriteAll(err, "llmp mcp: cannot write to standard output\n");
        return false;
      }
    }
    return true;
  };

  std::string line;
  bool discard_until_nl = false;
  const int in_fd = ::fileno(in);
  if (in_fd >= 0) {
    std::array<char, 8192> buf{};
    bool stop = false;
    while (!stop) {
      if (const int sig = StandaloneSignalReceived(); sig != 0) {
        return 128 + sig;
      }
      struct pollfd pfd{};
      pfd.fd = in_fd;
      pfd.events = POLLIN;
      const int pr = ::poll(&pfd, 1, 200);
      if (pr == 0) continue;
      if (pr < 0) {
        if (errno == EINTR) continue;
        break;
      }
      const ssize_t n = ::read(in_fd, buf.data(), buf.size());
      if (n < 0) {
        if (errno == EINTR) continue;
        break;
      }
      if (n == 0) break;
      const std::string_view chunk(buf.data(), static_cast<std::size_t>(n));
      std::size_t pos = 0;
      while (pos < chunk.size()) {
        const std::size_t nl = chunk.find('\n', pos);
        if (nl == std::string_view::npos) {
          if (!discard_until_nl) {
            if (line.size() + (chunk.size() - pos) > kMaxMcpLineBytes) {
              line.clear();
              discard_until_nl = true;
            } else {
              line.append(chunk.data() + pos, chunk.size() - pos);
            }
          }
          break;
        }
        if (discard_until_nl) {
          discard_until_nl = false;
        } else {
          if (line.size() + (nl - pos) > kMaxMcpLineBytes) {
            line.clear();
          } else {
            line.append(chunk.data() + pos, nl - pos);
            if (!dispatch_line(line)) {
              stop = true;
              return kExitFailure;
            }
            line.clear();
          }
        }
        pos = nl + 1;
      }
    }
  } else {
    std::array<char, 4096> buf{};
    while (std::fgets(buf.data(), static_cast<int>(buf.size()), in) != nullptr) {
      if (const int sig = StandaloneSignalReceived(); sig != 0) {
        return 128 + sig;
      }
      const std::string_view chunk(buf.data());
      if (!chunk.empty() && chunk.back() == '\n') {
        if (discard_until_nl) {
          discard_until_nl = false;
          continue;
        }
        if (line.size() + chunk.size() > kMaxMcpLineBytes) {
          line.clear();
          continue;
        }
        line.append(chunk);
        if (!dispatch_line(line)) return kExitFailure;
        line.clear();
      } else if (!discard_until_nl) {
        if (line.size() + chunk.size() > kMaxMcpLineBytes) {
          line.clear();
          discard_until_nl = true;
        } else {
          line.append(chunk);
        }
      }
    }
  }
  if (!discard_until_nl && !line.empty() && StandaloneSignalReceived() == 0) {
    if (!dispatch_line(line)) return kExitFailure;
  }
  if (const int sig = StandaloneSignalReceived(); sig != 0) {
    return 128 + sig;
  }
  return kExitOk;
}

int RunMcp(std::span<const std::string_view> args, std::FILE* in, std::FILE* out, std::FILE* err) {
  McpCliOptions opts;
  opts.lock_path = platform::FileLock::DefaultGpuLockPath();
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env_key = std::getenv("LLMP_API_KEY"); env_key != nullptr && env_key[0] != '\0') {
    opts.api_key = env_key;
  }

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    auto need_val = [&](std::string_view flag) -> std::optional<std::string_view> {
      if (i + 1 >= args.size()) {
        WriteAll(err, std::format("llmp mcp: {} requires a value\n", flag));
        return std::nullopt;
      }
      return args[++i];
    };
    if (a == "--help" || a == "-h") {
      return WriteAll(out, kMcpHelp) ? kExitOk : kExitFailure;
    }
    if (a == "--endpoint") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      opts.endpoint = StripTrailingSlash(std::string(*v));
    } else if (a == "--api-key") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      opts.api_key = std::string(*v);
    } else if (a == "--ca-cert") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      opts.ca_cert_path = std::string(*v);
    } else if (a == "--standalone") {
      opts.standalone = true;
    } else if (a == "--admin") {
      opts.admin = true;
    } else if (a == "--config") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      opts.config_file = std::filesystem::path(*v);
    } else if (a == "--runtime-bin") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      opts.runtime_bin = std::filesystem::path(*v);
    } else if (a == "--lock-file") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      opts.lock_path = std::filesystem::path(*v);
    } else if (a == "--lock-timeout") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      auto parsed = ParseDouble(*v);
      if (!parsed || *parsed < 0.0 || *parsed > 1e9) {
        WriteAll(err, "llmp mcp: --lock-timeout must be a finite non-negative number of seconds\n");
        return kExitUsage;
      }
      opts.lock_timeout = std::chrono::milliseconds(static_cast<std::int64_t>(*parsed * 1000.0));
    } else if (a == "--timeout") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      auto parsed = ParseI64(*v);
      if (!parsed || *parsed < 0 || *parsed > std::numeric_limits<int>::max()) {
        WriteAll(err, "llmp mcp: --timeout must be a safe non-negative integer\n");
        return kExitUsage;
      }
      opts.timeout_seconds = static_cast<int>(*parsed);
    } else {
      WriteAll(err, std::format("llmp mcp: unknown option '{}'\n", a));
      return kExitUsage;
    }
  }

  if (opts.standalone && opts.endpoint) {
    WriteAll(err, "llmp mcp: --standalone and --endpoint are mutually exclusive\n");
    return kExitUsage;
  }

  StandaloneRuntimeGuard guard;
  std::string target_url;
  const std::string env_endpoint = ResolveEnvEndpoint();
  if (opts.endpoint) {
    target_url = *opts.endpoint;
  } else if (!opts.standalone && !env_endpoint.empty()) {
    target_url = env_endpoint;
  } else if (!opts.standalone) {
    const std::string candidate = ResolveConfiguredEndpoint(opts.config_file);
    if (ProbeDaemonHealthy(candidate, opts.api_key, opts.ca_cert_path)) {
      target_url = candidate;
    }
  }
  if (target_url.empty()) {
    auto started = StandaloneRuntimeGuard::Start(opts.config_file, opts.runtime_bin,
                                                 opts.lock_path, opts.lock_timeout);
    if (!started) {
      WriteAll(err, std::format("llmp mcp: {}\n", started.error().second));
      return started.error().first;
    }
    guard = std::move(*started);
    target_url = guard.endpoint();
  }
  opts.endpoint = target_url;

  const std::string api_key = opts.api_key;
  const std::string ca_cert = opts.ca_cert_path;
  const int timeout_s = opts.timeout_seconds;
  mcp::UpstreamTransportFn transport = [target_url, api_key, ca_cert,
                                        timeout_s](const mcp::UpstreamRequest& req) {
    return CurlUpstreamCall(target_url, api_key, ca_cert, timeout_s, req);
  };

  return RunMcpStdioWithTransport(opts, in, out, err, std::move(transport));
}

}  // namespace llmp::cli
