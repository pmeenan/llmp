// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/run_cmd.h"

#include <arpa/inet.h>
#include <curl/curl.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"
#include "cli/cli.h"
#include "config/config_edit.h"
#include "config/node_config.h"
#include "platform/file_lock.h"
#include "platform/files.h"
#include "platform/process.h"

namespace llmp::cli {
namespace {

constexpr std::size_t kMaxFileBytes = std::size_t{64} << 20U;
constexpr std::size_t kMaxHttpResponseBytes = std::size_t{128} << 20U;
constexpr std::size_t kMaxNdjsonLineBytes = std::size_t{16} << 20U;
constexpr std::string_view kDefaultEndpoint = "http://127.0.0.1:8114";
constexpr int kDefaultKeepaliveSeconds = 300;

// Signal state shared with SIGINT/SIGTERM handler while standalone runtime is active.
std::atomic<pid_t> g_standalone_child_pid{-1};
volatile std::sig_atomic_t g_standalone_signal = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
std::mutex g_sig_mutex;
int g_sig_refcount = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
struct sigaction g_prev_sigint{};   // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
struct sigaction g_prev_sigterm{};  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

void StandaloneSignalHandler(int sig) noexcept {
  g_standalone_signal = sig;
  const pid_t child = g_standalone_child_pid.load(std::memory_order_relaxed);
  if (child > 0) {
    (void)::kill(child, SIGTERM);
  }
}

void InstallStandaloneSignalHandlers() noexcept {
  std::lock_guard<std::mutex> lock(g_sig_mutex);
  if (g_sig_refcount++ == 0) {
    g_standalone_signal = 0;
    struct sigaction sa{};
    sa.sa_handler = StandaloneSignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // No SA_RESTART so blocking poll/read unwind cleanly.
    (void)::sigaction(SIGINT, &sa, &g_prev_sigint);
    (void)::sigaction(SIGTERM, &sa, &g_prev_sigterm);
  }
}

void RestoreStandaloneSignalHandlers() noexcept {
  std::lock_guard<std::mutex> lock(g_sig_mutex);
  if (g_sig_refcount > 0 && --g_sig_refcount == 0) {
    (void)::sigaction(SIGINT, &g_prev_sigint, nullptr);
    (void)::sigaction(SIGTERM, &g_prev_sigterm, nullptr);
    g_standalone_child_pid.store(-1, std::memory_order_relaxed);
  }
}

constexpr std::string_view kRunHelp =
    "Usage: llmp run [OPTIONS] [PROMPT|@FILE]\n"
    "\n"
    "Invoke any llmp HTTP inference endpoint from the CLI, in single-shot, batch\n"
    "NDJSON, or persistent --keepalive mode. Routes to a running llmp.service by\n"
    "default; if none is running or --standalone is passed, acquires the GPU\n"
    "lockfile and spawns an ephemeral loopback llmp-runtime for the session.\n"
    "\n"
    "Operations:\n"
    "  --op OP               chat (default), responses, messages, embed, decide,\n"
    "                        image, image-edit, speech, transcribe, video, raw\n"
    "  --endpoint-path PATH  explicit HTTP path (e.g. /v1/chat/completions)\n"
    "  --method METHOD       HTTP method for raw calls (default POST)\n"
    "  --body JSON|@FILE     raw JSON request body\n"
    "\n"
    "Prompt & Parameters:\n"
    "  --model NAME|default  model name or 'default' (resolved server-side)\n"
    "  -p, --prompt TEXT     prompt text (or positional argument; @FILE reads file)\n"
    "  --prompt-file PATH    read prompt text from file\n"
    "  --system TEXT         optional system prompt\n"
    "  --input PATH          multimodal input file (image/audio/video/PDF) or JSON\n"
    "                        file containing state & questions for --op decide\n"
    "  --json-schema S|@FILE JSON schema for structured output\n"
    "  --decision-layout L   decision_attention_layout for --op decide:\n"
    "                        state_sees_own_question, state_sees_no_questions,\n"
    "                        or state_sees_all_questions\n"
    "  --voice VOICE         voice identifier for --op speech\n"
    "  --max-tokens N        maximum generated tokens\n"
    "  --temperature F       sampling temperature\n"
    "  --output-dir DIR      write generated media (PNG/WAV/MP4) to DIR\n"
    "                        (required for --op speech)\n"
    "\n"
    "Batch & Keepalive (NDJSON on stdout, logs strictly on stderr):\n"
    "  --batch FILE          process NDJSON request frames from FILE\n"
    "  --stdin               process NDJSON request frames from stdin\n"
    "  --keepalive[=SEC]     keep stdin NDJSON loop open (default idle 300 s)\n"
    "  --fail-fast           abort batch on first failed frame\n"
    "  --dry-run             validate frames/files/schemas without inference\n"
    "\n"
    "Routing & Locking:\n"
    "  --endpoint URL        connect directly to an explicit HTTP/HTTPS endpoint\n"
    "  --api-key KEY         optional bearer token (default $LLMP_API_KEY)\n"
    "  --ca-cert PATH        optional PEM CA bundle for https:// endpoints\n"
    "  --standalone          force ephemeral local llmp-runtime + GPU lockfile\n"
    "  --config FILE         node config path (default /etc/llmp/llmp.toml)\n"
    "  --runtime-bin PATH    explicit path to llmp-runtime binary\n"
    "  --lock-file PATH      GPU lockfile path\n"
    "  --lock-timeout SEC    wait up to SEC seconds for lock (default 0; exit 3)\n"
    "  --timeout SEC         per-request HTTP timeout in seconds (default 0)\n"
    "  --help, -h            print this help\n";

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

std::string Quoted(std::string_view s) {
  std::string out;
  base::json::AppendQuoted(s, out);
  return out;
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

struct CurlBuf {
  std::string body;
  std::string content_type;
  bool overflow = false;
};

std::size_t CurlWriteCb(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* buf = static_cast<CurlBuf*>(userdata);
  const std::size_t n = size * nmemb;
  if (buf->body.size() + n > kMaxHttpResponseBytes) {
    buf->overflow = true;
    return 0;
  }
  buf->body.append(ptr, n);
  return n;
}

std::size_t CurlHeaderCb(char* ptr, std::size_t size, std::size_t nitems, void* userdata) {
  auto* buf = static_cast<CurlBuf*>(userdata);
  const std::size_t n = size * nitems;
  std::string_view line(ptr, n);
  const std::size_t colon = line.find(':');
  if (colon != std::string_view::npos) {
    const std::string key = LowerAscii(TrimAscii(line.substr(0, colon)));
    if (key == "content-type") {
      buf->content_type = std::string(TrimAscii(line.substr(colon + 1)));
    }
  }
  return n;
}

std::expected<std::vector<std::uint8_t>, std::string> ReadFileBytes(std::string_view raw_path) {
  if (raw_path.empty()) return std::unexpected("file path must not be empty");
  std::filesystem::path p(raw_path);
  std::error_code ec;
  const auto st = std::filesystem::status(p, ec);
  if (ec || !std::filesystem::is_regular_file(st)) {
    return std::unexpected(std::format("file '{}' is not a readable regular file", raw_path));
  }
  const auto sz = std::filesystem::file_size(p, ec);
  if (ec || sz > kMaxFileBytes) {
    return std::unexpected(
        std::format("file '{}' exceeds maximum size ({} bytes)", raw_path, kMaxFileBytes));
  }
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    return std::unexpected(std::format("cannot open file '{}'", raw_path));
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
  if (sz > 0) {
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz));
    if (!in) {
      return std::unexpected(std::format("cannot read file '{}'", raw_path));
    }
  }
  return bytes;
}

std::expected<std::string, std::string> ReadFileText(std::string_view raw_path) {
  auto bytes = ReadFileBytes(raw_path);
  if (!bytes) return std::unexpected(bytes.error());
  return std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size());
}

std::expected<std::string, std::string> ResolveInlineOrFile(std::string_view value) {
  if (value.starts_with('@') && value.size() > 1) {
    return ReadFileText(value.substr(1));
  }
  return std::string(value);
}

std::string GuessMimeFromPathOrBytes(std::string_view path,
                                     std::span<const std::uint8_t> bytes,
                                     std::string_view fallback) {
  if (bytes.size() >= 8 && bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' &&
      bytes[3] == 'G') {
    return "image/png";
  }
  if (bytes.size() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) {
    return "image/jpeg";
  }
  if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
      std::memcmp(bytes.data() + 8, "WEBP", 4) == 0) {
    return "image/webp";
  }
  if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
      std::memcmp(bytes.data() + 8, "WAVE", 4) == 0) {
    return "audio/wav";
  }
  if (bytes.size() >= 8 && std::memcmp(bytes.data() + 4, "ftyp", 4) == 0) {
    return "video/mp4";
  }
  if (bytes.size() >= 4 && std::memcmp(bytes.data(), "%PDF", 4) == 0) {
    return "application/pdf";
  }
  const std::string ext = LowerAscii(std::filesystem::path(path).extension().string());
  if (ext == ".png") return "image/png";
  if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
  if (ext == ".webp") return "image/webp";
  if (ext == ".gif") return "image/gif";
  if (ext == ".wav") return "audio/wav";
  if (ext == ".mp3") return "audio/mpeg";
  if (ext == ".flac") return "audio/flac";
  if (ext == ".ogg") return "audio/ogg";
  if (ext == ".mp4") return "video/mp4";
  if (ext == ".pdf") return "application/pdf";
  if (ext == ".json") return "application/json";
  return std::string(fallback);
}

std::string ExtForMime(std::string_view mime, std::string_view op) {
  const std::string m = LowerAscii(mime);
  if (m.find("image/png") != std::string::npos) return ".png";
  if (m.find("image/jpeg") != std::string::npos) return ".jpg";
  if (m.find("image/webp") != std::string::npos) return ".webp";
  if (m.find("audio/wav") != std::string::npos || m.find("audio/x-wav") != std::string::npos) {
    return ".wav";
  }
  if (m.find("audio/mpeg") != std::string::npos) return ".mp3";
  if (m.find("audio/flac") != std::string::npos) return ".flac";
  if (m.find("video/mp4") != std::string::npos) return ".mp4";
  if (op == "image" || op == "image-edit" || op == "images") return ".png";
  if (op == "speech" || op == "tts") return ".wav";
  if (op == "video" || op == "videos") return ".mp4";
  return ".bin";
}

std::string SanitizeFilenameToken(std::string_view id) {
  std::string out;
  out.reserve(id.size());
  for (char ch : id) {
    const auto c = static_cast<unsigned char>(ch);
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
        c == '-' || c == '_') {
      out.push_back(ch);
    } else {
      out.push_back('_');
    }
  }
  if (out.empty()) return "artifact";
  if (out.size() > 64) out.resize(64);
  return out;
}

std::string Sha256Hex(std::span<const std::uint8_t> bytes) {
  base::Sha256 hasher;
  hasher.Update(std::as_bytes(bytes));
  return base::ToHex(hasher.Finish());
}

std::expected<ArtifactRecord, std::string> WriteOneArtifact(
    const std::filesystem::path& dir, std::string_view filename, std::string_view mime,
    std::span<const std::uint8_t> bytes) {
  if (filename.find("..") != std::string_view::npos ||
      filename.find('/') != std::string_view::npos ||
      filename.find('\\') != std::string_view::npos || filename.empty()) {
    return std::unexpected("invalid artifact filename");
  }
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot create output directory '{}': {}", dir.string(), ec.message()));
  }
  const std::filesystem::path base_name(filename);
  const std::string stem = base_name.stem().string();
  const std::string ext = base_name.extension().string();

  std::filesystem::path dest;
  int fd = -1;
  for (int attempt = 1; attempt <= 10000; ++attempt) {
    const std::string candidate_name =
        (attempt == 1) ? std::string(filename) : std::format("{}-{}{}", stem, attempt, ext);
    dest = dir / candidate_name;
    fd = ::open(dest.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd >= 0) break;
    if (errno != EEXIST) {
      return std::unexpected(
          std::format("cannot create artifact file '{}': {}", dest.string(), std::strerror(errno)));
    }
  }
  if (fd < 0) {
    return std::unexpected(
        std::format("cannot allocate unique artifact filename for '{}'", filename));
  }

  std::size_t written = 0;
  while (written < bytes.size()) {
    const ssize_t n = ::write(fd, bytes.data() + written, bytes.size() - written);
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      (void)::close(fd);
      (void)::unlink(dest.c_str());
      return std::unexpected(
          std::format("cannot write artifact file '{}': {}", dest.string(), std::strerror(err)));
    }
    written += static_cast<std::size_t>(n);
  }
  if (::close(fd) != 0) {
    const int err = errno;
    (void)::unlink(dest.c_str());
    return std::unexpected(
        std::format("cannot close artifact file '{}': {}", dest.string(), std::strerror(err)));
  }
  return ArtifactRecord{
      .path = dest.string(),
      .mime = std::string(mime),
      .sha256 = Sha256Hex(bytes),
      .bytes = static_cast<std::uint64_t>(bytes.size()),
  };
}

std::string ValueToJson(const base::json::Value& v) {
  std::string out;
  base::json::AppendValue(v, out);
  return out;
}

void AppendObjectWithoutOrRedacted(const base::json::Value& obj, std::string_view redact_key,
                                   std::string& out) {
  out.push_back('{');
  for (std::size_t i = 0; i < obj.size(); ++i) {
    if (i > 0) out.push_back(',');
    const std::string_view key = obj.key(i);
    base::json::AppendQuoted(key, out);
    out.push_back(':');
    if (key == redact_key && obj.member(i).is_string()) {
      base::json::AppendQuoted("[saved to artifact]", out);
    } else {
      base::json::AppendValue(obj.member(i), out);
    }
  }
  out.push_back('}');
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

std::optional<int> ParseBoundedNonNegInt(std::string_view s, int max_val) {
  auto parsed = ParseI64(s);
  if (!parsed || *parsed < 0 || *parsed > max_val) return std::nullopt;
  return static_cast<int>(*parsed);
}

std::optional<std::chrono::milliseconds> ParseLockTimeoutMs(std::string_view s) {
  auto parsed = ParseDouble(s);
  if (!parsed || *parsed < 0.0 || *parsed > 1e9) return std::nullopt;
  return std::chrono::milliseconds(static_cast<std::int64_t>(*parsed * 1000.0));
}

bool IsValidDecisionLayout(std::string_view layout) {
  return layout == "state_sees_own_question" || layout == "state_sees_no_questions" ||
         layout == "state_sees_all_questions";
}

std::string AudioFormatFromMime(std::string_view data_uri) {
  if (data_uri.starts_with("data:audio/mpeg")) return "mp3";
  if (data_uri.starts_with("data:audio/mp3")) return "mp3";
  if (data_uri.starts_with("data:audio/flac")) return "flac";
  if (data_uri.starts_with("data:audio/ogg")) return "ogg";
  return "wav";
}

std::string MergeJsonObjectOverrides(const base::json::Value& obj,
                                     const std::optional<std::string>& model_override,
                                     const std::optional<std::string>& inject_model_if_missing,
                                     const std::optional<std::string>& layout_override) {
  bool saw_model = false;
  bool saw_layout = false;
  std::string out;
  out.push_back('{');
  for (std::size_t i = 0; i < obj.size(); ++i) {
    if (i > 0) out.push_back(',');
    const std::string_view key = obj.key(i);
    base::json::AppendQuoted(key, out);
    out.push_back(':');
    if (key == "model") {
      saw_model = true;
      if (model_override) {
        base::json::AppendQuoted(*model_override, out);
        continue;
      }
    } else if (key == "decision_attention_layout") {
      saw_layout = true;
      if (layout_override) {
        base::json::AppendQuoted(*layout_override, out);
        continue;
      }
    }
    base::json::AppendValue(obj.member(i), out);
  }
  bool need_comma = obj.size() > 0;
  if (!saw_model && (model_override || inject_model_if_missing)) {
    if (need_comma) out.push_back(',');
    out += "\"model\":";
    base::json::AppendQuoted(model_override ? *model_override : *inject_model_if_missing, out);
    need_comma = true;
  }
  if (!saw_layout && layout_override) {
    if (need_comma) out.push_back(',');
    out += "\"decision_attention_layout\":";
    base::json::AppendQuoted(*layout_override, out);
  }
  out.push_back('}');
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

std::string ResolveDefaultApiKey() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env = std::getenv("LLMP_API_KEY"); env != nullptr && env[0] != '\0') {
    return env;
  }
  return {};
}

int CurlProgressCb(void* /*clientp*/, curl_off_t /*dltotal*/, curl_off_t /*dlnow*/,
                   curl_off_t /*ultotal*/, curl_off_t /*ulnow*/) {
  return StandaloneSignalReceived() != 0 ? 1 : 0;
}

std::expected<RunHttpResponse, std::string> CurlRequest(
    std::string_view base_url, std::string_view api_key, std::string_view ca_cert_path,
    int timeout_seconds, std::string_view method, std::string_view path,
    std::string_view content_type, std::string_view body) {
  EnsureCurlInit();
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init failed");

  const std::string url = StripTrailingSlash(std::string(base_url)) + std::string(path);
  CurlBuf buf;
  CurlSlist headers;
  headers.reset(curl_slist_append(headers.release(), "Accept: */*"));
  if (!content_type.empty()) {
    const std::string ct = std::format("Content-Type: {}", content_type);
    headers.reset(curl_slist_append(headers.release(), ct.c_str()));
  }
  if (!api_key.empty()) {
    const std::string auth = std::format("Authorization: Bearer {}", api_key);
    headers.reset(curl_slist_append(headers.release(), auth.c_str()));
  }

  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, CurlWriteCb);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buf);
  curl_easy_setopt(curl.get(), CURLOPT_HEADERFUNCTION, CurlHeaderCb);
  curl_easy_setopt(curl.get(), CURLOPT_HEADERDATA, &buf);
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, CurlProgressCb);
  if (timeout_seconds > 0) {
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, static_cast<long>(timeout_seconds));
  }
  if (!ca_cert_path.empty()) {
    const std::string ca(ca_cert_path);
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, ca.c_str());
  }

  std::string method_str(method);
  if (method_str == "GET") {
    curl_easy_setopt(curl.get(), CURLOPT_HTTPGET, 1L);
  } else {
    curl_easy_setopt(curl.get(), CURLOPT_CUSTOMREQUEST, method_str.c_str());
    if (!body.empty() || method_str == "POST" || method_str == "PUT" || method_str == "PATCH") {
      curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDS, body.data());
      curl_easy_setopt(curl.get(), CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    }
  }

  const CURLcode rc = curl_easy_perform(curl.get());
  if (buf.overflow) {
    return std::unexpected("HTTP response exceeded maximum size limit");
  }
  if (rc != CURLE_OK) {
    return std::unexpected(curl_easy_strerror(rc));
  }
  long status = 0;
  (void)curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
  return RunHttpResponse{
      .status = static_cast<int>(status),
      .content_type = std::move(buf.content_type),
      .body = std::move(buf.body),
  };
}

std::expected<std::pair<std::uint16_t, std::uint16_t>, std::string> PickTwoDistinctLoopbackPorts() {
  auto bind_one = []() -> std::expected<std::pair<int, std::uint16_t>, std::string> {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      return std::unexpected(std::format("socket() failed: {}", std::strerror(errno)));
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
      const int err = errno;
      (void)::close(fd);
      return std::unexpected(std::format("bind(127.0.0.1:0) failed: {}", std::strerror(err)));
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
      const int err = errno;
      (void)::close(fd);
      return std::unexpected(std::format("getsockname() failed: {}", std::strerror(err)));
    }
    return std::pair{fd, ntohs(addr.sin_port)};
  };

  auto first = bind_one();
  if (!first) return std::unexpected(first.error());
  auto second = bind_one();
  (void)::close(first->first);
  if (!second) return std::unexpected(second.error());
  (void)::close(second->first);
  if (first->second == second->second) {
    return std::unexpected("failed to allocate distinct loopback ports");
  }
  return std::pair{first->second, second->second};
}

bool IsTlsSection(std::string_view section) {
  return section == "tls" || section.starts_with("tls.");
}

bool IsStrippedKey(std::string_view section, std::string_view key) {
  if (IsTlsSection(section)) return true;
  if (section == "client" || section == "management") {
    return key == "bind" || key == "port";
  }
  if (section.empty()) {
    return key == "client.bind" || key == "client.port" || key == "management.bind" ||
           key == "management.port" || key == "tls" || key.starts_with("tls.");
  }
  return false;
}

std::string NormalizeTomlKey(std::string_view raw_key) {
  std::string out;
  for (char ch : raw_key) {
    if (std::isspace(static_cast<unsigned char>(ch)) == 0) out.push_back(ch);
  }
  return out;
}

enum class TomlStrState : std::uint8_t { kNone, kBasic, kBasicMl, kLiteral, kLiteralMl };

void AdvanceTomlScanState(std::string_view line, TomlStrState& str_state, int& bracket_depth,
                          int& brace_depth) {
  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    switch (str_state) {
      case TomlStrState::kNone:
        if (c == '#') return;
        if (c == '"') {
          if (i + 2 < line.size() && line[i + 1] == '"' && line[i + 2] == '"') {
            str_state = TomlStrState::kBasicMl;
            i += 2;
          } else {
            str_state = TomlStrState::kBasic;
          }
        } else if (c == '\'') {
          if (i + 2 < line.size() && line[i + 1] == '\'' && line[i + 2] == '\'') {
            str_state = TomlStrState::kLiteralMl;
            i += 2;
          } else {
            str_state = TomlStrState::kLiteral;
          }
        } else if (c == '[') {
          ++bracket_depth;
        } else if (c == ']' && bracket_depth > 0) {
          --bracket_depth;
        } else if (c == '{') {
          ++brace_depth;
        } else if (c == '}' && brace_depth > 0) {
          --brace_depth;
        }
        break;
      case TomlStrState::kBasic:
        if (c == '\\' && i + 1 < line.size()) {
          ++i;
        } else if (c == '"') {
          str_state = TomlStrState::kNone;
        }
        break;
      case TomlStrState::kBasicMl:
        if (c == '\\' && i + 1 < line.size()) {
          ++i;
        } else if (c == '"' && i + 2 < line.size() && line[i + 1] == '"' && line[i + 2] == '"') {
          str_state = TomlStrState::kNone;
          i += 2;
        }
        break;
      case TomlStrState::kLiteral:
        if (c == '\'') str_state = TomlStrState::kNone;
        break;
      case TomlStrState::kLiteralMl:
        if (c == '\'' && i + 2 < line.size() && line[i + 1] == '\'' && line[i + 2] == '\'') {
          str_state = TomlStrState::kNone;
          i += 2;
        }
        break;
    }
  }
  if (str_state == TomlStrState::kBasic || str_state == TomlStrState::kLiteral) {
    str_state = TomlStrState::kNone;
  }
}

std::optional<std::string> ParseTomlTableHeader(std::string_view trimmed) {
  if (trimmed.starts_with("[[")) {
    const std::size_t end = trimmed.find("]]", 2);
    if (end == std::string_view::npos) return std::nullopt;
    const std::string_view after = TrimAscii(trimmed.substr(end + 2));
    if (!after.empty() && !after.starts_with('#')) return std::nullopt;
    return NormalizeTomlKey(trimmed.substr(2, end - 2));
  }
  if (trimmed.starts_with('[')) {
    const std::size_t end = trimmed.find(']', 1);
    if (end == std::string_view::npos) return std::nullopt;
    const std::string_view after = TrimAscii(trimmed.substr(end + 1));
    if (!after.empty() && !after.starts_with('#')) return std::nullopt;
    return NormalizeTomlKey(trimmed.substr(1, end - 1));
  }
  return std::nullopt;
}

std::string FilterTomlForLoopback(const std::string& base_toml,
                                  std::optional<std::pair<std::uint16_t, std::uint16_t>> inject) {
  std::istringstream in(base_toml);
  std::string out;
  std::string line;
  std::string section;
  bool skip_section = false;
  bool skip_continuation = false;
  bool saw_client = false;
  bool saw_mgmt = false;
  TomlStrState str_state = TomlStrState::kNone;
  int bracket_depth = 0;
  int brace_depth = 0;

  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::string_view trimmed = TrimAscii(line);

    if (skip_continuation) {
      AdvanceTomlScanState(line, str_state, bracket_depth, brace_depth);
      if (str_state == TomlStrState::kNone && bracket_depth == 0 && brace_depth == 0) {
        skip_continuation = false;
      }
      continue;
    }

    if (str_state == TomlStrState::kNone && bracket_depth == 0 && brace_depth == 0) {
      if (auto header = ParseTomlTableHeader(trimmed)) {
        const bool is_array_table = trimmed.starts_with("[[");
        section = std::move(*header);
        skip_section = IsTlsSection(section);
        if (skip_section) continue;
        out += line + "\n";
        if (inject && !is_array_table) {
          if (section == "client" && !saw_client) {
            saw_client = true;
            out += std::format("bind = [\"127.0.0.1:{}\"]\nport = {}\n", inject->first,
                               inject->first);
          } else if (section == "management" && !saw_mgmt) {
            saw_mgmt = true;
            out += std::format("bind = [\"127.0.0.1:{}\"]\nport = {}\n", inject->second,
                               inject->second);
          }
        }
        continue;
      }
      if (skip_section) {
        AdvanceTomlScanState(line, str_state, bracket_depth, brace_depth);
        continue;
      }
      if (!trimmed.empty() && !trimmed.starts_with('#')) {
        const std::size_t eq = line.find('=');
        if (eq != std::string::npos) {
          const std::string key = NormalizeTomlKey(std::string_view(line).substr(0, eq));
          if (IsStrippedKey(section, key)) {
            AdvanceTomlScanState(std::string_view(line).substr(eq + 1), str_state, bracket_depth,
                                 brace_depth);
            if (str_state != TomlStrState::kNone || bracket_depth > 0 || brace_depth > 0) {
              skip_continuation = true;
            }
            continue;
          }
        }
      }
    } else if (skip_section) {
      AdvanceTomlScanState(line, str_state, bracket_depth, brace_depth);
      continue;
    }

    AdvanceTomlScanState(line, str_state, bracket_depth, brace_depth);
    out += line + "\n";
  }

  if (inject) {
    if (!saw_client) {
      out += std::format("\n[client]\nbind = [\"127.0.0.1:{}\"]\nport = {}\n", inject->first,
                         inject->first);
    }
    if (!saw_mgmt) {
      out += std::format("\n[management]\nbind = [\"127.0.0.1:{}\"]\nport = {}\n", inject->second,
                         inject->second);
    }
    out += "\n[tls]\nlocal_ca = false\n";
  }
  return out;
}

void CopySanitizedDropIns(const std::filesystem::path& src_dir,
                          const std::filesystem::path& dst_dir,
                          std::set<std::string>& seen_names) {
  std::error_code ec;
  if (!std::filesystem::is_directory(src_dir, ec) || ec) return;
  for (std::filesystem::directory_iterator it(
           src_dir, std::filesystem::directory_options::skip_permission_denied, ec);
       !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
    const std::filesystem::path p = it->path();
    if (p.extension() != ".toml") continue;
    const std::string name = p.filename().string();
    if (seen_names.contains(name)) continue;
    std::error_code st_ec;
    const auto st = std::filesystem::status(p, st_ec);
    if (st_ec || !std::filesystem::is_regular_file(st)) continue;
    auto text = platform::ReadSmallFile(p, config::kDocumentLimit);
    if (!text) continue;
    const std::string filtered = FilterTomlForLoopback(*text, std::nullopt);
    std::filesystem::create_directories(dst_dir, st_ec);
    if (st_ec) return;
    std::ofstream out(dst_dir / name, std::ios::binary | std::ios::trunc);
    if (!out) continue;
    out.write(filtered.data(), static_cast<std::streamsize>(filtered.size()));
    out.flush();
    if (out.good()) {
      out.close();
      seen_names.insert(name);
    }
  }
}

std::expected<std::filesystem::path, std::string> CreateTempConfigDir() {
  std::string tmpl;
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* xdg = std::getenv("XDG_RUNTIME_DIR"); xdg != nullptr && xdg[0] == '/') {
    tmpl = std::format("{}/llmp-standalone-XXXXXX", xdg);
  } else {
    tmpl = "/tmp/llmp-standalone-XXXXXX";
  }
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* res = ::mkdtemp(buf.data());
  if (res == nullptr) {
    return std::unexpected(std::format("mkdtemp() failed: {}", std::strerror(errno)));
  }
  return std::filesystem::path(res);
}

std::string InferOpFromPath(std::string_view path) {
  if (path == "/v1/chat/completions") return "chat";
  if (path == "/v1/responses") return "responses";
  if (path == "/v1/messages") return "messages";
  if (path == "/v1/embeddings") return "embed";
  if (path == "/v1/systemone") return "decide";
  if (path == "/v1/images/generations") return "image";
  if (path == "/v1/images/edits") return "image-edit";
  if (path == "/v1/audio/speech") return "speech";
  if (path == "/v1/audio/transcriptions") return "transcribe";
  if (path == "/v1/videos") return "video";
  return "raw";
}

}  // namespace

std::optional<std::string_view> ResolveOpPath(std::string_view op) {
  const std::string lower = LowerAscii(op);
  if (lower.empty() || lower == "chat") return "/v1/chat/completions";
  if (lower == "responses") return "/v1/responses";
  if (lower == "messages") return "/v1/messages";
  if (lower == "embed" || lower == "embeddings") return "/v1/embeddings";
  if (lower == "decide" || lower == "decision" || lower == "systemone") return "/v1/systemone";
  if (lower == "image" || lower == "images") return "/v1/images/generations";
  if (lower == "image-edit" || lower == "image_edit") return "/v1/images/edits";
  if (lower == "speech" || lower == "tts") return "/v1/audio/speech";
  if (lower == "transcribe" || lower == "asr" || lower == "stt") return "/v1/audio/transcriptions";
  if (lower == "video" || lower == "videos") return "/v1/videos";
  if (lower == "raw") return std::nullopt;
  return std::nullopt;
}

std::expected<NdjsonRequestFrame, std::string> ParseNdjsonRequestFrame(std::string_view line) {
  const std::string_view trimmed = TrimAscii(line);
  if (trimmed.empty()) {
    return std::unexpected("empty NDJSON line");
  }
  auto doc = base::json::Parse(trimmed);
  if (!doc) {
    return std::unexpected(std::format("invalid JSON frame: {}", doc.error().ToString()));
  }
  if (!doc->root().is_object()) {
    return std::unexpected("NDJSON request frame must be a JSON object");
  }
  const auto& root = doc->root();
  NdjsonRequestFrame frame;

  if (auto id = root.find("id")) {
    if (id->is_string()) {
      frame.id = std::string(id->string());
    } else if (id->is_number()) {
      frame.id = std::string(id->number());
    }
  }
  if (auto op = root.find("op"); op && op->is_string()) {
    frame.op = LowerAscii(op->string());
  }
  if (auto path = root.find("path"); path && path->is_string()) {
    frame.path = std::string(path->string());
  }
  if (auto method = root.find("method"); method && method->is_string() && !method->string().empty()) {
    frame.method = std::string(method->string());
    for (char& c : frame.method) {
      c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
  }
  if (auto model = root.find("model"); model && model->is_string()) {
    frame.model = std::string(model->string());
  }
  if (auto prompt = root.find("prompt"); prompt && prompt->is_string()) {
    frame.prompt = std::string(prompt->string());
  }
  if (auto system = root.find("system"); system && system->is_string()) {
    frame.system = std::string(system->string());
  }
  if (auto out_dir = root.find("output_dir"); out_dir && out_dir->is_string()) {
    frame.output_dir = std::string(out_dir->string());
  }
  if (auto layout = root.find("decision_layout"); layout && layout->is_string()) {
    frame.decision_layout = std::string(layout->string());
  }
  if (auto input = root.find("input"); input && input->is_string()) {
    frame.input_path = std::string(input->string());
  }
  if (auto voice = root.find("voice"); voice && voice->is_string()) {
    frame.voice = std::string(voice->string());
  }
  if (auto mt = root.find("max_tokens"); mt && mt->int64()) {
    frame.max_tokens = *mt->int64();
  }
  if (auto temp = root.find("temperature"); temp && temp->float64()) {
    frame.temperature = *temp->float64();
  }
  if (auto body = root.find("body")) {
    frame.body_json = ValueToJson(*body);
  }
  if (auto schema = root.find("json_schema")) {
    if (schema->is_object()) {
      frame.json_schema_json = ValueToJson(*schema);
    } else if (schema->is_string()) {
      auto parsed = base::json::Parse(schema->string());
      if (!parsed || !parsed->root().is_object()) {
        return std::unexpected("json_schema string must be a valid JSON object");
      }
      frame.json_schema_json = ValueToJson(parsed->root());
    } else {
      return std::unexpected("json_schema must be a JSON object or object string");
    }
  }

  // Leave `op`, `path`, and `method` empty when omitted so command-level CLI
  // flags (--op, --endpoint-path, --method) can supply batch defaults.
  if (!frame.op.empty()) {
    if (frame.path.empty()) {
      auto resolved = ResolveOpPath(frame.op);
      if (!resolved) {
        return std::unexpected(
            std::format("operation '{}' requires an explicit 'path' starting with '/'", frame.op));
      }
      frame.path = std::string(*resolved);
    }
  }
  if (!frame.path.empty() && !frame.path.starts_with('/')) {
    return std::unexpected(std::format("invalid endpoint path '{}' (must start with '/')",
                                       frame.path));
  }
  return frame;
}

std::string FormatNdjsonResponseFrame(const NdjsonResponseFrame& frame) {
  std::string out = "{\"id\":";
  base::json::AppendQuoted(frame.id, out);
  out += std::format(",\"ok\":{},\"status\":{},\"body\":", frame.ok ? "true" : "false",
                     frame.status);
  if (frame.body_json.empty()) {
    out += "null";
  } else {
    out += frame.body_json;
  }
  out += ",\"artifacts\":[";
  for (std::size_t i = 0; i < frame.artifacts.size(); ++i) {
    if (i > 0) out.push_back(',');
    const auto& a = frame.artifacts[i];
    out += "{\"path\":";
    base::json::AppendQuoted(a.path, out);
    out += ",\"mime\":";
    base::json::AppendQuoted(a.mime, out);
    out += ",\"sha256\":";
    base::json::AppendQuoted(a.sha256, out);
    out += std::format(",\"bytes\":{}}}", a.bytes);
  }
  out += std::format("],\"elapsed_ms\":{:.3f}", frame.elapsed_ms);
  if (!frame.error.empty()) {
    out += ",\"error\":";
    base::json::AppendQuoted(frame.error, out);
  }
  out.push_back('}');
  return out;
}

std::expected<std::string, std::string> BuildRequestBody(const NdjsonRequestFrame& frame,
                                                         const RunDefaults& defaults) {
  const std::string op = frame.op.empty() ? defaults.default_op : frame.op;
  const std::string model = frame.model.empty() ? defaults.default_model : frame.model;
  const std::optional<std::string> explicit_model =
      (!model.empty() && model != "default") ? std::optional<std::string>(model) : std::nullopt;
  const std::string prompt = frame.prompt;
  const std::string system = frame.system.empty() ? defaults.default_system : frame.system;
  const std::string schema =
      frame.json_schema_json.empty() ? defaults.default_json_schema_json : frame.json_schema_json;
  const std::string layout =
      frame.decision_layout.empty() ? defaults.default_decision_layout : frame.decision_layout;
  const std::string input_path =
      frame.input_path.empty() ? defaults.default_input_path : frame.input_path;
  const std::string voice = frame.voice.empty() ? defaults.default_voice : frame.voice;
  const auto max_tokens = frame.max_tokens.has_value() ? frame.max_tokens : defaults.default_max_tokens;
  const auto temperature =
      frame.temperature.has_value() ? frame.temperature : defaults.default_temperature;

  if (!layout.empty() && !IsValidDecisionLayout(layout)) {
    return std::unexpected(std::format(
        "invalid decision_attention_layout '{}' (expected state_sees_own_question, "
        "state_sees_no_questions, or state_sees_all_questions)",
        layout));
  }

  if (!frame.body_json.empty()) {
    auto doc = base::json::Parse(frame.body_json);
    if (!doc || !doc->root().is_object()) {
      return frame.body_json;
    }
    const bool is_decide = (op == "decide" || op == "decision" || op == "systemone");
    const std::optional<std::string> inject_if_missing =
        (op != "raw" && frame.method != "GET") ? std::optional<std::string>(model) : std::nullopt;
    const std::optional<std::string> layout_override =
        (is_decide && !layout.empty()) ? std::optional<std::string>(layout) : std::nullopt;
    if (explicit_model || inject_if_missing || layout_override) {
      return MergeJsonObjectOverrides(doc->root(), explicit_model, inject_if_missing,
                                      layout_override);
    }
    return ValueToJson(doc->root());
  }

  if (op == "raw") {
    if (!input_path.empty()) {
      auto text = ReadFileText(input_path);
      if (!text) return std::unexpected(text.error());
      return *text;
    }
    return std::string("{}");
  }

  auto read_data_uri = [&](std::string_view p,
                           std::string_view fallback_mime) -> std::expected<std::string, std::string> {
    auto bytes = ReadFileBytes(p);
    if (!bytes) return std::unexpected(bytes.error());
    const std::string mime = GuessMimeFromPathOrBytes(p, *bytes, fallback_mime);
    return std::format("data:{};base64,{}", mime, base::Base64Encode(*bytes));
  };

  std::string out = "{";
  out += "\"model\":" + Quoted(model);

  if (op == "chat") {
    out += ",\"stream\":false,\"messages\":[";
    bool first = true;
    if (!system.empty()) {
      out += "{\"role\":\"system\",\"content\":" + Quoted(system) + "}";
      first = false;
    }
    if (!first) out.push_back(',');
    out += "{\"role\":\"user\",\"content\":";
    if (!input_path.empty()) {
      auto uri = read_data_uri(input_path, "application/octet-stream");
      if (!uri) return std::unexpected(uri.error());
      out += "[";
      if (!prompt.empty()) {
        out += "{\"type\":\"text\",\"text\":" + Quoted(prompt) + "},";
      }
      if (uri->starts_with("data:image/")) {
        out += "{\"type\":\"image_url\",\"image_url\":{\"url\":" + Quoted(*uri) + "}}";
      } else if (uri->starts_with("data:audio/")) {
        const std::string fmt = AudioFormatFromMime(*uri);
        out += "{\"type\":\"input_audio\",\"input_audio\":{\"data\":" + Quoted(*uri) +
               ",\"format\":" + Quoted(fmt) + "}}";
      } else if (uri->starts_with("data:video/")) {
        out += "{\"type\":\"video_url\",\"video_url\":{\"url\":" + Quoted(*uri) + "}}";
      } else {
        const std::string filename = std::filesystem::path(input_path).filename().string();
        out += "{\"type\":\"file\",\"file\":{\"file_data\":" + Quoted(*uri);
        if (!filename.empty()) {
          out += ",\"filename\":" + Quoted(filename);
        }
        out += "}}";
      }
      out += "]";
    } else {
      out += Quoted(prompt);
    }
    out += "}]";
    if (max_tokens) out += std::format(",\"max_tokens\":{}", *max_tokens);
    if (temperature) out += std::format(",\"temperature\":{}", *temperature);
    if (!schema.empty()) {
      out += ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":"
             "{\"name\":\"response\",\"schema\":" +
             schema + "}}";
    }
  } else if (op == "responses") {
    out += ",\"input\":" + Quoted(prompt);
    if (!system.empty()) out += ",\"instructions\":" + Quoted(system);
    if (max_tokens) out += std::format(",\"max_output_tokens\":{}", *max_tokens);
    if (temperature) out += std::format(",\"temperature\":{}", *temperature);
    if (!schema.empty()) {
      out += ",\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"response\",\"schema\":" +
             schema + "}}";
    }
  } else if (op == "messages") {
    if (!system.empty()) out += ",\"system\":" + Quoted(system);
    out += ",\"max_tokens\":" + std::to_string(max_tokens.value_or(1024));
    if (temperature) out += std::format(",\"temperature\":{}", *temperature);
    out += ",\"messages\":[{\"role\":\"user\",\"content\":" + Quoted(prompt) + "}]";
  } else if (op == "embed" || op == "embeddings") {
    out += ",\"input\":" + Quoted(prompt);
  } else if (op == "decide" || op == "decision" || op == "systemone") {
    if (!input_path.empty() &&
        LowerAscii(std::filesystem::path(input_path).extension().string()) == ".json") {
      auto raw = ReadFileText(input_path);
      if (!raw) return std::unexpected(raw.error());
      auto doc = base::json::Parse(*raw);
      if (!doc || !doc->root().is_object()) {
        return std::unexpected("--input JSON file for decide must be a valid JSON object");
      }
      const auto& root = doc->root();
      if (!root.find("state") || !root.find("questions")) {
        return std::unexpected(
            "decide payload (/v1/systemone) requires both 'state' and 'questions'");
      }
      const std::optional<std::string> layout_override =
          !layout.empty() ? std::optional<std::string>(layout) : std::nullopt;
      return MergeJsonObjectOverrides(root, explicit_model, std::optional<std::string>(model),
                                      layout_override);
    }
    return std::unexpected(
        "--op decide (/v1/systemone) requires a JSON object with 'state' and 'questions' "
        "via --body or --input <file.json>");
  } else if (op == "image" || op == "images") {
    out += ",\"prompt\":" + Quoted(prompt);
    out += ",\"response_format\":\"b64_json\"";
  } else if (op == "image-edit" || op == "image_edit") {
    out += ",\"prompt\":" + Quoted(prompt);
    if (!input_path.empty()) {
      auto uri = read_data_uri(input_path, "image/png");
      if (!uri) return std::unexpected(uri.error());
      out += ",\"image\":" + Quoted(*uri);
    }
    out += ",\"response_format\":\"b64_json\"";
  } else if (op == "speech" || op == "tts") {
    out += ",\"input\":" + Quoted(prompt);
    if (!voice.empty()) out += ",\"voice\":" + Quoted(voice);
    out += ",\"response_format\":\"wav\"";
  } else if (op == "transcribe" || op == "asr" || op == "stt") {
    if (!input_path.empty()) {
      auto uri = read_data_uri(input_path, "audio/wav");
      if (!uri) return std::unexpected(uri.error());
      out += ",\"file\":" + Quoted(*uri);
    } else if (!prompt.empty()) {
      out += ",\"prompt\":" + Quoted(prompt);
    }
    if (!prompt.empty() && !input_path.empty()) {
      out += ",\"prompt\":" + Quoted(prompt);
    }
  } else if (op == "video" || op == "videos") {
    out += ",\"prompt\":" + Quoted(prompt);
    if (!input_path.empty()) {
      auto uri = read_data_uri(input_path, "image/png");
      if (!uri) return std::unexpected(uri.error());
      out += ",\"image\":" + Quoted(*uri);
    }
  } else {
    return std::unexpected(std::format("unsupported operation '{}'", op));
  }

  out.push_back('}');
  return out;
}

std::expected<std::vector<ArtifactRecord>, std::string> WriteMediaArtifacts(
    std::string_view output_dir, std::string_view request_id, std::string_view op,
    std::string_view content_type, std::string_view body, std::string& out_body_json) {
  std::vector<ArtifactRecord> artifacts;
  const std::string ct_lower = LowerAscii(content_type);
  const bool is_binary_ct = ct_lower.starts_with("image/") || ct_lower.starts_with("audio/") ||
                            ct_lower.starts_with("video/") ||
                            ct_lower.starts_with("application/octet-stream");
  const std::string token = SanitizeFilenameToken(request_id);

  if (is_binary_ct) {
    if (!output_dir.empty()) {
      const std::span<const std::uint8_t> raw(reinterpret_cast<const std::uint8_t*>(body.data()),
                                              body.size());
      const std::string mime = GuessMimeFromPathOrBytes("", raw, content_type);
      const std::string fname = token + ExtForMime(mime, op);
      auto rec = WriteOneArtifact(std::filesystem::path(output_dir), fname, mime, raw);
      if (!rec) return std::unexpected(rec.error());
      artifacts.push_back(*rec);
      out_body_json = std::format("{{\"saved\":true,\"bytes\":{},\"mime\":{}}}", rec->bytes,
                                  Quoted(rec->mime));
    } else {
      out_body_json = std::format("{{\"binary\":true,\"bytes\":{},\"mime\":{}}}", body.size(),
                                  Quoted(content_type));
    }
    return artifacts;
  }

  auto doc = base::json::Parse(body);
  if (!doc) {
    out_body_json = Quoted(body);
    return artifacts;
  }
  const auto& root = doc->root();
  if (output_dir.empty() || !root.is_object()) {
    out_body_json = ValueToJson(root);
    return artifacts;
  }

  const std::filesystem::path dir(output_dir);
  bool modified = false;

  if (auto data = root.find("data"); data && data->is_array()) {
    std::string rebuilt;
    rebuilt.push_back('{');
    for (std::size_t k = 0; k < root.size(); ++k) {
      if (k > 0) rebuilt.push_back(',');
      const std::string_view key = root.key(k);
      base::json::AppendQuoted(key, rebuilt);
      rebuilt.push_back(':');
      if (key != "data") {
        base::json::AppendValue(root.member(k), rebuilt);
        continue;
      }
      rebuilt.push_back('[');
      for (std::size_t i = 0; i < data->size(); ++i) {
        if (i > 0) rebuilt.push_back(',');
        const auto item = data->at(i);
        if (item.is_object()) {
          if (auto b64 = item.find("b64_json"); b64 && b64->is_string() && !b64->string().empty()) {
            auto decoded = base::Base64Decode(b64->string(), kMaxFileBytes);
            if (!decoded) return std::unexpected("failed to decode b64_json: " + decoded.error());
            const std::string mime = GuessMimeFromPathOrBytes("", *decoded,
                                                              op == "speech" ? "audio/wav" : "image/png");
            const std::string fname = std::format("{}_{}{}", token, i, ExtForMime(mime, op));
            auto rec = WriteOneArtifact(dir, fname, mime, *decoded);
            if (!rec) return std::unexpected(rec.error());
            artifacts.push_back(*rec);
            AppendObjectWithoutOrRedacted(item, "b64_json", rebuilt);
            modified = true;
            continue;
          }
        }
        base::json::AppendValue(item, rebuilt);
      }
      rebuilt.push_back(']');
    }
    rebuilt.push_back('}');
    if (modified) {
      out_body_json = std::move(rebuilt);
      return artifacts;
    }
  }

  for (const std::string_view audio_key : {"audio", "audio_b64", "b64_audio"}) {
    if (auto val = root.find(audio_key); val && val->is_string() && !val->string().empty()) {
      auto decoded = base::Base64Decode(val->string(), kMaxFileBytes);
      if (decoded) {
        const std::string mime = GuessMimeFromPathOrBytes("", *decoded, "audio/wav");
        const std::string fname = token + ExtForMime(mime, op);
        auto rec = WriteOneArtifact(dir, fname, mime, *decoded);
        if (!rec) return std::unexpected(rec.error());
        artifacts.push_back(*rec);
        std::string rebuilt;
        AppendObjectWithoutOrRedacted(root, audio_key, rebuilt);
        out_body_json = std::move(rebuilt);
        return artifacts;
      }
    }
  }

  out_body_json = ValueToJson(root);
  return artifacts;
}

int HttpStatusToExitCode(int status) {
  if (status >= 200 && status < 300) return kExitOk;
  if (status == 401 || status == 403) return kExitAuth;
  if (status == 404) return kExitNotFound;
  return kExitFailure;
}

bool ProbeDaemonHealthy(std::string_view endpoint, std::string_view api_key,
                        std::string_view ca_cert_path) {
  auto res = CurlRequest(endpoint, api_key, ca_cert_path, /*timeout_seconds=*/2, "GET",
                         "/healthz", "", "");
  return res.has_value() && res->status >= 200 && res->status < 300;
}

bool ProbeDaemonReady(std::string_view endpoint, std::string_view api_key,
                      std::string_view ca_cert_path) {
  auto res = CurlRequest(endpoint, api_key, ca_cert_path, /*timeout_seconds=*/2, "GET",
                         "/readyz", "", "");
  return res.has_value() && res->status == 200;
}

int StandaloneSignalReceived() noexcept {
  return static_cast<int>(g_standalone_signal);
}

std::string StripLoopbackOverrideKeys(const std::string& toml_text) {
  return FilterTomlForLoopback(toml_text, std::nullopt);
}

std::string RewriteConfigForLoopback(const std::string& base_toml, std::uint16_t client_port,
                                     std::uint16_t mgmt_port) {
  return FilterTomlForLoopback(base_toml, std::pair{client_port, mgmt_port});
}

std::optional<std::filesystem::path> FindRuntimeBinary(
    const std::optional<std::filesystem::path>& explicit_path) {
  std::error_code ec;
  if (explicit_path && !explicit_path->empty()) {
    if (std::filesystem::is_regular_file(*explicit_path, ec) && !ec) {
      return *explicit_path;
    }
    return std::nullopt;
  }
  if (auto self = platform::RunningExecutablePath()) {
    const std::filesystem::path sibling = self->parent_path() / "llmp-runtime";
    if (std::filesystem::is_regular_file(sibling, ec) && !ec) return sibling;
    ec.clear();
    const std::filesystem::path libexec =
        self->parent_path().parent_path() / "libexec/llmp/llmp-runtime";
    if (std::filesystem::is_regular_file(libexec, ec) && !ec) return libexec;
    ec.clear();
  }
  const std::filesystem::path sys("/usr/libexec/llmp/llmp-runtime");
  if (std::filesystem::is_regular_file(sys, ec) && !ec) return sys;
  return std::nullopt;
}

StandaloneRuntimeGuard::StandaloneRuntimeGuard(StandaloneRuntimeGuard&& other) noexcept
    : lock_(std::move(other.lock_)),
      pid_(std::exchange(other.pid_, -1)),
      port_(std::exchange(other.port_, 0)),
      endpoint_(std::move(other.endpoint_)),
      temp_dir_(std::move(other.temp_dir_)) {}

StandaloneRuntimeGuard& StandaloneRuntimeGuard::operator=(StandaloneRuntimeGuard&& other) noexcept {
  if (this != &other) {
    Stop();
    lock_ = std::move(other.lock_);
    pid_ = std::exchange(other.pid_, -1);
    port_ = std::exchange(other.port_, 0);
    endpoint_ = std::move(other.endpoint_);
    temp_dir_ = std::move(other.temp_dir_);
  }
  return *this;
}

StandaloneRuntimeGuard::~StandaloneRuntimeGuard() { Stop(); }

void StandaloneRuntimeGuard::Stop() noexcept {
  if (pid_ > 0) {
    (void)::kill(pid_, SIGTERM);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool reaped = false;
    while (std::chrono::steady_clock::now() < deadline) {
      int status = 0;
      const pid_t r = ::waitpid(pid_, &status, WNOHANG);
      if (r == pid_ || (r < 0 && errno == ECHILD)) {
        reaped = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    if (!reaped) {
      (void)::kill(pid_, SIGKILL);
      int status = 0;
      (void)::waitpid(pid_, &status, 0);
    }
    if (g_standalone_child_pid.load(std::memory_order_relaxed) == pid_) {
      g_standalone_child_pid.store(-1, std::memory_order_relaxed);
    }
    pid_ = -1;
    RestoreStandaloneSignalHandlers();
  }
  if (!temp_dir_.empty()) {
    std::error_code ec;
    std::filesystem::remove_all(temp_dir_, ec);
    temp_dir_.clear();
  }
  lock_.reset();
}

std::expected<StandaloneRuntimeGuard, std::pair<int, std::string>> StandaloneRuntimeGuard::Start(
    const std::optional<std::filesystem::path>& config_file,
    const std::optional<std::filesystem::path>& runtime_bin,
    const std::filesystem::path& lock_path, std::chrono::milliseconds lock_timeout,
    std::chrono::milliseconds ready_timeout) {
  auto lock = platform::FileLock::Acquire(lock_path, lock_timeout);
  if (!lock) {
    const int code =
        lock.error().error == platform::LockError::kTimeout ? kExitLockBusy : kExitFailure;
    return std::unexpected(std::pair{code, lock.error().message});
  }

  auto bin = FindRuntimeBinary(runtime_bin);
  if (!bin) {
    return std::unexpected(std::pair{kExitNotFound, std::string("llmp-runtime binary not found")});
  }

  auto ports = PickTwoDistinctLoopbackPorts();
  if (!ports) {
    return std::unexpected(std::pair{kExitFailure, ports.error()});
  }
  const std::uint16_t client_port = ports->first;
  const std::uint16_t mgmt_port = ports->second;

  std::string base_toml = "schema_version = 2\n";
  std::filesystem::path src_cfg =
      config_file.value_or(std::filesystem::path(config::kDefaultConfigFile));
  if (!config_file) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (const char* env = std::getenv("LLMP_CONFIG"); env != nullptr && env[0] != '\0') {
      src_cfg = std::filesystem::path(env);
    }
  }
  std::error_code cfg_ec;
  const bool cfg_exists = std::filesystem::exists(src_cfg, cfg_ec);
  if (config_file) {
    if (cfg_ec || !cfg_exists) {
      return std::unexpected(std::pair{
          kExitNotFound, std::format("config file '{}' not found", src_cfg.string())});
    }
    auto existing = platform::ReadSmallFile(src_cfg, config::kDocumentLimit);
    if (!existing) {
      return std::unexpected(std::pair{
          kExitFailure,
          std::format("cannot read config file '{}': {}", src_cfg.string(),
                      existing.error().message())});
    }
    base_toml = std::move(*existing);
  } else if (!cfg_ec && cfg_exists) {
    auto existing = platform::ReadSmallFile(src_cfg, config::kDocumentLimit);
    if (!existing) {
      return std::unexpected(std::pair{
          kExitFailure,
          std::format("cannot read config file '{}': {}", src_cfg.string(),
                      existing.error().message())});
    }
    base_toml = std::move(*existing);
  }

  auto tmp = CreateTempConfigDir();
  if (!tmp) {
    return std::unexpected(std::pair{kExitFailure, tmp.error()});
  }

  const std::filesystem::path anchor_path = *tmp / "enrollment";
  const std::filesystem::path temp_cfg = *tmp / "llmp.toml";
  const std::filesystem::path temp_dropins = *tmp / "llmp.d";

  auto cleanup_tmp = [&](int code, std::string msg)
      -> std::expected<StandaloneRuntimeGuard, std::pair<int, std::string>> {
    std::error_code ec;
    std::filesystem::remove_all(*tmp, ec);
    return std::unexpected(std::pair{code, std::move(msg)});
  };

  // Copy drop-ins from <config_stem>.d/ and <config_dir>/llmp.d/ (if distinct).
  std::set<std::string> seen_dropins;
  std::filesystem::path stem_dropins = src_cfg;
  stem_dropins.replace_extension(".d");
  CopySanitizedDropIns(stem_dropins, temp_dropins, seen_dropins);
  const std::filesystem::path sibling_llmp_d = src_cfg.parent_path() / "llmp.d";
  if (sibling_llmp_d != stem_dropins) {
    CopySanitizedDropIns(sibling_llmp_d, temp_dropins, seen_dropins);
  }

  {
    std::ofstream out(temp_cfg, std::ios::binary | std::ios::trunc);
    if (!out) {
      return cleanup_tmp(kExitFailure,
                         std::format("cannot write temp config '{}'", temp_cfg.string()));
    }
    const std::string rewritten = RewriteConfigForLoopback(base_toml, client_port, mgmt_port);
    out.write(rewritten.data(), static_cast<std::streamsize>(rewritten.size()));
    out.flush();
    if (!out.good()) {
      return cleanup_tmp(kExitFailure,
                         std::format("cannot flush temp config '{}'", temp_cfg.string()));
    }
    out.close();
    if (out.fail()) {
      return cleanup_tmp(kExitFailure,
                         std::format("cannot close temp config '{}'", temp_cfg.string()));
    }
  }

  // Validate and canonicalize via toml++ inside config::SetConfigValue.
  if (auto validated = config::SetConfigValue(temp_cfg, "tls.local_ca", "false", anchor_path);
      !validated) {
    return cleanup_tmp(
        kExitFailure,
        std::format("invalid configuration for standalone runtime: {}", validated.error()));
  }

  StandaloneRuntimeGuard guard;
  guard.lock_ = std::move(*lock);
  guard.temp_dir_ = *tmp;
  guard.port_ = client_port;
  guard.endpoint_ = std::format("http://127.0.0.1:{}", client_port);

  const std::string bin_str = bin->string();
  const std::string cfg_str = temp_cfg.string();
  const std::string anchor_str = anchor_path.string();
  const pid_t parent_pid = ::getpid();

  InstallStandaloneSignalHandlers();
  const pid_t pid = ::fork();
  if (pid < 0) {
    RestoreStandaloneSignalHandlers();
    return std::unexpected(
        std::pair{kExitFailure, std::format("fork() failed: {}", std::strerror(errno))});
  }
  if (pid == 0) {
    platform::SetParentDeathSignal(SIGTERM, parent_pid);
    // Keep child stdin isolated and logs off stdout so NDJSON/MCP stdio framing stays spotless.
    const int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (devnull >= 0) {
      (void)::dup2(devnull, STDIN_FILENO);
      if (devnull > STDERR_FILENO) (void)::close(devnull);
    }
    (void)::dup2(STDERR_FILENO, STDOUT_FILENO);
    std::array<char*, 6> argv = {
        const_cast<char*>(bin_str.c_str()),
        const_cast<char*>("--config"),
        const_cast<char*>(cfg_str.c_str()),
        const_cast<char*>("--anchor"),
        const_cast<char*>(anchor_str.c_str()),
        nullptr,
    };
    ::execv(bin_str.c_str(), argv.data());
    _exit(127);
  }
  guard.pid_ = pid;
  g_standalone_child_pid.store(pid, std::memory_order_relaxed);

  const auto deadline = std::chrono::steady_clock::now() + ready_timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (const int sig = StandaloneSignalReceived(); sig != 0) {
      return std::unexpected(
          std::pair{128 + sig, std::format("interrupted by signal {} while starting standalone runtime", sig)});
    }
    if (ProbeDaemonReady(guard.endpoint_)) {
      return guard;
    }
    int status = 0;
    const pid_t r = ::waitpid(pid, &status, WNOHANG);
    if (r == pid) {
      if (g_standalone_child_pid.load(std::memory_order_relaxed) == pid) {
        g_standalone_child_pid.store(-1, std::memory_order_relaxed);
      }
      guard.pid_ = -1;
      RestoreStandaloneSignalHandlers();
      return std::unexpected(std::pair{
          kExitFailure,
          std::format("standalone llmp-runtime exited early (status={})",
                      WIFEXITED(status) ? WEXITSTATUS(status) : -1)});
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return std::unexpected(std::pair{
      kExitFailure,
      std::format("timed out waiting for standalone llmp-runtime /readyz on {}", guard.endpoint_)});
}

int RunPromptWithTransport(std::span<const std::string_view> args, std::FILE* in, std::FILE* out,
                           std::FILE* err, const RunTransportFn& transport_override) {
  RunDefaults defaults;
  std::optional<std::string> model_opt;
  std::optional<std::string> op_opt;
  std::optional<std::string> endpoint_path_opt;
  std::string method = "POST";
  std::optional<std::string> body_arg;
  std::optional<std::string> prompt_arg;
  std::optional<std::string> prompt_file_arg;
  std::optional<std::string> json_schema_arg;
  std::optional<std::string> batch_file;
  bool use_stdin = false;
  bool keepalive = false;
  int keepalive_seconds = kDefaultKeepaliveSeconds;
  bool fail_fast = false;
  bool dry_run = false;
  bool standalone = false;
  std::optional<std::string> endpoint_opt;
  std::string api_key = ResolveDefaultApiKey();
  std::string ca_cert_path;
  std::optional<std::filesystem::path> config_file;
  std::optional<std::filesystem::path> runtime_bin;
  std::filesystem::path lock_path = platform::FileLock::DefaultGpuLockPath();
  std::chrono::milliseconds lock_timeout{0};
  int timeout_seconds = 0;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view a = args[i];
    auto need_val = [&](std::string_view flag) -> std::optional<std::string_view> {
      if (i + 1 >= args.size()) {
        WriteAll(err, std::format("llmp run: {} requires a value\n", flag));
        return std::nullopt;
      }
      return args[++i];
    };
    if (a == "--help" || a == "-h") {
      return WriteAll(out, kRunHelp) ? kExitOk : kExitFailure;
    }
    if (a == "--op") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      op_opt = LowerAscii(*v);
    } else if (a == "--endpoint-path") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      endpoint_path_opt = std::string(*v);
    } else if (a == "--method") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      method = std::string(*v);
      for (char& c : method) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    } else if (a == "--body") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      body_arg = std::string(*v);
    } else if (a == "--model" || a == "-m") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      model_opt = std::string(*v);
    } else if (a == "-p" || a == "--prompt") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      prompt_arg = std::string(*v);
    } else if (a == "--prompt-file") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      prompt_file_arg = std::string(*v);
    } else if (a == "--system") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      defaults.default_system = std::string(*v);
    } else if (a == "--input") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      defaults.default_input_path = std::string(*v);
    } else if (a == "--json-schema") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      json_schema_arg = std::string(*v);
    } else if (a == "--decision-layout") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      defaults.default_decision_layout = std::string(*v);
    } else if (a == "--voice") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      defaults.default_voice = std::string(*v);
    } else if (a == "--max-tokens") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      auto parsed = ParseI64(*v);
      if (!parsed || *parsed <= 0) {
        WriteAll(err, "llmp run: --max-tokens must be a positive integer\n");
        return kExitUsage;
      }
      defaults.default_max_tokens = *parsed;
    } else if (a == "--temperature") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      auto parsed = ParseDouble(*v);
      if (!parsed) {
        WriteAll(err, "llmp run: --temperature must be a number\n");
        return kExitUsage;
      }
      defaults.default_temperature = *parsed;
    } else if (a == "--output-dir") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      defaults.default_output_dir = std::string(*v);
    } else if (a == "--batch") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      batch_file = std::string(*v);
    } else if (a == "--stdin") {
      use_stdin = true;
    } else if (a == "--keepalive") {
      keepalive = true;
      use_stdin = true;
    } else if (a.starts_with("--keepalive=")) {
      keepalive = true;
      use_stdin = true;
      auto parsed = ParseBoundedNonNegInt(a.substr(12), std::numeric_limits<int>::max() / 1000);
      if (!parsed) {
        WriteAll(err, "llmp run: --keepalive seconds must be a safe non-negative integer\n");
        return kExitUsage;
      }
      keepalive_seconds = *parsed;
    } else if (a == "--fail-fast") {
      fail_fast = true;
    } else if (a == "--dry-run") {
      dry_run = true;
    } else if (a == "--standalone") {
      standalone = true;
    } else if (a == "--endpoint") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      endpoint_opt = StripTrailingSlash(std::string(*v));
    } else if (a == "--api-key") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      api_key = std::string(*v);
    } else if (a == "--ca-cert") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      ca_cert_path = std::string(*v);
    } else if (a == "--config") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      config_file = std::filesystem::path(*v);
    } else if (a == "--runtime-bin") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      runtime_bin = std::filesystem::path(*v);
    } else if (a == "--lock-file") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      lock_path = std::filesystem::path(*v);
    } else if (a == "--lock-timeout") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      auto parsed = ParseLockTimeoutMs(*v);
      if (!parsed) {
        WriteAll(err, "llmp run: --lock-timeout must be a finite non-negative number of seconds\n");
        return kExitUsage;
      }
      lock_timeout = *parsed;
    } else if (a == "--timeout") {
      auto v = need_val(a);
      if (!v) return kExitUsage;
      auto parsed = ParseBoundedNonNegInt(*v, std::numeric_limits<int>::max());
      if (!parsed) {
        WriteAll(err, "llmp run: --timeout must be a safe non-negative integer\n");
        return kExitUsage;
      }
      timeout_seconds = *parsed;
    } else if (a.starts_with('-')) {
      WriteAll(err, std::format("llmp run: unknown option '{}'\n", a));
      return kExitUsage;
    } else if (!prompt_arg) {
      prompt_arg = std::string(a);
    } else {
      WriteAll(err, std::format("llmp run: unexpected positional argument '{}'\n", a));
      return kExitUsage;
    }
  }

  if (standalone && endpoint_opt) {
    WriteAll(err, "llmp run: --standalone and --endpoint are mutually exclusive\n");
    return kExitUsage;
  }

  if (op_opt && *op_opt != "raw" && !ResolveOpPath(*op_opt)) {
    WriteAll(err, std::format("llmp run: unsupported operation '{}'\n", *op_opt));
    return kExitUsage;
  }
  if (endpoint_path_opt && !endpoint_path_opt->starts_with('/')) {
    WriteAll(err, "llmp run: --endpoint-path must start with '/'\n");
    return kExitUsage;
  }
  if (!defaults.default_decision_layout.empty() &&
      !IsValidDecisionLayout(defaults.default_decision_layout)) {
    WriteAll(err,
             "llmp run: --decision-layout must be state_sees_own_question, "
             "state_sees_no_questions, or state_sees_all_questions\n");
    return kExitUsage;
  }

  defaults.default_op = op_opt.value_or("chat");
  // Pass "default" through to the server so remote endpoints and non-chat routes
  // can perform route-compatible fallback.
  if (model_opt && !model_opt->empty() && *model_opt != "default") {
    defaults.default_model = *model_opt;
  } else {
    defaults.default_model = "default";
  }

  if (json_schema_arg) {
    auto schema_raw = ResolveInlineOrFile(*json_schema_arg);
    if (!schema_raw) {
      WriteAll(err, std::format("llmp run: --json-schema: {}\n", schema_raw.error()));
      return kExitNotFound;
    }
    auto parsed = base::json::Parse(*schema_raw);
    if (!parsed || !parsed->root().is_object()) {
      WriteAll(err, "llmp run: --json-schema must be a valid JSON object\n");
      return kExitUsage;
    }
    defaults.default_json_schema_json = ValueToJson(parsed->root());
  }

  if (!defaults.default_input_path.empty()) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(defaults.default_input_path, ec) || ec) {
      WriteAll(err, std::format("llmp run: --input file '{}' not found\n",
                                defaults.default_input_path));
      return kExitNotFound;
    }
  }

  // Validate batch file or single-shot inputs BEFORE acquiring the GPU lock or
  // spawning a standalone runtime.
  std::unique_ptr<std::ifstream> batch_stream;
  std::optional<NdjsonRequestFrame> single_frame;
  std::optional<std::string> single_body;
  if (batch_file) {
    batch_stream = std::make_unique<std::ifstream>(*batch_file);
    if (!batch_stream || !(*batch_stream)) {
      WriteAll(err, std::format("llmp run: cannot open batch file '{}'\n", *batch_file));
      return kExitNotFound;
    }
  } else if (!use_stdin) {
    NdjsonRequestFrame frame;
    frame.id = "req-1";
    frame.op = defaults.default_op;
    frame.method = method;
    frame.model = defaults.default_model;

    if (endpoint_path_opt) {
      frame.path = *endpoint_path_opt;
      if (!op_opt) frame.op = InferOpFromPath(frame.path);
    } else {
      auto resolved = ResolveOpPath(frame.op);
      if (!resolved) {
        WriteAll(err, std::format("llmp run: operation '{}' requires --endpoint-path\n", frame.op));
        return kExitUsage;
      }
      frame.path = std::string(*resolved);
    }

    if ((frame.op == "speech" || frame.op == "tts") && defaults.default_output_dir.empty() &&
        !dry_run) {
      WriteAll(err, "llmp run: --op speech requires --output-dir to save audio bytes\n");
      return kExitUsage;
    }

    if (body_arg) {
      auto body_raw = ResolveInlineOrFile(*body_arg);
      if (!body_raw) {
        WriteAll(err, std::format("llmp run: --body: {}\n", body_raw.error()));
        return kExitNotFound;
      }
      auto parsed = base::json::Parse(*body_raw);
      if (!parsed) {
        WriteAll(err, std::format("llmp run: --body is not valid JSON: {}\n",
                                  parsed.error().ToString()));
        return kExitUsage;
      }
      frame.body_json = ValueToJson(parsed->root());
    }

    if (prompt_file_arg) {
      auto text = ReadFileText(*prompt_file_arg);
      if (!text) {
        WriteAll(err, std::format("llmp run: --prompt-file: {}\n", text.error()));
        return kExitNotFound;
      }
      frame.prompt = std::move(*text);
    } else if (prompt_arg) {
      if (prompt_arg->starts_with('@') && prompt_arg->size() > 1) {
        auto text = ReadFileText(std::string_view(*prompt_arg).substr(1));
        if (!text) {
          WriteAll(err, std::format("llmp run: prompt file: {}\n", text.error()));
          return kExitNotFound;
        }
        frame.prompt = std::move(*text);
      } else {
        frame.prompt = *prompt_arg;
      }
    } else if (frame.body_json.empty() && frame.op != "raw" && defaults.default_input_path.empty()) {
      WriteAll(err, "llmp run: prompt, --prompt-file, --input, or --body is required\n");
      return kExitUsage;
    }

    auto prebuilt = BuildRequestBody(frame, defaults);
    if (!prebuilt) {
      WriteAll(err, std::format("llmp run: {}\n", prebuilt.error()));
      return kExitUsage;
    }
    single_frame = std::move(frame);
    single_body = std::move(*prebuilt);
  }

  // Acquire transport: override -> dry-run -> explicit endpoint / LLMP_ENDPOINT
  // -> daemon-first -> standalone.
  StandaloneRuntimeGuard guard;
  RunTransportFn transport = transport_override;
  if (!transport && !dry_run) {
    std::string target_url;
    const std::string env_endpoint = ResolveEnvEndpoint();
    if (endpoint_opt) {
      target_url = *endpoint_opt;
    } else if (!standalone && !env_endpoint.empty()) {
      target_url = env_endpoint;
    } else if (!standalone) {
      const std::string candidate = ResolveConfiguredEndpoint(config_file);
      if (ProbeDaemonHealthy(candidate, api_key, ca_cert_path)) {
        target_url = candidate;
      }
    }
    if (target_url.empty()) {
      auto started = StandaloneRuntimeGuard::Start(config_file, runtime_bin, lock_path, lock_timeout);
      if (!started) {
        WriteAll(err, std::format("llmp run: {}\n", started.error().second));
        return started.error().first;
      }
      guard = std::move(*started);
      target_url = guard.endpoint();
    }
    transport = [target_url, api_key, ca_cert_path, timeout_seconds](
                    std::string_view m, std::string_view p, std::string_view ct,
                    std::string_view b) {
      return CurlRequest(target_url, api_key, ca_cert_path, timeout_seconds, m, p, ct, b);
    };
  }

  auto emit_response = [&](const NdjsonResponseFrame& resp) -> bool {
    const std::string line = FormatNdjsonResponseFrame(resp) + "\n";
    return WriteAll(out, line);
  };

  auto execute_frame = [&](const NdjsonRequestFrame& frame,
                           const std::optional<std::string>& prebuilt_body = std::nullopt) -> int {
    const auto start = std::chrono::steady_clock::now();
    NdjsonResponseFrame resp;
    resp.id = frame.id;

    if (!frame.input_path.empty()) {
      std::error_code ec;
      if (!std::filesystem::is_regular_file(frame.input_path, ec) || ec) {
        resp.ok = false;
        resp.status = 404;
        resp.error = std::format("input file '{}' not found", frame.input_path);
        resp.elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        (void)emit_response(resp);
        return kExitNotFound;
      }
    }

    const std::string out_dir =
        frame.output_dir.empty() ? defaults.default_output_dir : frame.output_dir;
    if ((frame.op == "speech" || frame.op == "tts") && out_dir.empty() && !dry_run) {
      resp.ok = false;
      resp.status = 400;
      resp.error = "--op speech requires output_dir / --output-dir to save audio bytes";
      resp.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
      (void)emit_response(resp);
      return kExitUsage;
    }

    std::string body_str;
    if (prebuilt_body) {
      body_str = *prebuilt_body;
    } else {
      auto body = BuildRequestBody(frame, defaults);
      if (!body) {
        resp.ok = false;
        resp.status = 400;
        resp.error = body.error();
        resp.elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        (void)emit_response(resp);
        return kExitUsage;
      }
      body_str = std::move(*body);
    }

    if (dry_run) {
      resp.ok = true;
      resp.status = 200;
      resp.body_json = std::format("{{\"dry_run\":true,\"method\":{},\"path\":{},\"request\":{}}}",
                                   Quoted(frame.method), Quoted(frame.path), body_str);
      resp.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
      return emit_response(resp) ? kExitOk : kExitFailure;
    }

    auto http_res = transport(frame.method, frame.path, "application/json", body_str);
    if (!http_res) {
      resp.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
      resp.ok = false;
      resp.status = 0;
      resp.error = http_res.error();
      (void)emit_response(resp);
      return kExitFailure;
    }

    resp.status = http_res->status;
    resp.ok = (http_res->status >= 200 && http_res->status < 300);

    if (resp.ok && (frame.op == "video" || frame.op == "videos")) {
      std::string job_body = http_res->body;
      auto job_doc = base::json::Parse(job_body);
      if (job_doc && job_doc->root().is_object()) {
        std::string job_id;
        std::string job_status;
        if (auto id_v = job_doc->root().find("id"); id_v && id_v->is_string()) {
          job_id = std::string(id_v->string());
        }
        if (auto st_v = job_doc->root().find("status"); st_v && st_v->is_string()) {
          job_status = LowerAscii(st_v->string());
        }
        if (!job_id.empty()) {
          const auto poll_deadline =
              timeout_seconds > 0
                  ? std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds)
                  : std::chrono::steady_clock::time_point::max();
          int sleep_ms = 25;
          while (job_status == "queued" || job_status == "running") {
            if (const int sig = StandaloneSignalReceived(); sig != 0) {
              resp.ok = false;
              resp.error = std::format("interrupted by signal {} while polling video job", sig);
              resp.body_json = ValueToJson(job_doc->root());
              resp.elapsed_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                      .count();
              (void)emit_response(resp);
              return 128 + sig;
            }
            if (std::chrono::steady_clock::now() >= poll_deadline) {
              resp.ok = false;
              resp.error = std::format("timed out polling video job '{}'", job_id);
              resp.body_json = ValueToJson(job_doc->root());
              resp.elapsed_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                      .count();
              (void)emit_response(resp);
              return kExitFailure;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
            sleep_ms = std::min(sleep_ms * 2, 250);
            auto poll_res = transport("GET", "/v1/videos/" + job_id, "", "");
            if (!poll_res) {
              resp.ok = false;
              resp.status = 0;
              resp.error = poll_res.error();
              resp.elapsed_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                      .count();
              (void)emit_response(resp);
              return kExitFailure;
            }
            resp.status = poll_res->status;
            if (poll_res->status < 200 || poll_res->status >= 300) {
              resp.ok = false;
              if (auto edoc = base::json::Parse(poll_res->body)) {
                resp.body_json = ValueToJson(edoc->root());
              } else {
                resp.body_json = Quoted(poll_res->body);
              }
              resp.error = std::format("HTTP {} polling video job '{}'", poll_res->status, job_id);
              resp.elapsed_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                      .count();
              (void)emit_response(resp);
              return HttpStatusToExitCode(poll_res->status);
            }
            job_body = poll_res->body;
            job_doc = base::json::Parse(job_body);
            if (!job_doc || !job_doc->root().is_object()) {
              resp.ok = false;
              resp.body_json = Quoted(job_body);
              resp.error = "invalid JSON returned while polling video job";
              resp.elapsed_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                      .count();
              (void)emit_response(resp);
              return kExitFailure;
            }
            job_status.clear();
            if (auto st_v = job_doc->root().find("status"); st_v && st_v->is_string()) {
              job_status = LowerAscii(st_v->string());
            }
          }

          resp.body_json = ValueToJson(job_doc->root());
          if (job_status == "failed" || job_status == "cancelled" || job_status == "expired") {
            resp.ok = false;
            if (auto err_v = job_doc->root().find("error"); err_v && err_v->is_string()) {
              resp.error = std::string(err_v->string());
            } else {
              resp.error = std::format("video job '{}' ended with status '{}'", job_id, job_status);
            }
            resp.elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                    .count();
            (void)emit_response(resp);
            return kExitFailure;
          }

          if (job_status == "completed" && !out_dir.empty()) {
            auto content_res = transport("GET", "/v1/videos/" + job_id + "/content", "", "");
            if (!content_res) {
              resp.ok = false;
              resp.status = 0;
              resp.error = content_res.error();
              resp.elapsed_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                      .count();
              (void)emit_response(resp);
              return kExitFailure;
            }
            if (content_res->status < 200 || content_res->status >= 300) {
              resp.ok = false;
              resp.status = content_res->status;
              resp.error =
                  std::format("HTTP {} fetching video content for '{}'", content_res->status, job_id);
              resp.elapsed_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                      .count();
              (void)emit_response(resp);
              return HttpStatusToExitCode(content_res->status);
            }
            std::string ignored_body;
            const std::string ct =
                content_res->content_type.empty() ? "video/mp4" : content_res->content_type;
            auto artifacts =
                WriteMediaArtifacts(out_dir, frame.id.empty() ? job_id : frame.id, frame.op, ct,
                                    content_res->body, ignored_body);
            if (!artifacts) {
              resp.ok = false;
              resp.error = artifacts.error();
              resp.elapsed_ms =
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                      .count();
              (void)emit_response(resp);
              return kExitFailure;
            }
            resp.artifacts = std::move(*artifacts);
          }

          resp.elapsed_ms =
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                  .count();
          if (!emit_response(resp)) return kExitFailure;
          return kExitOk;
        }
      }
    }

    resp.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    if (resp.ok) {
      auto artifacts = WriteMediaArtifacts(out_dir, frame.id.empty() ? "req" : frame.id, frame.op,
                                           http_res->content_type, http_res->body, resp.body_json);
      if (!artifacts) {
        resp.ok = false;
        resp.error = artifacts.error();
        (void)emit_response(resp);
        return kExitFailure;
      }
      resp.artifacts = std::move(*artifacts);
    } else {
      if (auto doc = base::json::Parse(http_res->body)) {
        resp.body_json = ValueToJson(doc->root());
      } else {
        resp.body_json = Quoted(http_res->body);
      }
      resp.error = std::format("HTTP {}", http_res->status);
    }

    if (!emit_response(resp)) return kExitFailure;
    return HttpStatusToExitCode(http_res->status);
  };

  // Batch or keepalive NDJSON mode.
  if (batch_file || use_stdin) {
    int overall_exit = kExitOk;
    std::size_t line_no = 0;

    auto emit_oversized = [&]() -> bool {
      ++line_no;
      NdjsonResponseFrame resp;
      resp.id = std::format("line-{}", line_no);
      resp.ok = false;
      resp.status = 413;
      resp.error = std::format("NDJSON request frame exceeds {} byte limit", kMaxNdjsonLineBytes);
      (void)emit_response(resp);
      if (overall_exit == kExitOk) overall_exit = kExitUsage;
      return !fail_fast;
    };

    auto handle_line = [&](std::string_view raw_line) -> bool {
      const std::string_view trimmed = TrimAscii(raw_line);
      if (trimmed.empty()) return true;
      ++line_no;
      auto parsed = ParseNdjsonRequestFrame(trimmed);
      if (!parsed) {
        NdjsonResponseFrame resp;
        resp.id = std::format("line-{}", line_no);
        resp.ok = false;
        resp.status = 400;
        resp.error = parsed.error();
        (void)emit_response(resp);
        if (overall_exit == kExitOk) overall_exit = kExitUsage;
        return !fail_fast;
      }
      // Apply command-level defaults for fields omitted in the NDJSON frame.
      if (parsed->op.empty()) {
        if (!parsed->path.empty()) {
          parsed->op = InferOpFromPath(parsed->path);
        } else {
          parsed->op = defaults.default_op;
        }
      }
      if (parsed->method.empty()) {
        parsed->method = method;
      }
      if (parsed->path.empty()) {
        if (endpoint_path_opt && parsed->op == defaults.default_op) {
          parsed->path = *endpoint_path_opt;
        } else {
          auto resolved = ResolveOpPath(parsed->op);
          if (!resolved) {
            NdjsonResponseFrame resp;
            resp.id = parsed->id.empty() ? std::format("req-{}", line_no) : parsed->id;
            resp.ok = false;
            resp.status = 400;
            resp.error = std::format(
                "operation '{}' requires an explicit 'path' starting with '/'", parsed->op);
            (void)emit_response(resp);
            if (overall_exit == kExitOk) overall_exit = kExitUsage;
            return !fail_fast;
          }
          parsed->path = std::string(*resolved);
        }
      }
      if (parsed->model.empty()) {
        parsed->model = defaults.default_model;
      }
      if (parsed->id.empty()) {
        parsed->id = std::format("req-{}", line_no);
      }
      const int rc = execute_frame(*parsed);
      if (rc != kExitOk && overall_exit == kExitOk) {
        overall_exit = rc;
      }
      return !fail_fast || rc == kExitOk;
    };

    if (batch_stream) {
      std::string line;
      std::array<char, 8192> buf{};
      bool discard_until_nl = false;
      while (batch_stream->read(buf.data(), static_cast<std::streamsize>(buf.size())) ||
             batch_stream->gcount() > 0) {
        if (const int sig = StandaloneSignalReceived(); sig != 0) {
          overall_exit = 128 + sig;
          break;
        }
        const std::string_view chunk(buf.data(), static_cast<std::size_t>(batch_stream->gcount()));
        std::size_t pos = 0;
        while (pos < chunk.size()) {
          const std::size_t nl = chunk.find('\n', pos);
          if (nl == std::string_view::npos) {
            if (!discard_until_nl) {
              if (line.size() + (chunk.size() - pos) > kMaxNdjsonLineBytes) {
                line.clear();
                discard_until_nl = true;
                if (!emit_oversized()) {
                  pos = chunk.size();
                  batch_stream->setstate(std::ios::eofbit);
                  break;
                }
              } else {
                line.append(chunk.data() + pos, chunk.size() - pos);
              }
            }
            break;
          }
          if (discard_until_nl) {
            discard_until_nl = false;
          } else if (line.size() + (nl - pos) > kMaxNdjsonLineBytes) {
            line.clear();
            if (!emit_oversized()) {
              batch_stream->setstate(std::ios::eofbit);
              break;
            }
          } else {
            line.append(chunk.data() + pos, nl - pos);
            const bool cont = handle_line(line);
            line.clear();
            if (!cont) {
              batch_stream->setstate(std::ios::eofbit);
              break;
            }
          }
          pos = nl + 1;
        }
      }
      if (!discard_until_nl && !line.empty() && StandaloneSignalReceived() == 0) {
        (void)handle_line(line);
      }
    } else {
      const int in_fd = ::fileno(in);
      if (keepalive && in_fd >= 0) {
        std::array<char, 8192> buf{};
        std::string pending;
        bool discard_until_nl = false;
        bool stop = false;
        while (!stop) {
          if (const int sig = StandaloneSignalReceived(); sig != 0) {
            overall_exit = 128 + sig;
            break;
          }
          if (keepalive_seconds > 0) {
            struct pollfd pfd{};
            pfd.fd = in_fd;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, keepalive_seconds * 1000);
            if (pr == 0) {
              // Idle keepalive timeout reached: process any trailing frame before exit.
              if (!discard_until_nl && !pending.empty()) {
                (void)handle_line(pending);
              }
              break;
            }
            if (pr < 0) {
              if (errno == EINTR) continue;
              break;
            }
          }
          const ssize_t n = ::read(in_fd, buf.data(), buf.size());
          if (n < 0) {
            if (errno == EINTR) continue;
            break;
          }
          if (n == 0) {
            if (!discard_until_nl && !pending.empty()) (void)handle_line(pending);
            break;
          }
          const std::string_view chunk(buf.data(), static_cast<std::size_t>(n));
          std::size_t pos = 0;
          while (pos < chunk.size()) {
            const std::size_t nl = chunk.find('\n', pos);
            if (nl == std::string_view::npos) {
              if (!discard_until_nl) {
                if (pending.size() + (chunk.size() - pos) > kMaxNdjsonLineBytes) {
                  pending.clear();
                  discard_until_nl = true;
                  if (!emit_oversized()) {
                    stop = true;
                    break;
                  }
                } else {
                  pending.append(chunk.data() + pos, chunk.size() - pos);
                }
              }
              break;
            }
            if (discard_until_nl) {
              discard_until_nl = false;
            } else if (pending.size() + (nl - pos) > kMaxNdjsonLineBytes) {
              pending.clear();
              if (!emit_oversized()) {
                stop = true;
                break;
              }
            } else {
              pending.append(chunk.data() + pos, nl - pos);
              const bool cont = handle_line(pending);
              pending.clear();
              if (!cont) {
                stop = true;
                break;
              }
            }
            pos = nl + 1;
          }
        }
      } else {
        std::string line;
        bool discard_until_nl = false;
        std::array<char, 4096> buf{};
        while (std::fgets(buf.data(), static_cast<int>(buf.size()), in) != nullptr) {
          if (const int sig = StandaloneSignalReceived(); sig != 0) {
            overall_exit = 128 + sig;
            break;
          }
          const std::string_view chunk(buf.data());
          if (!chunk.empty() && chunk.back() == '\n') {
            if (discard_until_nl) {
              discard_until_nl = false;
              continue;
            }
            std::string_view piece = chunk.substr(0, chunk.size() - 1);
            if (!piece.empty() && piece.back() == '\r') piece.remove_suffix(1);
            if (line.size() + piece.size() > kMaxNdjsonLineBytes) {
              line.clear();
              if (!emit_oversized()) break;
              continue;
            }
            line.append(piece);
            const bool cont = handle_line(line);
            line.clear();
            if (!cont) break;
          } else if (!discard_until_nl) {
            if (line.size() + chunk.size() > kMaxNdjsonLineBytes) {
              line.clear();
              discard_until_nl = true;
              if (!emit_oversized()) break;
            } else {
              line.append(chunk);
            }
          }
        }
        if (!discard_until_nl && !line.empty() && StandaloneSignalReceived() == 0) {
          (void)handle_line(line);
        }
      }
    }
    if (const int sig = StandaloneSignalReceived(); sig != 0 && overall_exit == kExitOk) {
      return 128 + sig;
    }
    return overall_exit;
  }

  return execute_frame(*single_frame, single_body);
}

int RunPrompt(std::span<const std::string_view> args, std::FILE* in, std::FILE* out,
              std::FILE* err) {
  return RunPromptWithTransport(args, in, out, err, nullptr);
}

}  // namespace llmp::cli
