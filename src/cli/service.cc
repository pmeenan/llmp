// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/service.h"

#include <curl/curl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "base/build_info.h"
#include "base/json.h"
#include "base/sha256.h"
#include "cli/cli.h"
#include "config/node_config.h"
#include "platform/diagnostics_probe.h"
#include "platform/files.h"
#include "platform/process.h"

namespace llmp::cli {
namespace {

constexpr std::string_view kServiceUsage =
    "Usage: llmp service install [--user] [--config FILE] [--dry-run]\n"
    "       llmp service start|stop|restart|reload|enable|disable [--user]\n"
    "       llmp service status [--user] [--config FILE] [--json]\n"
    "       llmp service logs [--user] [-f] [-n N] [--since SPEC]\n"
    "       llmp service update [--auto] [--check] [--dry-run] [--json] [--config FILE] [--user]\n";

constexpr std::string_view kMainUnit = "llmp.service";
constexpr std::string_view kUpdateTimerUnit = "llmp-update.timer";
constexpr std::uint64_t kMaxCommandOutput = std::uint64_t{4} << 20U;
constexpr std::size_t kMaxHttpResponseBytes = std::size_t{2} << 20U;
constexpr auto kCommandTimeout = std::chrono::seconds(60);

struct CurlGlobalInit {
  CurlGlobalInit() { (void)curl_global_init(CURL_GLOBAL_DEFAULT); }
};
struct CurlDeleter {
  void operator()(CURL* h) const noexcept {
    if (h != nullptr) curl_easy_cleanup(h);
  }
};
using CurlHandle = std::unique_ptr<CURL, CurlDeleter>;

struct HttpBuf {
  std::string data;
  std::size_t limit = kMaxHttpResponseBytes;
  bool overflow = false;
};

std::size_t CurlWriteBuf(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* buf = static_cast<HttpBuf*>(userdata);
  const std::size_t n = size * nmemb;
  if (buf->data.size() + n > buf->limit) {
    buf->overflow = true;
    return 0;
  }
  buf->data.append(ptr, n);
  return n;
}

struct FileWriteState {
  std::FILE* fp = nullptr;
  std::uint64_t written = 0;
  std::uint64_t limit = std::uint64_t{2} << 30U;  // 2 GiB safety cap
  bool overflow = false;
};

std::size_t CurlWriteFile(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  auto* st = static_cast<FileWriteState*>(userdata);
  const std::size_t n = size * nmemb;
  if (st->written + n > st->limit) {
    st->overflow = true;
    return 0;
  }
  const std::size_t wrote = std::fwrite(ptr, 1, n, st->fp);
  st->written += wrote;
  return wrote;
}

bool WriteAll(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

std::string LowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string TrimAscii(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) {
    s.remove_prefix(1);
  }
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) {
    s.remove_suffix(1);
  }
  return std::string(s);
}

std::string NowIso8601Utc() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  (void)::gmtime_r(&now, &utc);
  std::array<char, 32> buf{};
  const std::size_t len = std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return std::string(buf.data(), len);
}

std::filesystem::path ResolveConfigPath(const std::optional<std::filesystem::path>& flag_path) {
  if (flag_path) return *flag_path;
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env = std::getenv("LLMP_CONFIG"); env != nullptr && env[0] != '\0') {
    return std::filesystem::path(env);
  }
  return std::filesystem::path(config::kDefaultConfigFile);
}

std::expected<config::NodeConfig, std::string> LoadConfig(
    const std::optional<std::filesystem::path>& flag_path) {
  config::LoadOptions load;
  load.main_file = ResolveConfigPath(flag_path);
  load.main_file_optional = !flag_path.has_value();
  auto cfg = config::LoadNodeConfig(load);
  if (!cfg) {
    std::string msg;
    for (const auto& d : cfg.error()) {
      msg += (msg.empty() ? "" : "; ") + config::FormatDiagnostic(d);
    }
    return std::unexpected(msg);
  }
  return std::move(*cfg);
}

std::optional<std::filesystem::path> FindExecutable(
    std::string_view name, std::initializer_list<std::string_view> preferred) {
  auto is_exec = [](const std::filesystem::path& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(p.c_str(), X_OK) == 0;
  };
  for (const std::string_view dir : preferred) {
    std::filesystem::path p = std::filesystem::path(dir) / name;
    if (is_exec(p)) return p;
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* path_env = std::getenv("PATH"); path_env != nullptr && path_env[0] != '\0') {
    std::string_view rest(path_env);
    while (!rest.empty()) {
      const std::size_t sep = rest.find(':');
      const std::string_view entry = (sep == std::string_view::npos) ? rest : rest.substr(0, sep);
      if (!entry.empty()) {
        std::filesystem::path p = std::filesystem::path(entry) / name;
        if (is_exec(p)) return p;
      }
      if (sep == std::string_view::npos) break;
      rest.remove_prefix(sep + 1);
    }
  }
  return std::nullopt;
}

std::expected<platform::CapturedProcess, std::string> RunTool(
    const std::filesystem::path& exe, std::span<const std::string> args,
    std::chrono::milliseconds timeout = kCommandTimeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  return platform::RunCapturing(exe, args, "", kMaxCommandOutput,
                                [deadline] { return std::chrono::steady_clock::now() >= deadline; });
}

struct HttpGetResult {
  long status = 0;
  std::string body;
};

std::expected<HttpGetResult, std::string> HttpGet(const std::string& url, long timeout_seconds,
                                                  const std::filesystem::path& ca_cert = {},
                                                  bool https_only = false) {
  static const CurlGlobalInit kInit;
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init failed");
  HttpBuf buf;
  std::array<char, CURL_ERROR_SIZE> errbuf{};
  const char* protos = https_only ? "https" : "http,https";
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, protos);
  curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, protos);
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 5L);
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 5L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, timeout_seconds);
  curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "llmp-service");
  if (!ca_cert.empty()) {
    curl_easy_setopt(curl.get(), CURLOPT_CAINFO, ca_cert.c_str());
  }
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, CurlWriteBuf);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &buf);
  curl_easy_setopt(curl.get(), CURLOPT_ERRORBUFFER, errbuf.data());
  const CURLcode rc = curl_easy_perform(curl.get());
  if (rc != CURLE_OK) {
    return std::unexpected(
        buf.overflow ? "HTTP response exceeded size limit"
                     : (errbuf[0] != '\0' ? std::string(errbuf.data())
                                          : std::string(curl_easy_strerror(rc))));
  }
  long code = 0;
  curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &code);
  return HttpGetResult{.status = code, .body = std::move(buf.data)};
}

std::expected<long, std::string> HttpDownloadFile(const std::string& url,
                                                  const std::filesystem::path& dest,
                                                  long timeout_seconds) {
  static const CurlGlobalInit kInit;
  CurlHandle curl(curl_easy_init());
  if (!curl) return std::unexpected("curl_easy_init failed");
  std::FILE* fp = std::fopen(dest.c_str(), "wb");
  if (fp == nullptr) return std::unexpected("cannot open destination file for download");
  FileWriteState st{.fp = fp};
  std::array<char, CURL_ERROR_SIZE> errbuf{};
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "https");
  curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "https");
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 5L);
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 10L);
  curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, timeout_seconds);
  curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "llmp-service");
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, CurlWriteFile);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &st);
  curl_easy_setopt(curl.get(), CURLOPT_ERRORBUFFER, errbuf.data());
  const CURLcode rc = curl_easy_perform(curl.get());
  const int close_rc = std::fclose(fp);
  if (rc != CURLE_OK) {
    std::error_code ec;
    std::filesystem::remove(dest, ec);
    return std::unexpected(
        st.overflow ? "download exceeded size limit"
                    : (errbuf[0] != '\0' ? std::string(errbuf.data())
                                         : std::string(curl_easy_strerror(rc))));
  }
  if (close_rc != 0) {
    std::error_code ec;
    std::filesystem::remove(dest, ec);
    return std::unexpected("failed to flush downloaded file");
  }
  long code = 0;
  curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &code);
  return code;
}

std::expected<std::string, std::string> Sha256OfFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::unexpected("cannot open file for SHA-256 verification");
  base::Sha256 hasher;
  std::array<char, 65536> buf{};
  while (in.good()) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) {
      hasher.Update(std::string_view(buf.data(), static_cast<std::size_t>(got)));
    }
  }
  if (in.bad()) return std::unexpected("I/O error reading file for SHA-256 verification");
  return base::ToHex(hasher.Finish());
}

std::optional<std::uint64_t> FindPositiveCounter(const base::json::Value& obj,
                                                 std::string_view key) {
  if (!obj.is_object()) return std::nullopt;
  if (const auto val = obj.find(key); val.has_value()) {
    if (const auto n = val->uint64(); n.has_value() && *n > 0) return *n;
  }
  return std::nullopt;
}

std::optional<std::string> CheckActiveCounters(const base::json::Value& obj) {
  static constexpr std::array<std::string_view, 11> kBusyKeys = {
      "active_requests", "in_flight",         "in_flight_requests", "queued",
      "queued_requests", "active_streams",    "streams",            "active_cohorts",
      "running_cohorts", "active_video_jobs", "video_jobs_active",
  };
  for (std::string_view k : kBusyKeys) {
    if (const auto n = FindPositiveCounter(obj, k)) {
      return std::format("{}={}", k, *n);
    }
  }
  static constexpr std::array<std::string_view, 4> kSubObjects = {
      "server", "requests", "runtime", "node",
  };
  for (std::string_view sub : kSubObjects) {
    if (const auto child = obj.find(sub); child.has_value() && child->is_object()) {
      if (auto hit = CheckActiveCounters(*child)) return hit;
    }
  }
  return std::nullopt;
}

bool IsTerminalJobState(std::string_view raw_state) {
  const std::string s = LowerAscii(raw_state);
  return s == "succeeded" || s == "completed" || s == "failed" || s == "cancelled" ||
         s == "canceled" || s == "done";
}

bool ContainsLineBreak(std::string_view s) {
  return s.find('\n') != std::string_view::npos || s.find('\r') != std::string_view::npos;
}

std::string NormalizeVersion(std::string_view version) {
  std::string trimmed = TrimAscii(version);
  if (trimmed.size() > 1 && (trimmed[0] == 'v' || trimmed[0] == 'V')) {
    trimmed.erase(trimmed.begin());
  }
  return trimmed;
}

std::string_view PlatformArch() {
#if defined(__aarch64__) || defined(_M_ARM64)
  return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
  return "amd64";
#else
  return "unknown";
#endif
}

std::optional<std::string> FindPersistentStorageSubdir(const std::filesystem::path& dir) {
  static constexpr std::array<std::string_view, 4> kStorageSubdirs = {
      "models", "installed", "spill", "checkpoints",
  };
  std::error_code ec;
  for (const std::string_view sub : kStorageSubdirs) {
    if (std::filesystem::exists(dir / sub, ec)) {
      return std::string(sub);
    }
    ec.clear();
  }
  return std::nullopt;
}

bool IsValidTarballInstallDir(const std::filesystem::path& dir, std::string& reason) {
  if (dir.empty()) {
    reason = ".llmp-install-marker is missing install_dir";
    return false;
  }
  if (dir == "/") {
    reason = "refusing to replace /";
    return false;
  }
  std::error_code ec;
  if (std::filesystem::is_symlink(dir, ec)) {
    reason = std::format("refusing to replace symlink install_dir '{}'", dir.string());
    return false;
  }
  if (!std::filesystem::is_directory(dir, ec)) {
    reason = std::format("install_dir '{}' is not a directory", dir.string());
    return false;
  }
  if (const auto sub = FindPersistentStorageSubdir(dir)) {
    reason = std::format(
        "refusing to replace install_dir '{}': contains persistent storage directory '{}'",
        dir.string(), *sub);
    return false;
  }
  return true;
}

bool IsValidRepoSlug(std::string_view repo) {
  if (repo.empty() || repo.find("..") != std::string_view::npos) return false;
  const std::size_t slash = repo.find('/');
  if (slash == std::string_view::npos || slash == 0 || slash + 1 >= repo.size() ||
      repo.find('/', slash + 1) != std::string_view::npos) {
    return false;
  }
  return std::ranges::all_of(repo, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '/' || c == '_' || c == '.' || c == '-';
  });
}

std::string SystemdQuoteArg(std::string_view arg) {
  bool needs_quote = arg.empty();
  for (char c : arg) {
    const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                      c == '/' || c == '.' || c == '_' || c == '-' || c == ':' || c == '+';
    if (!safe) {
      needs_quote = true;
      break;
    }
  }
  std::string out;
  out.reserve(arg.size() + 2);
  if (needs_quote) out.push_back('"');
  for (char c : arg) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '%') {
      out.push_back('%');
      out.push_back('%');
    } else {
      out.push_back(c);
    }
  }
  if (needs_quote) out.push_back('"');
  return out;
}

int RunInteractive(const std::filesystem::path& exe, std::span<const std::string> args,
                   std::FILE* out, std::FILE* err) {
  (void)std::fflush(out);
  (void)std::fflush(err);
  std::vector<std::string> argv_storage;
  argv_storage.reserve(args.size() + 1);
  argv_storage.push_back(exe.string());
  argv_storage.insert(argv_storage.end(), args.begin(), args.end());
  std::vector<char*> argv;
  argv.reserve(argv_storage.size() + 1);
  for (std::string& a : argv_storage) argv.push_back(a.data());
  argv.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_t* actions_ptr = nullptr;
  const int out_fd = ::fileno(out);
  const int err_fd = ::fileno(err);
  if ((out_fd >= 0 && out_fd != STDOUT_FILENO) || (err_fd >= 0 && err_fd != STDERR_FILENO)) {
    if (::posix_spawn_file_actions_init(&actions) == 0) {
      if (out_fd >= 0 && out_fd != STDOUT_FILENO) {
        (void)::posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
      }
      if (err_fd >= 0 && err_fd != STDERR_FILENO) {
        (void)::posix_spawn_file_actions_adddup2(&actions, err_fd, STDERR_FILENO);
      }
      actions_ptr = &actions;
    }
  }

  pid_t child = -1;
  const int rc = ::posix_spawn(&child, exe.c_str(), actions_ptr, nullptr, argv.data(), environ);
  if (actions_ptr != nullptr) {
    (void)::posix_spawn_file_actions_destroy(&actions);
  }
  if (rc != 0 || child <= 0) {
    WriteAll(err, std::format("llmp service logs: failed to spawn {} (errno {})\n", exe.string(),
                              rc));
    return kExitFailure;
  }
  int status = 0;
  pid_t waited = 0;
  do {
    waited = ::waitpid(child, &status, 0);
  } while (waited < 0 && errno == EINTR);
  if (waited != child) {
    WriteAll(err, "llmp service logs: waitpid failed\n");
    return kExitFailure;
  }
  return (WIFEXITED(status) && WEXITSTATUS(status) == 0) ? kExitOk : kExitFailure;
}

std::optional<std::filesystem::path> DefaultUserConfigPath() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return std::filesystem::path(xdg) / "llmp/llmp.toml";
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / ".config/llmp/llmp.toml";
  }
  return std::nullopt;
}

std::expected<std::string, std::string> ResolveLatestReleaseTag(const std::string& repo,
                                                                const std::string& channel) {
  if (!IsValidRepoSlug(repo)) {
    return std::unexpected(std::format("invalid GitHub repository '{}' in marker", repo));
  }
  if (channel == "stable") {
    const std::string api_url = std::format("https://api.github.com/repos/{}/releases/latest", repo);
    auto res = HttpGet(api_url, 15, {}, /*https_only=*/true);
    if (!res || res->status != 200) {
      return std::unexpected(std::format("could not query {}", api_url));
    }
    auto doc = base::json::Parse(res->body);
    if (!doc || !doc->root().is_object()) {
      return std::unexpected("invalid JSON from GitHub latest release API");
    }
    if (auto tag = doc->root().find("tag_name"); tag && tag->is_string() && !tag->string().empty()) {
      return std::string(tag->string());
    }
    return std::unexpected("GitHub latest release response missing tag_name");
  }
  const std::string api_url =
      std::format("https://api.github.com/repos/{}/releases?per_page=20", repo);
  auto res = HttpGet(api_url, 15, {}, /*https_only=*/true);
  if (!res || res->status != 200) {
    return std::unexpected(std::format("could not query {}", api_url));
  }
  auto doc = base::json::Parse(res->body);
  if (!doc || !doc->root().is_array()) {
    return std::unexpected("invalid JSON from GitHub releases API");
  }
  for (std::size_t i = 0; i < doc->root().size(); ++i) {
    const auto entry = doc->root().at(i);
    if (!entry.is_object()) continue;
    if (auto draft = entry.find("draft"); draft && draft->is_bool() && draft->boolean()) continue;
    if (auto tag = entry.find("tag_name"); tag && tag->is_string() && !tag->string().empty()) {
      return std::string(tag->string());
    }
  }
  return std::unexpected(std::format("no non-draft release found for {}", repo));
}

std::filesystem::path FindRuntimeBinary() {
  if (const auto self = platform::RunningExecutablePath()) {
    const std::filesystem::path sibling = self->parent_path() / "llmp-runtime";
    std::error_code ec;
    if (std::filesystem::is_regular_file(sibling, ec)) return sibling;
    const std::filesystem::path libexec_rel =
        self->parent_path().parent_path() / "libexec/llmp/llmp-runtime";
    if (std::filesystem::is_regular_file(libexec_rel, ec)) return libexec_rel;
  }
  return "/usr/libexec/llmp/llmp-runtime";
}

std::optional<std::filesystem::path> UserUnitPath() {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return std::filesystem::path(xdg) / "systemd/user" / kMainUnit;
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / ".config/systemd/user" / kMainUnit;
  }
  return std::nullopt;
}

std::expected<void, std::string> WriteFileAtomic(const std::filesystem::path& target,
                                                 std::string_view content, mode_t mode) {
  std::error_code ec;
  if (!target.parent_path().empty()) {
    std::filesystem::create_directories(target.parent_path(), ec);
    if (ec) return std::unexpected(std::format("cannot create {}: {}", target.parent_path().string(), ec.message()));
  }
  const std::filesystem::path tmp =
      target.parent_path() / std::format(".{}.tmp.{}", target.filename().string(), ::getpid());
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return std::unexpected(std::format("cannot write {}", tmp.string()));
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    if (!out) {
      std::filesystem::remove(tmp, ec);
      return std::unexpected(std::format("write failed for {}", tmp.string()));
    }
  }
  if (::chmod(tmp.c_str(), mode) != 0) {
    std::filesystem::remove(tmp, ec);
    return std::unexpected(std::format("chmod failed for {}", tmp.string()));
  }
  std::filesystem::rename(tmp, target, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    return std::unexpected(std::format("rename failed for {}: {}", target.string(), ec.message()));
  }
  return {};
}

std::optional<std::filesystem::path> FindTarballMarker(const std::filesystem::path& marker_root) {
  std::error_code ec;
  if (!marker_root.empty()) {
    const std::filesystem::path p = marker_root / ".llmp-install-marker";
    if (std::filesystem::is_regular_file(p, ec)) return p;
    return std::nullopt;
  }
  std::vector<std::filesystem::path> candidates;
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg != nullptr && xdg[0] != '\0') {
    candidates.emplace_back(std::filesystem::path(xdg) / "llmp/.llmp-install-marker");
  }
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    candidates.emplace_back(std::filesystem::path(home) / ".local/share/llmp/.llmp-install-marker");
  }
  candidates.emplace_back("/usr/local/share/llmp/.llmp-install-marker");
  candidates.emplace_back("/opt/llmp/.llmp-install-marker");
  candidates.emplace_back("/usr/share/llmp/.llmp-install-marker");
  for (const auto& c : candidates) {
    if (std::filesystem::is_regular_file(c, ec)) return c;
  }
  if (const auto self = platform::RunningExecutablePath()) {
    const auto beside = self->parent_path() / ".llmp-install-marker";
    if (std::filesystem::is_regular_file(beside, ec)) return beside;
    const auto parent = self->parent_path().parent_path() / ".llmp-install-marker";
    if (std::filesystem::is_regular_file(parent, ec)) return parent;
  }
  return std::nullopt;
}

struct TarballMarker {
  std::string base_url;
  std::string version;
  std::string channel;
  std::string repo;
  std::filesystem::path install_dir;
  std::string asset_name;
};

std::optional<TarballMarker> ParseTarballMarker(const std::filesystem::path& path) {
  auto content = platform::ReadSmallFile(path, 65536);
  if (!content) return std::nullopt;
  TarballMarker m;
  bool saw_header = false;
  bool saw_install_field = false;
  std::istringstream iss(*content);
  std::string line;
  while (std::getline(iss, line)) {
    const std::string trimmed = TrimAscii(line);
    if (trimmed.empty() || trimmed.starts_with('#')) continue;
    if (trimmed == "llmpalooza") {
      saw_header = true;
      continue;
    }
    const std::size_t eq = trimmed.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = LowerAscii(TrimAscii(std::string_view(trimmed).substr(0, eq)));
    const std::string val = TrimAscii(std::string_view(trimmed).substr(eq + 1));
    if (key == "base_url") m.base_url = val;
    else if (key == "version") {
      m.version = val;
      saw_install_field = true;
    } else if (key == "channel") {
      m.channel = val;
      saw_install_field = true;
    } else if (key == "repo") {
      m.repo = val;
      saw_install_field = true;
    } else if (key == "install_dir") {
      m.install_dir = val;
      saw_install_field = true;
    } else if (key == "asset_name") {
      m.asset_name = val;
    }
  }
  if (m.repo.empty()) m.repo = "pmeenan/llmp";
  if (!m.base_url.empty()) {
    if (!m.base_url.starts_with("https://")) return std::nullopt;
    return m;
  }
  if (!saw_header && !saw_install_field) return std::nullopt;
  if (!IsValidRepoSlug(m.repo)) return std::nullopt;
  return m;
}

int RunSystemctl(bool user_mode, std::span<const std::string> extra_args, std::FILE* out,
                 std::FILE* err) {
  const auto systemctl = FindExecutable("systemctl", {"/usr/bin", "/bin"});
  if (!systemctl) {
    WriteAll(err, "llmp service: systemctl not found\n");
    return kExitFailure;
  }
  std::vector<std::string> argv;
  if (user_mode) argv.emplace_back("--user");
  for (const auto& a : extra_args) argv.push_back(a);
  auto res = RunTool(*systemctl, argv);
  if (!res) {
    WriteAll(err, std::format("llmp service: failed to run systemctl: {}\n", res.error()));
    return kExitFailure;
  }
  if (!res->out.empty()) WriteAll(out, res->out);
  if (!res->err.empty()) WriteAll(err, res->err);
  if (res->cancelled) {
    WriteAll(err, "llmp service: systemctl timed out\n");
    return kExitFailure;
  }
  return res->exit_code == 0 ? kExitOk : kExitFailure;
}

bool WaitForReadyz(const std::string& client_base_url, int max_seconds) {
  const std::string url = client_base_url + "/readyz";
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(max_seconds);
  while (std::chrono::steady_clock::now() < deadline) {
    auto res = HttpGet(url, 3);
    if (res && res->status == 200) return true;
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  return false;
}

std::string DefaultManagementUrl(const config::NodeConfig& cfg) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env = std::getenv("LLMP_MANAGEMENT_URL"); env != nullptr && env[0] != '\0') {
    return env;
  }
  return std::format("http://127.0.0.1:{}", cfg.management.port);
}

std::string DefaultClientUrl(const config::NodeConfig& cfg) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (const char* env = std::getenv("LLMP_CLIENT_URL"); env != nullptr && env[0] != '\0') {
    return env;
  }
  return std::format("http://127.0.0.1:{}", cfg.client.port);
}

int EmitUpdateOutcome(const UpdateStatusRecord& record, bool as_json, std::FILE* out,
                      int exit_code) {
  if (as_json) {
    WriteAll(out, UpdateStatusToJson(record) + "\n");
  } else {
    WriteAll(out, std::format("status:  {}\nchannel: {}\nmethod:  {}\n", record.status,
                              record.channel, record.install_method));
    if (!record.current_version.empty()) {
      WriteAll(out, std::format("current: {}\n", record.current_version));
    }
    if (!record.target_version.empty()) {
      WriteAll(out, std::format("target:  {}\n", record.target_version));
    }
    if (!record.message.empty()) {
      WriteAll(out, std::format("message: {}\n", record.message));
    }
  }
  return exit_code;
}

int HandleInstall(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool user_mode = false;
  bool dry_run = false;
  std::optional<std::filesystem::path> config_flag;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteAll(out, kServiceUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--user") {
      user_mode = true;
    } else if (arg == "--dry-run") {
      dry_run = true;
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp service install: --config requires a file\n");
        return kExitUsage;
      }
      if (ContainsLineBreak(args[i + 1])) {
        WriteAll(err, "llmp service install: --config path must not contain newlines\n");
        return kExitUsage;
      }
      config_flag = std::filesystem::path(args[++i]);
    } else {
      WriteAll(err, std::format("llmp service install: unknown option '{}'\n{}", arg, kServiceUsage));
      return kExitUsage;
    }
  }

  auto cfg = LoadConfig(config_flag);
  if (!cfg) {
    WriteAll(err, std::format("llmp service install: {}\n", cfg.error()));
    return kExitFailure;
  }

  std::optional<std::filesystem::path> unit_config_path = config_flag;
  if (user_mode && !unit_config_path) {
    unit_config_path = DefaultUserConfigPath();
  }
  std::error_code abs_ec;
  if (unit_config_path && !unit_config_path->empty()) {
    const std::filesystem::path abs = std::filesystem::absolute(*unit_config_path, abs_ec);
    if (!abs_ec) unit_config_path = abs;
    if (ContainsLineBreak(unit_config_path->string())) {
      WriteAll(err, "llmp service install: config path must not contain newlines\n");
      return kExitUsage;
    }
  }

  const std::filesystem::path runtime_bin = FindRuntimeBinary();
  if (ContainsLineBreak(runtime_bin.string())) {
    WriteAll(err, "llmp service install: runtime binary path must not contain newlines\n");
    return kExitFailure;
  }
  const std::string unit_text = RenderServiceUnit(user_mode, runtime_bin, unit_config_path);
  std::filesystem::path unit_path = "/etc/systemd/system/llmp.service";
  if (user_mode) {
    const auto p = UserUnitPath();
    if (!p) {
      WriteAll(err, "llmp service install --user: HOME and XDG_CONFIG_HOME are unset\n");
      return kExitFailure;
    }
    if (ContainsLineBreak(p->string())) {
      WriteAll(err, "llmp service install --user: unit path must not contain newlines\n");
      return kExitFailure;
    }
    unit_path = *p;
  }

  const std::filesystem::path packaged_unit = "/usr/lib/systemd/system/llmp.service";
  std::error_code ec;
  const bool packaged_exists = !user_mode && std::filesystem::is_regular_file(packaged_unit, ec);

  if (dry_run) {
    std::string text;
    text += std::format("mode: {}\n", user_mode ? "user" : "system");
    text += std::format("unit: {}\n", packaged_exists ? packaged_unit.string() : unit_path.string());
    if (!packaged_exists) {
      text += "\n--- unit content ---\n" + unit_text + "--- end unit ---\n\n";
    }
    text += "commands:\n";
    const std::string sc = user_mode ? "systemctl --user" : "systemctl";
    text += std::format("  {} daemon-reload\n", sc);
    text += std::format("  {} enable {}\n", sc, kMainUnit);
    if (!user_mode && cfg->service.auto_update) {
      text += std::format("  {} enable --now {}\n", sc, kUpdateTimerUnit);
    }
    if (!user_mode) {
      text += "\nsystem-mode setup hints:\n"
              "  sudo systemd-sysusers /usr/lib/sysusers.d/llmp.conf\n"
              "  sudo systemd-tmpfiles --create /usr/lib/tmpfiles.d/llmp.conf\n"
              "  # Ensure cgroup v2 delegation (Delegate=memory pids cpu io, DelegateSubgroup=runtime)\n";
    }
    return WriteAll(out, text) ? kExitOk : kExitFailure;
  }

  if (!packaged_exists) {
    if (auto w = WriteFileAtomic(unit_path, unit_text, 0644); !w) {
      WriteAll(err, std::format("llmp service install: {}\n", w.error()));
      return kExitFailure;
    }
    WriteAll(out, std::format("installed unit: {}\n", unit_path.string()));
  } else {
    WriteAll(out, std::format("using packaged unit: {}\n", packaged_unit.string()));
  }

  const std::array<std::string, 1> reload_args = {"daemon-reload"};
  if (RunSystemctl(user_mode, reload_args, out, err) != kExitOk) return kExitFailure;
  const std::array<std::string, 2> enable_args = {"enable", std::string(kMainUnit)};
  if (RunSystemctl(user_mode, enable_args, out, err) != kExitOk) return kExitFailure;

  if (!user_mode && cfg->service.auto_update) {
    const std::array<std::string, 3> timer_args = {"enable", "--now", std::string(kUpdateTimerUnit)};
    if (RunSystemctl(false, timer_args, out, err) != kExitOk) {
      WriteAll(err, "llmp service install: warning: could not enable llmp-update.timer\n");
    }
  }
  if (!user_mode) {
    WriteAll(out,
             "hints:\n"
             "  systemd-sysusers /usr/lib/sysusers.d/llmp.conf\n"
             "  systemd-tmpfiles --create /usr/lib/tmpfiles.d/llmp.conf\n"
             "  cgroup v2 delegation: Delegate=memory pids cpu io (DelegateSubgroup=runtime)\n");
  }
  return kExitOk;
}

int HandleStatus(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool user_mode = false;
  bool as_json = false;
  std::optional<std::filesystem::path> config_flag;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteAll(out, kServiceUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--user") user_mode = true;
    else if (arg == "--json") as_json = true;
    else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp service status: --config requires a file\n");
        return kExitUsage;
      }
      config_flag = std::filesystem::path(args[++i]);
    } else {
      WriteAll(err, std::format("llmp service status: unknown option '{}'\n{}", arg, kServiceUsage));
      return kExitUsage;
    }
  }

  auto cfg = LoadConfig(config_flag);
  const std::filesystem::path state_dir =
      cfg ? cfg->storage.state : std::filesystem::path(config::kDefaultDataDir) / "state";
  const bool auto_update = cfg ? cfg->service.auto_update : true;
  const std::string channel = cfg ? std::string(config::ToString(cfg->service.update_channel)) : "beta";
  const auto svc = platform::ProbeSystemdService(kMainUnit, user_mode);
  const auto timer = platform::ProbeSystemdService(kUpdateTimerUnit, user_mode);
  const auto update_rec = ReadUpdateStatus(state_dir);
  const InstallMethod method = DetectInstallMethod();

  if (as_json) {
    std::string j = "{";
    j += std::format("\"user_mode\":{},\"systemd_available\":{},", user_mode ? "true" : "false",
                     svc.systemd_available ? "true" : "false");
    j += std::format("\"service\":{{\"unit\":\"{}\",\"exists\":{},\"active\":{},\"failed\":{},\"enabled\":{},\"active_state\":",
                     kMainUnit, svc.exists ? "true" : "false", svc.active ? "true" : "false",
                     svc.failed ? "true" : "false", svc.enabled ? "true" : "false");
    base::json::AppendQuoted(svc.active_state, j);
    j += ",\"enabled_state\":";
    base::json::AppendQuoted(svc.enabled_state, j);
    j += std::format(",\"cgroup_v2\":{},\"cgroup_delegated\":{}}},",
                     svc.cgroup_v2 ? "true" : "false", svc.cgroup_delegated ? "true" : "false");
    j += std::format("\"update_timer\":{{\"unit\":\"{}\",\"exists\":{},\"active\":{},\"enabled\":{},\"active_state\":",
                     kUpdateTimerUnit, timer.exists ? "true" : "false",
                     timer.active ? "true" : "false", timer.enabled ? "true" : "false");
    base::json::AppendQuoted(timer.active_state, j);
    j += "},\"auto_update\":" + std::string(auto_update ? "true" : "false");
    j += ",\"update_channel\":";
    base::json::AppendQuoted(channel, j);
    j += ",\"install_method\":";
    base::json::AppendQuoted(ToString(method), j);
    j += ",\"last_update\":";
    j += update_rec ? UpdateStatusToJson(*update_rec) : "null";
    j += "}\n";
    return WriteAll(out, j) ? kExitOk : kExitFailure;
  }

  std::string text;
  text += std::format("service:        {} ({})\n", kMainUnit,
                      svc.summary.empty() ? svc.active_state : svc.summary);
  text += std::format("cgroup v2:      {}{}\n", svc.cgroup_v2 ? "yes" : "no",
                      svc.cgroup_delegated ? " (delegated)" : "");
  text += std::format("install method: {}\n", ToString(method));
  text += std::format("auto-update:    {} (channel: {})\n", auto_update ? "enabled" : "disabled",
                      channel);
  text += std::format("update timer:   {} ({})\n", kUpdateTimerUnit,
                      timer.summary.empty() ? timer.active_state : timer.summary);
  if (update_rec) {
    text += std::format("last update:    {} at {}", update_rec->status, update_rec->checked_at);
    if (!update_rec->message.empty()) text += std::format(" ({})", update_rec->message);
    text.push_back('\n');
  }
  return WriteAll(out, text) ? kExitOk : kExitFailure;
}

int HandleLogs(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool user_mode = false;
  bool follow = false;
  std::optional<std::string> lines;
  std::optional<std::string> since;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteAll(out, kServiceUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--user") user_mode = true;
    else if (arg == "-f" || arg == "--follow") follow = true;
    else if (arg == "-n" || arg == "--lines") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp service logs: -n requires a positive integer\n");
        return kExitUsage;
      }
      const std::string_view v = args[++i];
      if (!std::ranges::all_of(v, [](char c) { return c >= '0' && c <= '9'; })) {
        WriteAll(err, "llmp service logs: -n requires a positive integer\n");
        return kExitUsage;
      }
      lines = std::string(v);
    } else if (arg == "--since") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp service logs: --since requires a time specification\n");
        return kExitUsage;
      }
      since = std::string(args[++i]);
    } else {
      WriteAll(err, std::format("llmp service logs: unknown option '{}'\n{}", arg, kServiceUsage));
      return kExitUsage;
    }
  }
  const auto journalctl = FindExecutable("journalctl", {"/usr/bin", "/bin"});
  if (!journalctl) {
    WriteAll(err, "llmp service logs: journalctl not found\n");
    return kExitFailure;
  }
  std::vector<std::string> argv;
  if (user_mode) argv.emplace_back("--user");
  argv.emplace_back("-u");
  argv.emplace_back(kMainUnit);
  if (follow) argv.emplace_back("-f");
  if (lines) {
    argv.emplace_back("-n");
    argv.push_back(*lines);
  }
  if (since) {
    argv.emplace_back("--since");
    argv.push_back(*since);
  }
  if (follow) {
    // Inherit stdout/stderr directly when following so output streams live.
    return RunInteractive(*journalctl, argv, out, err);
  }
  auto res = RunTool(*journalctl, argv);
  if (!res) {
    WriteAll(err, std::format("llmp service logs: {}\n", res.error()));
    return kExitFailure;
  }
  if (!res->out.empty()) WriteAll(out, res->out);
  if (!res->err.empty()) WriteAll(err, res->err);
  return res->exit_code == 0 ? kExitOk : kExitFailure;
}

int HandleUpdate(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool is_auto = false;
  bool check_only = false;
  bool dry_run = false;
  bool as_json = false;
  bool user_mode = false;
  std::optional<std::filesystem::path> config_flag;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteAll(out, kServiceUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--auto") is_auto = true;
    else if (arg == "--check") check_only = true;
    else if (arg == "--dry-run") dry_run = true;
    else if (arg == "--json") as_json = true;
    else if (arg == "--user") user_mode = true;
    else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteAll(err, "llmp service update: --config requires a file\n");
        return kExitUsage;
      }
      config_flag = std::filesystem::path(args[++i]);
    } else {
      WriteAll(err, std::format("llmp service update: unknown option '{}'\n{}", arg, kServiceUsage));
      return kExitUsage;
    }
  }

  auto cfg = LoadConfig(config_flag);
  if (!cfg) {
    WriteAll(err, std::format("llmp service update: {}\n", cfg.error()));
    return kExitFailure;
  }

  const InstallMethod method = DetectInstallMethod();
  UpdateStatusRecord rec;
  rec.checked_at = NowIso8601Utc();
  rec.channel = std::string(config::ToString(cfg->service.update_channel));
  rec.install_method = std::string(ToString(method));
  rec.current_version = std::string(base::GetBuildInfo().version);

  if (method == InstallMethod::kContainer) {
    rec.status = "skipped_container";
    rec.message = "running inside a container; update the container image instead";
    if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitOk);
  }

  if (is_auto && !cfg->service.auto_update) {
    rec.status = "disabled";
    rec.message = "service.auto_update is false";
    if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitOk);
  }

  // Verify idle before proceeding on --auto.
  if (is_auto) {
    const std::string mgmt_url = DefaultManagementUrl(*cfg);
    auto status_res = HttpGet(mgmt_url + "/llmp/v1/node/status", 5);
    if (status_res && status_res->status == 404) {
      status_res = HttpGet(mgmt_url + "/llmp/v1/status", 5);
    }
    auto jobs_res = HttpGet(mgmt_url + "/llmp/v1/jobs", 5);
    if (status_res && status_res->status == 200 && jobs_res && jobs_res->status == 200) {
      const IdleCheckResult idle = EvaluateUpdateIdle(status_res->body, jobs_res->body);
      if (!idle.idle) {
        rec.status = "deferred_busy";
        rec.message = idle.reason;
        if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
        return EmitUpdateOutcome(rec, as_json, out, kExitOk);
      }
    } else {
      // If the management server is reachable with an unexpected response, defer;
      // if it is completely stopped, safe to proceed if service is inactive.
      const auto svc = platform::ProbeSystemdService(kMainUnit, user_mode);
      if (svc.active) {
        rec.status = "deferred_busy";
        rec.message = "service is active but management status/jobs endpoints are unreachable";
        if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
        return EmitUpdateOutcome(rec, as_json, out, kExitOk);
      }
    }
  }

  if (method == InstallMethod::kUnknown) {
    rec.status = "up_to_date";
    rec.message = "no apt package or install.sh marker detected (source/dev build)";
    if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitOk);
  }

  const std::string client_url = DefaultClientUrl(*cfg);

  if (method == InstallMethod::kApt) {
    const auto apt_cache = FindExecutable("apt-cache", {"/usr/bin", "/bin"});
    const auto apt_get = FindExecutable("apt-get", {"/usr/bin", "/bin"});
    if (!apt_cache || !apt_get) {
      rec.status = "error";
      rec.message = "apt-cache or apt-get not found";
      if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
    }
    if (!check_only && !dry_run) {
      const std::array<std::string, 1> upd = {"update"};
      if (auto r = RunTool(*apt_get, upd, std::chrono::seconds(120)); !r || r->exit_code != 0) {
        rec.status = "error";
        rec.message = "apt-get update failed (GPG verification or network error)";
        (void)WriteUpdateStatus(cfg->storage.state, rec);
        return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
      }
    }
    const std::array<std::string, 2> policy_args = {"policy", "llmp"};
    auto pol = RunTool(*apt_cache, policy_args);
    std::string installed;
    std::string candidate;
    if (pol && pol->exit_code == 0) {
      std::istringstream iss(pol->out);
      std::string line;
      while (std::getline(iss, line)) {
        const std::string t = TrimAscii(line);
        if (t.starts_with("Installed:")) installed = TrimAscii(t.substr(10));
        else if (t.starts_with("Candidate:")) candidate = TrimAscii(t.substr(10));
      }
    }
    if (!installed.empty()) rec.current_version = installed;
    if (!candidate.empty()) rec.target_version = candidate;
    if (candidate.empty() || candidate == "(none)" || candidate == installed) {
      rec.status = "up_to_date";
      rec.message = "installed apt package is up to date";
      if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitOk);
    }
    if (check_only || dry_run) {
      rec.status = "update_available";
      rec.message = std::format("apt candidate {} available (installed {})", candidate, installed);
      if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitOk);
    }
    const auto env_exe = FindExecutable("env", {"/usr/bin", "/bin"});
    if (!env_exe) {
      rec.status = "error";
      rec.message = "env not found (required for DEBIAN_FRONTEND=noninteractive apt-get)";
      (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
    }
    // Pre-download package BEFORE stopping the running service.
    const std::array<std::string, 9> dl_args = {
        "DEBIAN_FRONTEND=noninteractive",
        apt_get->string(),
        "install",
        "-y",
        "--download-only",
        "--only-upgrade",
        "-o",
        "Dpkg::Options::=--force-confold",
        "llmp",
    };
    if (auto dl = RunTool(*env_exe, dl_args, std::chrono::seconds(300)); !dl || dl->exit_code != 0) {
      rec.status = "error";
      rec.message = "apt-get download-only pre-fetch failed (service was not stopped)";
      (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
    }
    const std::array<std::string, 2> stop_args = {"stop", std::string(kMainUnit)};
    if (RunSystemctl(user_mode, stop_args, out, err) != kExitOk) {
      rec.status = "error";
      rec.message = "failed to stop llmp.service before apt upgrade";
      (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
    }
    const std::array<std::string, 8> inst_args = {
        "DEBIAN_FRONTEND=noninteractive",
        apt_get->string(),
        "install",
        "-y",
        "--only-upgrade",
        "-o",
        "Dpkg::Options::=--force-confold",
        "llmp",
    };
    auto inst = RunTool(*env_exe, inst_args, std::chrono::seconds(300));
    const std::array<std::string, 2> start_args = {"start", std::string(kMainUnit)};
    const int start_rc = RunSystemctl(user_mode, start_args, out, err);
    if (!inst || inst->exit_code != 0) {
      rec.status = "error";
      rec.message = start_rc == kExitOk
                        ? "apt-get install --only-upgrade llmp failed (service restarted)"
                        : "apt-get install --only-upgrade llmp failed and service restart failed";
      (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
    }
    if (start_rc != kExitOk) {
      rec.status = "error";
      rec.message = "upgraded package via apt, but restarting llmp.service failed";
      (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
    }
    if (!WaitForReadyz(client_url, 60)) {
      rec.status = "error";
      rec.message = "upgraded package did not pass /readyz within 60s";
      (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
    }
    rec.status = "updated";
    rec.message = std::format("upgraded to {} via apt (GPG-verified)", candidate);
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitOk);
  }

  // Tarball install path (.llmp-install-marker).
  const auto marker_path = FindTarballMarker({});
  const auto marker = marker_path ? ParseTarballMarker(*marker_path) : std::nullopt;
  if (!marker) {
    rec.status = "error";
    rec.message = "invalid or unreadable .llmp-install-marker";
    if (!dry_run) (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  if (!marker->channel.empty()) rec.channel = marker->channel;
  if (!marker->version.empty()) rec.current_version = marker->version;
  const std::string installed_ver = NormalizeVersion(rec.current_version);
  const std::string repo = marker->repo.empty() ? std::string("pmeenan/llmp") : marker->repo;
  const bool use_github_releases = marker->base_url.empty();

  std::string target_ver;
  std::string asset;
  std::string sums_url;
  std::string asset_url;
  if (use_github_releases) {
    if (dry_run) {
      rec.status = "up_to_date";
      rec.message = std::format("dry-run: would check latest {} release for {}", rec.channel, repo);
      return EmitUpdateOutcome(rec, as_json, out, kExitOk);
    }
    auto latest_tag = ResolveLatestReleaseTag(repo, rec.channel);
    if (!latest_tag) {
      rec.status = "error";
      rec.message = latest_tag.error();
      (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
    }
    target_ver = NormalizeVersion(*latest_tag);
    rec.target_version = target_ver;
    if (!target_ver.empty() && target_ver == installed_ver) {
      rec.status = "up_to_date";
      rec.message = std::format("installed tarball ({}) is up to date", rec.current_version);
      (void)WriteUpdateStatus(cfg->storage.state, rec);
      return EmitUpdateOutcome(rec, as_json, out, kExitOk);
    }
    asset = marker->asset_name.empty()
                ? std::format("llmp-{}-linux-{}.tar.gz", target_ver, PlatformArch())
                : marker->asset_name;
    const std::string release_url =
        std::format("https://github.com/{}/releases/download/{}", repo, *latest_tag);
    sums_url = release_url + "/SHA256SUMS.txt";
    asset_url = release_url + "/" + asset;
  } else {
    sums_url = std::format("{}/{}/SHA256SUMS.txt", marker->base_url, rec.channel);
    asset = marker->asset_name.empty() ? std::string("llmp-linux.tar.gz") : marker->asset_name;
    asset_url = std::format("{}/{}/{}", marker->base_url, rec.channel, asset);
    target_ver = marker->version;
    if (dry_run) {
      rec.status = "up_to_date";
      rec.message = std::format("dry-run: would check {}", sums_url);
      return EmitUpdateOutcome(rec, as_json, out, kExitOk);
    }
  }

  auto sums = HttpGet(sums_url, 15, {}, /*https_only=*/true);
  if (!sums || sums->status != 200) {
    rec.status = "error";
    rec.message = std::format("could not fetch {}", sums_url);
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  auto expected_sha = LookupSha256Sum(sums->body, asset);
  if (!expected_sha) {
    rec.status = "error";
    rec.message = expected_sha.error();
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  if (!use_github_releases && !target_ver.empty() &&
      NormalizeVersion(target_ver) == installed_ver && marker->version.empty()) {
    rec.status = "up_to_date";
    rec.message = std::format("installed tarball ({}) is up to date", rec.current_version);
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitOk);
  }
  if (check_only) {
    rec.status = "update_available";
    rec.message = std::format("verified SHA256SUMS entry for {}", asset);
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitOk);
  }

  std::string install_dir_err;
  if (!IsValidTarballInstallDir(marker->install_dir, install_dir_err)) {
    rec.status = "error";
    rec.message = install_dir_err;
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }

  const auto tar_exe = FindExecutable("tar", {"/usr/bin", "/bin"});
  if (!tar_exe) {
    rec.status = "error";
    rec.message = "tar not found";
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  const std::filesystem::path stage_root =
      marker->install_dir.parent_path() / std::format(".llmp-update-{}", ::getpid());
  const std::filesystem::path archive_path = stage_root / asset;
  const std::filesystem::path extract_dir = stage_root / "new";
  std::error_code ec;
  std::filesystem::create_directories(extract_dir, ec);
  if (ec) {
    rec.status = "error";
    rec.message = std::format("failed to create staging directory: {}", ec.message());
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  auto dl = HttpDownloadFile(asset_url, archive_path, 300);
  if (!dl || *dl != 200) {
    std::filesystem::remove_all(stage_root, ec);
    rec.status = "error";
    rec.message = std::format("failed to download {}", asset_url);
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  auto actual_sha = Sha256OfFile(archive_path);
  if (!actual_sha || *actual_sha != *expected_sha) {
    std::filesystem::remove_all(stage_root, ec);
    rec.status = "error";
    rec.message = "SHA-256 verification failed for downloaded tarball";
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  const std::array<std::string, 5> tar_args = {
      "-xzf", archive_path.string(), "--strip-components=1", "-C", extract_dir.string(),
  };
  if (auto tr = RunTool(*tar_exe, tar_args, std::chrono::seconds(120)); !tr || tr->exit_code != 0) {
    std::filesystem::remove_all(stage_root, ec);
    rec.status = "error";
    rec.message = "tar extraction failed";
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }

  std::string new_marker = std::format(
      "llmpalooza\nversion={}\nchannel={}\nrepo={}\ninstall_dir={}\n",
      target_ver.empty() ? rec.current_version : target_ver, rec.channel, repo,
      marker->install_dir.string());
  if (!marker->base_url.empty()) {
    new_marker += std::format("base_url={}\n", marker->base_url);
  }
  if (!marker->asset_name.empty()) {
    new_marker += std::format("asset_name={}\n", marker->asset_name);
  }
  if (auto mw = WriteFileAtomic(extract_dir / ".llmp-install-marker", new_marker, 0644); !mw) {
    std::filesystem::remove_all(stage_root, ec);
    rec.status = "error";
    rec.message = std::format("failed to write .llmp-install-marker into staged install: {}",
                              mw.error());
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }

  const std::filesystem::path backup_dir = marker->install_dir.string() + ".prev";
  const std::array<std::string, 2> stop_args = {"stop", std::string(kMainUnit)};
  const std::array<std::string, 2> start_args = {"start", std::string(kMainUnit)};
  if (RunSystemctl(user_mode, stop_args, out, err) != kExitOk) {
    std::filesystem::remove_all(stage_root, ec);
    rec.status = "error";
    rec.message = "failed to stop llmp.service before tarball swap";
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }

  std::filesystem::remove_all(backup_dir, ec);
  ec.clear();
  std::filesystem::rename(marker->install_dir, backup_dir, ec);
  if (ec) {
    const std::string rename_err = ec.message();
    const int restart_rc = RunSystemctl(user_mode, start_args, out, err);
    std::filesystem::remove_all(stage_root, ec);
    rec.status = "error";
    rec.message = std::format(
        "failed to move current install aside ({}); service restart {}",
        rename_err, restart_rc == kExitOk ? "succeeded" : "failed");
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  ec.clear();
  std::filesystem::rename(extract_dir, marker->install_dir, ec);
  if (ec) {
    const std::string swap_err = ec.message();
    std::error_code restore_ec;
    std::filesystem::rename(backup_dir, marker->install_dir, restore_ec);
    const int restart_rc =
        !restore_ec ? RunSystemctl(user_mode, start_args, out, err) : kExitFailure;
    std::filesystem::remove_all(stage_root, ec);
    rec.status = "error";
    if (!restore_ec && restart_rc == kExitOk) {
      rec.message = std::format(
          "failed to swap new install into place ({}); restored previous install and restarted",
          swap_err);
    } else if (!restore_ec) {
      rec.message = std::format(
          "failed to swap new install into place ({}); restored previous install but restart failed",
          swap_err);
    } else {
      rec.message = std::format(
          "failed to swap new install into place ({}); rollback rename failed ({})",
          swap_err, restore_ec.message());
    }
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }

  const int start_rc = RunSystemctl(user_mode, start_args, out, err);
  if (start_rc != kExitOk || !WaitForReadyz(client_url, 60)) {
    const std::string fail_reason =
        start_rc != kExitOk ? "new tarball failed to start" : "new tarball failed /readyz check";
    (void)RunSystemctl(user_mode, stop_args, out, err);
    std::error_code rm_ec;
    std::filesystem::remove_all(marker->install_dir, rm_ec);
    std::error_code restore_ec;
    if (!rm_ec) {
      std::filesystem::rename(backup_dir, marker->install_dir, restore_ec);
    }
    const int restart_restore_rc =
        (!rm_ec && !restore_ec) ? RunSystemctl(user_mode, start_args, out, err) : kExitFailure;
    std::filesystem::remove_all(stage_root, ec);
    if (!rm_ec && !restore_ec && restart_restore_rc == kExitOk) {
      rec.status = "rolled_back";
      rec.message = std::format("{}; rolled back to previous version", fail_reason);
    } else {
      rec.status = "error";
      rec.message = std::format(
          "{}; rollback incomplete (remove_ok={}, restore_ok={}, restart_ok={})",
          fail_reason, !rm_ec, !restore_ec, restart_restore_rc == kExitOk);
    }
    (void)WriteUpdateStatus(cfg->storage.state, rec);
    return EmitUpdateOutcome(rec, as_json, out, kExitFailure);
  }
  std::filesystem::remove_all(backup_dir, ec);
  std::filesystem::remove_all(stage_root, ec);
  rec.status = "updated";
  rec.message = std::format("updated from {} (SHA256SUMS-verified)", asset);
  (void)WriteUpdateStatus(cfg->storage.state, rec);
  return EmitUpdateOutcome(rec, as_json, out, kExitOk);
}

}  // namespace

std::string_view ToString(InstallMethod method) {
  switch (method) {
    case InstallMethod::kApt:
      return "apt";
    case InstallMethod::kTarball:
      return "tarball";
    case InstallMethod::kContainer:
      return "container";
    case InstallMethod::kUnknown:
      return "unknown";
  }
  return "unknown";
}

InstallMethod DetectInstallMethod(const std::filesystem::path& marker_root) {
  if (marker_root.empty() && platform::IsRunningInContainer()) {
    return InstallMethod::kContainer;
  }
  if (FindTarballMarker(marker_root).has_value()) {
    return InstallMethod::kTarball;
  }
  if (marker_root.empty()) {
    if (const auto dpkg = FindExecutable("dpkg-query", {"/usr/bin", "/bin"})) {
      const std::array<std::string, 3> args = {"-W", "-f=${Status}", "llmp"};
      auto res = RunTool(*dpkg, args, std::chrono::seconds(5));
      if (res && res->exit_code == 0 && res->out.find("install ok installed") != std::string::npos) {
        return InstallMethod::kApt;
      }
    }
  }
  return InstallMethod::kUnknown;
}

IdleCheckResult EvaluateUpdateIdle(std::string_view status_json, std::string_view jobs_json) {
  auto status_doc = base::json::Parse(status_json);
  if (!status_doc || !status_doc->root().is_object()) {
    return {.idle = false, .reason = "unreadable: invalid or missing node status response"};
  }
  const base::json::Value status_root = status_doc->root();
  const auto models = status_root.find("models");
  if (!models || !models->is_array()) {
    return {.idle = false, .reason = "unreadable: node status missing models array"};
  }
  if (auto node = status_root.find("node"); node && node->is_object()) {
    if (auto occ = node->find("occupancy"); occ && occ->is_object()) {
      if (const auto n = FindPositiveCounter(*occ, "loading_bytes")) {
        return {.idle = false, .reason = std::format("busy: node loading_bytes={}", *n)};
      }
      if (const auto n = FindPositiveCounter(*occ, "evicting_bytes")) {
        return {.idle = false, .reason = std::format("busy: node evicting_bytes={}", *n)};
      }
    }
  }
  for (std::size_t i = 0; i < models->size(); ++i) {
    const base::json::Value m = models->at(i);
    if (!m.is_object()) {
      return {.idle = false, .reason = "unreadable: invalid model entry in node status"};
    }
    std::string_view name = "<unknown>";
    if (auto mv = m.find("model"); mv && mv->is_string()) name = mv->string();
    if (const auto n = FindPositiveCounter(m, "busy")) {
      return {.idle = false, .reason = std::format("busy: model '{}' has busy={}", name, *n)};
    }
    if (const auto n = FindPositiveCounter(m, "held")) {
      return {.idle = false, .reason = std::format("busy: model '{}' has held={}", name, *n)};
    }
    if (auto running = m.find("running"); running && running->is_bool() && running->boolean()) {
      return {.idle = false, .reason = std::format("busy: model '{}' is running", name)};
    }
  }
  if (auto busy = CheckActiveCounters(status_root)) {
    return {.idle = false, .reason = std::format("busy: active workload detected ({})", *busy)};
  }
  auto jobs_doc = base::json::Parse(jobs_json);
  if (!jobs_doc) {
    return {.idle = false, .reason = "unreadable: invalid or missing jobs response"};
  }
  const base::json::Value root = jobs_doc->root();
  std::optional<base::json::Value> list;
  if (root.is_array()) {
    list = root;
  } else if (root.is_object()) {
    if (auto j = root.find("jobs"); j.has_value() && j->is_array()) list = *j;
  }
  if (!list) {
    return {.idle = false, .reason = "unreadable: jobs response does not contain a jobs array"};
  }
  for (std::size_t i = 0; i < list->size(); ++i) {
    const base::json::Value job = list->at(i);
    if (!job.is_object()) {
      return {.idle = false, .reason = "unreadable: invalid job entry"};
    }
    std::string_view state;
    if (auto s = job.find("state"); s.has_value() && s->is_string()) state = s->string();
    else if (auto s2 = job.find("status"); s2.has_value() && s2->is_string()) state = s2->string();
    if (state.empty()) {
      return {.idle = false, .reason = "unreadable: job entry missing state"};
    }
    if (!IsTerminalJobState(state)) {
      return {.idle = false, .reason = std::format("busy: active job in state '{}'", state)};
    }
  }
  return {.idle = true, .reason = {}};
}

std::string RenderServiceUnit(bool user_mode, const std::filesystem::path& runtime_binary,
                              const std::optional<std::filesystem::path>& config_file) {
  std::string exec = SystemdQuoteArg(runtime_binary.string());
  if (config_file && !config_file->empty()) {
    exec += " --config " + SystemdQuoteArg(config_file->string());
  }
  if (user_mode) {
    return std::format(
        "[Unit]\n"
        "Description=llmpalooza node runtime (user)\n"
        "Documentation=https://github.com/pmeenan/llmp\n"
        "After=network.target\n"
        "\n"
        "[Service]\n"
        "Type=notify\n"
        "NotifyAccess=main\n"
        "ExecStart={}\n"
        "ExecReload=/bin/kill -HUP $MAINPID\n"
        "Restart=on-failure\n"
        "RestartSec=5s\n"
        "RestartPreventExitStatus=78\n"
        "TimeoutStartSec=5min\n"
        "TimeoutStopSec=90s\n"
        "LimitCORE=0\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n",
        exec);
  }
  return std::format(
      "[Unit]\n"
      "Description=llmpalooza node runtime\n"
      "Documentation=https://github.com/pmeenan/llmp\n"
      "After=local-fs.target network.target nvidia-persistenced.service tailscaled.service\n"
      "StartLimitIntervalSec=0\n"
      "\n"
      "[Service]\n"
      "Type=notify\n"
      "NotifyAccess=main\n"
      "ExecStart={}\n"
      "ExecReload=/bin/kill -HUP $MAINPID\n"
      "User=llmp\n"
      "Group=llmp\n"
      "Restart=on-failure\n"
      "RestartSec=5s\n"
      "RestartSteps=4\n"
      "RestartMaxDelaySec=30s\n"
      "RestartPreventExitStatus=78\n"
      "TimeoutStartSec=5min\n"
      "KillMode=control-group\n"
      "TimeoutStopSec=90s\n"
      "ConfigurationDirectory=llmp\n"
      "StateDirectory=llmp\n"
      "StateDirectoryMode=0755\n"
      "RuntimeDirectory=llmp\n"
      "UMask=0077\n"
      "Delegate=memory pids cpu io\n"
      "DelegateSubgroup=runtime\n"
      "LimitCORE=0\n"
      "LimitMEMLOCK=infinity\n"
      "\n"
      "[Install]\n"
      "WantedBy=multi-user.target\n",
      exec);
}

std::filesystem::path UpdateStatusPath(const std::filesystem::path& state_dir) {
  return state_dir / "update-status.json";
}

std::string UpdateStatusToJson(const UpdateStatusRecord& r) {
  std::string j = "{\"checked_at\":";
  base::json::AppendQuoted(r.checked_at, j);
  j += ",\"status\":";
  base::json::AppendQuoted(r.status, j);
  j += ",\"channel\":";
  base::json::AppendQuoted(r.channel, j);
  j += ",\"install_method\":";
  base::json::AppendQuoted(r.install_method, j);
  j += ",\"current_version\":";
  base::json::AppendQuoted(r.current_version, j);
  j += ",\"target_version\":";
  base::json::AppendQuoted(r.target_version, j);
  j += ",\"message\":";
  base::json::AppendQuoted(r.message, j);
  j.push_back('}');
  return j;
}

std::expected<void, std::string> WriteUpdateStatus(const std::filesystem::path& state_dir,
                                                   const UpdateStatusRecord& record) {
  return WriteFileAtomic(UpdateStatusPath(state_dir), UpdateStatusToJson(record) + "\n", 0644);
}

std::optional<UpdateStatusRecord> ReadUpdateStatus(const std::filesystem::path& state_dir) {
  const auto text = platform::ReadSmallFile(UpdateStatusPath(state_dir), 65536);
  if (!text) return std::nullopt;
  const auto doc = base::json::Parse(*text);
  if (!doc || !doc->root().is_object()) return std::nullopt;
  const auto root = doc->root();
  UpdateStatusRecord rec;
  auto grab = [&](std::string_view key, std::string& dst) {
    if (auto v = root.find(key); v.has_value() && v->is_string()) dst = std::string(v->string());
  };
  grab("checked_at", rec.checked_at);
  grab("status", rec.status);
  grab("channel", rec.channel);
  grab("install_method", rec.install_method);
  grab("current_version", rec.current_version);
  grab("target_version", rec.target_version);
  grab("message", rec.message);
  return rec;
}

std::expected<std::string, std::string> LookupSha256Sum(std::string_view sums_text,
                                                        std::string_view filename) {
  std::istringstream iss{std::string(sums_text)};
  std::string line;
  while (std::getline(iss, line)) {
    const std::string t = TrimAscii(line);
    if (t.size() < 66) continue;
    const std::string_view hash = std::string_view(t).substr(0, 64);
    const bool valid_hex = std::ranges::all_of(hash, [](char c) {
      return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    });
    if (!valid_hex) continue;
    std::string_view rest = std::string_view(t).substr(64);
    while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t' || rest.front() == '*')) {
      rest.remove_prefix(1);
    }
    if (rest == filename) {
      return LowerAscii(hash);
    }
  }
  return std::unexpected(std::format("SHA256SUMS.txt has no entry for '{}'", filename));
}

int Service(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  if (args.empty()) {
    WriteAll(err, kServiceUsage);
    return kExitUsage;
  }
  const std::string_view action = args[0];
  if (action == "--help" || action == "-h") {
    return WriteAll(out, kServiceUsage) ? kExitOk : kExitFailure;
  }
  const auto rest = args.subspan(1);
  if (action == "install") return HandleInstall(rest, out, err);
  if (action == "status") return HandleStatus(rest, out, err);
  if (action == "logs") return HandleLogs(rest, out, err);
  if (action == "update") return HandleUpdate(rest, out, err);
  if (action == "start" || action == "stop" || action == "restart" || action == "reload" ||
      action == "enable" || action == "disable") {
    bool user_mode = false;
    for (std::string_view arg : rest) {
      if (arg == "--help" || arg == "-h") {
        return WriteAll(out, kServiceUsage) ? kExitOk : kExitFailure;
      }
      if (arg == "--user") {
        user_mode = true;
      } else {
        WriteAll(err, std::format("llmp service {}: unknown option '{}'\n{}", action, arg, kServiceUsage));
        return kExitUsage;
      }
    }
    const std::array<std::string, 2> sc_args = {std::string(action), std::string(kMainUnit)};
    return RunSystemctl(user_mode, sc_args, out, err);
  }
  WriteAll(err, std::format("llmp service: unknown action '{}'\n{}", action, kServiceUsage));
  return kExitUsage;
}

}  // namespace llmp::cli
