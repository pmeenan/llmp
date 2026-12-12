// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "install/hf_client.h"

#include <curl/curl.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <set>
#include <string>
#include <string_view>

#include "base/json.h"
#include "base/sha256.h"
#include "install/token.h"

namespace llmp::install {
namespace {

constexpr std::size_t kMaxApiResponseBytes = std::size_t{32} << 20U;

struct CurlGlobalInit {
  CurlGlobalInit() { (void)curl_global_init(CURL_GLOBAL_DEFAULT); }
};

void EnsureCurlInit() {
  static const CurlGlobalInit kInit;
  (void)kInit;
}

struct CurlDeleter {
  void operator()(CURL* h) const {
    if (h != nullptr) curl_easy_cleanup(h);
  }
};
using CurlHandle = std::unique_ptr<CURL, CurlDeleter>;

struct SlistDeleter {
  void operator()(curl_slist* l) const {
    if (l != nullptr) curl_slist_free_all(l);
  }
};
using CurlSlist = std::unique_ptr<curl_slist, SlistDeleter>;

struct EvpMdCtxDeleter {
  void operator()(EVP_MD_CTX* ctx) const {
    if (ctx != nullptr) EVP_MD_CTX_free(ctx);
  }
};
using EvpMdCtx = std::unique_ptr<EVP_MD_CTX, EvpMdCtxDeleter>;

std::string HexLower(std::span<const unsigned char> bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (unsigned char b : bytes) {
    out.push_back(kHex[(b >> 4U) & 0xFU]);
    out.push_back(kHex[b & 0xFU]);
  }
  return out;
}

bool IsHexLower40(std::string_view s) {
  if (s.size() != 40) return false;
  return std::ranges::all_of(s, [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

bool IsHexLower64(std::string_view s) {
  if (s.size() != 64) return false;
  return std::ranges::all_of(s, [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

bool IsValidRepoPart(std::string_view part) {
  if (part.empty() || part.size() > 96) return false;
  const auto is_alnum = [](char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
  };
  if (!is_alnum(part.front())) return false;
  for (char c : part) {
    if (!is_alnum(c) && c != '.' && c != '_' && c != '-') {
      return false;
    }
  }
  return true;
}

std::string LowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string UrlEncodeSegment(CURL* curl, std::string_view segment) {
  char* escaped = curl_easy_escape(curl, segment.data(), static_cast<int>(segment.size()));
  if (escaped == nullptr) {
    return std::string(segment);
  }
  std::string result(escaped);
  curl_free(escaped);
  return result;
}

std::string UrlEncodePath(CURL* curl, std::string_view path) {
  std::string out;
  std::size_t pos = 0;
  while (pos < path.size()) {
    const std::size_t slash = path.find('/', pos);
    const std::string_view seg =
        slash == std::string_view::npos ? path.substr(pos) : path.substr(pos, slash - pos);
    if (!out.empty()) out.push_back('/');
    out.append(UrlEncodeSegment(curl, seg));
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return out;
}

std::string TrimTrailingSlash(std::string_view url) {
  while (url.size() > 1 && url.back() == '/') {
    url.remove_suffix(1);
  }
  return std::string(url);
}

struct MemorySink {
  std::string data;
  bool overflow = false;
};

std::size_t WriteMemoryCallback(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  const std::size_t total = size * nmemb;
  auto* sink = static_cast<MemorySink*>(userdata);
  if (sink->data.size() + total > kMaxApiResponseBytes) {
    sink->overflow = true;
    return 0;
  }
  sink->data.append(ptr, total);
  return total;
}

struct DownloadSink {
  int fd = -1;
  std::uint64_t written = 0;
  std::uint64_t expected_size = 0;
  std::uint64_t resume_offset = 0;
  int http_status = 0;
  bool need_git_oid = false;
  bool server_ignored_range = false;
  bool content_range_ok = false;
  bool range_mismatch = false;
  int fs_errno = 0;
  base::Sha256 sha256;
  EvpMdCtx sha1_ctx;
  const std::function<void(std::uint64_t, std::uint64_t)>* progress = nullptr;

  bool ResetHashers() {
    sha256 = base::Sha256{};
    if (need_git_oid) {
      sha1_ctx.reset(EVP_MD_CTX_new());
      if (!sha1_ctx || EVP_DigestInit_ex(sha1_ctx.get(), EVP_sha1(), nullptr) != 1) {
        return false;
      }
      const std::string header = std::format("blob {}", expected_size);
      if (EVP_DigestUpdate(sha1_ctx.get(), header.data(), header.size()) != 1 ||
          EVP_DigestUpdate(sha1_ctx.get(), "\0", 1) != 1) {
        return false;
      }
    }
    return true;
  }
};

std::size_t WriteDownloadCallback(char* ptr, std::size_t size, std::size_t nmemb, void* userdata) {
  const std::size_t total = size * nmemb;
  auto* sink = static_cast<DownloadSink*>(userdata);

  // Never write non-200/206 response bodies (e.g. 3xx/4xx/5xx error pages) into the partial file.
  if (sink->http_status != 200 && sink->http_status != 206) {
    return total;
  }

  if (sink->http_status == 206 && sink->resume_offset > 0 && !sink->content_range_ok) {
    sink->range_mismatch = true;
    return 0;
  }

  if (sink->server_ignored_range) {
    // Server returned 200 OK to a Range request: truncate and restart from 0.
    if (::ftruncate(sink->fd, 0) != 0 || ::lseek(sink->fd, 0, SEEK_SET) != 0) {
      sink->fs_errno = errno;
      return 0;
    }
    sink->written = 0;
    sink->resume_offset = 0;
    sink->server_ignored_range = false;
    if (!sink->ResetHashers()) {
      sink->fs_errno = EIO;
      return 0;
    }
  }

  std::size_t off = 0;
  while (off < total) {
    const ssize_t n = ::write(sink->fd, ptr + off, total - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      sink->fs_errno = errno;
      return 0;
    }
    off += static_cast<std::size_t>(n);
  }
  sink->sha256.Update(std::string_view(ptr, total));
  if (sink->need_git_oid && sink->sha1_ctx) {
    if (EVP_DigestUpdate(sink->sha1_ctx.get(), ptr, total) != 1) {
      sink->fs_errno = EIO;
      return 0;
    }
  }
  sink->written += total;
  if (sink->progress != nullptr && *sink->progress) {
    (*sink->progress)(sink->written, sink->expected_size);
  }
  return total;
}

std::size_t HeaderDownloadCallback(char* buffer, std::size_t size, std::size_t nitems,
                                   void* userdata) {
  const std::size_t total = size * nitems;
  auto* sink = static_cast<DownloadSink*>(userdata);
  const std::string_view line(buffer, total);
  if (line.starts_with("HTTP/")) {
    // Reset per-response header state (handles 3xx redirect chains cleanly).
    sink->http_status = 0;
    sink->server_ignored_range = false;
    sink->content_range_ok = false;
    const std::size_t sp = line.find(' ');
    if (sp != std::string_view::npos && sp + 4 <= line.size()) {
      const std::string_view code = line.substr(sp + 1, 3);
      if (code[0] >= '0' && code[0] <= '9' && code[1] >= '0' && code[1] <= '9' &&
          code[2] >= '0' && code[2] <= '9') {
        sink->http_status = (code[0] - '0') * 100 + (code[1] - '0') * 10 + (code[2] - '0');
        if (sink->http_status == 200 && sink->resume_offset > 0) {
          sink->server_ignored_range = true;
        }
      }
    }
    return total;
  }
  if (sink->http_status == 206 && sink->resume_offset > 0) {
    const std::size_t colon = line.find(':');
    if (colon != std::string_view::npos && LowerAscii(line.substr(0, colon)) == "content-range") {
      std::string_view val = line.substr(colon + 1);
      while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
      if (val.starts_with("bytes ")) {
        val.remove_prefix(6);
        const std::size_t dash = val.find('-');
        if (dash != std::string_view::npos && dash > 0) {
          std::uint64_t start = 0;
          bool valid = true;
          for (std::size_t i = 0; i < dash; ++i) {
            if (val[i] < '0' || val[i] > '9') {
              valid = false;
              break;
            }
            if (start > (UINT64_MAX - 9) / 10) {
              valid = false;
              break;
            }
            start = start * 10 + static_cast<std::uint64_t>(val[i] - '0');
          }
          if (valid && start == sink->resume_offset) {
            sink->content_range_ok = true;
          }
        }
      }
    }
  }
  return total;
}

std::expected<void, std::string> HashExistingPrefix(int fd, std::uint64_t bytes,
                                                    DownloadSink& sink) {
  if (::lseek(fd, 0, SEEK_SET) != 0) {
    return std::unexpected(std::format("lseek failed on partial file: {}", std::strerror(errno)));
  }
  std::array<char, 65536> buf{};
  std::uint64_t remaining = bytes;
  while (remaining > 0) {
    const std::size_t chunk =
        static_cast<std::size_t>(std::min<std::uint64_t>(remaining, buf.size()));
    const ssize_t n = ::read(fd, buf.data(), chunk);
    if (n < 0) {
      if (errno == EINTR) continue;
      return std::unexpected(std::format("read failed on partial file: {}", std::strerror(errno)));
    }
    if (n == 0) {
      return std::unexpected("partial file truncated unexpectedly while hashing prefix");
    }
    const auto got = static_cast<std::size_t>(n);
    sink.sha256.Update(std::string_view(buf.data(), got));
    if (sink.need_git_oid && sink.sha1_ctx) {
      if (EVP_DigestUpdate(sink.sha1_ctx.get(), buf.data(), got) != 1) {
        return std::unexpected("SHA-1 update failed while hashing partial prefix");
      }
    }
    remaining -= got;
  }
  return {};
}

}  // namespace

bool IsValidRepoId(std::string_view repo) {
  const std::size_t slash = repo.find('/');
  if (slash == std::string_view::npos) return false;
  if (repo.find('/', slash + 1) != std::string_view::npos) return false;
  return IsValidRepoPart(repo.substr(0, slash)) && IsValidRepoPart(repo.substr(slash + 1));
}

bool IsValidArchiveRelativePath(std::string_view path) {
  if (path.empty() || path.front() == '/' || path.back() == '/') return false;
  if (path == "llmp-archive.json") return false;
  if (path.find(".llmp-partial.") != std::string_view::npos ||
      path.find(".llmp-tmp.") != std::string_view::npos) {
    return false;
  }
  static constexpr std::string_view kForbidden = "\\:*?\"<>|";
  for (char c : path) {
    if (static_cast<unsigned char>(c) < 0x20 || static_cast<unsigned char>(c) == 0x7F) {
      return false;
    }
    if (kForbidden.find(c) != std::string_view::npos) {
      return false;
    }
  }
  std::size_t pos = 0;
  while (pos < path.size()) {
    const std::size_t slash = path.find('/', pos);
    const std::string_view comp =
        slash == std::string_view::npos ? path.substr(pos) : path.substr(pos, slash - pos);
    if (comp.empty() || comp == "." || comp == ".." || comp.size() > 255) {
      return false;
    }
    if (comp.back() == '.' || comp.back() == ' ') {
      return false;
    }
    if (slash == std::string_view::npos) break;
    pos = slash + 1;
  }
  return true;
}

std::expected<ParsedRepoSpec, std::string> ParseRepoSpec(std::string_view spec) {
  if (spec.empty()) {
    return std::unexpected("repository spec must not be empty");
  }
  const std::size_t at = spec.find('@');
  const std::string_view repo = at == std::string_view::npos ? spec : spec.substr(0, at);
  const std::string_view rev =
      at == std::string_view::npos ? std::string_view("main") : spec.substr(at + 1);
  if (!IsValidRepoId(repo)) {
    return std::unexpected(std::format("invalid Hugging Face repository ID '{}'", repo));
  }
  if (rev.empty() || rev.size() > 128) {
    return std::unexpected(std::format("invalid revision '{}' for '{}'", rev, repo));
  }
  for (char c : rev) {
    if (static_cast<unsigned char>(c) <= 0x20 || static_cast<unsigned char>(c) >= 0x7F) {
      return std::unexpected(std::format("invalid character in revision for '{}'", repo));
    }
  }
  return ParsedRepoSpec{.repo = std::string(repo), .revision = std::string(rev)};
}

HfClient::HfClient(HfClientOptions options) : options_(std::move(options)) {
  EnsureCurlInit();
  options_.endpoint = TrimTrailingSlash(options_.endpoint);
}

HfClient::~HfClient() = default;

std::expected<HfRevisionInfo, std::string> HfClient::FetchRevision(std::string_view repo,
                                                                   std::string_view rev) const {
  if (!IsValidRepoId(repo)) {
    return std::unexpected(std::format("invalid repository ID '{}'", repo));
  }
  CurlHandle curl(curl_easy_init());
  if (!curl) {
    return std::unexpected("curl_easy_init failed");
  }

  const std::string url = std::format("{}/api/models/{}/revision/{}?blobs=true", options_.endpoint,
                                      UrlEncodePath(curl.get(), repo),
                                      UrlEncodeSegment(curl.get(), rev));
  MemorySink sink;
  std::array<char, CURL_ERROR_SIZE> errbuf{};
  CurlSlist headers;
  headers.reset(curl_slist_append(headers.release(), "Accept: application/json"));
  if (options_.token && !options_.token->empty()) {
    const std::string auth = "Authorization: Bearer " + *options_.token;
    headers.reset(curl_slist_append(headers.release(), auth.c_str()));
  }

  const char* allowed_protos = options_.endpoint.starts_with("https://") ? "https" : "http,https";
  curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, allowed_protos);
  curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, allowed_protos);
  curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
  curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 10L);
  // Never leak Authorization header across hosts on redirect (D-114).
  curl_easy_setopt(curl.get(), CURLOPT_UNRESTRICTED_AUTH, 0L);
  curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "llmp-install/1");
  curl_easy_setopt(curl.get(), CURLOPT_ACCEPT_ENCODING, "");
  curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, options_.connect_timeout_seconds);
  curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_LIMIT, options_.low_speed_limit);
  curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_TIME, options_.low_speed_time);
  curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, WriteMemoryCallback);
  curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &sink);
  curl_easy_setopt(curl.get(), CURLOPT_ERRORBUFFER, errbuf.data());

  const CURLcode rc = curl_easy_perform(curl.get());
  if (rc != CURLE_OK) {
    const std::string msg = errbuf[0] != '\0' ? std::string(errbuf.data())
                                              : std::string(curl_easy_strerror(rc));
    const std::string safe =
        options_.token ? RedactToken(msg, *options_.token) : msg;
    return std::unexpected(std::format("HF revision request failed: {}", safe));
  }
  if (sink.overflow) {
    return std::unexpected("HF revision metadata response exceeded 32 MiB limit");
  }

  long http_code = 0;
  curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
  if (http_code == 401 || http_code == 403) {
    return std::unexpected(std::format(
        "HF Hub refused access to '{}' (HTTP {}); configure HF_TOKEN or [hub] token_file", repo,
        http_code));
  }
  if (http_code == 404) {
    return std::unexpected(
        std::format("HF Hub repository or revision '{}@{}' not found (HTTP 404)", repo, rev));
  }
  if (http_code < 200 || http_code >= 300) {
    return std::unexpected(
        std::format("HF Hub returned HTTP {} for '{}@{}'", http_code, repo, rev));
  }

  auto parsed = base::json::Parse(sink.data);
  if (!parsed || !parsed->root().is_object()) {
    return std::unexpected("HF Hub returned invalid JSON for revision metadata");
  }
  const base::json::Value& root = parsed->root();

  HfRevisionInfo info;
  info.requested = std::string(rev);
  if (const auto id = root.find("id"); id && id->is_string() && IsValidRepoId(id->string())) {
    info.repo = std::string(id->string());
  } else {
    info.repo = std::string(repo);
  }
  const auto sha = root.find("sha");
  if (!sha || !sha->is_string() || !IsHexLower40(sha->string())) {
    return std::unexpected("HF Hub revision metadata missing valid 40-hex 'sha' commit");
  }
  info.commit = std::string(sha->string());

  if (const auto lm = root.find("lastModified"); lm && lm->is_string()) {
    info.last_modified = std::string(lm->string());
  }
  if (const auto gated = root.find("gated")) {
    if (gated->is_bool()) {
      info.gated = gated->boolean() ? "auto" : "false";
    } else if (gated->is_string()) {
      info.gated = std::string(gated->string());
    }
  } else {
    info.gated = "false";
  }
  if (const auto priv = root.find("private"); priv && priv->is_bool()) {
    info.is_private = priv->boolean();
  }
  if (const auto pt = root.find("pipeline_tag"); pt && pt->is_string()) {
    info.pipeline_tag = std::string(pt->string());
  }
  if (const auto ln = root.find("library_name"); ln && ln->is_string()) {
    info.library_name = std::string(ln->string());
  }
  if (const auto cd = root.find("cardData"); cd && cd->is_object()) {
    if (const auto lic = cd->find("license"); lic && lic->is_string()) {
      info.license = std::string(lic->string());
    }
  }
  if (const auto tags = root.find("tags"); tags && tags->is_array()) {
    for (std::size_t i = 0; i < tags->size(); ++i) {
      const auto t = tags->at(i);
      if (t.is_string()) {
        info.tags.emplace_back(t.string());
      }
    }
  }

  const auto siblings = root.find("siblings");
  if (!siblings || !siblings->is_array()) {
    return std::unexpected("HF Hub revision metadata missing 'siblings' array");
  }

  std::set<std::string> seen_lower;
  for (std::size_t i = 0; i < siblings->size(); ++i) {
    const auto sib = siblings->at(i);
    if (!sib.is_object()) continue;
    const auto rfilename = sib.find("rfilename");
    if (!rfilename || !rfilename->is_string()) continue;
    const std::string_view rel = rfilename->string();
    if (!IsValidArchiveRelativePath(rel)) {
      return std::unexpected(
          std::format("HF Hub revision '{}' contains unsafe file path '{}'", info.repo, rel));
    }
    const std::string lower = LowerAscii(rel);
    if (!seen_lower.insert(lower).second) {
      return std::unexpected(std::format(
          "HF Hub revision '{}' has case-insensitive path collision on '{}'", info.repo, rel));
    }

    HfFileEntry entry;
    entry.path = std::string(rel);
    if (const auto sz = sib.find("size"); sz) {
      if (const auto v = sz->uint64()) entry.size = *v;
    }
    if (const auto oid = sib.find("blobId"); oid && oid->is_string()) {
      entry.git_oid = std::string(oid->string());
    }
    if (const auto lfs = sib.find("lfs"); lfs && lfs->is_object()) {
      entry.lfs = true;
      if (const auto lfs_sha = lfs->find("sha256"); lfs_sha && lfs_sha->is_string()) {
        if (!IsHexLower64(lfs_sha->string())) {
          return std::unexpected(
              std::format("HF Hub file '{}' has invalid LFS sha256", entry.path));
        }
        entry.sha256 = std::string(lfs_sha->string());
      }
      if (const auto lfs_sz = lfs->find("size"); lfs_sz) {
        if (const auto v = lfs_sz->uint64()) entry.size = *v;
      }
    }
    info.files.push_back(std::move(entry));
  }

  std::ranges::sort(info.files, [](const HfFileEntry& a, const HfFileEntry& b) {
    return a.path < b.path;
  });
  return info;
}

std::expected<std::string, std::string> HfClient::DownloadFile(
    const HfRevisionInfo& rev, const HfFileEntry& file, const std::filesystem::path& partial_path,
    const std::filesystem::path& final_path,
    const std::function<void(std::uint64_t done, std::uint64_t total)>& progress) const {
  if (!IsValidArchiveRelativePath(file.path)) {
    return std::unexpected(std::format("refused unsafe file path '{}'", file.path));
  }
  const bool has_sha256 = file.sha256.has_value() && IsHexLower64(*file.sha256);
  const bool has_git_oid = IsHexLower40(file.git_oid);
  if (file.lfs && !has_sha256) {
    return std::unexpected(
        std::format("refused LFS file '{}': Hub did not supply a valid SHA-256", file.path));
  }
  if (!has_sha256 && !has_git_oid) {
    return std::unexpected(
        std::format("refused '{}': Hub supplied neither SHA-256 nor Git blob OID", file.path));
  }

  std::error_code ec;
  std::filesystem::create_directories(partial_path.parent_path(), ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot create directory '{}': {}", partial_path.parent_path().string(),
                    ec.message()));
  }

  CurlHandle curl(curl_easy_init());
  if (!curl) {
    return std::unexpected("curl_easy_init failed");
  }

  const std::string url = std::format("{}/{}/resolve/{}/{}", options_.endpoint,
                                      UrlEncodePath(curl.get(), rev.repo),
                                      UrlEncodeSegment(curl.get(), rev.commit),
                                      UrlEncodePath(curl.get(), file.path));

  std::uint32_t failures = 0;
  while (true) {
    int fd = ::open(partial_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0644);
    if (fd < 0) {
      return std::unexpected(
          std::format("cannot open partial file '{}': {}", partial_path.string(),
                      std::strerror(errno)));
    }
    struct FdGuard {
      int fd;
      ~FdGuard() {
        if (fd >= 0) ::close(fd);
      }
    } fd_guard{fd};

    const off_t existing_off = ::lseek(fd, 0, SEEK_END);
    if (existing_off < 0) {
      return std::unexpected(
          std::format("lseek failed on '{}': {}", partial_path.string(), std::strerror(errno)));
    }
    std::uint64_t existing = static_cast<std::uint64_t>(existing_off);
    if (existing > file.size) {
      // Corrupt oversized partial: restart from 0.
      if (::ftruncate(fd, 0) != 0 || ::lseek(fd, 0, SEEK_SET) != 0) {
        return std::unexpected(std::format("cannot truncate oversized partial '{}': {}",
                                           partial_path.string(), std::strerror(errno)));
      }
      existing = 0;
    }

    DownloadSink sink;
    sink.fd = fd;
    sink.written = existing;
    sink.expected_size = file.size;
    sink.resume_offset = existing;
    sink.need_git_oid = !file.lfs && has_git_oid;
    sink.progress = &progress;
    if (!sink.ResetHashers()) {
      return std::unexpected("failed to initialize digest context");
    }

    if (existing > 0) {
      if (auto hashed = HashExistingPrefix(fd, existing, sink); !hashed) {
        return std::unexpected(hashed.error());
      }
    }

    bool download_needed = existing < file.size;
    if (download_needed) {
      curl_easy_reset(curl.get());
      std::array<char, CURL_ERROR_SIZE> errbuf{};
      CurlSlist headers;
      if (options_.token && !options_.token->empty()) {
        const std::string auth = "Authorization: Bearer " + *options_.token;
        headers.reset(curl_slist_append(headers.release(), auth.c_str()));
      }
      if (existing > 0) {
        const std::string range = std::format("Range: bytes={}-", existing);
        headers.reset(curl_slist_append(headers.release(), range.c_str()));
      }

      const char* allowed_protos =
          options_.endpoint.starts_with("https://") ? "https" : "http,https";
      curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
      curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, allowed_protos);
      curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, allowed_protos);
      if (headers) {
        curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers.get());
      }
      curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
      curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 10L);
      curl_easy_setopt(curl.get(), CURLOPT_UNRESTRICTED_AUTH, 0L);
      curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "llmp-install/1");
      curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, options_.connect_timeout_seconds);
      curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_LIMIT, options_.low_speed_limit);
      curl_easy_setopt(curl.get(), CURLOPT_LOW_SPEED_TIME, options_.low_speed_time);
      curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
      curl_easy_setopt(curl.get(), CURLOPT_HEADERFUNCTION, HeaderDownloadCallback);
      curl_easy_setopt(curl.get(), CURLOPT_HEADERDATA, &sink);
      curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, WriteDownloadCallback);
      curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &sink);
      curl_easy_setopt(curl.get(), CURLOPT_ERRORBUFFER, errbuf.data());

      const std::uint64_t before = sink.written;
      const CURLcode rc = curl_easy_perform(curl.get());
      if (sink.fs_errno != 0) {
        // Filesystem write error (ENOSPC, EIO, etc.): never retry as network error.
        return std::unexpected(std::format("write failed for '{}': {}", file.path,
                                           std::strerror(sink.fs_errno)));
      }
      if (sink.range_mismatch) {
        std::filesystem::remove(partial_path, ec);
        return std::unexpected(std::format(
            "HF Hub returned HTTP 206 with mismatched or missing Content-Range for '{}'",
            file.path));
      }
      if (rc != CURLE_OK) {
        if (sink.written > before) {
          failures = 0;
        } else {
          ++failures;
        }
        if (failures <= options_.max_retries) {
          continue;
        }
        const std::string msg = errbuf[0] != '\0' ? std::string(errbuf.data())
                                                  : std::string(curl_easy_strerror(rc));
        const std::string safe = options_.token ? RedactToken(msg, *options_.token) : msg;
        return std::unexpected(std::format("download failed for '{}': {}", file.path, safe));
      }

      long http_code = 0;
      curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &http_code);
      if (http_code == 401 || http_code == 403) {
        return std::unexpected(std::format(
            "HF Hub refused download of '{}' (HTTP {}); check HF_TOKEN", file.path, http_code));
      }
      if (http_code == 416) {
        // Range not satisfiable: restart from 0 once.
        (void)::ftruncate(fd, 0);
        ++failures;
        if (failures <= options_.max_retries) continue;
        return std::unexpected(
            std::format("HF Hub returned HTTP 416 for '{}'", file.path));
      }
      if (http_code >= 500 && http_code < 600) {
        ++failures;
        if (failures <= options_.max_retries) continue;
        return std::unexpected(
            std::format("HF Hub returned HTTP {} for '{}'", http_code, file.path));
      }
      if (http_code != 200 && http_code != 206) {
        return std::unexpected(
            std::format("HF Hub returned HTTP {} for '{}'", http_code, file.path));
      }
    }

    // Verify exact size.
    if (sink.written != file.size) {
      std::filesystem::remove(partial_path, ec);
      return std::unexpected(
          std::format("size mismatch for '{}': got {} bytes, expected {}", file.path, sink.written,
                      file.size));
    }

    // Verify SHA-256 (for LFS) and Git blob OID (for non-LFS).
    const std::string actual_sha256 = base::ToHex(sink.sha256.Finish());
    if (has_sha256 && actual_sha256 != *file.sha256) {
      std::filesystem::remove(partial_path, ec);
      return std::unexpected(std::format("SHA-256 mismatch for '{}': got {}, expected {}",
                                         file.path, actual_sha256, *file.sha256));
    }
    if (sink.need_git_oid && sink.sha1_ctx) {
      std::array<unsigned char, EVP_MAX_MD_SIZE> md{};
      unsigned int md_len = 0;
      if (EVP_DigestFinal_ex(sink.sha1_ctx.get(), md.data(), &md_len) != 1) {
        std::filesystem::remove(partial_path, ec);
        return std::unexpected(std::format("SHA-1 finalization failed for '{}'", file.path));
      }
      const std::string actual_oid = HexLower(std::span<const unsigned char>(md.data(), md_len));
      if (actual_oid != file.git_oid) {
        std::filesystem::remove(partial_path, ec);
        return std::unexpected(std::format("Git blob OID mismatch for '{}': got {}, expected {}",
                                           file.path, actual_oid, file.git_oid));
      }
    }

    if (::fsync(fd) != 0) {
      return std::unexpected(
          std::format("fsync failed for '{}': {}", partial_path.string(), std::strerror(errno)));
    }
    ::close(fd_guard.fd);
    fd_guard.fd = -1;

    std::filesystem::create_directories(final_path.parent_path(), ec);
    if (ec) {
      return std::unexpected(std::format("cannot create target dir '{}': {}",
                                         final_path.parent_path().string(), ec.message()));
    }
    if (::rename(partial_path.c_str(), final_path.c_str()) != 0) {
      return std::unexpected(std::format("cannot rename '{}' to '{}': {}", partial_path.string(),
                                         final_path.string(), std::strerror(errno)));
    }
    return actual_sha256;
  }
}

}  // namespace llmp::install
