// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "install/archive_writer.h"

#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <format>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "base/json.h"
#include "base/sha256.h"
#include "platform/files.h"

namespace llmp::install {
namespace {

std::string HostName() {
  std::array<char, 256> buf{};
  if (::gethostname(buf.data(), buf.size() - 1) == 0) {
    buf.back() = '\0';
    return std::string(buf.data());
  }
  return "localhost";
}

std::string RandomHex8() {
  std::random_device rd;
  const std::uint32_t v = rd();
  return std::format("{:08x}", v);
}

std::string UtcTimestampIso() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  ::gmtime_r(&now, &utc);
  std::array<char, 32> buf{};
  std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return std::string(buf.data());
}

std::string UtcTimestampCompact() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  ::gmtime_r(&now, &utc);
  std::array<char, 32> buf{};
  std::strftime(buf.data(), buf.size(), "%Y%m%dT%H%M%SZ", &utc);
  return std::string(buf.data());
}

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (const char ch : s) {
    const auto c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (c < 0x20) {
          out.append(std::format("\\u{:04x}", static_cast<unsigned>(c)));
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string SerializeJsonValue(const base::json::Value& val) {
  switch (val.kind()) {
    case base::json::Kind::kNull:
      return "null";
    case base::json::Kind::kFalse:
      return "false";
    case base::json::Kind::kTrue:
      return "true";
    case base::json::Kind::kNumber:
      return std::string(val.number());
    case base::json::Kind::kString:
      return JsonEscape(val.string());
    case base::json::Kind::kArray: {
      std::string out = "[";
      for (std::size_t i = 0; i < val.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append(SerializeJsonValue(val.at(i)));
      }
      out.push_back(']');
      return out;
    }
    case base::json::Kind::kObject: {
      std::vector<std::size_t> order(val.size());
      for (std::size_t i = 0; i < val.size(); ++i) order[i] = i;
      std::ranges::sort(order,
                        [&](std::size_t a, std::size_t b) { return val.key(a) < val.key(b); });
      std::string out = "{";
      for (std::size_t idx = 0; idx < order.size(); ++idx) {
        if (idx > 0) out.push_back(',');
        const std::size_t i = order[idx];
        out.append(JsonEscape(val.key(i)));
        out.push_back(':');
        out.append(SerializeJsonValue(val.member(i)));
      }
      out.push_back('}');
      return out;
    }
  }
  return "null";
}

std::expected<void, std::string> AtomicWriteFile(const std::filesystem::path& target,
                                                 std::string_view content,
                                                 std::string_view suffix) {
  std::error_code ec;
  std::filesystem::create_directories(target.parent_path(), ec);
  if (ec) {
    return std::unexpected(std::format("cannot create directory '{}': {}",
                                       target.parent_path().string(), ec.message()));
  }
  const std::filesystem::path tmp =
      target.parent_path() / (target.filename().string() + ".llmp-tmp." + std::string(suffix));
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) {
    return std::unexpected(
        std::format("cannot open temp file '{}': {}", tmp.string(), std::strerror(errno)));
  }
  std::size_t off = 0;
  while (off < content.size()) {
    const ssize_t n = ::write(fd, content.data() + off, content.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      std::filesystem::remove(tmp, ec);
      return std::unexpected(
          std::format("write failed on '{}': {}", tmp.string(), std::strerror(err)));
    }
    off += static_cast<std::size_t>(n);
  }
  if (::fsync(fd) != 0) {
    const int err = errno;
    ::close(fd);
    std::filesystem::remove(tmp, ec);
    return std::unexpected(
        std::format("fsync failed on '{}': {}", tmp.string(), std::strerror(err)));
  }
  ::close(fd);
  if (::rename(tmp.c_str(), target.c_str()) != 0) {
    const int err = errno;
    std::filesystem::remove(tmp, ec);
    return std::unexpected(std::format("rename '{}' -> '{}' failed: {}", tmp.string(),
                                       target.string(), std::strerror(err)));
  }
  return {};
}

bool EndsWithInsensitive(std::string_view s, std::string_view suffix) {
  if (s.size() < suffix.size()) return false;
  const std::string_view tail = s.substr(s.size() - suffix.size());
  for (std::size_t i = 0; i < suffix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(tail[i])) !=
        std::tolower(static_cast<unsigned char>(suffix[i]))) {
      return false;
    }
  }
  return true;
}

bool IsPyTorchPickle(std::string_view path) {
  return EndsWithInsensitive(path, ".bin") || EndsWithInsensitive(path, ".pt") ||
         EndsWithInsensitive(path, ".pth");
}

bool IsWeightFile(std::string_view path) {
  return EndsWithInsensitive(path, ".gguf") || EndsWithInsensitive(path, ".safetensors") ||
         IsPyTorchPickle(path);
}

bool IsAlwaysIncludedMetadata(std::string_view path) {
  if (IsWeightFile(path)) return false;
  return true;
}

std::string GgufVariantId(std::string_view path) {
  std::string_view id = path;
  if (EndsWithInsensitive(id, ".gguf")) {
    id.remove_suffix(5);
  }
  // Strip split suffix -00001-of-00003 if present.
  const std::size_t of_pos = id.rfind("-of-");
  if (of_pos != std::string_view::npos && of_pos >= 6) {
    const std::size_t dash = id.rfind('-', of_pos - 1);
    if (dash != std::string_view::npos && of_pos - dash == 6) {
      id = id.substr(0, dash);
    }
  }
  return std::string(id);
}

std::string LowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string FormatBytesHuman(std::uint64_t bytes) {
  constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
  constexpr double kMib = 1024.0 * 1024.0;
  if (bytes >= (std::uint64_t{1} << 30U)) {
    return std::format("{:.2f} GiB ({} bytes)", static_cast<double>(bytes) / kGib, bytes);
  }
  if (bytes >= (std::uint64_t{1} << 20U)) {
    return std::format("{:.2f} MiB ({} bytes)", static_cast<double>(bytes) / kMib, bytes);
  }
  return std::format("{} bytes", bytes);
}

// Recovery only by a writer holding the same host-local mutex (its device and
// inode recorded in owner.json), so two recoveries of one dead owner are
// serialized by that mutex and never remove each other's new guard.
bool IsSameHostDeadOwner(const std::filesystem::path& owner_json_path, std::string_view my_host,
                         const struct stat& my_mutex) {
  auto text = platform::ReadSmallFile(owner_json_path);
  if (!text) return false;
  auto doc = base::json::Parse(*text);
  if (!doc || !doc->root().is_object()) return false;
  const auto host = doc->root().find("host");
  const auto pid = doc->root().find("pid");
  const auto mutex = doc->root().find("local_mutex");
  if (!host || !host->is_string() || host->string() != my_host) return false;
  if (!mutex || mutex->size() != 2) return false;
  const auto dev = mutex->at(0).uint64();
  const auto ino = mutex->at(1).uint64();
  if (!dev || !ino || *dev != static_cast<std::uint64_t>(my_mutex.st_dev) ||
      *ino != static_cast<std::uint64_t>(my_mutex.st_ino)) {
    return false;
  }
  if (!pid) return false;
  const auto pid_val = pid->int64();
  if (!pid_val || *pid_val <= 0) return false;
  const pid_t owner_pid = static_cast<pid_t>(*pid_val);
  if (::kill(owner_pid, 0) == -1 && errno == ESRCH) {
    return true;
  }
  return false;
}

}  // namespace

// Simple wildcard matcher supporting `*` and `?`.
bool GlobMatch(std::string_view pattern, std::string_view text) {
  std::size_t p = 0;
  std::size_t t = 0;
  std::size_t star_p = std::string_view::npos;
  std::size_t star_t = 0;
  while (t < text.size()) {
    if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
      ++p;
      ++t;
    } else if (p < pattern.size() && pattern[p] == '*') {
      star_p = p++;
      star_t = t;
    } else if (star_p != std::string_view::npos) {
      p = star_p + 1;
      t = ++star_t;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') {
    ++p;
  }
  return p == pattern.size();
}

std::vector<ArchiveVariant> ListArchiveVariants(const HfRevisionInfo& rev) {
  const bool is_diffusers = std::ranges::any_of(
      rev.files, [](const HfFileEntry& f) { return f.path == "model_index.json"; });
  std::map<std::string, ArchiveVariant> variants;
  for (const HfFileEntry& f : rev.files) {
    if (EndsWithInsensitive(f.path, ".gguf")) {
      const std::string vid = GgufVariantId(f.path);
      auto& v = variants[vid];
      v.id = vid;
      const std::string fname = std::filesystem::path(f.path).filename().string();
      if (LowerAscii(fname).starts_with("mmproj")) {
        v.role = "projector";
      }
      v.files.push_back(f.path);
      v.bytes += f.size;
    } else if (EndsWithInsensitive(f.path, ".safetensors")) {
      const std::filesystem::path parent = std::filesystem::path(f.path).parent_path();
      const std::string vid = (is_diffusers || parent.empty()) ? "*" : parent.generic_string();
      auto& v = variants[vid];
      v.id = vid;
      v.files.push_back(f.path);
      v.bytes += f.size;
    }
  }
  std::vector<ArchiveVariant> out;
  out.reserve(variants.size());
  for (auto& [vid, v] : variants) {
    std::ranges::sort(v.files);
    out.push_back(std::move(v));
  }
  return out;
}

std::filesystem::path ArchiveWriterMutexPath(const std::filesystem::path& archive_root,
                                             const std::filesystem::path& directory) {
  std::error_code ec;
  std::filesystem::path canonical = std::filesystem::weakly_canonical(archive_root, ec);
  if (ec) canonical = std::filesystem::absolute(archive_root, ec).lexically_normal();
  // As Python's Path.resolve(): no trailing separator (a root not yet made keeps one here).
  std::string native = canonical.native();
  while (native.size() > 1 && native.back() == '/') native.pop_back();
  const std::string key = base::ToHex(base::Sha256().Update(native).Finish());
  return directory / std::format("llmp-archive-writer-{}-{}.lock",
                                 static_cast<unsigned>(::getuid()), key.substr(0, 16));
}

ArchiveWriterLock::ArchiveWriterLock(int local_lock_fd, std::filesystem::path writer_dir,
                                     std::string writer_id)
    : local_lock_fd_(local_lock_fd),
      writer_dir_(std::move(writer_dir)),
      writer_id_(std::move(writer_id)) {}

ArchiveWriterLock::ArchiveWriterLock(ArchiveWriterLock&& other) noexcept
    : local_lock_fd_(std::exchange(other.local_lock_fd_, -1)),
      writer_dir_(std::move(other.writer_dir_)),
      writer_id_(std::move(other.writer_id_)) {
  other.writer_dir_.clear();
}

ArchiveWriterLock& ArchiveWriterLock::operator=(ArchiveWriterLock&& other) noexcept {
  if (this != &other) {
    Release();
    local_lock_fd_ = std::exchange(other.local_lock_fd_, -1);
    writer_dir_ = std::move(other.writer_dir_);
    writer_id_ = std::move(other.writer_id_);
    other.writer_dir_.clear();
  }
  return *this;
}

ArchiveWriterLock::~ArchiveWriterLock() { Release(); }

void ArchiveWriterLock::Release() {
  if (!writer_dir_.empty()) {
    std::error_code ec;
    std::filesystem::remove(writer_dir_ / "owner.json", ec);
    std::filesystem::remove(writer_dir_, ec);
    writer_dir_.clear();
  }
  if (local_lock_fd_ >= 0) {
    (void)::flock(local_lock_fd_, LOCK_UN);
    ::close(local_lock_fd_);
    local_lock_fd_ = -1;
  }
}

std::expected<ArchiveWriterLock, std::string> ArchiveWriterLock::Acquire(
    const std::filesystem::path& archive_root) {
  // 1. Per-user host-local flock serializing this archive's local writers and
  // recovery (D-115), named by the archive's canonical root (F71).
  const std::filesystem::path local_lock_path = ArchiveWriterMutexPath(archive_root);
  const int lfd = ::open(local_lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (lfd < 0) {
    return std::unexpected(std::format("cannot open local archive mutex '{}': {}",
                                       local_lock_path.string(), std::strerror(errno)));
  }
  struct stat mutex_info{};
  if (::fstat(lfd, &mutex_info) != 0 || mutex_info.st_uid != ::getuid() ||
      !S_ISREG(mutex_info.st_mode)) {
    ::close(lfd);
    return std::unexpected(std::format("local archive mutex '{}' is not this user's regular file",
                                       local_lock_path.string()));
  }
  if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
    const int err = errno;
    ::close(lfd);
    return std::unexpected(std::format("another local archive writer holds '{}' ({})",
                                       local_lock_path.string(), std::strerror(err)));
  }

  // 2. Atomic archive-wide ownership directory `<root>/.llmp-writer/`.
  const std::filesystem::path writer_dir = archive_root / ".llmp-writer";
  const std::string host = HostName();
  const pid_t pid = ::getpid();
  const std::string writer_id = std::format("{}.{}.{}", host, pid, RandomHex8());

  if (::mkdir(writer_dir.c_str(), 0755) != 0) {
    if (errno == EEXIST) {
      // Dead-owner recovery only when same host and PID is confirmed gone.
      if (IsSameHostDeadOwner(writer_dir / "owner.json", host, mutex_info)) {
        std::error_code ec;
        std::filesystem::remove(writer_dir / "owner.json", ec);
        std::filesystem::remove(writer_dir, ec);
        if (::mkdir(writer_dir.c_str(), 0755) != 0) {
          const int err = errno;
          (void)::flock(lfd, LOCK_UN);
          ::close(lfd);
          return std::unexpected(std::format("archive writer lock '{}' busy after recovery ({})",
                                             writer_dir.string(), std::strerror(err)));
        }
      } else {
        (void)::flock(lfd, LOCK_UN);
        ::close(lfd);
        return std::unexpected(
            std::format("another writer holds archive lock '{}'", writer_dir.string()));
      }
    } else {
      const int err = errno;
      (void)::flock(lfd, LOCK_UN);
      ::close(lfd);
      return std::unexpected(std::format("cannot create archive lock '{}': {}", writer_dir.string(),
                                         std::strerror(err)));
    }
  }

  const std::string owner_json = std::format(
      "{{\"format\":\"llmp-archive-writer\",\"format_version\":2,\"host\":{},"
      "\"local_mutex\":[{},{}],\"pid\":{},\"started\":{},\"writer_id\":{}}}\n",
      JsonEscape(host), static_cast<std::uint64_t>(mutex_info.st_dev),
      static_cast<std::uint64_t>(mutex_info.st_ino), pid, JsonEscape(UtcTimestampIso()),
      JsonEscape(writer_id));
  if (auto written = AtomicWriteFile(writer_dir / "owner.json", owner_json, writer_id); !written) {
    std::error_code ec;
    std::filesystem::remove(writer_dir, ec);
    (void)::flock(lfd, LOCK_UN);
    ::close(lfd);
    return std::unexpected(written.error());
  }

  return ArchiveWriterLock(lfd, writer_dir, writer_id);
}

std::expected<import::SpaceCheckResult, std::string> CheckArchiveSpace(
    const std::filesystem::path& archive_root, const std::filesystem::path& installed_store,
    std::uint64_t required_bytes, std::uint64_t reserve_bytes,
    std::optional<std::uint64_t> available_override) {
  std::uint64_t available = 0;
  if (available_override) {
    available = *available_override;
  } else {
    auto free_bytes = platform::FilesystemFreeBytes(archive_root);
    if (!free_bytes) {
      return std::unexpected(std::format("cannot query free space for '{}': {}",
                                         archive_root.string(), free_bytes.error().message()));
    }
    available = *free_bytes;
  }

  const std::uint64_t needed =
      required_bytes > (UINT64_MAX - reserve_bytes) ? UINT64_MAX : required_bytes + reserve_bytes;
  import::SpaceCheckResult result{
      .available_bytes = available,
      .required_bytes = required_bytes,
      .reserve_bytes = reserve_bytes,
      .deficit_bytes = needed > available ? needed - available : 0,
      .candidates = {},
  };
  if (result.deficit_bytes > 0) {
    if (!installed_store.empty()) {
      result.candidates = import::ListRemovableArtifacts(installed_store);
    }
    std::string msg = std::format(
        "insufficient disk space in '{}': need {} (plus {} reserve), {} available (short by {})",
        archive_root.string(), FormatBytesHuman(required_bytes), FormatBytesHuman(reserve_bytes),
        FormatBytesHuman(available), FormatBytesHuman(result.deficit_bytes));
    if (!result.candidates.empty()) {
      msg.append("; removal candidates in installed store: ");
      const std::size_t shown = std::min<std::size_t>(result.candidates.size(), 5);
      for (std::size_t i = 0; i < shown; ++i) {
        if (i > 0) msg.append(", ");
        msg.append(std::format("{} ({})", result.candidates[i].id,
                               FormatBytesHuman(result.candidates[i].bytes)));
      }
    }
    return std::unexpected(std::move(msg));
  }
  return result;
}

std::expected<std::filesystem::path, std::string> WriteCatalogEvent(
    const std::filesystem::path& archive_root, std::string_view kind, std::string_view body_json) {
  const std::string host = HostName();
  const pid_t pid = ::getpid();
  const std::string rand_id = RandomHex8();
  const std::string event_id =
      std::format("{}-{}-{}-{}", UtcTimestampCompact(), host, pid, rand_id);
  const std::filesystem::path events_dir = archive_root / "catalog" / "events";
  const std::filesystem::path event_path = events_dir / (event_id + ".json");
  const std::string payload = std::format(
      "{{\"body\":{},\"format\":\"llmp-archive-event\",\"format_version\":1,\"host\":{},\"id\":{},"
      "\"kind\":{},\"time\":{},\"tool\":\"llmp-install/1\"}}\n",
      body_json, JsonEscape(host), JsonEscape(event_id), JsonEscape(kind),
      JsonEscape(UtcTimestampIso()));
  if (auto written = AtomicWriteFile(event_path, payload, rand_id); !written) {
    return std::unexpected(written.error());
  }
  return event_path;
}

std::expected<std::filesystem::path, std::string> WriteInstallCatalogEvent(
    const std::filesystem::path& archive_root, std::string_view artifact_id,
    const std::filesystem::path& store) {
  const std::string host = HostName();
  const std::string body =
      std::format("{{\"artifact_id\":{},\"host\":{},\"store\":{}}}", JsonEscape(artifact_id),
                  JsonEscape(host), JsonEscape(store.string()));
  return WriteCatalogEvent(archive_root, "install", body);
}

std::expected<ArchiveInstallResult, std::string> InstallToArchive(
    const ArchiveInstallRequest& req) {
  if (req.archive_root.empty()) {
    return std::unexpected("archive root path must not be empty");
  }
  const std::filesystem::path root_marker = req.archive_root / "llmp-archive-root.json";
  std::error_code ec;
  if (!std::filesystem::is_regular_file(root_marker, ec)) {
    if (!req.init_root) {
      return std::unexpected(std::format(
          "archive root '{}' has no llmp-archive-root.json (is the share mounted? Pass --init-root "
          "to initialize a new archive)",
          req.archive_root.string()));
    }
    if (auto created = AtomicWriteFile(
            root_marker, "{\"format\":\"llmp-archive-root\",\"format_version\":1}\n", RandomHex8());
        !created) {
      return std::unexpected(created.error());
    }
  }

  auto lock = ArchiveWriterLock::Acquire(req.archive_root);
  if (!lock) {
    return std::unexpected(lock.error());
  }

  HfClient client(req.client_options);
  std::expected<HfRevisionInfo, std::string> rev =
      req.prefetched_revision ? std::expected<HfRevisionInfo, std::string>(*req.prefetched_revision)
                              : client.FetchRevision(req.repo, req.revision);
  if (!rev) {
    return std::unexpected(rev.error());
  }

  const std::filesystem::path rev_dir = req.archive_root / "hf" / (rev->repo + "@" + rev->commit);
  std::filesystem::create_directories(rev_dir, ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot create revision directory '{}': {}", rev_dir.string(), ec.message()));
  }

  // Select files to download: always metadata/config/tokenizer, plus weights
  // matching quant_filter (or all non-pickle weights if no filter is set).
  std::vector<const HfFileEntry*> selected;
  for (const HfFileEntry& f : rev->files) {
    if (IsAlwaysIncludedMetadata(f.path)) {
      selected.push_back(&f);
      continue;
    }
    if (req.quant_filter && !req.quant_filter->empty()) {
      const std::string_view q = *req.quant_filter;
      const bool glob_hit = GlobMatch(q, f.path);
      const bool sub_hit = LowerAscii(f.path).find(LowerAscii(q)) != std::string::npos;
      if (glob_hit || sub_hit) {
        selected.push_back(&f);
      }
    } else if (!IsPyTorchPickle(f.path)) {
      selected.push_back(&f);
    }
  }

  if (req.quant_filter && !req.quant_filter->empty()) {
    const bool any_weight =
        std::ranges::any_of(selected, [](const HfFileEntry* f) { return IsWeightFile(f->path); });
    if (!any_weight) {
      return std::unexpected(std::format("quant filter '{}' matched no weight files in '{}@{}'",
                                         *req.quant_filter, rev->repo, rev->commit));
    }
  }

  // Determine missing bytes for pre-flight space check.
  std::uint64_t missing_bytes = 0;
  std::vector<const HfFileEntry*> to_download;
  std::map<std::string, std::string> file_sha256;
  std::map<std::string, std::string> existing_fetched;
  std::map<std::string, std::string> existing_variant_detected;
  std::string existing_base_models = "[]";
  std::set<std::string> present_files;
  std::set<std::string> downloaded_this_run;

  // Load any existing manifest to preserve previously verified files and
  // provenance metadata (fetch records, hub.base_models, variants[].detected).
  const std::filesystem::path manifest_path = rev_dir / "llmp-archive.json";
  std::string archived_time = UtcTimestampIso();
  if (auto existing_text = platform::ReadSmallFile(manifest_path, std::size_t{16} << 20U)) {
    if (auto doc = base::json::Parse(*existing_text); doc && doc->root().is_object()) {
      if (const auto arch = doc->root().find("archived"); arch && arch->is_string()) {
        archived_time = std::string(arch->string());
      }
      if (const auto hub = doc->root().find("hub"); hub && hub->is_object()) {
        if (const auto bm = hub->find("base_models"); bm && bm->is_array()) {
          existing_base_models = SerializeJsonValue(*bm);
        }
      }
      if (const auto vars = doc->root().find("variants"); vars && vars->is_array()) {
        for (std::size_t i = 0; i < vars->size(); ++i) {
          const auto item = vars->at(i);
          if (!item.is_object()) continue;
          const auto id = item.find("id");
          const auto det = item.find("detected");
          if (id && id->is_string() && det && !det->is_null()) {
            existing_variant_detected[std::string(id->string())] = SerializeJsonValue(*det);
          }
        }
      }
      if (const auto files = doc->root().find("files"); files && files->is_array()) {
        for (std::size_t i = 0; i < files->size(); ++i) {
          const auto item = files->at(i);
          if (!item.is_object()) continue;
          const auto p = item.find("path");
          const auto pres = item.find("present");
          const auto sha = item.find("sha256");
          const auto fetched = item.find("fetched");
          if (p && p->is_string() && IsValidArchiveRelativePath(p->string()) && pres &&
              pres->is_bool() && pres->boolean()) {
            const std::filesystem::path disk_path = rev_dir / p->string();
            const auto sz = item.find("size");
            const auto sz_val = sz ? sz->uint64() : std::nullopt;
            const auto st = std::filesystem::symlink_status(disk_path, ec);
            if (!ec && !std::filesystem::is_symlink(st) && std::filesystem::is_regular_file(st) &&
                sz_val && std::filesystem::file_size(disk_path, ec) == *sz_val && !ec) {
              const std::string path_str(p->string());
              present_files.insert(path_str);
              if (sha && sha->is_string()) {
                file_sha256[path_str] = std::string(sha->string());
              }
              if (fetched && fetched->is_object()) {
                existing_fetched[path_str] = SerializeJsonValue(*fetched);
              }
            }
          }
        }
      }
    }
  }

  ArchiveInstallResult result;
  result.repo = rev->repo;
  result.commit = rev->commit;
  result.revision_dir = rev_dir;
  result.manifest_path = manifest_path;

  for (const HfFileEntry* f : selected) {
    const std::filesystem::path final_path = rev_dir / f->path;
    const auto st = std::filesystem::symlink_status(final_path, ec);
    if (present_files.contains(f->path) && !ec && !std::filesystem::is_symlink(st) &&
        std::filesystem::is_regular_file(st) &&
        std::filesystem::file_size(final_path, ec) == f->size && !ec) {
      ++result.files_reused;
      continue;
    }
    missing_bytes = (missing_bytes > UINT64_MAX - f->size) ? UINT64_MAX : (missing_bytes + f->size);
    to_download.push_back(f);
  }

  // Pre-flight statvfs space check before downloading (D-054).
  if (missing_bytes > 0 || req.available_space_override.has_value()) {
    if (auto space = CheckArchiveSpace(req.archive_root, req.installed_store, missing_bytes,
                                       req.reserve_bytes, req.available_space_override);
        !space) {
      return std::unexpected(space.error());
    }
  }

  // Download each missing file, adopting any existing partial under our exclusive lock.
  for (const HfFileEntry* f : to_download) {
    // Re-check archive root marker before each file write (unmounted share guard).
    if (!std::filesystem::is_regular_file(root_marker, ec)) {
      return std::unexpected(std::format("archive root marker '{}' disappeared during download",
                                         root_marker.string()));
    }
    const std::filesystem::path final_path = rev_dir / f->path;
    const std::filesystem::path partial_path =
        final_path.parent_path() /
        (final_path.filename().string() + ".llmp-partial." + std::string(lock->writer_id()));

    // Adopt any existing orphaned partial for this file if our own partial doesn't exist.
    if (!std::filesystem::exists(partial_path, ec) &&
        std::filesystem::is_directory(final_path.parent_path(), ec)) {
      const std::string prefix = final_path.filename().string() + ".llmp-partial.";
      for (const auto& entry : std::filesystem::directory_iterator(final_path.parent_path(), ec)) {
        const auto est = std::filesystem::symlink_status(entry.path(), ec);
        if (!ec && !std::filesystem::is_symlink(est) && std::filesystem::is_regular_file(est) &&
            entry.path().filename().string().starts_with(prefix)) {
          std::filesystem::rename(entry.path(), partial_path, ec);
          break;
        }
      }
    }

    std::function<void(std::uint64_t, std::uint64_t)> cb;
    if (req.progress) {
      cb = [&](std::uint64_t done, std::uint64_t total) { req.progress(f->path, done, total); };
    }
    auto sha = client.DownloadFile(*rev, *f, partial_path, final_path, cb);
    if (!sha) {
      return std::unexpected(sha.error());
    }
    present_files.insert(f->path);
    downloaded_this_run.insert(f->path);
    file_sha256[f->path] = *sha;
    ++result.files_downloaded;
    result.bytes_downloaded += f->size;
  }

  // Resolve the concrete import source for the selected variant so multi-quant
  // GGUF revisions pass the chosen GGUF file (or first shard) to `llmp import`
  // rather than the ambiguous revision directory (Finding #9).
  {
    std::map<std::string, std::vector<std::string>> sel_gguf_weights;
    std::map<std::string, std::vector<std::string>> sel_gguf_projectors;
    for (const HfFileEntry* f : selected) {
      if (!EndsWithInsensitive(f->path, ".gguf")) continue;
      const std::string vid = GgufVariantId(f->path);
      const std::string fname = std::filesystem::path(f->path).filename().string();
      if (LowerAscii(fname).starts_with("mmproj")) {
        sel_gguf_projectors[vid].push_back(f->path);
      } else {
        sel_gguf_weights[vid].push_back(f->path);
      }
    }
    if (sel_gguf_weights.size() == 1) {
      auto& files = sel_gguf_weights.begin()->second;
      std::ranges::sort(files);
      result.import_source = rev_dir / files.front();
    } else if (sel_gguf_weights.empty() && sel_gguf_projectors.size() == 1) {
      auto& files = sel_gguf_projectors.begin()->second;
      std::ranges::sort(files);
      result.import_source = rev_dir / files.front();
    } else {
      result.import_source = rev_dir;
    }
  }

  // Build variants list matching tools/llmp_archive.py:group_variants:
  // GGUF per-variant, safetensors under `*` when Diffusers (`model_index.json`
  // at revision root) or at revision root, otherwise grouped by parent directory.
  const bool is_diffusers = std::ranges::any_of(
      rev->files, [](const HfFileEntry& f) { return f.path == "model_index.json"; });
  struct VariantAgg {
    std::string id;
    std::string role = "weights";
    std::vector<std::string> files;
    std::uint64_t bytes = 0;
    std::size_t present_count = 0;
  };
  std::map<std::string, VariantAgg> variants;
  for (const HfFileEntry& f : rev->files) {
    if (EndsWithInsensitive(f.path, ".gguf")) {
      const std::string vid = GgufVariantId(f.path);
      auto& v = variants[vid];
      v.id = vid;
      const std::string fname = std::filesystem::path(f.path).filename().string();
      if (LowerAscii(fname).starts_with("mmproj")) {
        v.role = "projector";
      }
      v.files.push_back(f.path);
      v.bytes += f.size;
      if (present_files.contains(f.path)) ++v.present_count;
    } else if (EndsWithInsensitive(f.path, ".safetensors")) {
      const std::filesystem::path parent = std::filesystem::path(f.path).parent_path();
      const std::string vid = (is_diffusers || parent.empty()) ? "*" : parent.generic_string();
      auto& v = variants[vid];
      v.id = vid;
      v.files.push_back(f.path);
      v.bytes += f.size;
      if (present_files.contains(f.path)) ++v.present_count;
    }
  }
  for (auto& [vid, v] : variants) {
    std::ranges::sort(v.files);
  }

  // Serialize llmp-archive.json (format_version 1, sorted keys).
  const std::string now = UtcTimestampIso();
  const std::string host = HostName();
  std::ostringstream mj;
  mj << "{\"archived\":" << JsonEscape(archived_time) << ",\"commit\":" << JsonEscape(rev->commit)
     << ",\"files\":[";
  for (std::size_t i = 0; i < rev->files.size(); ++i) {
    const HfFileEntry& f = rev->files[i];
    if (i > 0) mj << ',';
    const bool is_present = present_files.contains(f.path);
    std::string sha_val = "null";
    if (const auto it = file_sha256.find(f.path); it != file_sha256.end()) {
      sha_val = JsonEscape(it->second);
    } else if (f.sha256) {
      sha_val = JsonEscape(*f.sha256);
    }
    mj << "{";
    if (is_present) {
      if (!downloaded_this_run.contains(f.path)) {
        if (const auto fit = existing_fetched.find(f.path); fit != existing_fetched.end()) {
          mj << "\"fetched\":" << fit->second << ",";
        } else {
          mj << "\"fetched\":{\"host\":" << JsonEscape(host) << ",\"time\":" << JsonEscape(now)
             << ",\"tool\":\"llmp-install/1\",\"via\":\"hub\"},";
        }
      } else {
        mj << "\"fetched\":{\"host\":" << JsonEscape(host) << ",\"time\":" << JsonEscape(now)
           << ",\"tool\":\"llmp-install/1\",\"via\":\"hub\"},";
      }
    }
    mj << "\"git_oid\":" << JsonEscape(f.git_oid) << ",\"lfs\":" << (f.lfs ? "true" : "false")
       << ",\"path\":" << JsonEscape(f.path) << ",\"present\":" << (is_present ? "true" : "false")
       << ",\"sha256\":" << sha_val << ",\"size\":" << f.size << "}";
  }
  mj << "],\"format\":\"llmp-archive-checkpoint\",\"format_version\":1,\"hub\":{"
     << "\"base_models\":" << existing_base_models
     << ",\"gated\":" << (rev->gated == "false" ? std::string("false") : JsonEscape(rev->gated))
     << ",\"last_modified\":"
     << (rev->last_modified.empty() ? std::string("null") : JsonEscape(rev->last_modified))
     << ",\"library_name\":"
     << (rev->library_name.empty() ? std::string("null") : JsonEscape(rev->library_name))
     << ",\"license\":" << (rev->license.empty() ? std::string("null") : JsonEscape(rev->license))
     << ",\"pipeline_tag\":"
     << (rev->pipeline_tag.empty() ? std::string("null") : JsonEscape(rev->pipeline_tag))
     << ",\"private\":" << (rev->is_private ? "true" : "false")
     << ",\"requested\":" << JsonEscape(rev->requested) << ",\"tags\":[";
  for (std::size_t i = 0; i < rev->tags.size(); ++i) {
    if (i > 0) mj << ',';
    mj << JsonEscape(rev->tags[i]);
  }
  mj << "]},\"origin\":\"hf\",\"repo\":" << JsonEscape(rev->repo)
     << ",\"updated\":" << JsonEscape(now) << ",\"variants\":[";
  bool first_v = true;
  for (const auto& [vid, v] : variants) {
    if (!first_v) mj << ',';
    first_v = false;
    std::string pres_json = "false";
    if (v.present_count == v.files.size() && !v.files.empty()) {
      pres_json = "true";
    } else if (v.present_count > 0) {
      pres_json = "\"partial\"";
    }
    mj << "{\"bytes\":" << v.bytes;
    if (const auto dit = existing_variant_detected.find(v.id);
        dit != existing_variant_detected.end()) {
      mj << ",\"detected\":" << dit->second;
    }
    mj << ",\"files\":[";
    for (std::size_t i = 0; i < v.files.size(); ++i) {
      if (i > 0) mj << ',';
      mj << JsonEscape(v.files[i]);
    }
    mj << "],\"id\":" << JsonEscape(v.id) << ",\"present\":" << pres_json
       << ",\"role\":" << JsonEscape(v.role) << "}";
  }
  mj << "]}\n";

  const std::string manifest_text = mj.str();
  if (auto written = AtomicWriteFile(manifest_path, manifest_text, lock->writer_id()); !written) {
    return std::unexpected(written.error());
  }

  // Emit `revision` catalog event.
  base::Sha256 msha;
  msha.Update(manifest_text);
  const std::string manifest_sha = base::ToHex(msha.Finish());
  const std::string rel_path = "hf/" + rev->repo + "@" + rev->commit;
  const std::string body = std::format("{{\"manifest\":{},\"manifest_sha256\":{},\"path\":{}}}",
                                       manifest_text.substr(0, manifest_text.size() - 1),
                                       JsonEscape(manifest_sha), JsonEscape(rel_path));
  if (auto ev = WriteCatalogEvent(req.archive_root, "revision", body); !ev) {
    return std::unexpected("manifest written, but catalog revision event failed: " + ev.error());
  }

  lock->Release();
  return result;
}

}  // namespace llmp::install
