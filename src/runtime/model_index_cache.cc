// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/model_index_cache.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/identity.h"
#include "artifact/json.h"
#include "base/json.h"
#include "base/sha256.h"
#include "platform/files.h"
#include "platform/kept_files.h"
#include "providers/device_probe.h"
#include "runtime/calibration.h"

namespace llmp::runtime {
namespace {

namespace fs = std::filesystem;
namespace bjson = llmp::base::json;

using SteadyClock = std::chrono::steady_clock;

double ElapsedMs(SteadyClock::time_point start, SteadyClock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

std::int64_t MtimeNs(const struct stat& st) {
  return (static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1'000'000'000LL) +
         static_cast<std::int64_t>(st.st_mtim.tv_nsec);
}

bool IsLowerHex64(std::string_view s) {
  if (s.size() != 64) return false;
  for (const char c : s) {
    const bool digit = c >= '0' && c <= '9';
    const bool hex = c >= 'a' && c <= 'f';
    if (!digit && !hex) return false;
  }
  return true;
}

void AppendJsonString(std::string& out, std::string_view s) {
  out.push_back('"');
  constexpr std::string_view kHex = "0123456789abcdef";
  for (const char raw : s) {
    const auto c = static_cast<unsigned char>(raw);
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20U) {
          out += "\\u00";
          out.push_back(kHex[c >> 4U]);
          out.push_back(kHex[c & 0x0FU]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
}

void AppendJsonStringArray(std::string& out, const std::vector<std::string>& items) {
  out.push_back('[');
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) out.push_back(',');
    AppendJsonString(out, items[i]);
  }
  out.push_back(']');
}

std::string EntriesChecksum(const std::map<std::string, ModelIndexEntry, std::less<>>& entries) {
  base::Sha256 hash;
  const auto field = [&](std::string_view text) {
    const std::string len = std::format("{}:", text.size());
    hash.Update(len).Update(text).Update("\n");
  };
  const auto u64 = [&](std::uint64_t v) { field(std::to_string(v)); };
  const auto i64 = [&](std::int64_t v) { field(std::to_string(v)); };

  u64(entries.size());
  for (const auto& [id, e] : entries) {
    field(id);
    field(e.key.artifact_id);
    field(e.key.content_sha256);
    field(e.key.build_id);
    field(e.key.profile);
    field(e.key.platform_capabilities_digest);
    field(SupportStatusName(e.support_status));
    field(e.unsupported_reason);
    field(e.architecture);
    field(e.container);
    field(e.pipeline);
    u64(e.modalities.size());
    for (const auto& m : e.modalities) field(m);
    u64(e.context_length);
    u64(e.parameter_count);
    u64(e.weight_bytes);
    field(e.template_hash);
    u64(e.operations.size());
    for (const auto& op : e.operations) field(op);
    u64(e.resource_count);
    u64(e.group_count);
    u64(e.shard_count);
    u64(e.estimated_detail_bytes);
    u64(e.estimated_plan_bytes);
    u64(e.fingerprint.manifest_size);
    i64(e.fingerprint.manifest_mtime_ns);
    u64(e.fingerprint.index_size);
    i64(e.fingerprint.index_mtime_ns);
  }
  return base::ToHex(hash.Finish());
}

struct StatEntry {
  std::uint64_t size = 0;
  std::int64_t mtime_ns = 0;
};

struct ReadFileResult {
  std::string content;
  StatEntry stat;
};

std::expected<ReadFileResult, std::string> ReadRegularFileAt(int dir_fd, const char* name,
                                                             std::size_t max_bytes) {
  auto pinned = platform::OpenPathReference(dir_fd, name, false);
  if (!pinned) {
    return std::unexpected(std::format("cannot open {}: {}", name, std::strerror(pinned.error())));
  }
  const int ref_fd = *pinned;
  auto reopened = platform::ReopenRegularFileForRead(ref_fd);
  (void)::close(ref_fd);
  if (!reopened) {
    return std::unexpected(
        std::format("cannot open regular file {}: {}", name, std::strerror(reopened.error())));
  }
  const int fd = *reopened;
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    (void)::close(fd);
    return std::unexpected(std::format("fstat {} failed: {}", name, std::strerror(err)));
  }
  if (!S_ISREG(st.st_mode)) {
    (void)::close(fd);
    return std::unexpected(std::format("{} is not a regular file", name));
  }
  if (st.st_size < 0 || static_cast<std::uint64_t>(st.st_size) > max_bytes) {
    (void)::close(fd);
    return std::unexpected(std::format("{} exceeds maximum size ({} bytes)", name, max_bytes));
  }
  std::string content;
  content.reserve(static_cast<std::size_t>(st.st_size));
  std::array<char, 8192> buf{};
  for (;;) {
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      (void)::close(fd);
      return std::unexpected(std::format("read {} failed: {}", name, std::strerror(err)));
    }
    if (n == 0) break;
    if (content.size() + static_cast<std::size_t>(n) > max_bytes) {
      (void)::close(fd);
      return std::unexpected(std::format("{} grew past maximum size", name));
    }
    content.append(buf.data(), static_cast<std::size_t>(n));
  }
  (void)::close(fd);
  return ReadFileResult{
      .content = std::move(content),
      .stat = StatEntry{.size = static_cast<std::uint64_t>(st.st_size), .mtime_ns = MtimeNs(st)},
  };
}

std::expected<std::vector<std::string>, std::string> ScanArtifactSubdir(
    int dir_fd, std::string_view prefix, std::map<std::string, StatEntry, std::less<>>& files,
    std::size_t& entry_budget) {
  const int dup_fd = ::fcntl(dir_fd, F_DUPFD_CLOEXEC, 0);
  if (dup_fd < 0) {
    return std::unexpected(std::format("fcntl F_DUPFD_CLOEXEC failed: {}", std::strerror(errno)));
  }
  DIR* dir = ::fdopendir(dup_fd);
  if (dir == nullptr) {
    const int err = errno;
    (void)::close(dup_fd);
    return std::unexpected(std::format("fdopendir failed: {}", std::strerror(err)));
  }
  std::vector<std::string> subdirs;
  for (;;) {
    errno = 0;
    const struct dirent* ent = ::readdir(dir);
    if (ent == nullptr) {
      if (errno != 0) {
        const int err = errno;
        (void)::closedir(dir);
        return std::unexpected(std::format("readdir failed: {}", std::strerror(err)));
      }
      break;
    }
    const std::string_view name(ent->d_name);
    if (name == "." || name == "..") continue;
    if (entry_budget == 0) {
      (void)::closedir(dir);
      return std::unexpected("artifact directory exceeds entry limit");
    }
    --entry_budget;

    struct stat st{};
    if (::fstatat(dir_fd, ent->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
      (void)::closedir(dir);
      return std::unexpected(std::format("fstatat {} failed", name));
    }
    if (S_ISLNK(st.st_mode)) {
      (void)::closedir(dir);
      return std::unexpected(std::format("symbolic link inside artifact: {}{}", prefix, name));
    }
    if (S_ISDIR(st.st_mode)) {
      subdirs.emplace_back(name);
      continue;
    }
    if (!S_ISREG(st.st_mode)) {
      (void)::closedir(dir);
      return std::unexpected(std::format("non-regular file inside artifact: {}{}", prefix, name));
    }
    if (st.st_size < 0) {
      (void)::closedir(dir);
      return std::unexpected(std::format("negative file size inside artifact: {}{}", prefix, name));
    }
    files.emplace(
        std::string(prefix) + std::string(name),
        StatEntry{.size = static_cast<std::uint64_t>(st.st_size), .mtime_ns = MtimeNs(st)});
  }
  (void)::closedir(dir);
  return subdirs;
}

bool ParseStringField(const bjson::Value& obj, std::string_view key, std::string& out,
                      bool required = true) {
  const auto field = obj.find(key);
  if (!field) return !required;
  if (!field->is_string()) return false;
  out = std::string(field->string());
  return true;
}

bool ParseU64Field(const bjson::Value& obj, std::string_view key, std::uint64_t& out,
                   bool required = true) {
  const auto field = obj.find(key);
  if (!field) return !required;
  const auto val = field->uint64();
  if (!val) return false;
  out = *val;
  return true;
}

bool ParseI64Field(const bjson::Value& obj, std::string_view key, std::int64_t& out,
                   bool required = true) {
  const auto field = obj.find(key);
  if (!field) return !required;
  const auto val = field->int64();
  if (!val) return false;
  out = *val;
  return true;
}

bool ParseU32Field(const bjson::Value& obj, std::string_view key, std::uint32_t& out,
                   bool required = true) {
  std::uint64_t wide = 0;
  if (!ParseU64Field(obj, key, wide, required)) return false;
  if (wide > std::numeric_limits<std::uint32_t>::max()) return false;
  out = static_cast<std::uint32_t>(wide);
  return true;
}

bool ParseStringArrayField(const bjson::Value& obj, std::string_view key,
                           std::vector<std::string>& out) {
  const auto field = obj.find(key);
  if (!field) return true;
  if (!field->is_array()) return false;
  out.clear();
  out.reserve(field->size());
  for (std::size_t i = 0; i < field->size(); ++i) {
    const auto elem = field->at(i);
    if (!elem.is_string()) return false;
    out.emplace_back(elem.string());
  }
  return true;
}

bool ParseEntryObject(const bjson::Value& obj, ModelIndexEntry& out) {
  if (!obj.is_object()) return false;
  if (!ParseStringField(obj, "artifact_id", out.key.artifact_id) ||
      !ParseStringField(obj, "content_sha256", out.key.content_sha256) ||
      !ParseStringField(obj, "build_id", out.key.build_id) ||
      !ParseStringField(obj, "profile", out.key.profile) ||
      !ParseStringField(obj, "platform_capabilities_digest",
                        out.key.platform_capabilities_digest)) {
    return false;
  }
  std::string status_str;
  if (!ParseStringField(obj, "support_status", status_str)) return false;
  if (status_str == "supported") {
    out.support_status = SupportStatus::kSupported;
  } else if (status_str == "unsupported") {
    out.support_status = SupportStatus::kUnsupported;
  } else {
    return false;
  }
  if (!ParseStringField(obj, "unsupported_reason", out.unsupported_reason, false) ||
      !ParseStringField(obj, "architecture", out.architecture, false) ||
      !ParseStringField(obj, "container", out.container, false) ||
      !ParseStringField(obj, "pipeline", out.pipeline, false) ||
      !ParseStringArrayField(obj, "modalities", out.modalities) ||
      !ParseU32Field(obj, "context_length", out.context_length, false) ||
      !ParseU64Field(obj, "parameter_count", out.parameter_count, false) ||
      !ParseU64Field(obj, "weight_bytes", out.weight_bytes, false) ||
      !ParseStringField(obj, "template_hash", out.template_hash, false) ||
      !ParseStringArrayField(obj, "operations", out.operations) ||
      !ParseU32Field(obj, "resource_count", out.resource_count, false) ||
      !ParseU32Field(obj, "group_count", out.group_count, false) ||
      !ParseU32Field(obj, "shard_count", out.shard_count, false) ||
      !ParseU64Field(obj, "estimated_detail_bytes", out.estimated_detail_bytes, false) ||
      !ParseU64Field(obj, "estimated_plan_bytes", out.estimated_plan_bytes, false) ||
      !ParseU64Field(obj, "manifest_size", out.fingerprint.manifest_size, false) ||
      !ParseI64Field(obj, "manifest_mtime_ns", out.fingerprint.manifest_mtime_ns, false) ||
      !ParseU64Field(obj, "index_size", out.fingerprint.index_size, false) ||
      !ParseI64Field(obj, "index_mtime_ns", out.fingerprint.index_mtime_ns, false)) {
    return false;
  }
  return !out.key.artifact_id.empty();
}

}  // namespace

std::string_view SupportStatusName(SupportStatus status) {
  switch (status) {
    case SupportStatus::kSupported:
      return "supported";
    case SupportStatus::kUnsupported:
      return "unsupported";
  }
  return "unsupported";
}

std::string_view RegistrationStateName(ModelRegistrationState state) {
  switch (state) {
    case ModelRegistrationState::kPendingRegistration:
      return "pending_registration";
    case ModelRegistrationState::kRegistered:
      return "registered";
    case ModelRegistrationState::kUnsupported:
      return "unsupported";
    case ModelRegistrationState::kFailed:
      return "failed";
  }
  return "failed";
}

ModelIndexEnvironment CurrentModelIndexEnvironment(std::string_view profile) {
  const std::string device = providers::DeviceIdentity("/");
  const std::string caps_digest = base::ToHex(base::Sha256().Update(device).Finish());
  return ModelIndexEnvironment{
      .build_id = BuildIdentity(),
      .profile = std::string(profile),
      .platform_capabilities_digest = caps_digest,
  };
}

std::uint64_t ModelIndexEntry::EstimatedMemoryBytes() const {
  std::uint64_t bytes = sizeof(ModelIndexEntry);
  bytes += key.artifact_id.capacity() + key.content_sha256.capacity() + key.build_id.capacity() +
           key.profile.capacity() + key.platform_capabilities_digest.capacity();
  bytes += unsupported_reason.capacity() + architecture.capacity() + container.capacity() +
           pipeline.capacity() + template_hash.capacity();
  bytes += modalities.capacity() * sizeof(std::string);
  for (const auto& m : modalities) bytes += m.capacity();
  bytes += operations.capacity() * sizeof(std::string);
  for (const auto& op : operations) bytes += op.capacity();
  return bytes;
}

std::expected<ShallowArtifactSummary, std::string> ShallowCheckArtifact(
    const fs::path& artifact_root, std::optional<std::string_view> expected_id) {
  fs::path root = artifact_root;
  while (root.has_relative_path() && !root.has_filename()) {
    root = root.parent_path();
  }
  const std::string want_id = expected_id ? std::string(*expected_id) : root.filename().string();
  if (!IsLowerHex64(want_id)) {
    return std::unexpected(std::format("artifact directory name '{}' is not a 64-hex ID", want_id));
  }

  const int root_fd = ::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (root_fd < 0) {
    return std::unexpected(
        std::format("cannot open artifact directory {}: {}", root.string(), std::strerror(errno)));
  }
  struct FdGuard {
    int fd = -1;
    ~FdGuard() {
      if (fd >= 0) (void)::close(fd);
    }
  } root_guard{root_fd};

  std::map<std::string, StatEntry, std::less<>> present;
  std::size_t budget = artifact::kMaxDirectoryEntries;
  auto subdirs = ScanArtifactSubdir(root_fd, "", present, budget);
  if (!subdirs) return std::unexpected(subdirs.error());

  for (const std::string& sub : *subdirs) {
    if (sub != "data" && sub != "meta") {
      return std::unexpected(std::format("unexpected directory '{}' in artifact", sub));
    }
    const int sub_fd =
        ::openat(root_fd, sub.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (sub_fd < 0) {
      return std::unexpected(
          std::format("cannot open {}/ in artifact: {}", sub, std::strerror(errno)));
    }
    FdGuard sub_guard{sub_fd};
    auto nested = ScanArtifactSubdir(sub_fd, sub + "/", present, budget);
    if (!nested) return std::unexpected(nested.error());
    if (!nested->empty()) {
      return std::unexpected(std::format("unexpected nested directory inside {}/", sub));
    }
  }

  const auto manifest_stat = present.find("manifest.json");
  if (manifest_stat == present.end()) {
    return std::unexpected("manifest.json missing from artifact");
  }
  if (!present.contains(std::string(artifact::kContentRecord))) {
    return std::unexpected("content.sha256 missing from artifact");
  }

  auto manifest_read = ReadRegularFileAt(root_fd, "manifest.json", artifact::kMaxManifestBytes);
  if (!manifest_read) return std::unexpected(manifest_read.error());

  auto content_read =
      ReadRegularFileAt(root_fd, std::string(artifact::kContentRecord).c_str(), 128);
  if (!content_read) return std::unexpected(content_read.error());

  auto doc = artifact::json::Parse(manifest_read->content, false);
  if (!doc) {
    return std::unexpected(std::format("invalid manifest.json: {}", doc.error().ToString()));
  }
  if (!doc->canonical()) {
    return std::unexpected("manifest.json is not canonical JSON");
  }
  const auto m = doc->root();
  if (!m.is_object()) {
    return std::unexpected("manifest.json root is not an object");
  }

  const auto fmt = m.find("format");
  const auto ver = m.find("format_version");
  if (!fmt || !fmt->is_string() || fmt->string() != "llmp-artifact") {
    return std::unexpected("unsupported artifact format");
  }
  if (!ver || !ver->integer() || *ver->integer() != artifact::kFormatVersion) {
    return std::unexpected("unsupported artifact format_version");
  }

  const auto stable_id = artifact::StableId(m);
  const auto partition = artifact::ReadIdentityPartition(m);
  const std::string content_hex = artifact::ContentDigestHex(m);
  auto coverage = m.find("coverage");
  if (coverage && (partition || !coverage->is_string() || coverage->string().empty() ||
                   coverage->string().find_first_not_of("01") != std::string_view::npos))
    return std::unexpected("invalid cell coverage");
  if (!stable_id ||
      (partition || (coverage && want_id == content_hex) ? content_hex : *stable_id) != want_id) {
    return std::unexpected("artifact directory name does not match manifest identity digest");
  }
  if (content_read->content != artifact::ContentRecord(content_hex)) {
    return std::unexpected("content.sha256 does not match manifest content digest");
  }

  const auto model = m.find("model");
  if (!model || !model->is_object()) {
    return std::unexpected("manifest.json missing model object");
  }
  const auto arch = model->find("architecture");
  const auto container = model->find("container");
  const auto experts = model->find("expert_count");
  if (!arch || !arch->is_string() || !container || !container->is_string() || !experts ||
      !experts->integer() || *experts->integer() < 0 ||
      *experts->integer() > std::numeric_limits<std::uint32_t>::max()) {
    return std::unexpected("manifest.json model fields invalid");
  }

  const auto files_val = m.find("files");
  if (!files_val || !files_val->is_array() || files_val->size() < 2) {
    return std::unexpected("manifest.json files list invalid");
  }

  std::set<std::string, std::less<>> expected_files;
  expected_files.emplace("manifest.json");
  expected_files.emplace(std::string(artifact::kContentRecord));

  std::uint32_t shard_count = 0;
  std::uint64_t total_shard_bytes = 0;
  bool has_index = false;
  std::size_t cell = 0;
  for (std::size_t i = 0; i < files_val->size(); ++i) {
    const auto f = files_val->at(i);
    if (!f.is_object()) return std::unexpected("manifest.json file entry is not an object");
    const auto fpath = f.find("path");
    const auto frole = f.find("role");
    const auto fbytes = f.find("bytes");
    if (!fpath || !fpath->is_string() || !frole || !frole->is_string() || !fbytes ||
        !fbytes->integer() || *fbytes->integer() < 0) {
      return std::unexpected("manifest.json file entry missing required fields");
    }
    const std::string path_str(fpath->string());
    if (coverage && frole->string() == "shard") {
      if (cell >= coverage->string().size() ||
          path_str != std::format("data/{:05}.safetensors", cell))
        return std::unexpected("invalid cell shard");
      if (coverage->string()[cell++] == '0') continue;
    }
    const auto listed_bytes = static_cast<std::uint64_t>(*fbytes->integer());
    if (!expected_files.insert(path_str).second) {
      return std::unexpected(std::format("duplicate file '{}' in manifest.json", path_str));
    }
    const auto found = present.find(path_str);
    if (found == present.end()) {
      return std::unexpected(std::format("listed file '{}' missing from artifact", path_str));
    }
    if (found->second.size != listed_bytes) {
      return std::unexpected(std::format("file '{}' size mismatch (got {}, manifest lists {})",
                                         path_str, found->second.size, listed_bytes));
    }
    if (frole->string() == "index") {
      if (path_str != "index.json") {
        return std::unexpected("index role must name index.json");
      }
      has_index = true;
    } else if (frole->string() == "shard") {
      ++shard_count;
      if (__builtin_add_overflow(total_shard_bytes, listed_bytes, &total_shard_bytes)) {
        return std::unexpected("shard bytes overflow");
      }
    }
  }
  if (coverage && coverage->string().size() != cell)
    return std::unexpected("invalid coverage length");
  if (!has_index) {
    return std::unexpected("manifest.json lists no index.json");
  }
  if (present.size() != expected_files.size()) {
    return std::unexpected("artifact contains unexpected extra files");
  }

  const auto index_stat = present.find("index.json");
  if (index_stat == present.end()) {
    return std::unexpected("index.json missing from artifact");
  }

  return ShallowArtifactSummary{
      .partition = partition,
      .artifact_id = want_id,
      .content_sha256 = content_hex,
      .architecture = std::string(arch->string()),
      .container = std::string(container->string()),
      .expert_count = static_cast<std::uint32_t>(*experts->integer()),
      .shard_count = shard_count,
      .total_shard_bytes = total_shard_bytes,
      .fingerprint =
          ModelIndexFingerprint{
              .manifest_size = manifest_read->stat.size,
              .manifest_mtime_ns = manifest_read->stat.mtime_ns,
              .index_size = index_stat->second.size,
              .index_mtime_ns = index_stat->second.mtime_ns,
          },
  };
}

// --------------------------------------------------------- ModelIndexCache

ModelIndexCache::LoadResult ModelIndexCache::Load(const fs::path& state_dir) {
  LoadResult result;
  if (state_dir.empty()) {
    result.note = "no state directory configured";
    return result;
  }
  const int dir_fd = ::open(state_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dir_fd < 0) {
    if (errno == ENOENT) {
      result.note = "no existing model index cache";
      return result;
    }
    result.discarded_corrupt = true;
    result.note =
        std::format("discarded unreadable model index cache directory: {}", std::strerror(errno));
    return result;
  }
  auto raw = platform::ReadPrivateFile(dir_fd, std::string(kModelIndexCacheFilename).c_str(),
                                       kMaxModelIndexCacheBytes);
  (void)::close(dir_fd);
  if (!raw) {
    if (raw.error() == ENOENT) {
      result.note = "no existing model index cache";
      return result;
    }
    result.discarded_corrupt = true;
    result.note =
        std::format("discarded unreadable model index cache: {}", std::strerror(raw.error()));
    return result;
  }

  bjson::Limits limits;
  limits.max_bytes = kMaxModelIndexCacheBytes;
  limits.max_depth = 8;
  limits.max_values = std::size_t{1} << 20U;
  limits.max_string_bytes = kMaxModelIndexCacheBytes;
  auto doc = bjson::Parse(*raw, limits);
  if (!doc) {
    result.discarded_corrupt = true;
    result.note = std::format("discarded corrupt model index cache: {}", doc.error().ToString());
    return result;
  }

  const auto root = doc->root();
  if (!root.is_object()) {
    result.discarded_corrupt = true;
    result.note = "discarded model index cache: root is not an object";
    return result;
  }
  const auto fmt = root.find("format");
  if (!fmt || !fmt->is_string() || fmt->string() != kModelIndexCacheFormat) {
    result.discarded_corrupt = true;
    result.note = "discarded model index cache: format version mismatch";
    return result;
  }
  const auto checksum = root.find("checksum");
  const auto entries_val = root.find("entries");
  if (!checksum || !checksum->is_string() || !entries_val || !entries_val->is_array()) {
    result.discarded_corrupt = true;
    result.note = "discarded model index cache: missing checksum or entries";
    return result;
  }

  ModelIndexCache loaded;
  for (std::size_t i = 0; i < entries_val->size(); ++i) {
    ModelIndexEntry entry;
    if (!ParseEntryObject(entries_val->at(i), entry)) {
      result.discarded_corrupt = true;
      result.note = std::format("discarded model index cache: malformed entry {}", i);
      return result;
    }
    if (loaded.FindByArtifactId(entry.key.artifact_id) != nullptr) {
      result.discarded_corrupt = true;
      result.note = std::format("discarded model index cache: duplicate entry {}", i);
      return result;
    }
    loaded.Upsert(std::move(entry));
  }

  const std::string computed = EntriesChecksum(loaded.entries_);
  if (computed != checksum->string()) {
    result.discarded_corrupt = true;
    result.note = "discarded model index cache: checksum mismatch";
    return result;
  }

  result.cache = std::move(loaded);
  result.loaded_from_disk = true;
  result.note = std::format("loaded {} cached model index entries", result.cache.size());
  return result;
}

std::expected<void, std::string> ModelIndexCache::Save(const fs::path& state_dir) const {
  if (state_dir.empty()) {
    return {};
  }
  std::error_code ec;
  fs::create_directories(state_dir, ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot create state directory {}: {}", state_dir.string(), ec.message()));
  }

  const std::string checksum = EntriesChecksum(entries_);
  std::string out;
  out.reserve(256 + (entries_.size() * 512));
  out += "{\"format\":";
  AppendJsonString(out, kModelIndexCacheFormat);
  out += ",\"checksum\":";
  AppendJsonString(out, checksum);
  out += ",\"entries\":[";
  bool first = true;
  for (const auto& [id, e] : entries_) {
    if (!first) out.push_back(',');
    first = false;
    out.push_back('{');
    out += "\"artifact_id\":";
    AppendJsonString(out, e.key.artifact_id);
    out += ",\"content_sha256\":";
    AppendJsonString(out, e.key.content_sha256);
    out += ",\"build_id\":";
    AppendJsonString(out, e.key.build_id);
    out += ",\"profile\":";
    AppendJsonString(out, e.key.profile);
    out += ",\"platform_capabilities_digest\":";
    AppendJsonString(out, e.key.platform_capabilities_digest);
    out += ",\"support_status\":";
    AppendJsonString(out, SupportStatusName(e.support_status));
    out += ",\"unsupported_reason\":";
    AppendJsonString(out, e.unsupported_reason);
    out += ",\"architecture\":";
    AppendJsonString(out, e.architecture);
    out += ",\"container\":";
    AppendJsonString(out, e.container);
    out += ",\"pipeline\":";
    AppendJsonString(out, e.pipeline);
    out += ",\"modalities\":";
    AppendJsonStringArray(out, e.modalities);
    out += std::format(",\"context_length\":{}", e.context_length);
    out += std::format(",\"parameter_count\":{}", e.parameter_count);
    out += std::format(",\"weight_bytes\":{}", e.weight_bytes);
    out += ",\"template_hash\":";
    AppendJsonString(out, e.template_hash);
    out += ",\"operations\":";
    AppendJsonStringArray(out, e.operations);
    out += std::format(",\"resource_count\":{}", e.resource_count);
    out += std::format(",\"group_count\":{}", e.group_count);
    out += std::format(",\"shard_count\":{}", e.shard_count);
    out += std::format(",\"estimated_detail_bytes\":{}", e.estimated_detail_bytes);
    out += std::format(",\"estimated_plan_bytes\":{}", e.estimated_plan_bytes);
    out += std::format(",\"manifest_size\":{}", e.fingerprint.manifest_size);
    out += std::format(",\"manifest_mtime_ns\":{}", e.fingerprint.manifest_mtime_ns);
    out += std::format(",\"index_size\":{}", e.fingerprint.index_size);
    out += std::format(",\"index_mtime_ns\":{}", e.fingerprint.index_mtime_ns);
    out.push_back('}');
  }
  out += "]}\n";

  auto dir_fd = platform::OpenPrivateDirectory(-1, state_dir.c_str());
  if (!dir_fd) {
    return std::unexpected(std::format("cannot open state directory {}: {}", state_dir.string(),
                                       std::strerror(dir_fd.error())));
  }
  const auto written =
      platform::ReplacePrivateFile(*dir_fd, std::string(kModelIndexCacheFilename).c_str(), out);
  (void)::close(*dir_fd);
  if (!written) {
    return std::unexpected(
        std::format("cannot write model index cache: {}", std::strerror(written.error())));
  }
  return {};
}

const ModelIndexEntry* ModelIndexCache::Find(const ModelIndexCacheKey& key,
                                             const ModelIndexFingerprint& fingerprint) const {
  const auto it = entries_.find(key.artifact_id);
  if (it == entries_.end()) return nullptr;
  if (it->second.key != key) return nullptr;
  if (it->second.fingerprint != fingerprint) return nullptr;
  return &it->second;
}

const ModelIndexEntry* ModelIndexCache::FindByArtifactId(std::string_view artifact_id) const {
  const auto it = entries_.find(artifact_id);
  return it == entries_.end() ? nullptr : &it->second;
}

void ModelIndexCache::Upsert(ModelIndexEntry entry) {
  const std::string id = entry.key.artifact_id;
  entries_.insert_or_assign(id, std::move(entry));
}

std::size_t ModelIndexCache::Prune(const std::set<std::string>& present_artifact_ids,
                                   const ModelIndexEnvironment& current_env) {
  std::size_t removed = 0;
  for (auto it = entries_.begin(); it != entries_.end();) {
    const auto& k = it->second.key;
    const bool present = present_artifact_ids.contains(it->first);
    const bool env_match =
        k.build_id == current_env.build_id && k.profile == current_env.profile &&
        k.platform_capabilities_digest == current_env.platform_capabilities_digest;
    if (!present || !env_match) {
      it = entries_.erase(it);
      ++removed;
    } else {
      ++it;
    }
  }
  return removed;
}

std::uint64_t ModelIndexCache::EstimatedMemoryBytes() const {
  std::uint64_t total = sizeof(ModelIndexCache);
  for (const auto& [id, entry] : entries_) {
    total += id.capacity() + entry.EstimatedMemoryBytes() + 64;
  }
  return total;
}

std::vector<ModelIndexEntry> ModelIndexCache::entries() const {
  std::vector<ModelIndexEntry> out;
  out.reserve(entries_.size());
  for (const auto& [_, entry] : entries_) {
    out.push_back(entry);
  }
  return out;
}

// --------------------------------------------------- Registration & F detail

RegistrationRefusal PendingRegistrationError(std::string_view model_name,
                                             std::uint32_t retry_after_seconds) {
  return RegistrationRefusal{
      .error =
          api::Error{
              .status = 503,
              .type = "service_unavailable",
              .message = std::format("model '{}' is still registering; retry after {}s", model_name,
                                     retry_after_seconds),
              .param = "model",
              .code = "model_registration_pending",
          },
      .retry_after_seconds = retry_after_seconds,
  };
}

std::uint64_t EstimateDetailReservationBytes(const ModelIndexEntry& entry) {
  std::uint64_t base_bytes = entry.estimated_f_reservation_bytes();
  // Minimum floor derived from index size and resource/group counts if the
  // entry did not populate explicit estimates yet.
  std::uint64_t count_floor = 0;
  std::uint64_t index_term = 0;
  if (__builtin_mul_overflow(entry.fingerprint.index_size, std::uint64_t{4}, &index_term)) {
    index_term = std::numeric_limits<std::uint64_t>::max();
  }
  const std::uint64_t resource_term = static_cast<std::uint64_t>(entry.resource_count) * 512ULL;
  const std::uint64_t group_term = static_cast<std::uint64_t>(entry.group_count) * 256ULL;
  if (__builtin_add_overflow(index_term, resource_term, &count_floor) ||
      __builtin_add_overflow(count_floor, group_term, &count_floor)) {
    count_floor = std::numeric_limits<std::uint64_t>::max();
  }
  constexpr std::uint64_t kMinDetailReservation = std::uint64_t{64} << 10U;  // 64 KiB
  return std::max({base_bytes, count_floor, kMinDetailReservation});
}

std::expected<std::unique_ptr<DetailFReservation>, std::string> DetailFReservation::Acquire(
    catalog::Catalog& catalog, catalog::DomainId domain, std::uint64_t bytes,
    std::uint64_t f_budget_cap) {
  if (bytes == 0) {
    return std::unexpected("F detail reservation requires non-zero bytes");
  }
  const std::uint64_t current = catalog.OccupancyOf(domain).Total().value();
  if (f_budget_cap != 0 && (current > f_budget_cap || bytes > f_budget_cap - current)) {
    return std::unexpected(
        std::format("detail F reservation of {} bytes exceeds remaining F budget ({} / {} bytes)",
                    bytes, current, f_budget_cap));
  }
  auto extent = catalog.AddExtent({.domain = domain,
                                   .memory_class = catalog::MemoryClass::kRuntime,
                                   .recovery = catalog::Recovery::kPinned,
                                   .size = base::Bytes(bytes),
                                   .content = {}},
                                  true);
  if (!extent) {
    return std::unexpected("failed to catalog F reservation extent for model detail");
  }
  return std::unique_ptr<DetailFReservation>(new DetailFReservation(catalog, *extent, bytes));
}

DetailFReservation::~DetailFReservation() {
  if (catalog_ != nullptr && bytes_ != 0) {
    (void)catalog_->ReleasePinned(extent_);
    (void)catalog_->RemoveExtent(extent_);
  }
}

// -------------------------------------------------- ModelLifecycleRegistry

ModelLifecycleRegistry::DetailLease::~DetailLease() { Release(); }

ModelLifecycleRegistry::DetailLease::DetailLease(DetailLease&& other) noexcept
    : registry_(std::exchange(other.registry_, nullptr)),
      artifact_id_(std::move(other.artifact_id_)),
      scan_epoch_(std::exchange(other.scan_epoch_, 0)),
      generation_(std::exchange(other.generation_, 0)),
      rebuilt_(std::exchange(other.rebuilt_, false)),
      reserved_f_bytes_(std::exchange(other.reserved_f_bytes_, 0)),
      payload_(std::move(other.payload_)) {}

ModelLifecycleRegistry::DetailLease& ModelLifecycleRegistry::DetailLease::operator=(
    DetailLease&& other) noexcept {
  if (this != &other) {
    Release();
    registry_ = std::exchange(other.registry_, nullptr);
    artifact_id_ = std::move(other.artifact_id_);
    scan_epoch_ = std::exchange(other.scan_epoch_, 0);
    generation_ = std::exchange(other.generation_, 0);
    rebuilt_ = std::exchange(other.rebuilt_, false);
    reserved_f_bytes_ = std::exchange(other.reserved_f_bytes_, 0);
    payload_ = std::move(other.payload_);
  }
  return *this;
}

void ModelLifecycleRegistry::DetailLease::Release() {
  payload_.reset();
  if (registry_ != nullptr) {
    ModelLifecycleRegistry* reg = std::exchange(registry_, nullptr);
    reg->ReleaseLease(artifact_id_, scan_epoch_);
  }
}

ModelLifecycleRegistry::~ModelLifecycleRegistry() { Stop(); }

void ModelLifecycleRegistry::Stop() {
  std::lock_guard worker_lock(worker_mu_);
  if (worker_.joinable()) {
    worker_.request_stop();
    worker_.join();
  }
  std::lock_guard lock(mu_);
  background_running_ = false;
  cv_.notify_all();
}

void ModelLifecycleRegistry::ScanInstalled(const fs::path& installed_dir, const fs::path& state_dir,
                                           const ModelIndexEnvironment& env,
                                           std::span<const ArtifactTarget> targets) {
  Stop();
  const auto scan_start = SteadyClock::now();

  auto loaded = ModelIndexCache::Load(state_dir);

  std::vector<ArtifactTarget> scan_list;
  if (!targets.empty()) {
    scan_list.assign(targets.begin(), targets.end());
  } else if (!installed_dir.empty()) {
    if (auto names = platform::ListDirectory(installed_dir); names) {
      for (const std::string& name : *names) {
        if (!IsLowerHex64(name)) continue;
        std::error_code ec;
        if (fs::is_directory(installed_dir / name, ec) && !ec) {
          scan_list.push_back(ArtifactTarget{.alias = name, .artifact_id = name});
        }
      }
    }
  }

  std::set<std::string> present_ids;
  for (const auto& t : scan_list) {
    present_ids.insert(t.artifact_id);
  }
  const std::size_t pruned = loaded.cache.Prune(present_ids, env);

  std::lock_guard lock(mu_);
  ++scan_epoch_;
  installed_dir_ = installed_dir;
  state_dir_ = state_dir;
  env_ = env;
  cache_ = std::move(loaded.cache);
  cache_loaded_from_disk_ = loaded.loaded_from_disk;
  cache_discarded_corrupt_ = loaded.discarded_corrupt;
  cache_dirty_ = pruned > 0;
  records_.clear();
  alias_to_id_.clear();
  pending_queue_.clear();
  telemetry_ = ModelLifecycleTelemetry{};
  telemetry_.pruned_entries = pruned;

  for (const auto& target : scan_list) {
    const std::string alias = target.alias.empty() ? target.artifact_id : target.alias;
    if (records_.contains(target.artifact_id)) {
      alias_to_id_[alias] = target.artifact_id;
      continue;
    }

    ++telemetry_.total_artifacts;
    ModelRecord rec;
    rec.alias = alias;
    rec.artifact_id = target.artifact_id;
    rec.artifact_path = installed_dir / target.artifact_id;

    auto shallow = ShallowCheckArtifact(rec.artifact_path, rec.artifact_id);
    if (!shallow) {
      rec.state = ModelRegistrationState::kFailed;
      rec.error = shallow.error();
      ++telemetry_.shallow_failures;
    } else {
      rec.shallow = std::move(*shallow);
      const ModelIndexCacheKey key{
          .artifact_id = rec.shallow->artifact_id,
          .content_sha256 = rec.shallow->content_sha256,
          .build_id = env_.build_id,
          .profile = env_.profile,
          .platform_capabilities_digest = env_.platform_capabilities_digest,
      };
      if (const ModelIndexEntry* hit = cache_.Find(key, rec.shallow->fingerprint)) {
        rec.entry = *hit;
        rec.state = hit->support_status == SupportStatus::kSupported
                        ? ModelRegistrationState::kRegistered
                        : ModelRegistrationState::kUnsupported;
        if (rec.state == ModelRegistrationState::kUnsupported) {
          rec.error = hit->unsupported_reason;
        }
        ++telemetry_.cache_hits;
      } else {
        rec.state = ModelRegistrationState::kPendingRegistration;
        pending_queue_.push_back(rec.artifact_id);
        ++telemetry_.cache_misses;
      }
    }

    alias_to_id_[rec.alias] = rec.artifact_id;
    records_.insert_or_assign(rec.artifact_id, std::move(rec));
  }

  const auto scan_end = SteadyClock::now();
  telemetry_.startup_scan_ms = ElapsedMs(scan_start, scan_end);
  UpdateTelemetryLocked();
  cv_.notify_all();
}

void ModelLifecycleRegistry::StartBackgroundRegistration(RegistrarFn registrar) {
  std::lock_guard worker_lock(worker_mu_);
  if (worker_.joinable()) {
    worker_.request_stop();
    worker_.join();
  }
  std::vector<std::string> queue;
  {
    std::lock_guard lock(mu_);
    if (pending_queue_.empty() || !registrar) {
      background_running_ = false;
      cv_.notify_all();
      return;
    }
    queue = pending_queue_;
    background_running_ = true;
  }

  worker_ = std::jthread(
      [this, registrar = std::move(registrar), queue = std::move(queue)](std::stop_token stop) {
        bool any_updated = false;
        for (const std::string& id : queue) {
          if (stop.stop_requested()) break;

          std::string alias;
          fs::path path;
          ShallowArtifactSummary shallow;
          ModelIndexEnvironment env;
          {
            std::lock_guard lock(mu_);
            const auto it = records_.find(id);
            if (it == records_.end() ||
                it->second.state != ModelRegistrationState::kPendingRegistration ||
                !it->second.shallow) {
              continue;
            }
            alias = it->second.alias;
            path = it->second.artifact_path;
            shallow = *it->second.shallow;
            env = env_;
          }

          auto result = registrar(alias, path, shallow, env);

          {
            std::lock_guard lock(mu_);
            const auto it = records_.find(id);
            if (it != records_.end()) {
              if (!result) {
                it->second.state = ModelRegistrationState::kFailed;
                it->second.error = result.error();
                ++telemetry_.background_failed;
              } else {
                ModelIndexEntry entry = std::move(*result);
                entry.key.artifact_id = shallow.artifact_id;
                entry.key.content_sha256 = shallow.content_sha256;
                entry.key.build_id = env.build_id;
                entry.key.profile = env.profile;
                entry.key.platform_capabilities_digest = env.platform_capabilities_digest;
                entry.fingerprint = shallow.fingerprint;
                it->second.state = entry.support_status == SupportStatus::kSupported
                                       ? ModelRegistrationState::kRegistered
                                       : ModelRegistrationState::kUnsupported;
                it->second.error = entry.unsupported_reason;
                it->second.entry = entry;
                cache_.Upsert(std::move(entry));
                cache_dirty_ = true;
                any_updated = true;
                if (it->second.state == ModelRegistrationState::kRegistered) {
                  ++telemetry_.background_registered;
                } else {
                  ++telemetry_.background_unsupported;
                }
              }
              std::erase(pending_queue_, id);
              UpdateTelemetryLocked();
            }
          }
        }

        if (any_updated && !stop.stop_requested()) {
          std::ignore = SaveCache();
        }

        {
          std::lock_guard lock(mu_);
          background_running_ = false;
          cv_.notify_all();
        }
      });
}

void ModelLifecycleRegistry::WaitForBackgroundRegistration() {
  std::unique_lock lock(mu_);
  cv_.wait(lock, [this] { return !background_running_; });
}

void ModelLifecycleRegistry::RecordRegisteredEntry(std::string_view alias, ModelIndexEntry entry) {
  std::lock_guard lock(mu_);
  const std::string id = entry.key.artifact_id;
  auto& rec = records_[id];
  if (rec.artifact_id.empty()) {
    rec.artifact_id = id;
    rec.artifact_path = installed_dir_ / id;
  }
  if (!alias.empty()) {
    rec.alias = std::string(alias);
    alias_to_id_[rec.alias] = id;
  }
  rec.state = entry.support_status == SupportStatus::kSupported
                  ? ModelRegistrationState::kRegistered
                  : ModelRegistrationState::kUnsupported;
  rec.error = entry.unsupported_reason;
  rec.entry = entry;
  cache_.Upsert(std::move(entry));
  cache_dirty_ = true;
  std::erase(pending_queue_, id);
  UpdateTelemetryLocked();
}

std::expected<void, std::string> ModelLifecycleRegistry::SaveCache() const {
  std::lock_guard save_lock(save_mu_);
  ModelIndexCache snapshot;
  fs::path dir;
  {
    std::lock_guard lock(mu_);
    snapshot = cache_;
    dir = state_dir_;
  }
  return snapshot.Save(dir);
}

ModelLifecycleRegistry::ModelRecord* ModelLifecycleRegistry::FindRecordLocked(
    std::string_view name_or_id) {
  if (const auto it = records_.find(name_or_id); it != records_.end()) {
    return &it->second;
  }
  if (const auto alias_it = alias_to_id_.find(name_or_id); alias_it != alias_to_id_.end()) {
    if (const auto it = records_.find(alias_it->second); it != records_.end()) {
      return &it->second;
    }
  }
  return nullptr;
}

const ModelLifecycleRegistry::ModelRecord* ModelLifecycleRegistry::FindRecordLocked(
    std::string_view name_or_id) const {
  if (const auto it = records_.find(name_or_id); it != records_.end()) {
    return &it->second;
  }
  if (const auto alias_it = alias_to_id_.find(name_or_id); alias_it != alias_to_id_.end()) {
    if (const auto it = records_.find(alias_it->second); it != records_.end()) {
      return &it->second;
    }
  }
  return nullptr;
}

bool ModelLifecycleRegistry::Contains(std::string_view name_or_id) const {
  std::lock_guard lock(mu_);
  return FindRecordLocked(name_or_id) != nullptr;
}

ModelRegistrationState ModelLifecycleRegistry::StateOf(std::string_view name_or_id) const {
  std::lock_guard lock(mu_);
  const auto* rec = FindRecordLocked(name_or_id);
  return rec ? rec->state : ModelRegistrationState::kFailed;
}

std::optional<std::string> ModelLifecycleRegistry::ErrorOf(std::string_view name_or_id) const {
  std::lock_guard lock(mu_);
  const auto* rec = FindRecordLocked(name_or_id);
  if (!rec || rec->error.empty()) return std::nullopt;
  return rec->error;
}

std::optional<ModelIndexEntry> ModelLifecycleRegistry::EntryOf(std::string_view name_or_id) const {
  std::lock_guard lock(mu_);
  const auto* rec = FindRecordLocked(name_or_id);
  if (!rec) return std::nullopt;
  return rec->entry;
}

std::optional<ShallowArtifactSummary> ModelLifecycleRegistry::ShallowOf(
    std::string_view name_or_id) const {
  std::lock_guard lock(mu_);
  const auto* rec = FindRecordLocked(name_or_id);
  if (!rec) return std::nullopt;
  return rec->shallow;
}

std::optional<RegistrationRefusal> ModelLifecycleRegistry::CheckRegistrationReady(
    std::string_view name_or_id) const {
  std::lock_guard lock(mu_);
  const auto* rec = FindRecordLocked(name_or_id);
  if (!rec) {
    return RegistrationRefusal{
        .error = api::Error{.status = 404,
                            .type = "invalid_request_error",
                            .message = std::format("model '{}' not found", name_or_id),
                            .param = "model",
                            .code = "model_not_found"},
        .retry_after_seconds = 0,
    };
  }
  switch (rec->state) {
    case ModelRegistrationState::kRegistered:
      return std::nullopt;
    case ModelRegistrationState::kPendingRegistration:
      return PendingRegistrationError(rec->alias);
    case ModelRegistrationState::kUnsupported:
      return RegistrationRefusal{
          .error = api::Error{.status = 400,
                              .type = "invalid_request_error",
                              .message = std::format("model '{}' is unsupported: {}", rec->alias,
                                                     rec->error),
                              .param = "model",
                              .code = "model_unsupported"},
          .retry_after_seconds = 0,
      };
    case ModelRegistrationState::kFailed:
      return RegistrationRefusal{
          .error = api::Error{.status = 503,
                              .type = "service_unavailable",
                              .message = std::format("model '{}' failed registration: {}",
                                                     rec->alias, rec->error),
                              .param = "model",
                              .code = "model_registration_failed"},
          .retry_after_seconds = 0,
      };
  }
  return std::nullopt;
}

std::expected<ModelLifecycleRegistry::DetailLease, RegistrationRefusal>
ModelLifecycleRegistry::AcquireDetail(std::string_view name_or_id, catalog::Catalog& catalog,
                                      catalog::DomainId domain, std::uint64_t f_budget_cap,
                                      const DetailBuilderFn& builder) {
  std::unique_lock lock(mu_);
  for (;;) {
    ModelRecord* rec = FindRecordLocked(name_or_id);
    if (!rec) {
      return std::unexpected(RegistrationRefusal{
          .error = api::Error{.status = 404,
                              .type = "invalid_request_error",
                              .message = std::format("model '{}' not found", name_or_id),
                              .param = "model",
                              .code = "model_not_found"},
          .retry_after_seconds = 0,
      });
    }
    if (rec->state == ModelRegistrationState::kPendingRegistration) {
      return std::unexpected(PendingRegistrationError(rec->alias));
    }
    if (rec->state == ModelRegistrationState::kUnsupported) {
      return std::unexpected(RegistrationRefusal{
          .error = api::Error{.status = 400,
                              .type = "invalid_request_error",
                              .message = std::format("model '{}' is unsupported: {}", rec->alias,
                                                     rec->error),
                              .param = "model",
                              .code = "model_unsupported"},
          .retry_after_seconds = 0,
      });
    }
    if (rec->state == ModelRegistrationState::kFailed || !rec->entry) {
      return std::unexpected(RegistrationRefusal{
          .error = api::Error{.status = 503,
                              .type = "service_unavailable",
                              .message = std::format("model '{}' is unavailable: {}", rec->alias,
                                                     rec->error),
                              .param = "model",
                              .code = "model_registration_failed"},
          .retry_after_seconds = 0,
      });
    }

    if (rec->detail_building) {
      cv_.wait(lock);
      continue;
    }

    if (rec->detail_payload && rec->f_reservation) {
      ++rec->active_refs;
      return DetailLease(this, rec->artifact_id, scan_epoch_, rec->detail_generation, false,
                         rec->f_reservation->bytes(), rec->detail_payload);
    }

    if (!builder) {
      return std::unexpected(RegistrationRefusal{
          .error = api::Error{.status = 503,
                              .type = "service_unavailable",
                              .message = std::format("model '{}' detail builder is not configured",
                                                     rec->alias),
                              .param = "model",
                              .code = "detail_build_failed"},
          .retry_after_seconds = 0,
      });
    }

    const std::uint64_t f_bytes = EstimateDetailReservationBytes(*rec->entry);
    auto reservation = DetailFReservation::Acquire(catalog, domain, f_bytes, f_budget_cap);
    if (!reservation) {
      return std::unexpected(RegistrationRefusal{
          .error = api::Error{.status = 503,
                              .type = "service_unavailable",
                              .message = reservation.error(),
                              .param = "model",
                              .code = "capacity_refused"},
          .retry_after_seconds = kPendingRegistrationRetryAfterSeconds,
      });
    }

    const std::uint64_t my_epoch = scan_epoch_;
    const std::string artifact_id = rec->artifact_id;
    const std::string alias = rec->alias;
    const ModelIndexEntry entry_copy = *rec->entry;
    rec->detail_building = true;
    lock.unlock();

    const auto build_start = SteadyClock::now();
    auto built = builder(entry_copy, f_bytes);
    const auto build_end = SteadyClock::now();

    lock.lock();
    ModelRecord* post_rec = nullptr;
    if (scan_epoch_ == my_epoch) {
      if (const auto it = records_.find(artifact_id); it != records_.end()) {
        post_rec = &it->second;
        post_rec->detail_building = false;
      }
    }
    cv_.notify_all();

    if (!built || !*built) {
      // Destroy any payload before reservation releases its F catalog extent.
      if (built) built->reset();
      reservation->reset();
      const std::string reason = !built ? built.error() : "detail builder returned null payload";
      return std::unexpected(RegistrationRefusal{
          .error = api::Error{.status = 503,
                              .type = "service_unavailable",
                              .message =
                                  std::format("model '{}' detail build failed: {}", alias, reason),
                              .param = "model",
                              .code = "detail_build_failed"},
          .retry_after_seconds = 0,
      });
    }

    if (post_rec == nullptr || post_rec->state != ModelRegistrationState::kRegistered) {
      built->reset();
      reservation->reset();
      return std::unexpected(RegistrationRefusal{
          .error = api::Error{.status = 503,
                              .type = "service_unavailable",
                              .message = std::format(
                                  "model '{}' became unavailable during detail build", alias),
                              .param = "model",
                              .code = "model_registration_failed"},
          .retry_after_seconds = 0,
      });
    }

    ++post_rec->detail_generation;
    post_rec->f_reservation = std::move(*reservation);
    post_rec->detail_payload = std::move(*built);
    ++post_rec->active_refs;

    const double build_ms = ElapsedMs(build_start, build_end);
    ++telemetry_.detail_builds;
    telemetry_.last_cold_detail_build_ms = build_ms;
    telemetry_.total_cold_detail_build_ms += build_ms;
    UpdateTelemetryLocked();

    return DetailLease(this, post_rec->artifact_id, my_epoch, post_rec->detail_generation, true,
                       post_rec->f_reservation->bytes(), post_rec->detail_payload);
  }
}

void ModelLifecycleRegistry::ReleaseLease(const std::string& artifact_id,
                                          std::uint64_t scan_epoch) {
  std::lock_guard lock(mu_);
  if (scan_epoch_ != scan_epoch) return;
  if (const auto it = records_.find(artifact_id); it != records_.end()) {
    if (it->second.active_refs > 0) {
      --it->second.active_refs;
    }
  }
}

void ModelLifecycleRegistry::SetResidentChunks(std::string_view name_or_id, bool has_resident) {
  std::lock_guard lock(mu_);
  if (auto* rec = FindRecordLocked(name_or_id)) {
    rec->has_resident_chunks = has_resident;
  }
}

std::uint64_t ModelLifecycleRegistry::DropIdleDetail(std::string_view name_or_id) {
  std::lock_guard lock(mu_);
  auto* rec = FindRecordLocked(name_or_id);
  if (!rec || !rec->detail_payload || !rec->f_reservation) return 0;
  if (rec->active_refs > 0 || rec->has_resident_chunks) return 0;

  const std::uint64_t freed = rec->f_reservation->bytes();
  // Destroy payload before releasing its F reservation.
  rec->detail_payload.reset();
  rec->f_reservation.reset();
  ++telemetry_.detail_drops;
  UpdateTelemetryLocked();
  return freed;
}

std::uint64_t ModelLifecycleRegistry::DropAllIdleDetails() {
  std::lock_guard lock(mu_);
  std::uint64_t freed_total = 0;
  for (auto& [_, rec] : records_) {
    if (!rec.detail_payload || !rec.f_reservation) continue;
    if (rec.active_refs > 0 || rec.has_resident_chunks) continue;
    freed_total += rec.f_reservation->bytes();
    rec.detail_payload.reset();
    rec.f_reservation.reset();
    ++telemetry_.detail_drops;
  }
  if (freed_total > 0) {
    UpdateTelemetryLocked();
  }
  return freed_total;
}

bool ModelLifecycleRegistry::HasDetail(std::string_view name_or_id) const {
  std::lock_guard lock(mu_);
  const auto* rec = FindRecordLocked(name_or_id);
  return rec != nullptr && rec->detail_payload != nullptr && rec->f_reservation != nullptr;
}

std::uint64_t ModelLifecycleRegistry::DetailGeneration(std::string_view name_or_id) const {
  std::lock_guard lock(mu_);
  const auto* rec = FindRecordLocked(name_or_id);
  return rec ? rec->detail_generation : 0;
}

std::size_t ModelLifecycleRegistry::PendingCount() const {
  return pending_count_.load(std::memory_order_acquire);
}

bool ModelLifecycleRegistry::cache_loaded_from_disk() const {
  std::lock_guard lock(mu_);
  return cache_loaded_from_disk_;
}

bool ModelLifecycleRegistry::cache_discarded_corrupt() const {
  std::lock_guard lock(mu_);
  return cache_discarded_corrupt_;
}

ModelLifecycleTelemetry ModelLifecycleRegistry::telemetry() const {
  std::lock_guard lock(mu_);
  return telemetry_;
}

void ModelLifecycleRegistry::UpdateTelemetryLocked() {
  pending_count_.store(pending_queue_.size(), std::memory_order_release);
  telemetry_.compact_metadata_bytes = cache_.EstimatedMemoryBytes();
  std::uint64_t active_f = 0;
  for (const auto& [_, rec] : records_) {
    if (rec.f_reservation) {
      active_f += rec.f_reservation->bytes();
    }
  }
  telemetry_.active_detail_f_bytes = active_f;
}

}  // namespace llmp::runtime
