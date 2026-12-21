// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "install/hf_cache.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/sha256.h"
#include "install/archive_writer.h"
#include "install/hf_client.h"
#include "platform/files.h"

namespace llmp::install {
namespace {

bool IsHexLower(std::string_view s, std::size_t expected_len) {
  if (s.size() != expected_len) return false;
  return std::ranges::all_of(
      s, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

std::string LowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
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

std::string TrimAscii(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) {
    s.remove_prefix(1);
  }
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) {
    s.remove_suffix(1);
  }
  return std::string(s);
}

bool IsSafeRefName(std::string_view ref) {
  if (ref.empty() || ref.size() > 128) return false;
  if (ref == "." || ref == ".." || ref.find("..") != std::string_view::npos) return false;
  for (char c : ref) {
    const auto u = static_cast<unsigned char>(c);
    if (u <= 0x20 || u == 0x7F || c == '/' || c == '\\') return false;
  }
  return true;
}

bool IsWithinSubtree(const std::filesystem::path& candidate,
                     const std::filesystem::path& subtree) {
  auto c_it = candidate.begin();
  auto s_it = subtree.begin();
  for (; s_it != subtree.end(); ++s_it, ++c_it) {
    if (c_it == candidate.end() || *c_it != *s_it) {
      return false;
    }
  }
  return true;
}

std::string GgufVariantId(std::string_view path) {
  std::string_view id = path;
  if (EndsWithInsensitive(id, ".gguf")) {
    id.remove_suffix(5);
  }
  const std::size_t of_pos = id.rfind("-of-");
  if (of_pos != std::string_view::npos && of_pos >= 6) {
    const std::size_t dash = id.rfind('-', of_pos - 1);
    if (dash != std::string_view::npos && of_pos - dash == 6) {
      id = id.substr(0, dash);
    }
  }
  return std::string(id);
}

std::string RepoCacheDirName(std::string_view repo) {
  std::string name = "models--";
  for (char c : repo) {
    if (c == '/') {
      name.append("--");
    } else {
      name.push_back(c);
    }
  }
  return name;
}

std::optional<std::string> ResolveCommit(const std::filesystem::path& model_dir,
                                         std::string_view rev) {
  std::error_code ec;
  const std::filesystem::path snapshots_dir = model_dir / "snapshots";
  if (!std::filesystem::is_directory(snapshots_dir, ec) || ec) {
    return std::nullopt;
  }

  // Exact commit hash lookup.
  if (IsHexLower(rev, 40) && std::filesystem::is_directory(snapshots_dir / rev, ec) && !ec) {
    return std::string(rev);
  }

  // Named ref lookup (`refs/<rev>`).
  if (IsSafeRefName(rev)) {
    const std::filesystem::path ref_path = model_dir / "refs" / rev;
    if (auto ref_text = platform::ReadSmallFile(ref_path, 4096)) {
      const std::string commit = TrimAscii(*ref_text);
      if (IsHexLower(commit, 40) && std::filesystem::is_directory(snapshots_dir / commit, ec) &&
          !ec) {
        return commit;
      }
    }
  }

  // Prefix commit match (e.g. 8-char pinned short SHA in catalog entries).
  if (rev.size() >= 7 && rev.size() < 40 &&
      std::ranges::all_of(
          rev, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); })) {
    std::optional<std::string> match;
    for (const auto& entry : std::filesystem::directory_iterator(snapshots_dir, ec)) {
      if (ec) break;
      if (!entry.is_directory(ec) || ec) continue;
      const std::string name = entry.path().filename().string();
      if (IsHexLower(name, 40) && name.starts_with(rev)) {
        if (match.has_value()) {
          // Ambiguous short SHA prefix.
          return std::nullopt;
        }
        match = name;
      }
    }
    if (match) return match;
  }

  // Do not silently pick an arbitrary sole snapshot when refs/main is absent.
  return std::nullopt;
}

std::expected<std::string, std::string> HashFileSha256(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    return std::unexpected(
        std::format("cannot open '{}' for hashing: {}", path.string(), std::strerror(errno)));
  }
  base::Sha256 hasher;
  std::array<char, 65536> buf{};
  while (true) {
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(fd);
      return std::unexpected(
          std::format("read failed for '{}': {}", path.string(), std::strerror(err)));
    }
    if (n == 0) break;
    hasher.Update(std::string_view(buf.data(), static_cast<std::size_t>(n)));
  }
  ::close(fd);
  return base::ToHex(hasher.Finish());
}

std::expected<std::string, std::string> CopyRegularFileAtomic(
    const std::filesystem::path& src, const std::filesystem::path& dst,
    const std::optional<std::string>& expected_sha256) {
  std::error_code ec;
  std::filesystem::create_directories(dst.parent_path(), ec);
  if (ec) {
    return std::unexpected(std::format("cannot create directory '{}': {}",
                                       dst.parent_path().string(), ec.message()));
  }

  const int src_fd = ::open(src.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (src_fd < 0) {
    return std::unexpected(
        std::format("cannot open cache file '{}': {}", src.string(), std::strerror(errno)));
  }
  struct stat st{};
  if (::fstat(src_fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    const int err = errno;
    ::close(src_fd);
    return std::unexpected(
        std::format("cache file '{}' is not a regular file ({})", src.string(), std::strerror(err)));
  }

  const std::filesystem::path tmp =
      dst.parent_path() / std::format("{}.llmp-tmp.{}", dst.filename().string(), ::getpid());
  const int dst_fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0644);
  if (dst_fd < 0) {
    const int err = errno;
    ::close(src_fd);
    return std::unexpected(
        std::format("cannot create temp file '{}': {}", tmp.string(), std::strerror(err)));
  }

  base::Sha256 hasher;
  std::array<char, 65536> buf{};
  while (true) {
    const ssize_t n = ::read(src_fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      ::close(src_fd);
      ::close(dst_fd);
      std::filesystem::remove(tmp, ec);
      return std::unexpected(
          std::format("read failed for '{}': {}", src.string(), std::strerror(err)));
    }
    if (n == 0) break;
    const auto got = static_cast<std::size_t>(n);
    std::size_t off = 0;
    while (off < got) {
      const ssize_t w = ::write(dst_fd, buf.data() + off, got - off);
      if (w < 0) {
        if (errno == EINTR) continue;
        const int err = errno;
        ::close(src_fd);
        ::close(dst_fd);
        std::filesystem::remove(tmp, ec);
        return std::unexpected(
            std::format("write failed for '{}': {}", tmp.string(), std::strerror(err)));
      }
      off += static_cast<std::size_t>(w);
    }
    hasher.Update(std::string_view(buf.data(), got));
  }
  ::close(src_fd);

  const std::string actual_sha = base::ToHex(hasher.Finish());
  if (expected_sha256 && actual_sha != *expected_sha256) {
    ::close(dst_fd);
    std::filesystem::remove(tmp, ec);
    return std::unexpected(std::format("cache SHA-256 mismatch for '{}': got {}, expected {}",
                                       src.string(), actual_sha, *expected_sha256));
  }

  if (::fsync(dst_fd) != 0) {
    const int err = errno;
    ::close(dst_fd);
    std::filesystem::remove(tmp, ec);
    return std::unexpected(
        std::format("fsync failed for '{}': {}", tmp.string(), std::strerror(err)));
  }
  ::close(dst_fd);

  if (::rename(tmp.c_str(), dst.c_str()) != 0) {
    const int err = errno;
    std::filesystem::remove(tmp, ec);
    return std::unexpected(std::format("rename '{}' -> '{}' failed: {}", tmp.string(), dst.string(),
                                       std::strerror(err)));
  }
  return actual_sha;
}

}  // namespace

std::optional<std::filesystem::path> ResolveHfHubCacheDir(
    const std::optional<std::filesystem::path>& hf_home_override) {
  if (hf_home_override && !hf_home_override->empty()) {
    if (hf_home_override->filename() == "hub") {
      return *hf_home_override;
    }
    return *hf_home_override / "hub";
  }
  if (const char* hub = std::getenv("HUGGINGFACE_HUB_CACHE"); hub != nullptr && hub[0] != '\0') {
    return std::filesystem::path(hub);
  }
  if (const char* hf_home = std::getenv("HF_HOME"); hf_home != nullptr && hf_home[0] != '\0') {
    return std::filesystem::path(hf_home) / "hub";
  }
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0') {
    return std::filesystem::path(xdg) / "huggingface" / "hub";
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    return std::filesystem::path(home) / ".cache" / "huggingface" / "hub";
  }
  return std::nullopt;
}

std::optional<HfCacheSnapshot> FindHfCacheSnapshot(
    std::string_view repo, std::string_view rev,
    const std::optional<std::filesystem::path>& cache_dir_override) {
  if (!IsValidRepoId(repo)) {
    return std::nullopt;
  }
  std::optional<std::filesystem::path> cache_dir;
  if (cache_dir_override && !cache_dir_override->empty()) {
    cache_dir = *cache_dir_override;
  } else {
    cache_dir = ResolveHfHubCacheDir();
  }
  if (!cache_dir) {
    return std::nullopt;
  }

  std::error_code ec;
  const std::filesystem::path model_dir_raw = *cache_dir / RepoCacheDirName(repo);
  if (!std::filesystem::is_directory(model_dir_raw, ec) || ec) {
    return std::nullopt;
  }
  const std::filesystem::path model_dir = std::filesystem::canonical(model_dir_raw, ec);
  if (ec) {
    return std::nullopt;
  }

  const auto commit = ResolveCommit(model_dir, rev);
  if (!commit) {
    return std::nullopt;
  }

  ec.clear();
  const std::filesystem::path snapshot_dir =
      std::filesystem::canonical(model_dir / "snapshots" / *commit, ec);
  if (ec || !IsWithinSubtree(snapshot_dir, model_dir) ||
      !std::filesystem::is_directory(snapshot_dir, ec) || ec) {
    return std::nullopt;
  }
  std::filesystem::path blobs_dir;
  ec.clear();
  if (std::filesystem::is_directory(model_dir / "blobs", ec) && !ec) {
    blobs_dir = std::filesystem::canonical(model_dir / "blobs", ec);
    if (ec || !IsWithinSubtree(blobs_dir, model_dir)) {
      blobs_dir.clear();
    }
  }

  HfCacheSnapshot snapshot;
  snapshot.repo = std::string(repo);
  snapshot.commit = *commit;
  snapshot.snapshot_dir = snapshot_dir;

  // Iterate without following directory symlinks so cycles/escapes cannot occur.
  for (std::filesystem::recursive_directory_iterator it(
           snapshot_dir, std::filesystem::directory_options::skip_permission_denied, ec);
       it != std::filesystem::recursive_directory_iterator() && !ec; it.increment(ec)) {
    const std::filesystem::path entry_path = it->path();
    const auto lstat = std::filesystem::symlink_status(entry_path, ec);
    if (ec) continue;
    if (std::filesystem::is_directory(lstat) && !std::filesystem::is_symlink(lstat)) {
      continue;
    }
    if (!std::filesystem::is_regular_file(lstat) && !std::filesystem::is_symlink(lstat)) {
      continue;
    }

    // Use lexically_relative so symlinks (e.g. ../../blobs/<hash>) are NOT resolved before
    // computing the snapshot-relative filename.
    const std::filesystem::path rel = entry_path.lexically_relative(snapshot_dir);
    if (rel.empty()) continue;
    const std::string rel_str = rel.generic_string();
    if (!IsValidArchiveRelativePath(rel_str)) {
      continue;
    }

    // Safely resolve symlinks and confine target to snapshot_dir or blobs_dir.
    const std::filesystem::path resolved = std::filesystem::canonical(entry_path, ec);
    if (ec) {
      // Broken symlink: skip snapshot as incomplete.
      return std::nullopt;
    }
    const bool in_snapshot = IsWithinSubtree(resolved, snapshot_dir);
    const bool in_blobs = !blobs_dir.empty() && IsWithinSubtree(resolved, blobs_dir);
    if (!in_snapshot && !in_blobs) {
      // Symlink escaped this repo's cache subtree: refuse for safety.
      return std::nullopt;
    }
    const auto rst = std::filesystem::status(resolved, ec);
    if (ec || !std::filesystem::is_regular_file(rst)) {
      return std::nullopt;
    }
    const std::uint64_t fsize = std::filesystem::file_size(resolved, ec);
    if (ec) {
      return std::nullopt;
    }

    HfCacheFile file;
    file.rel_path = rel_str;
    file.resolved_path = resolved;
    file.size = fsize;
    if (in_blobs) {
      const std::string blob_name = resolved.filename().string();
      if (IsHexLower(blob_name, 64)) {
        file.sha256 = blob_name;
      }
    }
    snapshot.files.push_back(std::move(file));
  }

  if (snapshot.files.empty()) {
    return std::nullopt;
  }

  std::ranges::sort(snapshot.files,
                    [](const HfCacheFile& a, const HfCacheFile& b) { return a.rel_path < b.rel_path; });
  return snapshot;
}

std::expected<HfCacheMaterializeResult, std::string> MaterializeHfCacheSnapshot(
    const HfCacheSnapshot& snapshot, const std::filesystem::path& dest_dir,
    const std::optional<std::string>& quant_filter, const std::filesystem::path& installed_store,
    std::optional<std::uint64_t> available_space_override) {
  std::vector<const HfCacheFile*> selected;
  for (const HfCacheFile& f : snapshot.files) {
    if (!IsWeightFile(f.rel_path)) {
      selected.push_back(&f);
      continue;
    }
    if (quant_filter && !quant_filter->empty()) {
      const bool glob_hit = GlobMatch(*quant_filter, f.rel_path);
      const bool sub_hit =
          LowerAscii(f.rel_path).find(LowerAscii(*quant_filter)) != std::string::npos;
      if (glob_hit || sub_hit) {
        selected.push_back(&f);
      }
    } else if (!IsPyTorchPickle(f.rel_path)) {
      selected.push_back(&f);
    }
  }

  const bool any_weight =
      std::ranges::any_of(selected, [](const HfCacheFile* f) { return IsWeightFile(f->rel_path); });
  if (!any_weight) {
    return std::unexpected(std::format("local HF cache snapshot '{}@{}' has no matching weight files",
                                       snapshot.repo, snapshot.commit));
  }

  std::error_code ec;
  std::filesystem::create_directories(dest_dir, ec);
  if (ec) {
    return std::unexpected(
        std::format("cannot create destination '{}': {}", dest_dir.string(), ec.message()));
  }

  std::uint64_t copy_bytes = 0;
  std::vector<const HfCacheFile*> to_copy;
  HfCacheMaterializeResult result;
  result.dest_dir = dest_dir;

  for (const HfCacheFile* f : selected) {
    const std::filesystem::path dst = dest_dir / f->rel_path;
    const auto st = std::filesystem::symlink_status(dst, ec);
    if (!ec && !std::filesystem::is_symlink(st) && std::filesystem::is_regular_file(st) &&
        std::filesystem::file_size(dst, ec) == f->size && !ec) {
      if (f->sha256) {
        auto sha = HashFileSha256(dst);
        if (sha && *sha == *f->sha256) {
          ++result.files_reused;
          continue;
        }
      } else {
        ++result.files_reused;
        continue;
      }
    }
    copy_bytes = (copy_bytes > UINT64_MAX - f->size) ? UINT64_MAX : (copy_bytes + f->size);
    to_copy.push_back(f);
  }

  if (copy_bytes > 0 || available_space_override.has_value()) {
    if (auto space = CheckArchiveSpace(dest_dir, installed_store, copy_bytes,
                                       kDefaultArchiveReserveBytes, available_space_override);
        !space) {
      return std::unexpected(space.error());
    }
  }

  for (const HfCacheFile* f : to_copy) {
    const std::filesystem::path dst = dest_dir / f->rel_path;
    auto copied = CopyRegularFileAtomic(f->resolved_path, dst, f->sha256);
    if (!copied) {
      return std::unexpected(copied.error());
    }
    ++result.files_copied;
    result.bytes_copied += f->size;
  }

  // Resolve concrete import source (single selected GGUF file/first shard, else dest_dir).
  std::map<std::string, std::vector<std::string>> sel_gguf_weights;
  std::map<std::string, std::vector<std::string>> sel_gguf_projectors;
  for (const HfCacheFile* f : selected) {
    if (!EndsWithInsensitive(f->rel_path, ".gguf")) continue;
    const std::string vid = GgufVariantId(f->rel_path);
    const std::string fname = std::filesystem::path(f->rel_path).filename().string();
    if (LowerAscii(fname).starts_with("mmproj")) {
      sel_gguf_projectors[vid].push_back(f->rel_path);
    } else {
      sel_gguf_weights[vid].push_back(f->rel_path);
    }
  }
  if (sel_gguf_weights.size() == 1) {
    auto& files = sel_gguf_weights.begin()->second;
    std::ranges::sort(files);
    result.import_source = dest_dir / files.front();
  } else if (sel_gguf_weights.empty() && sel_gguf_projectors.size() == 1) {
    auto& files = sel_gguf_projectors.begin()->second;
    std::ranges::sort(files);
    result.import_source = dest_dir / files.front();
  } else {
    result.import_source = dest_dir;
  }

  return result;
}

}  // namespace llmp::install
