// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "artifact/verify.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/error.h"
#include "artifact/external_table.h"
#include "artifact/layout.h"
#include "base/sha256.h"
#include "platform/direct_io.h"
#include "platform/files.h"

namespace llmp::artifact {
namespace {

using Item = std::uint64_t;
constexpr std::size_t kReadPiece = std::size_t{1} << 20U;

std::unexpected<Error> Fail(Rule rule, std::string_view reason, Item item = kNoItem) {
  return std::unexpected(Error{.rule = rule, .reason = reason, .item = item});
}

template <typename T>
std::unexpected<Error> Pass(const std::expected<T, Error>& failed) {
  return std::unexpected(failed.error());
}

std::expected<FileDescriptor, Error> OpenRegular(int dir, const char* name, bool reject_hardlinks,
                                                 struct stat& status, Item item) {
  auto pinned = platform::OpenPathReference(dir, name, false);
  if (!pinned) {
    return Fail(Rule::kFileType, "cannot open a listed file as a regular file", item);
  }
  const FileDescriptor reference(*pinned);
  auto opened = platform::ReopenRegularFileForRead(reference.get());
  if (!opened) {
    if (opened.error() == EIO || opened.error() == EBADF) {
      return Fail(Rule::kIo, "cannot examine a pinned listed file", item);
    }
    return Fail(Rule::kFileType, "cannot open a listed file as a regular file", item);
  }
  FileDescriptor fd(*opened);
  if (::fstat(fd.get(), &status) != 0) {
    return Fail(Rule::kIo, "fstat failed", item);
  }
  if (!S_ISREG(status.st_mode)) {
    return Fail(Rule::kFileType, "not a regular file", item);
  }
  if (reject_hardlinks && status.st_nlink > 1) {
    return Fail(Rule::kFileType, "a hard-linked file in the artifact", item);
  }
  return fd;
}

std::expected<std::size_t, Error> ReadAt(int fd, std::uint64_t offset, std::span<std::byte> out,
                                         Item item) {
  std::size_t done = 0;
  while (done < out.size()) {
    const ssize_t n =
        ::pread(fd, out.data() + done, out.size() - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      return Fail(Rule::kIo, "read failed", item);
    }
    if (n == 0) break;
    done += static_cast<std::size_t>(n);
  }
  return done;
}

std::expected<std::vector<std::string>, Error> ListNames(int dir, std::size_t& budget) {
  const int dup_fd = ::fcntl(dir, F_DUPFD_CLOEXEC, 0);
  if (dup_fd < 0) return Fail(Rule::kIo, "cannot duplicate directory descriptor");
  DIR* stream = ::fdopendir(dup_fd);
  if (stream == nullptr) {
    (void)::close(dup_fd);
    return Fail(Rule::kFileType, "unreadable directory");
  }
  std::vector<std::string> names;
  std::expected<void, Error> status{};
  while (true) {
    errno = 0;
    const dirent* entry = ::readdir(stream);  // NOLINT(concurrency-mt-unsafe): own DIR*
    if (entry == nullptr) {
      if (errno != 0) status = Fail(Rule::kIo, "readdir failed");
      break;
    }
    const std::string_view name(entry->d_name);
    if (name == "." || name == "..") continue;
    if (budget == 0) {
      status = Fail(Rule::kBounds, "too many directory entries");
      break;
    }
    --budget;
    names.emplace_back(name);
  }
  ::closedir(stream);
  if (!status) return Pass(status);
  std::ranges::sort(names);
  return names;
}

std::expected<std::vector<std::string>, Error> ScanDir(int dir, std::string_view prefix,
                                                       bool reject_hardlinks, std::size_t& budget,
                                                       std::vector<std::string>& present) {
  auto names = ListNames(dir, budget);
  if (!names) return Pass(names);
  std::vector<std::string> subdirs;
  for (const std::string& name : *names) {
    struct stat st{};
    if (::fstatat(dir, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
      return Fail(Rule::kFileType, "unreadable directory entry");
    }
    if (S_ISLNK(st.st_mode)) {
      return Fail(Rule::kFileType, "a symbolic link in the artifact");
    }
    if (S_ISDIR(st.st_mode)) {
      subdirs.push_back(name);
      continue;
    }
    if (!S_ISREG(st.st_mode)) {
      return Fail(Rule::kFileType, "not a regular file");
    }
    if (reject_hardlinks && st.st_nlink > 1) {
      return Fail(Rule::kFileType, "a hard-linked file in the artifact");
    }
    present.push_back(std::string(prefix) + name);
  }
  return subdirs;
}

struct DataSpan {
  std::uint64_t start = 0;
  std::uint64_t end = 0;
};

bool IsAllZero(std::span<const std::byte> bytes) {
  return std::ranges::all_of(bytes, [](std::byte b) { return b == std::byte{0}; });
}

// Verifies that every byte in [piece_start, piece_end) not covered by any
// sorted, non-overlapping span in `spans` is 0x00. Advances `span_idx`.
bool CheckPaddingZero(std::span<const std::byte> piece, std::uint64_t piece_start,
                      std::span<const DataSpan> spans, std::size_t& span_idx) {
  const std::uint64_t piece_end = piece_start + piece.size();
  std::uint64_t cursor = piece_start;
  while (span_idx < spans.size() && spans[span_idx].end <= cursor) {
    ++span_idx;
  }
  while (cursor < piece_end) {
    if (span_idx >= spans.size() || spans[span_idx].start >= piece_end) {
      const auto gap = piece.subspan(static_cast<std::size_t>(cursor - piece_start),
                                     static_cast<std::size_t>(piece_end - cursor));
      return IsAllZero(gap);
    }
    if (spans[span_idx].start > cursor) {
      const std::uint64_t gap_end = std::min(spans[span_idx].start, piece_end);
      const auto gap = piece.subspan(static_cast<std::size_t>(cursor - piece_start),
                                     static_cast<std::size_t>(gap_end - cursor));
      if (!IsAllZero(gap)) return false;
      cursor = gap_end;
    }
    if (cursor < piece_end && spans[span_idx].start <= cursor) {
      cursor = std::min(spans[span_idx].end, piece_end);
      if (spans[span_idx].end <= piece_end) {
        ++span_idx;
      }
    }
  }
  return true;
}

}  // namespace

std::expected<VerifyReport, Error> VerifyArtifactDeep(const std::filesystem::path& root,
                                                      const VerifyOptions& options) {
  auto physical = options.open;
  physical.physical = true;
  auto opened = Artifact::Open(root, physical);
  if (!opened) return Pass(opened);
  const Artifact& artifact = *opened;
  const bool reject_links = options.reject_hardlinks.value_or(artifact.cells().empty());

  // Reuse the directory descriptor pinned by Artifact::Open so the tree cannot
  // be swapped between structural validation and deep verification (TOCTOU).
  const int root_fd = artifact.root_.get();
  if (root_fd < 0) {
    return Fail(Rule::kFileType, "the artifact root must be a directory");
  }

  // Re-walk the tree to enforce hardlink rejection and exact file set.
  std::size_t budget = kMaxDirectoryEntries;
  std::vector<std::string> present;
  auto top_dirs = ScanDir(root_fd, "", reject_links, budget, present);
  if (!top_dirs) return Pass(top_dirs);

  FileDescriptor data_dir;
  FileDescriptor meta_dir;
  for (const std::string& d : *top_dirs) {
    if (d != "data" && d != "meta") {
      return Fail(Rule::kFileSet, "an unexpected directory");
    }
    FileDescriptor fd(
        ::openat(root_fd, d.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (!fd.valid()) {
      return Fail(Rule::kFileType, "unreadable directory");
    }
    auto nested = ScanDir(fd.get(), d + "/", reject_links, budget, present);
    if (!nested) return Pass(nested);
    if (!nested->empty()) {
      return Fail(Rule::kFileSet, "an unexpected directory");
    }
    (d == "data" ? data_dir : meta_dir) = std::move(fd);
  }
  std::ranges::sort(present);

  std::vector<std::string> expected_files = {"content.sha256", "manifest.json"};
  expected_files.reserve(expected_files.size() + artifact.files().size());
  std::size_t shard_index = 0;
  for (const ListedFile& f : artifact.files()) {
    if (f.role == FileRole::kShard && !artifact.Covered(shard_index++)) continue;
    expected_files.push_back(f.path);
  }
  std::ranges::sort(expected_files);
  if (present != expected_files) {
    return Fail(Rule::kFileSet, "files present differ from the manifest");
  }

  VerifyReport report;
  report.id = artifact.id();
  report.content_digest = artifact.content_digest();
  report.architecture = artifact.model().architecture;

  std::vector<std::byte> buffer(kReadPiece);

  // Verify every kept metadata file's size and SHA-256.
  for (std::size_t i = 0; i < artifact.files().size(); ++i) {
    const ListedFile& f = artifact.files()[i];
    if (f.role != FileRole::kSourceMetadata) continue;
    if (!meta_dir.valid() || !f.path.starts_with("meta/")) {
      return Fail(Rule::kFileSet, "kept metadata directory is missing", i);
    }
    struct stat st{};
    auto fd = OpenRegular(meta_dir.get(), f.path.c_str() + 5, reject_links, st, i);
    if (!fd) return Pass(fd);
    if (std::cmp_not_equal(st.st_size, f.bytes.value())) {
      return Fail(Rule::kFileSize, "kept metadata size differs from the manifest", i);
    }
    base::Sha256 hash;
    std::uint64_t at = 0;
    while (at < f.bytes.value()) {
      const auto want =
          static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), f.bytes.value() - at));
      auto got = ReadAt(fd->get(), at, std::span(buffer).first(want), i);
      if (!got) return Pass(got);
      if (*got != want) {
        return Fail(Rule::kFileSize, "kept metadata truncated during verification", i);
      }
      hash.Update(std::span<const std::byte>(buffer.data(), *got));
      at += *got;
    }
    if (hash.Finish() != f.sha256) {
      return Fail(Rule::kHash, "kept metadata differs from its listed digest", i);
    }
    ++report.metadata_checked;
    report.bytes_checked += f.bytes.value();
  }

  // Group occupied tensor spans per group (resources + expert slices).
  const auto groups = artifact.groups();
  std::vector<std::vector<DataSpan>> group_spans(groups.size());
  for (const Resource& r : artifact.resources()) {
    if (r.is_external()) continue;
    group_spans[r.group].push_back(
        {.start = r.offset.value(), .end = r.offset.value() + r.bytes.value()});
  }
  for (const ExpertArray& a : artifact.expert_arrays()) {
    for (std::uint32_t e = 0; e < a.count; ++e) {
      const std::uint32_t gid = a.first_group + e;
      const std::uint64_t off = a.slice_offset(e).value();
      group_spans[gid].push_back({.start = off, .end = off + a.slice_bytes_at(e).value()});
    }
  }
  for (std::size_t i = 0; i < artifact.mirror_groups_.size(); ++i) {
    auto peer = artifact.mirror_groups_[i];
    if (peer < i) group_spans[i] = group_spans[peer];
  }
  for (auto& spans : group_spans) {
    std::ranges::sort(spans, {}, &DataSpan::start);
  }

  // Verify every shard: full-file SHA-256, header SHA-256, chunk SHA-256s, and zero padding.
  const auto shards = artifact.shards();
  const auto chunk_hashes = artifact.chunk_sha256();
  for (std::uint32_t s_idx = 0; s_idx < shards.size(); ++s_idx) {
    if (!artifact.Covered(s_idx)) continue;
    const Shard& shard = shards[s_idx];
    const auto listed = std::ranges::find_if(artifact.files(), [&shard](const ListedFile& f) {
      return f.role == FileRole::kShard && f.path == shard.path;
    });
    if (listed == artifact.files().end() || !data_dir.valid() || !shard.path.starts_with("data/")) {
      return Fail(Rule::kFileSet, "shard missing from manifest or data directory", s_idx);
    }
    struct stat st{};
    auto fd = OpenRegular(data_dir.get(), shard.path.c_str() + 5, reject_links, st, s_idx);
    if (!fd) return Pass(fd);
    const std::uint64_t expected_size = shard.data_offset.value() + shard.data_bytes.value();
    if (std::cmp_not_equal(st.st_size, listed->bytes.value()) ||
        listed->bytes.value() != expected_size) {
      return Fail(Rule::kFileSize, "shard size differs from the manifest", s_idx);
    }

    base::Sha256 shard_hash;
    base::Sha256 header_hash;
    std::uint64_t at = 0;
    while (at < shard.data_offset.value()) {
      const auto want = static_cast<std::size_t>(
          std::min<std::uint64_t>(buffer.size(), shard.data_offset.value() - at));
      auto got = ReadAt(fd->get(), at, std::span(buffer).first(want), s_idx);
      if (!got) return Pass(got);
      if (*got != want) {
        return Fail(Rule::kFileSize, "shard header truncated during verification", s_idx);
      }
      const std::span<const std::byte> piece(buffer.data(), *got);
      shard_hash.Update(piece);
      header_hash.Update(piece);
      at += *got;
    }
    if (header_hash.Finish() != shard.header_sha256) {
      return Fail(Rule::kHash, "shard header differs from its digest", s_idx);
    }

    for (std::uint32_t gid = 0; gid < groups.size(); ++gid) {
      const Group& g = groups[gid];
      if (g.shard != s_idx) continue;
      std::size_t span_idx = 0;
      const auto& spans = group_spans[gid];
      for (std::uint32_t k = 0; k < g.chunks; ++k) {
        const std::uint64_t global_chunk = g.first_chunk + k;
        if (global_chunk >= chunk_hashes.size()) {
          return Fail(Rule::kBounds, "chunk index exceeds chunk_sha256 table", global_chunk);
        }
        const std::uint64_t chunk_group_offset = static_cast<std::uint64_t>(k) * kChunkBytes;
        const std::uint64_t chunk_len =
            std::min<std::uint64_t>(kChunkBytes, g.stored.value() - chunk_group_offset);
        const std::uint64_t chunk_file_offset =
            shard.data_offset.value() + g.offset.value() + chunk_group_offset;

        base::Sha256 chunk_hash;
        std::uint64_t done = 0;
        while (done < chunk_len) {
          const auto want =
              static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), chunk_len - done));
          auto got = ReadAt(fd->get(), chunk_file_offset + done, std::span(buffer).first(want),
                            global_chunk);
          if (!got) return Pass(got);
          if (*got != want) {
            return Fail(Rule::kFileSize, "shard payload truncated during verification",
                        global_chunk);
          }
          const std::span<const std::byte> piece(buffer.data(), *got);
          if (!CheckPaddingZero(piece, chunk_group_offset + done, spans, span_idx)) {
            return Fail(Rule::kPad, "non-zero padding byte in shard", global_chunk);
          }
          chunk_hash.Update(piece);
          shard_hash.Update(piece);
          done += *got;
        }
        if (chunk_hash.Finish() != chunk_hashes[global_chunk]) {
          return Fail(Rule::kChunkHash, "chunk payload differs from its digest", global_chunk);
        }
        ++report.chunks_checked;
      }
    }

    if (shard_hash.Finish() != listed->sha256) {
      return Fail(Rule::kHash, "shard file differs from its listed digest", s_idx);
    }
    ++report.shards_checked;
    report.bytes_checked += expected_size;
  }

  // Verify external_tables when search roots are supplied; otherwise record
  // them honestly as unverified so external corruption is never silently passed.
  const auto ext_tables = artifact.external_tables();
  if (!ext_tables.empty()) {
    if (options.external_table_roots.empty()) {
      report.external_tables_unverified = ext_tables.size();
    } else {
      for (std::uint32_t e_idx = 0; e_idx < ext_tables.size(); ++e_idx) {
        const ExternalTableRef& ref = ext_tables[e_idx];
        auto ext_opened = OpenExternalTableForDirectRead(ref, options.external_table_roots,
                                                         /*buffered_fallback=*/true);
        if (!ext_opened) return Pass(ext_opened);
        if (ext_opened->direct) {
          if (auto cleared = platform::ClearDirectRead(ext_opened->fd.get()); !cleared) {
            return Fail(Rule::kIo, "cannot clear direct I/O for external table verification",
                        e_idx);
          }
        }
        base::Sha256 hash;
        std::uint64_t at = 0;
        while (at < ref.file_bytes.value()) {
          const auto want = static_cast<std::size_t>(
              std::min<std::uint64_t>(buffer.size(), ref.file_bytes.value() - at));
          auto got = ReadAt(ext_opened->fd.get(), at, std::span(buffer).first(want), e_idx);
          if (!got) return Pass(got);
          if (*got == 0) {
            return Fail(Rule::kFileSize, "external table truncated during verification", e_idx);
          }
          hash.Update(std::span<const std::byte>(buffer.data(), *got));
          at += *got;
        }
        if (hash.Finish() != ref.file_sha256) {
          return Fail(Rule::kHash, "external table differs from its listed digest", e_idx);
        }
        ++report.external_tables_checked;
        report.bytes_checked += ref.file_bytes.value();
      }
    }
  }

  return report;
}

}  // namespace llmp::artifact
