// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Model archive writer (D-114, D-115; docs/model-archive.md):
// - Protocol 2 exclusive writer ownership (.llmp-writer/owner.json + local flock)
// - Pre-flight statvfs space check with removable artifact candidates (D-054)
// - Resumable, verified HF Hub downloads into <root>/hf/<org>/<repo>@<commit>/
// - Atomic llmp-archive.json manifest + catalog/events/<id>.json emission

#ifndef LLMP_INSTALL_ARCHIVE_WRITER_H_
#define LLMP_INSTALL_ARCHIVE_WRITER_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "import/space_check.h"
#include "install/hf_client.h"

namespace llmp::install {

inline constexpr std::uint64_t kDefaultArchiveReserveBytes = std::uint64_t{64} << 20U;

// The per-user host-local mutex file of the archive at `archive_root` (D-115,
// F71): `<directory>/llmp-archive-writer-<uid>-<key>.lock`, `key` the first 16
// hex digits of the SHA-256 of the root's canonical path, so every local writer
// of one archive (through any symlinked path) meets at one file and writers of
// different archives never contend. `directory` is fixed, never TMPDIR, so
// every launch environment agrees; tools/llmp_archive.py's writer_mutex()
// computes the same name.
std::filesystem::path ArchiveWriterMutexPath(const std::filesystem::path& archive_root,
                                             const std::filesystem::path& directory = "/tmp");

// Exclusive archive writer lock (protocol 2, D-115).
class ArchiveWriterLock {
 public:
  ArchiveWriterLock(ArchiveWriterLock&& other) noexcept;
  ArchiveWriterLock& operator=(ArchiveWriterLock&& other) noexcept;
  ArchiveWriterLock(const ArchiveWriterLock&) = delete;
  ArchiveWriterLock& operator=(const ArchiveWriterLock&) = delete;
  ~ArchiveWriterLock();

  static std::expected<ArchiveWriterLock, std::string> Acquire(
      const std::filesystem::path& archive_root);

  std::string_view writer_id() const { return writer_id_; }
  void Release();

 private:
  ArchiveWriterLock(int local_lock_fd, std::filesystem::path writer_dir, std::string writer_id);

  int local_lock_fd_ = -1;
  std::filesystem::path writer_dir_;
  std::string writer_id_;
};

// Pre-flight statvfs space check for archive downloads (D-054).
// On insufficient space, returns an error naming required bytes, available bytes,
// deficit, and candidate removable artifacts from `installed_store` (if non-empty).
std::expected<import::SpaceCheckResult, std::string> CheckArchiveSpace(
    const std::filesystem::path& archive_root, const std::filesystem::path& installed_store,
    std::uint64_t required_bytes, std::uint64_t reserve_bytes = kDefaultArchiveReserveBytes,
    std::optional<std::uint64_t> available_override = std::nullopt);

struct ArchiveInstallRequest {
  std::string repo;
  std::string revision = "main";
  std::filesystem::path archive_root;
  std::filesystem::path installed_store;    // optional, for space-check removal candidates
  std::optional<std::string> quant_filter;  // glob or substring filter for GGUF/variant selection
  bool init_root = false;
  HfClientOptions client_options;
  std::uint64_t reserve_bytes = kDefaultArchiveReserveBytes;
  std::optional<std::uint64_t> available_space_override;  // for deterministic testing
  std::optional<HfRevisionInfo> prefetched_revision;      // skip duplicate API fetch if set
  std::function<void(std::string_view file, std::uint64_t done, std::uint64_t total)> progress;
};

struct ArchiveVariant {
  std::string id;
  std::string role = "weights";
  std::vector<std::string> files;
  std::uint64_t bytes = 0;
};

// Groups selectable weight/projector variants in `rev` (GGUF per-variant,
// safetensors under `*` or parent directory).
std::vector<ArchiveVariant> ListArchiveVariants(const HfRevisionInfo& rev);

struct ArchiveInstallResult {
  std::string repo;
  std::string commit;
  std::filesystem::path revision_dir;
  std::filesystem::path manifest_path;
  // Concrete import source for the selected variant (single GGUF file or first
  // shard for a selected GGUF variant, otherwise `revision_dir`).
  std::filesystem::path import_source;
  std::uint64_t files_downloaded = 0;
  std::uint64_t files_reused = 0;
  std::uint64_t bytes_downloaded = 0;
};

// Downloads missing selected files for `req.repo@req.revision` into
// `req.archive_root/hf/<repo>@<commit>/`, writes `llmp-archive.json` atomically,
// and emits a `revision` catalog event.
std::expected<ArchiveInstallResult, std::string> InstallToArchive(const ArchiveInstallRequest& req);

// Writes an immutable catalog event (`catalog/events/<id>.json`) atomically.
std::expected<std::filesystem::path, std::string> WriteCatalogEvent(
    const std::filesystem::path& archive_root, std::string_view kind, std::string_view body_json);

// Writes an `install` catalog event recording that `artifact_id` was installed
// into `store` on this host.
std::expected<std::filesystem::path, std::string> WriteInstallCatalogEvent(
    const std::filesystem::path& archive_root, std::string_view artifact_id,
    const std::filesystem::path& store);

// Simple wildcard matcher supporting `*` and `?`.
bool GlobMatch(std::string_view pattern, std::string_view text);

}  // namespace llmp::install

#endif  // LLMP_INSTALL_ARCHIVE_WRITER_H_
