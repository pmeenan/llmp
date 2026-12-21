// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Local Hugging Face Hub cache discovery and safe snapshot materialization.
// Inspects ~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/<rev>/
// (honoring HF_HOME and HUGGINGFACE_HUB_CACHE), validates symlink targets stay
// within the repo's cache subtree, and copies regular files (no symlinks) for
// strict-link native import without re-downloading.

#ifndef LLMP_INSTALL_HF_CACHE_H_
#define LLMP_INSTALL_HF_CACHE_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::install {

struct HfCacheFile {
  std::string rel_path;
  std::filesystem::path resolved_path;
  std::uint64_t size = 0;
  std::optional<std::string> sha256;  // set when blob filename is a 64-hex LFS digest
};

struct HfCacheSnapshot {
  std::string repo;
  std::string commit;
  std::filesystem::path snapshot_dir;
  std::vector<HfCacheFile> files;
};

struct HfCacheMaterializeResult {
  std::filesystem::path dest_dir;
  std::filesystem::path import_source;
  std::uint64_t files_copied = 0;
  std::uint64_t files_reused = 0;
  std::uint64_t bytes_copied = 0;
};

// Resolves the Hugging Face Hub cache directory:
// 1. `hf_home_override` (if provided, appends `/hub` unless already ending in `/hub`)
// 2. `HUGGINGFACE_HUB_CACHE` environment variable
// 3. `HF_HOME` environment variable + `/hub`
// 4. `XDG_CACHE_HOME` + `/huggingface/hub`
// 5. `HOME` + `/.cache/huggingface/hub`
std::optional<std::filesystem::path> ResolveHfHubCacheDir(
    const std::optional<std::filesystem::path>& hf_home_override = std::nullopt);

// Inspects the local Hugging Face Hub cache for `repo@rev`.
// Safely resolves symlinks, rejects broken links and targets escaping the
// repo's `blobs/` or `snapshots/<commit>/` subtree, and returns sorted files.
std::optional<HfCacheSnapshot> FindHfCacheSnapshot(
    std::string_view repo, std::string_view rev = "main",
    const std::optional<std::filesystem::path>& cache_dir_override = std::nullopt);

// Copies selected regular files from `snapshot` into `dest_dir` with NO symlinks,
// verifying any LFS blob SHA-256 digest and reusing already-present matching
// destination files. Checks free space beforehand via `CheckArchiveSpace`.
std::expected<HfCacheMaterializeResult, std::string> MaterializeHfCacheSnapshot(
    const HfCacheSnapshot& snapshot, const std::filesystem::path& dest_dir,
    const std::optional<std::string>& quant_filter = std::nullopt,
    const std::filesystem::path& installed_store = {},
    std::optional<std::uint64_t> available_space_override = std::nullopt);

}  // namespace llmp::install

#endif  // LLMP_INSTALL_HF_CACHE_H_
