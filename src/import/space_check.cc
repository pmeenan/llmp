// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/space_check.h"

#include <algorithm>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "import/error.h"
#include "platform/files.h"

namespace llmp::import {
namespace {

namespace fs = std::filesystem;

std::uint64_t SatAdd(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_add_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
}

std::uint64_t DirectoryBytes(const fs::path& dir) {
  std::uint64_t total = 0;
  std::error_code ec;
  for (const auto& entry :
       fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
    if (ec) break;
    std::error_code st_ec;
    if (entry.is_symlink(st_ec) || st_ec) continue;
    if (entry.is_regular_file(st_ec) && !st_ec) {
      const auto sz = entry.file_size(st_ec);
      if (!st_ec) total = SatAdd(total, sz);
    }
  }
  return total;
}

}  // namespace

std::vector<RemovableArtifact> ListRemovableArtifacts(const fs::path& store) {
  std::vector<RemovableArtifact> out;
  auto names = platform::ListDirectory(store);
  if (!names) return out;
  for (const std::string& name : *names) {
    if (name.starts_with('.')) continue;
    const fs::path dir = store / name;
    std::error_code ec;
    if (fs::is_symlink(dir, ec) || ec || !fs::is_directory(dir, ec) || ec) continue;
    ec.clear();
    if (!fs::exists(dir / "manifest.json", ec) || ec) continue;
    out.push_back({.id = name, .bytes = DirectoryBytes(dir)});
  }
  std::ranges::sort(out, [](const RemovableArtifact& a, const RemovableArtifact& b) {
    if (a.bytes != b.bytes) return a.bytes > b.bytes;
    return a.id < b.id;
  });
  return out;
}

std::expected<SpaceCheckResult, Error> CheckImportSpace(
    const fs::path& store, std::uint64_t required_bytes, std::uint64_t reserve_bytes,
    std::optional<std::uint64_t> available_override) {
  std::uint64_t available = 0;
  if (available_override) {
    available = *available_override;
  } else {
    auto queried = platform::FilesystemFreeBytes(store);
    if (!queried) {
      return std::unexpected(
          Error{.rule = Rule::kIo, .reason = "cannot query free space for artifact store"});
    }
    available = *queried;
  }

  const std::uint64_t needed = SatAdd(required_bytes, reserve_bytes);
  SpaceCheckResult result{
      .available_bytes = available,
      .required_bytes = required_bytes,
      .reserve_bytes = reserve_bytes,
      .deficit_bytes = available < needed ? needed - available : 0,
      .candidates = {},
  };

  if (result.deficit_bytes == 0) return result;

  result.candidates = ListRemovableArtifacts(store);
  std::string detail =
      std::format("need {} bytes ({} required + {} reserve), {} available (deficit {} bytes)",
                  needed, required_bytes, reserve_bytes, available, result.deficit_bytes);
  if (!result.candidates.empty()) {
    detail += "; removable artifacts: ";
    const std::size_t limit = std::min<std::size_t>(result.candidates.size(), 8);
    for (std::size_t i = 0; i < limit; ++i) {
      if (i > 0) detail += ", ";
      detail += std::format("{} ({} bytes)", result.candidates[i].id, result.candidates[i].bytes);
    }
  }
  return std::unexpected(Error{.rule = Rule::kIo,
                               .reason = "insufficient space in artifact store",
                               .detail = ErrorDetail(std::move(detail))});
}

}  // namespace llmp::import
