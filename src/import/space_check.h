// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Pre-write filesystem space check for imports (D-054): queries free space via
// statvfs (platform::FilesystemFreeBytes), compares against required bytes
// plus headroom/spill reserve, and on deficit reports required bytes and
// candidate removable artifacts already in the store.

#ifndef LLMP_IMPORT_SPACE_CHECK_H_
#define LLMP_IMPORT_SPACE_CHECK_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "import/error.h"

namespace llmp::import {

// Default headroom/spill reserve kept free on the artifact store's filesystem.
inline constexpr std::uint64_t kDefaultSpaceReserveBytes = std::uint64_t{64} << 20U;

struct RemovableArtifact {
  std::string id{};
  std::uint64_t bytes = 0;
};

struct SpaceCheckResult {
  std::uint64_t available_bytes = 0;
  std::uint64_t required_bytes = 0;
  std::uint64_t reserve_bytes = 0;
  std::uint64_t deficit_bytes = 0;
  std::vector<RemovableArtifact> candidates{};
};

// Inspects `store` for existing artifact directories and returns them sorted
// largest-first as candidates for removal.
std::vector<RemovableArtifact> ListRemovableArtifacts(const std::filesystem::path& store);

// Verifies that `store`'s filesystem has at least `required_bytes + reserve_bytes`
// available. When `available_override` is set (for deterministic testing), uses
// it instead of querying statvfs. On insufficient space, returns an Error
// (Rule::kIo) whose detail names the required bytes, available bytes, deficit,
// and largest candidate removable artifacts in `store`.
std::expected<SpaceCheckResult, Error> CheckImportSpace(
    const std::filesystem::path& store, std::uint64_t required_bytes,
    std::uint64_t reserve_bytes = kDefaultSpaceReserveBytes,
    std::optional<std::uint64_t> available_override = std::nullopt);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_SPACE_CHECK_H_
