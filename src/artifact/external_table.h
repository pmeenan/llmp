// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Content-addressed immutable external row-table references for artifacts
// whose huge NVMe-paged lookup tables (e.g. DeepSeek-V4.1's 189 GiB Engram
// `embed.weight` + `embed.scale` tables in shards 47/48) are shared across
// multiple model artifacts without duplicating bytes on disk.
//
// Each reference records the exact content identity (byte length + SHA-256)
// and non-overlapping byte ranges for both the element rows (`F8_E4M3`,
// 256 B/row) and per-block scale rows (`F8_E8M0`, 8 B/row for 1x32 blocks).
// No host paths are stored in the artifact manifest or index (D-056).

#ifndef LLMP_ARTIFACT_EXTERNAL_TABLE_H_
#define LLMP_ARTIFACT_EXTERNAL_TABLE_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>

#include "artifact/artifact.h"
#include "artifact/error.h"
#include "base/bytes.h"
#include "base/sha256.h"
#include "format/encoding.h"

namespace llmp::artifact {

inline constexpr std::string_view kSharedTablesDir = "shared-tables";

struct OpenedExternalTable {
  FileDescriptor fd;
  std::filesystem::path path;
  bool direct = false;  // true when opened bypassing the OS page cache
};

// Validates an ExternalTableRef's name, filename, encodings, block geometry,
// overflow-free byte ranges, non-overlap, and bounds within `file_bytes`.
std::expected<void, Error> ValidateExternalTableRef(const ExternalTableRef& ref,
                                                    std::uint64_t item = kNoItem);

// Returns `<store_root>/shared-tables/<sha256-hex>`, the content-addressed
// path for a shared immutable external row table shared across checkpoints.
std::filesystem::path SharedExternalTablePath(const std::filesystem::path& store_root,
                                              const Digest& file_sha256);

// Resolves and opens `ref` for direct read from the first matching candidate
// in `search_roots`:
//   - `<root>/shared-tables/<sha256-hex>` (content-addressed shared object)
//   - `<root>/<sha256-hex>`
// Enforces regular-file check (no final symlink) and exact `file_bytes` size.
std::expected<OpenedExternalTable, Error> OpenExternalTableForDirectRead(
    const ExternalTableRef& ref, std::span<const std::filesystem::path> search_roots,
    bool buffered_fallback = false);

}  // namespace llmp::artifact

#endif  // LLMP_ARTIFACT_EXTERNAL_TABLE_H_
