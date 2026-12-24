// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Deep artifact verification (docs/artifact-format.md; D-009, D-054, D-056):
// in addition to Artifact::Open's structural checks, verifies every chunk's
// SHA-256 against chunk_sha256(), every shard's full-file SHA-256, zero-padding
// bytes between tensors, over-read pads and group/shard tails, every kept
// metadata file's SHA-256, and the absence of symlinks, hardlinks (by default outside v2 cells)
// and unexpected files inside the artifact directory.

#ifndef LLMP_ARTIFACT_VERIFY_H_
#define LLMP_ARTIFACT_VERIFY_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/error.h"

namespace llmp::artifact {

// NOLINTBEGIN(readability-redundant-member-init)
struct VerifyOptions {
  OpenOptions open{};
  // Refuse hard-linked files (st_nlink > 1) inside the artifact directory.
  // Cell publication shares immutable files by default.
  std::optional<bool> reject_hardlinks{};
  // Optional search roots for verifying content-addressed `external_tables`.
  // When empty, external tables are reported in `external_tables_unverified`
  // rather than silently treated as verified.
  std::vector<std::filesystem::path> external_table_roots{};
};

struct VerifyReport {
  std::string id{};
  std::string content_digest{};
  std::string architecture{};
  std::uint64_t shards_checked = 0;
  std::uint64_t chunks_checked = 0;
  std::uint64_t metadata_checked = 0;
  std::uint64_t bytes_checked = 0;
  std::uint64_t external_tables_checked = 0;
  std::uint64_t external_tables_unverified = 0;
};
// NOLINTEND(readability-redundant-member-init)

std::expected<VerifyReport, Error> VerifyArtifactDeep(const std::filesystem::path& root,
                                                      const VerifyOptions& options = {});

}  // namespace llmp::artifact

#endif  // LLMP_ARTIFACT_VERIFY_H_
