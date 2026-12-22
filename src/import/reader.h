// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The container readers (D-109; docs/engine-components.md#the-importer):
// one per container, each normalizing a checkpoint into a Checkpoint
// (checkpoint.h) of tensor formats, extents and source metadata, and
// nothing family-specific. A reader claims a path by its shape and reads
// it as untrusted input (D-009): its files opened as files.h says, every
// count, length and offset bounded and checked before it drives a read or
// an allocation, and every refusal an Error naming its rule and place.
//
// The readers, in the order they are asked: GGUF (readers/gguf.h; a file
// named *.gguf), a diffusers pipeline (readers/diffusers.h; a directory
// with model_index.json), EXL3 (readers/exl3.h) and MLX (readers/mlx.h)
// (a directory whose config.json, opened as the reader opens it, names
// their quantization), and any other directory as safetensors with
// config.json (readers/safetensors.h, with readers/hf_quant.h's
// quantizations).

#ifndef LLMP_IMPORT_READER_H_
#define LLMP_IMPORT_READER_H_

#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "import/checkpoint.h"
#include "import/error.h"
#include "import/external_engram.h"
#include "import/files.h"

namespace llmp::import {

// Options controlling how ReadCheckpoint resolves files and external resources.
// NOLINTBEGIN(readability-redundant-member-init)
struct ReadOptions {
  LinkPolicy link_policy = LinkPolicy::kFollowRegular;
  // Explicit `--engram <path>` directory for external Engram shard resolution.
  std::optional<std::filesystem::path> engram_path{};
  // Additional archive roots searched for `hf/*/*/llmp-archive.json` when
  // resolving external Engram shards automatically by SHA-256.
  std::vector<std::filesystem::path> archive_roots{};
  // When true, always stream-hash resolved external shards even when an
  // archive manifest already records their SHA-256.
  bool verify_external_sha256 = false;
  // When true (default), stream-verify every tensor's seed-0 XXH64 checksum
  // inside TFQ6 (`.tffp6`) shards. May be set false only for explicit
  // header-only probes.
  bool verify_tfq6_checksums = true;
  // Trusted external shard pins. When empty, external_engram selects strictly
  // between DeepSeek-V4.1 1214 and 1017 from explicit SHA-256 / source / config
  // provenance and refuses ambiguity.
  std::span<const ExternalShardPin> engram_pins{};
};
// NOLINTEND(readability-redundant-member-init)

// NOLINTBEGIN(readability-redundant-member-init)
struct ContainerReader {
  std::string_view container{};  // the Checkpoint::container it produces
  // Whether the path is this container's (a cheap look at what it is:
  // Read checks everything again).
  bool (*claims)(const std::filesystem::path& path) = nullptr;
  std::expected<Checkpoint, Error> (*read)(const std::filesystem::path& path) = nullptr;
};
// NOLINTEND(readability-redundant-member-init)

std::span<const ContainerReader> Readers();

// The checkpoint at `path`, read by the first reader that claims it
// (kFileType when none does).
std::expected<Checkpoint, Error> ReadCheckpoint(const std::filesystem::path& path);
std::expected<Checkpoint, Error> ReadCheckpoint(const std::filesystem::path& path,
                                                LinkPolicy link_policy);
std::expected<Checkpoint, Error> ReadCheckpoint(const std::filesystem::path& path,
                                                const ReadOptions& options);

// The same, never as a pipeline: a pipeline's component.
std::expected<Checkpoint, Error> ReadComponentCheckpoint(const std::filesystem::path& path);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_READER_H_
