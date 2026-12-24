// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shared external Engram shard resolution and strict untrusted-input
// authentication for DeepSeek-V4.1-Flash checkpoints (both TFQ-Micro and
// Mia-AiLab One-DGX-Spark).
//
// Accounting distinction:
//   - TFQ-Micro's `model.safetensors.index.json` references all 12 external
//     tensors in shards 47 & 48, including ~0.293 GiB of resident Engram
//     projections (`q_weight`, `k_weight`, `wkv.weight`, `wkv.scale`).
//   - Mia's `external_engram.json` references only the 4 embedding tables
//     (`layers.{1,14}.engram.embed.{weight,scale}`), because Mia ships its
//     own native `q_weight`/`k_weight` and EXL3 `wkv`.
//
// Revision identity:
//   DeepSeek-V4.1-Flash `1017` and `1214` share identical shard filenames,
//   byte lengths (101,535,150,936 / 101,537,926,640 B), `config.json`, and
//   `tokenizer.json`, differing only in shard SHA-256. We NEVER infer a
//   revision from filename + size or `config_sha256`: pins must come from
//   explicit SHA-256s (`external_engram.sha256` or the checkpoint's own
//   `llmp-archive.json` for non-present shards) or a declared repo revision
//   name (with `@<commit>` stripped); ambiguous or conflicting inputs are
//   refused.
//
// Trust boundary:
//   - Explicit `--engram <dir>` is ALWAYS stream-hashed with `HashFileSha256`
//     (a forged `llmp-archive.json` inside `--engram` can never bypass hashing).
//   - Skip-hash is permitted ONLY for auto-discovered archive revisions
//     strictly validated against `llmp-archive-root.json`, canonical
//     `<root>/hf/<org>/<repo>@<40-hex-commit>` layout, `llmp-archive.json`
//     (format/version/origin/repo/commit/size/present/sha256), and the opened
//     file descriptor's `st_dev`/`st_ino` (no post-open pathname canonicalize).
//   - External shards without an expected SHA-256 digest are ALWAYS refused.

#ifndef LLMP_IMPORT_EXTERNAL_ENGRAM_H_
#define LLMP_IMPORT_EXTERNAL_ENGRAM_H_

#include <array>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "artifact/external_table.h"
#include "base/sha256.h"
#include "import/error.h"
#include "import/files.h"

namespace llmp::import {
std::expected<artifact::ExternalTableRef, Error> WriteSlicedExternalEngramTable(
    const artifact::ExternalTableRef& global, const std::filesystem::path& source,
    const std::filesystem::path& store, std::span<const std::uint64_t> boundaries,
    std::uint32_t rank, std::uint32_t ways, std::vector<std::filesystem::path>* created = nullptr);

// Pinned trusted identity for one external Engram shard.
struct ExternalShardPin {
  std::string_view filename;
  std::uint32_t layer_id = 0;
  std::uint64_t bytes = 0;
  std::string_view sha256_hex;
};

// Verified DeepSeek-V4.1-Flash-1214 external Engram shard pins.
inline constexpr std::array<ExternalShardPin, 2> kDsv41_1214EngramShards = {{
    {.filename = "model-00047-of-00048.safetensors",
     .layer_id = 1,
     .bytes = 101'535'150'936ULL,
     .sha256_hex = "d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf"},
    {.filename = "model-00048-of-00048.safetensors",
     .layer_id = 14,
     .bytes = 101'537'926'640ULL,
     .sha256_hex = "56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead"},
}};

// Verified DeepSeek-V4.1-Flash-1017 external Engram shard pins (same filenames
// and byte sizes as 1214, different SHA-256 digests).
inline constexpr std::array<ExternalShardPin, 2> kDsv41_1017EngramShards = {{
    {.filename = "model-00047-of-00048.safetensors",
     .layer_id = 1,
     .bytes = 101'535'150'936ULL,
     .sha256_hex = "76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5"},
    {.filename = "model-00048-of-00048.safetensors",
     .layer_id = 14,
     .bytes = 101'537'926'640ULL,
     .sha256_hex = "9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd"},
}};

// Default alias for callers explicitly targeting DeepSeek-V4.1-Flash-1214.
inline constexpr std::array<ExternalShardPin, 2> kDsv41EngramShards = kDsv41_1214EngramShards;

// Returns true for any DeepSeek-V4.1 Engram tensor (`*.engram.*`).
bool IsEngramTensor(std::string_view tensor_name);

// Returns true for the huge NVMe-paged Engram embedding table tensors
// (`*.engram.embed.weight` or `*.engram.embed.scale`).
bool IsEngramTableTensor(std::string_view tensor_name);

// Returns true for the small resident Engram projection tensors
// (`q_weight`, `k_weight`, `wkv.weight`, `wkv.scale`).
bool IsEngramProjectionTensor(std::string_view tensor_name);

struct ExpectedExternalShard {
  std::optional<std::uint64_t> bytes;
  std::optional<base::Sha256Digest> sha256;
  std::optional<std::uint32_t> layer_id;
};

// Parsed external Engram declaration (from `external_engram.json` +
// `external_engram.sha256`, or synthesized from missing `*.engram.*` entries
// in `model.safetensors.index.json`).
struct ExternalEngramSpec {
  std::string source;
  // Maps external tensor name -> plain shard filename.
  std::map<std::string, std::string, std::less<>> weight_map;
  // Maps plain shard filename -> expected identity (size / SHA-256 / layer).
  std::map<std::string, ExpectedExternalShard, std::less<>> shards;
  // True for Mia's `external_engram.json` (only `embed.{weight,scale}`);
  // false for TFQ's index-referenced external shards (all 12 tensors).
  bool tables_only = false;
};

struct ResolvedExternalShard {
  std::string filename;
  std::filesystem::path path;
  std::uint64_t bytes = 0;
  std::uint64_t device = 0;
  std::uint64_t inode = 0;
  base::Sha256Digest sha256{};
  // True ONLY when authenticated against a strictly validated auto-discovered
  // `llmp-archive.json` entry without stream-hashing the payload.
  bool archive_authenticated = false;
};

struct ExternalEngramResolveOptions {
  // Explicit `--engram <path>` directory; when set, no fallback search runs
  // and SHA-256 is ALWAYS stream-verified.
  std::optional<std::filesystem::path> explicit_dir;
  // Optional extra archive roots to scan for `hf/<org>/<repo>@<commit>/llmp-archive.json`.
  std::vector<std::filesystem::path> archive_roots;
  // Optional extra staged model roots (`<org>/<repo>@<commit>/`) to scan.
  std::vector<std::filesystem::path> staged_roots;
  // When true, always stream-hash every resolved external shard even for
  // auto-discovered archive revisions.
  bool force_verify_sha256 = false;
  // Explicit trusted shard pins. When empty, selects strictly between
  // `kDsv41_1214EngramShards` and `kDsv41_1017EngramShards` using explicit
  // SHA-256s or the declared repo revision name (without `@<commit>`); refuses
  // ambiguity or conflict.
  std::span<const ExternalShardPin> pins{};
};

// Parses and validates `external_engram.json` and optional
// `external_engram.sha256` text. When `pins` is empty, selects a single
// consistent known revision (1017 vs 1214) from `sha256_text` or `source` and
// refuses ambiguous, unknown, or mixed-revision declarations.
std::expected<ExternalEngramSpec, Error> ParseExternalEngramManifest(
    std::string_view manifest_json, std::optional<std::string_view> sha256_text,
    std::span<const ExternalShardPin> pins = {});

// Reads and validates `external_engram.json` (+ optional
// `external_engram.sha256`) from `checkpoint_dir`, enforcing `ResolvesInside`
// for both files. Returns nullopt if `external_engram.json` is absent.
std::expected<std::optional<ExternalEngramSpec>, Error> ReadExternalEngramManifest(
    const std::filesystem::path& checkpoint_dir, std::span<const ExternalShardPin> pins = {});

// Reads optional authoritative shard SHA-256 declarations for `shard_names`
// from `external_engram.sha256` and/or non-present entries in
// `llmp-archive.json` inside `checkpoint_dir` (enforcing `ResolvesInside`).
// Refuses conflicts between the two sources.
std::expected<std::map<std::string, base::Sha256Digest, std::less<>>, Error>
ReadDeclaredExternalShardDigests(const std::filesystem::path& checkpoint_dir,
                                 const std::set<std::string, std::less<>>& shard_names);

// Whether the repository name supplies revision evidence (including conflicting hints).
bool HasEngramRevisionHint(std::string_view source_hint);

// Builds an ExternalEngramSpec from missing `*.engram.*` entries in a
// safetensors index. Refuses if any missing tensor is not an Engram tensor or
// if revision identity is ambiguous/conflicting when `pins` is empty.
std::expected<ExternalEngramSpec, Error> BuildExternalEngramSpecFromIndex(
    const std::map<std::string, std::string, std::less<>>& missing_entries,
    std::span<const ExternalShardPin> pins = {},
    const std::map<std::string, base::Sha256Digest, std::less<>>* shard_sha256s = nullptr,
    std::string_view source_hint = {});

// Streams a file descriptor from offset 0 and computes its SHA-256 digest.
std::expected<base::Sha256Digest, Error> HashFileSha256(int fd, std::uint64_t expected_bytes,
                                                        std::uint64_t file_index = kNoItem);

// Resolves and authenticates every shard named in `spec`:
//   1. Refuses immediately if any shard lacks an expected SHA-256 digest.
//   2. Explicit `options.explicit_dir` (no fallback; always stream-hashes).
//   3. Auto-discovered archive `hf/<org>/<repo>@<commit>/llmp-archive.json`
//      under validated `llmp-archive-root.json` roots (skip-hash allowed only
//      when `!force_verify_sha256` and opened `dev`/`ino` matches).
//   4. Auto-discovered staged `<root>/<org>/<repo>@<commit>/` directories
//      under `options.staged_roots`, `LLMP_TEST_MODELS`, or
//      `~/.local/share/llmp/models` (always stream-hashed unless under a
//      validated archive root).
//   5. Otherwise refuses naming missing shard(s) and `--engram`.
std::expected<std::map<std::string, ResolvedExternalShard, std::less<>>, Error>
ResolveExternalEngramShards(const std::filesystem::path& checkpoint_dir,
                            const ExternalEngramSpec& spec,
                            const ExternalEngramResolveOptions& options = {});

// Validates that an external shard's parsed tensor names belong to the expected
// Engram layer (catches swapped shard 47 <-> shard 48) and contain every tensor
// declared in `spec` for that shard.
std::expected<void, Error> ValidateExternalShardTensors(
    const ExternalEngramSpec& spec, std::string_view shard_filename,
    std::span<const std::string_view> present_tensors, std::uint64_t file_index = kNoItem);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_EXTERNAL_ENGRAM_H_
