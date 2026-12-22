// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Native FITQ 2.0 container reader (`fitq_manifest.json` + aligned `.safetensors`
// shards; tpurtell/GPTQModel fitq2.py, tpurtell/cuteafd). Treats all manifest,
// config, and shard headers as untrusted input (D-009):
//   - strict `2.0-dev` manifest parsing, signature & float-free weights_sha256;
//   - ignores `__fitq_pad_*` / `__fitq_shard_pad` alignment padding entries cleanly;
//   - never opens `reply-ref-*.safetensors` (and refuses them if listed in manifest);
//   - preserves `meta.model.config_sha256` (which hashes the original config before
//     `quantization_config` injection) without falsely rejecting packaged archives;
//   - pairs 128 `exact F8_E4M3` PLE shards with the shared `BF16` `ngram_embedding.weight_scale`.

#ifndef LLMP_IMPORT_READERS_FITQ2_H_
#define LLMP_IMPORT_READERS_FITQ2_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <string_view>

#include "import/checkpoint.h"
#include "import/error.h"

namespace llmp::import {

inline constexpr std::uint64_t kMaxFitq2ManifestBytes = std::uint64_t{64} << 20U;
inline constexpr std::uint64_t kFitq2DataAlignment = 256;
inline constexpr std::uint64_t kFitq2MaxPadBytes = 16384;

// True if `path` is a directory containing `fitq_manifest.json`.
bool ClaimsFitq2(const std::filesystem::path& path);

// Read a FITQ 2.0 checkpoint directory into a normalized Checkpoint with
// SourceFile::parsed receipts for every shard, manifest, config, and sidecar.
std::expected<Checkpoint, Error> ReadFitq2(const std::filesystem::path& directory);

// Stream-verify every shard's full SHA-256 against `meta.shards[].sha256`.
std::expected<void, Error> VerifyFitq2Shards(const std::filesystem::path& directory);

// Parse and verify a `fitq_manifest.json` document alone (signature,
// float-free weights_sha256, schema invariants). Exposed for unit/fuzz tests.
std::expected<void, Error> VerifyFitq2Manifest(std::string_view manifest_json);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_READERS_FITQ2_H_
