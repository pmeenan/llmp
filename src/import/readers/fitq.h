// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Native FITQ 1.0 single-file container reader (`.fitq`, Morrowmake/fitq
// FORMAT.md v1.0). Treats all header and payload bytes as untrusted input
// (D-009): strict prefix/padding/JSON validation, duplicate-key refusal,
// signature and weights_sha256 verification, sorted 64-byte-aligned
// non-overlapping parts, zero-gap checks, and exact EOF enforcement.

#ifndef LLMP_IMPORT_READERS_FITQ_H_
#define LLMP_IMPORT_READERS_FITQ_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string_view>

#include "import/checkpoint.h"
#include "import/error.h"

namespace llmp::import {

inline constexpr std::uint64_t kMaxFitqHeaderBytes = std::uint64_t{64} << 20U;
inline constexpr std::uint64_t kFitqPartAlignment = 64;

// True if `path` is a `.fitq` regular file or a directory holding `*.fitq`.
bool ClaimsFitq(const std::filesystem::path& path);

// Read a `.fitq` file or a directory containing exactly one `*.fitq` file
// (and optional `config.json` + tokenizer/template/processor sidecars) into
// a normalized Checkpoint with SourceFile::parsed receipts.
std::expected<Checkpoint, Error> ReadFitq(const std::filesystem::path& path);

// Stream-verify every tensor's `tensor_sha256` and every inter-part zero gap
// on an on-disk `.fitq` file (bounded 1 MiB scratch buffer).
std::expected<void, Error> VerifyFitqPayload(const std::filesystem::path& path);

// Parse and verify a complete FITQ 1.0 file image in memory (checks header,
// signature, weights_sha256, part layout, zero gaps, and every tensor_sha256).
std::expected<Checkpoint, Error> ParseFitq(std::span<const std::byte> file_bytes,
                                           std::string_view file_name = "model.fitq",
                                           std::string_view config_json = {});

}  // namespace llmp::import

#endif  // LLMP_IMPORT_READERS_FITQ_H_
