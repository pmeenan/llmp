// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-License-Identifier: Apache-2.0

// Native TFQ6 (`*.tffp6`, TFP6 v6) container reader (D-009, D-109).
// Treats all headers, metadata, scales, sign vectors, and payloads as untrusted
// input:
//   - independent validation of TFP6 v6 magic/version/flags and 16 KiB section
//     alignment (never trusts `tfq6_manifest.json`);
//   - checked 64-bit arithmetic on every offset, count, and section endpoint;
//   - strict finite-FP16 validation on all block scales, `su`, and `sv` vectors
//     plus 4-half alignment on `su_off` and `sv_off`;
//   - full `per_rowblk_rate` metadata validation when present;
//   - parallel bounded-buffer seed-0 XXH64 verification over every tensor's
//     weight words.

#ifndef LLMP_IMPORT_READERS_TFQ6_H_
#define LLMP_IMPORT_READERS_TFQ6_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "import/checkpoint.h"
#include "import/error.h"
#include "import/files.h"

namespace llmp::import {

struct ReadOptions;

struct Tfp6HeaderView {
  std::uint32_t magic = 0;
  std::uint32_t version = 0;
  std::uint32_t num_tensors = 0;
  std::uint32_t flags = 0;
  std::uint64_t off_meta = 0;
  std::uint64_t off_scales = 0;
  std::uint64_t off_su_sv = 0;
  std::uint64_t off_weights = 0;
  std::uint64_t total_scale_halfs = 0;
  std::uint64_t total_weight_words = 0;
};

struct Tfp6TensorInfo {
  std::string name{};
  std::uint32_t r = 0;
  std::uint32_t c = 0;
  std::uint32_t orig_r = 0;
  std::uint32_t orig_c = 0;
  std::uint32_t rate_x2 = 0;
  std::uint32_t flags = 0;
  std::uint32_t sc_off = 0;
  std::uint32_t su_off = 0;
  std::uint32_t sv_off = 0;
  float snr_db = 0.0F;
  std::uint64_t word_off = 0;
  std::uint64_t word_count = 0;
  std::uint64_t weight_xxh64 = 0;
  std::uint64_t block_meta_off = 0;
  // Byte offsets within the `.tffp6` file.
  std::uint64_t codes_file_offset = 0;
  std::uint64_t codes_bytes = 0;
  std::uint64_t scales_file_offset = 0;
  std::uint64_t scales_bytes = 0;
  std::uint64_t su_file_offset = 0;
  std::uint64_t su_bytes = 0;
  std::uint64_t sv_file_offset = 0;
  std::uint64_t sv_bytes = 0;
  // Present when `flags & kTfq6FlagPerRowblkRate`.
  std::vector<std::uint8_t> rowblk_rates{};
  std::vector<std::uint64_t> rowblk_word_offs{};
};

struct Tfp6ParsedShard {
  Tfp6HeaderView header{};
  std::vector<Tfp6TensorInfo> tensors{};
  std::uint64_t file_bytes = 0;
  ParsedPrefix parsed{};
};

// True if `path` is a `*.tffp6` file or a directory containing
// `tfq6_manifest.json` or any `moe_L*.tffp6` file.
bool ClaimsTfq6(const std::filesystem::path& path);

// Parse and validate a complete TFP6 v6 shard image in memory.
// Checks header, alignment, ranges, names, finite FP16 scales/su/sv,
// optional row-block metadata, and (when `verify_checksums`) seed-0 XXH64.
std::expected<Tfp6ParsedShard, Error> ValidateTfp6Shard(std::span<const std::byte> bytes,
                                                        bool verify_checksums = true);

// Validate an on-disk TFP6 v6 file using bounded reads (no full-file mmap).
// When `verify_checksums` is true, verifies every tensor's seed-0 XXH64 in
// parallel across up to `max_threads` worker threads using 1 MiB scratch buffers.
std::expected<Tfp6ParsedShard, Error> ValidateTfp6File(const std::filesystem::path& path,
                                                       bool verify_checksums = true,
                                                       std::size_t max_threads = 4);

// Parse a complete TFP6 v6 shard image in memory into a normalized Checkpoint.
std::expected<Checkpoint, Error> ParseTfq6Shard(std::span<const std::byte> bytes,
                                                std::string_view file_name = "moe_L00.tffp6",
                                                bool verify_checksums = true);

// Read a `.tffp6` file or a TFQ6 checkpoint directory (validating all `.tffp6`
// shards independently and delegating non-MoE/Vision/MTP/Engram tensors to
// ReadSafetensors when present).
std::expected<Checkpoint, Error> ReadTfq6(const std::filesystem::path& path);
std::expected<Checkpoint, Error> ReadTfq6(const std::filesystem::path& path,
                                          const ReadOptions& options);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_READERS_TFQ6_H_
