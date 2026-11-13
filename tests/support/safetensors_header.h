// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A `.safetensors` file's header, read for tests' reference loaders (Clef's
// head, the drafter pipeline): test support only. Production reads
// checkpoints through the importer (import/readers/safetensors.h).

#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::test_support {

struct SafetensorsTensorHeader {
  std::string name;
  std::string dtype;
  std::vector<std::uint64_t> shape;
  std::uint64_t data_begin = 0;
  std::uint64_t data_end = 0;
  std::uint64_t expected_bytes = 0;

  static std::optional<std::uint64_t> ElementSizeForDtype(std::string_view dtype) noexcept;
  std::optional<std::uint64_t> ElementSize() const noexcept { return ElementSizeForDtype(dtype); }
  std::optional<std::uint64_t> CheckedBytes() const noexcept;
  std::uint64_t TotalBytes() const noexcept { return expected_bytes; }
};

struct SafetensorsFileHeader {
  std::uint64_t header_len = 0;
  std::uint64_t data_base = 0;
  std::uint64_t file_size = 0;
  std::vector<SafetensorsTensorHeader> tensors;

  const SafetensorsTensorHeader* FindTensor(std::string_view name) const noexcept;
};

// Reads and validates a `.safetensors` file header, checking that every tensor
// entry has a supported dtype, non-overflowing shape byte count, ordered
// `[data_begin, data_end]` matching `expected_bytes`, and `data_base + data_end <= file_size`.
std::expected<SafetensorsFileHeader, std::string> ReadSafetensorsFileHeader(
    std::string_view path, std::uint64_t max_header_bytes = std::uint64_t{64} << 20U);

}  // namespace llmp::test_support
