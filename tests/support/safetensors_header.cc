// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/safetensors_header.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"

namespace llmp::test_support {
namespace {

namespace json = base::json;

std::unexpected<std::string> Refused(std::string why) { return std::unexpected(std::move(why)); }

}  // namespace

std::optional<std::uint64_t> SafetensorsTensorHeader::ElementSizeForDtype(
    std::string_view dtype) noexcept {
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
  if (dtype == "I64" || dtype == "U64" || dtype == "F64") return 8;
  if (dtype == "I8" || dtype == "U8" || dtype == "BOOL" || dtype == "F8_E4M3" ||
      dtype == "F8_E5M2") {
    return 1;
  }
  return std::nullopt;
}

std::optional<std::uint64_t> SafetensorsTensorHeader::CheckedBytes() const noexcept {
  const auto elem = ElementSize();
  if (!elem) return std::nullopt;
  std::uint64_t count = 1;
  for (auto d : shape) {
    if (__builtin_mul_overflow(count, d, &count)) return std::nullopt;
  }
  std::uint64_t total = 0;
  if (__builtin_mul_overflow(count, *elem, &total)) return std::nullopt;
  return total;
}

const SafetensorsTensorHeader* SafetensorsFileHeader::FindTensor(
    std::string_view name) const noexcept {
  for (const auto& th : tensors) {
    if (th.name == name) return &th;
  }
  return nullptr;
}

std::expected<SafetensorsFileHeader, std::string> ReadSafetensorsFileHeader(
    std::string_view path, std::uint64_t max_header_bytes) {
  std::ifstream f(std::string(path), std::ios::binary);
  if (!f.is_open()) {
    return Refused(std::format("failed to open safetensors file: {}", path));
  }

  f.seekg(0, std::ios::end);
  const auto end_pos = f.tellg();
  if (!f.good() || end_pos < 8) {
    return Refused("safetensors file shorter than 8-byte header length");
  }
  const auto file_size = static_cast<std::uint64_t>(end_pos);
  f.seekg(0, std::ios::beg);

  std::array<std::uint8_t, 8> len_bytes{};
  f.read(reinterpret_cast<char*>(len_bytes.data()), static_cast<std::streamsize>(len_bytes.size()));
  if (std::cmp_not_equal(f.gcount(), len_bytes.size())) {
    return Refused("safetensors file shorter than 8-byte header length");
  }

  std::uint64_t header_len = 0;
  for (std::size_t i = 0; i < len_bytes.size(); ++i) {
    header_len |= (static_cast<std::uint64_t>(len_bytes[i]) << (i * 8));
  }

  if (header_len == 0 || (max_header_bytes > 0 && header_len > max_header_bytes)) {
    return Refused(std::format("invalid safetensors header length: {} bytes", header_len));
  }
  if (header_len > file_size - 8) {
    return Refused("truncated safetensors header");
  }

  std::string header_json(static_cast<std::size_t>(header_len), '\0');
  f.read(header_json.data(), static_cast<std::streamsize>(header_len));
  if (std::cmp_not_equal(f.gcount(), header_len)) {
    return Refused("truncated safetensors header");
  }

  auto doc = json::Parse(header_json);
  if (!doc) {
    return Refused(
        std::format("failed to parse safetensors header JSON: {}", doc.error().ToString()));
  }

  const auto root = doc->root();
  if (!root.is_object()) {
    return Refused("safetensors header root is not a JSON object");
  }

  SafetensorsFileHeader result{};
  result.header_len = header_len;
  result.data_base = 8 + header_len;
  result.file_size = file_size;

  const std::size_t num_members = root.size();
  result.tensors.reserve(num_members);

  for (std::size_t i = 0; i < num_members; ++i) {
    const std::string_view name = root.key(i);
    if (name == "__metadata__") continue;

    const auto tensor_val = root.member(i);
    if (!tensor_val.is_object()) {
      return Refused(std::format("safetensors entry '{}' is not a JSON object", name));
    }

    SafetensorsTensorHeader th{};
    th.name = std::string(name);

    const auto dtype_val = tensor_val.find("dtype");
    if (!dtype_val || !dtype_val->is_string()) {
      return Refused(std::format("missing dtype for tensor '{}'", name));
    }
    th.dtype = std::string(dtype_val->string());
    if (!th.ElementSize().has_value()) {
      return Refused(std::format("unsupported dtype '{}' for tensor '{}'", th.dtype, name));
    }

    const auto shape_val = tensor_val.find("shape");
    if (!shape_val || !shape_val->is_array()) {
      return Refused(std::format("missing or invalid shape for tensor '{}'", name));
    }
    const std::size_t rank = shape_val->size();
    th.shape.reserve(rank);
    for (std::size_t r = 0; r < rank; ++r) {
      const auto d = shape_val->at(r).int64();
      if (!d || *d < 0) {
        return Refused(std::format("invalid shape dimension for tensor '{}'", name));
      }
      th.shape.push_back(static_cast<std::uint64_t>(*d));
    }

    const auto expected_bytes = th.CheckedBytes();
    if (!expected_bytes.has_value()) {
      return Refused(std::format("byte size overflow for tensor '{}'", name));
    }
    th.expected_bytes = *expected_bytes;

    const auto offsets_val = tensor_val.find("data_offsets");
    if (!offsets_val || !offsets_val->is_array() || offsets_val->size() != 2) {
      return Refused(std::format("invalid data_offsets for tensor '{}'", name));
    }
    const auto b = offsets_val->at(0).int64();
    const auto e = offsets_val->at(1).int64();
    if (!b || !e || *b < 0 || *e < *b) {
      return Refused(std::format("invalid data_offsets values for tensor '{}'", name));
    }
    th.data_begin = static_cast<std::uint64_t>(*b);
    th.data_end = static_cast<std::uint64_t>(*e);
    if (th.data_end - th.data_begin != th.expected_bytes) {
      return Refused(std::format("byte length mismatch for tensor '{}': expected {}, found {}",
                                 name, th.expected_bytes, th.data_end - th.data_begin));
    }
    if (th.data_end > file_size - result.data_base) {
      return Refused(std::format("tensor '{}' data_offsets [{}, {}] exceed file size {}", name,
                                 th.data_begin, th.data_end, file_size));
    }

    result.tensors.push_back(std::move(th));
  }

  return result;
}

}  // namespace llmp::test_support
