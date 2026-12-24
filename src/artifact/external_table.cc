// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "artifact/external_table.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "artifact/error.h"
#include "artifact/schema.h"
#include "base/sha256.h"
#include "format/encoding.h"
#include "platform/direct_io.h"

namespace llmp::artifact {
namespace {

using schema::Fail;

bool ValidExternalShardFilename(std::string_view name) {
  return !name.empty() && name.size() <= 255 && name.ends_with(".safetensors") &&
         schema::IsFileName(name);
}

bool RangesOverlap(std::uint64_t a_off, std::uint64_t a_len, std::uint64_t b_off,
                   std::uint64_t b_len) {
  const std::uint64_t a_end = a_off + a_len;
  const std::uint64_t b_end = b_off + b_len;
  return a_off < b_end && b_off < a_end;
}

std::expected<OpenedExternalTable, Error> TryOpenDirect(const std::filesystem::path& path,
                                                        std::uint64_t expected_bytes,
                                                        bool buffered_fallback) {
  const std::filesystem::path parent = path.parent_path();
  const std::string name = path.filename().string();
  if (parent.empty() || name.empty() || !schema::IsFileName(name)) {
    return Fail(Rule::kPath, "invalid external table candidate path");
  }
  FileDescriptor dir(::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!dir.valid()) {
    return Fail(Rule::kFileType, "external table directory unavailable");
  }
  auto opened = platform::OpenForDirectRead(dir.get(), name.c_str(), buffered_fallback);
  if (!opened) {
    return Fail(opened.error() == EINVAL ? Rule::kIo : Rule::kFileType,
                "cannot open external table for direct read");
  }
  FileDescriptor fd(opened->fd);
  struct stat status{};
  if (::fstat(fd.get(), &status) != 0) {
    return Fail(Rule::kIo, "fstat failed on external table");
  }
  if (!S_ISREG(status.st_mode)) {
    return Fail(Rule::kFileType, "external table is not a regular file");
  }
  if (status.st_size < 0 || static_cast<std::uint64_t>(status.st_size) != expected_bytes) {
    return Fail(Rule::kFileSize, "external table size differs from manifest");
  }
  const int flags = ::fcntl(fd.get(), F_GETFL);
  if (flags < 0 || ::fcntl(fd.get(), F_SETFL, flags & ~O_NONBLOCK) != 0) {
    return Fail(Rule::kIo, "fcntl failed on external table");
  }
  return OpenedExternalTable{.fd = std::move(fd), .path = path, .direct = opened->direct};
}

}  // namespace

std::expected<void, Error> ValidateExternalTableRef(const ExternalTableRef& ref,
                                                    std::uint64_t item) {
  std::uint64_t total = 0, head = 0, row = 0;
  for (const auto& segment : ref.segments) {
    if ((total && (head != segment.first_head || row != segment.first_row)) ||
        segment.valid_rows > ref.rows - total || segment.sha256 != ref.file_sha256)
      return Fail(Rule::kBounds, "inconsistent external segment", item);
    total += segment.valid_rows;
    head = std::uint64_t{segment.first_head} + segment.head_count;
    row = segment.first_row + segment.valid_rows;
    auto& offsets = segment.offsets;
    if (!segment.head_count || segment.first_head > UINT32_MAX - segment.head_count ||
        segment.first_row > UINT64_MAX - segment.valid_rows || !segment.valid_rows ||
        segment.valid_rows > ref.rows || offsets.size() != std::uint64_t{segment.head_count} + 1 ||
        offsets.front() != 0 || offsets.back() != segment.valid_rows ||
        std::ranges::adjacent_find(offsets, std::greater_equal<>()) != offsets.end())
      return Fail(Rule::kBounds, "invalid external head boundaries", item);
  }
  if (!schema::IsName(ref.name)) {
    return Fail(Rule::kSchema, "external table name is invalid", item);
  }
  if (!ValidExternalShardFilename(ref.shard_filename)) {
    return Fail(Rule::kPath, "external table shard filename is invalid", item);
  }
  if (ref.rows == 0 || ref.data_row_bytes == 0 || ref.scale_row_bytes == 0 || ref.block_size == 0) {
    return Fail(Rule::kRepr, "external table geometry must be positive", item);
  }
  if (ref.data_encoding != format::Encoding::kF8E4M3 ||
      ref.scale_encoding != format::Encoding::kE8M0) {
    return Fail(Rule::kRepr, "unsupported external table encoding pair", item);
  }
  std::uint64_t expected_data_row = 0;
  if (__builtin_mul_overflow(ref.scale_row_bytes, std::uint64_t{ref.block_size},
                             &expected_data_row) ||
      expected_data_row != ref.data_row_bytes) {
    return Fail(Rule::kRepr, "external table scale block geometry disagrees with row width", item);
  }
  std::uint64_t data_total = 0;
  std::uint64_t scale_total = 0;
  std::uint64_t data_end = 0;
  std::uint64_t scale_end = 0;
  if (__builtin_mul_overflow(ref.rows, ref.data_row_bytes, &data_total) ||
      data_total != ref.row_data_bytes ||
      __builtin_mul_overflow(ref.rows, ref.scale_row_bytes, &scale_total) ||
      scale_total != ref.scale_bytes ||
      __builtin_add_overflow(ref.row_data_offset, ref.row_data_bytes, &data_end) ||
      __builtin_add_overflow(ref.scale_offset, ref.scale_bytes, &scale_end)) {
    return Fail(Rule::kBounds, "external table byte range overflows", item);
  }
  if (data_end > ref.file_bytes.value() || scale_end > ref.file_bytes.value()) {
    return Fail(Rule::kBounds, "external table byte range exceeds file_bytes", item);
  }
  if (RangesOverlap(ref.row_data_offset, ref.row_data_bytes, ref.scale_offset, ref.scale_bytes)) {
    return Fail(Rule::kOverlap, "external table data and scale ranges overlap", item);
  }
  return {};
}

std::filesystem::path SharedExternalTablePath(const std::filesystem::path& store_root,
                                              const Digest& file_sha256) {
  return store_root / kSharedTablesDir / base::ToHex(file_sha256);
}

std::expected<OpenedExternalTable, Error> OpenExternalTableForDirectRead(
    const ExternalTableRef& ref, std::span<const std::filesystem::path> search_roots,
    bool buffered_fallback) {
  if (auto ok = ValidateExternalTableRef(ref); !ok) {
    return std::unexpected(ok.error());
  }
  const std::string hex = base::ToHex(ref.file_sha256);
  std::optional<Error> last_error;
  // Content-addressed candidates ONLY: never open by plain `<shard_filename>`
  // because DeepSeek-V4.1 1017 and 1214 share identical shard filenames and sizes.
  for (const auto& root : search_roots) {
    const std::array<std::filesystem::path, 2> candidates = {
        SharedExternalTablePath(root, ref.file_sha256),
        root / hex,
    };
    for (const auto& cand : candidates) {
      struct stat st{};
      if (::lstat(cand.c_str(), &st) != 0) {
        if (errno == ENOENT) continue;
        last_error =
            Error{.rule = Rule::kFileType, .reason = "cannot inspect external table candidate"};
        continue;
      }
      if (S_ISLNK(st.st_mode)) {
        return Fail(Rule::kFileType, "external table candidate must not be a symlink");
      }
      auto opened = TryOpenDirect(cand, ref.file_bytes.value(), buffered_fallback);
      if (opened) return opened;
      last_error = opened.error();
    }
  }
  if (last_error) return std::unexpected(*last_error);
  return Fail(Rule::kFileSet, "external table object not found in search roots");
}

}  // namespace llmp::artifact
