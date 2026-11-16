// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "pdf/pdf_png.h"

#include <zlib.h>

#include <array>
#include <cstring>
#include <string_view>

namespace llmp::pdf {
namespace {

void PutU32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<std::uint8_t>(v >> shift));
}

void PutChunk(std::vector<std::uint8_t>& out, std::string_view type, const std::uint8_t* data,
              std::size_t size) {
  PutU32(out, static_cast<std::uint32_t>(size));
  const std::size_t start = out.size();
  out.insert(out.end(), type.begin(), type.begin() + 4);
  if (size != 0) out.insert(out.end(), data, data + size);
  const uLong crc = crc32(0, out.data() + start, static_cast<uInt>(out.size() - start));
  PutU32(out, static_cast<std::uint32_t>(crc));
}

}  // namespace

std::expected<std::vector<std::uint8_t>, std::string> EncodePagePng(const PageImage& image) {
  if (image.width == 0 || image.height == 0 ||
      image.rgb.size() != static_cast<std::size_t>(image.width) * image.height * 3) {
    return std::unexpected("the page image is malformed");
  }
  const std::size_t row = static_cast<std::size_t>(image.width) * 3;
  std::vector<std::uint8_t> raw((row + 1) * image.height);
  for (std::uint32_t y = 0; y < image.height; ++y) {
    raw[y * (row + 1)] = 0;
    std::memcpy(raw.data() + (y * (row + 1)) + 1, image.rgb.data() + (y * row), row);
  }
  uLongf packed_size = compressBound(static_cast<uLong>(raw.size()));
  std::vector<std::uint8_t> packed(packed_size);
  if (compress2(packed.data(), &packed_size, raw.data(), static_cast<uLong>(raw.size()), 6) !=
      Z_OK) {
    return std::unexpected("compressing the page image failed");
  }
  std::vector<std::uint8_t> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  std::vector<std::uint8_t> header;
  PutU32(header, image.width);
  PutU32(header, image.height);
  header.insert(header.end(),
                {8, 2, 0, 0, 0});  // 8-bit RGB, deflate, no filter method, no interlace
  PutChunk(out, "IHDR", header.data(), header.size());
  PutChunk(out, "IDAT", packed.data(), packed_size);
  PutChunk(out, "IEND", nullptr, 0);
  return out;
}

}  // namespace llmp::pdf
